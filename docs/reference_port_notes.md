# Spikformer Reference 포팅 노트
> 작성: 2026-06-01 | reference-analyst  
> 기준 레포: `reference_model/spikformer` (ICLR 2023)  
> 진실의 원천: `docs/ARCHITECTURE_v1.md`, `docs/ENV.md`  
> 목적: UWB 레이더(time×range_bin=361, 1ch 2D) + Spikformer 백본 포팅

---

## 0. 레포 구조 및 변형 3종

| 변형 | 입력 | T | SPS 특징 | MLP/SSA 텐서 | 파일 경로 |
|---|---|---|---|---|---|
| **cifar10** | 3ch RGB 32×32 이미지 | 4 (forward에서 repeat) | maxpool×2 (×1/4 다운샘플) | `Linear`+BN | `cifar10/model.py` |
| **cifar10dvs** | 2ch DVS 128×128 (T=16 내장) | 16 (데이터 자체 T축) | maxpool×4 (×1/16) | `Conv1d`+BN | `cifar10dvs/model.py` |
| **imagenet** | 3ch RGB 224×224 | 4 (forward 하드코딩) | maxpool×4 (×1/16) | `Conv1d`+BN (2D 혼합) | `imagenet/model.py` |

**포팅 기준 변형**: **cifar10** (단일 스케일 SPS, Linear 기반 SSA/MLP, T 파라미터화)이 가장 구조가 단순하고 수정이 용이. DVS 변형의 4-maxpool SPS 구조도 참조.

---

## 1. 핵심 모듈 분석

### 1-1. SPS (Spiking Patch Splitting) — 2D patch embedding

**역할**: 이미지/데이터 → spike 피처맵 → `(T, B, N, C)` 패치 토큰 시퀀스

**파일**: `cifar10/model.py` 클래스 `SPS` (lines 109-167)

```
구조 (cifar10 변형):
Conv2d(C_in, D//8, 3, s=1) → BN2d → MultiStepLIF
Conv2d(D//8, D//4, 3, s=1) → BN2d → MultiStepLIF
Conv2d(D//4, D//2, 3, s=1) → BN2d → MultiStepLIF → MaxPool2d(2)
Conv2d(D//2, D,    3, s=1) → BN2d → MultiStepLIF → MaxPool2d(2)
── 결과: H//4 × W//4 ──
rpe_conv (Conv2d D→D, 3, s=1) → BN2d → MultiStepLIF  [RPE: relative position encoding]
x = x + x_feat  (RPE 잔차)
flatten(-2) → transpose(-1,-2)  →  (T, B, N, C)  where N = (H//4)*(W//4)
```

**시그니처**: `SPS(img_size_h, img_size_w, patch_size, in_channels, embed_dims)`
- `patch_size`는 cifar10에서 effective stride 결정용(MaxPool 2회 → ×1/4, patch_size=4 대응)
- DVS/ImageNet 변형은 MaxPool 4회 → ×1/16, patch_size=16 대응

**forward 입력 shape**: `(T, B, C, H, W)`

---

### 1-2. SSA (Spike Self-Attention)

**역할**: Transformer Self-Attention을 spike 도메인으로. 소프트맥스 대신 LIF 비선형으로 attention 계산.

**파일**: `cifar10/model.py` 클래스 `SSA` (lines 41-90)

```
입력: (T, B, N, C)
Q: Linear(C,C) → BN1d → MultiStepLIF  → reshape (T,B,N,H,C//H)
K: Linear(C,C) → BN1d → MultiStepLIF  → reshape
V: Linear(C,C) → BN1d → MultiStepLIF  → reshape

attn = Q @ K^T  * scale(0.125)   # no softmax
x    = attn @ V
x = attn_lif(x)   # v_threshold=0.5 (낮춰서 더 많이 발화)
proj_linear → BN1d → proj_lif
출력: (T, B, N, C)
```

**핵심 포인트**:
- `scale = 0.125` (= 1/8, NOT 1/sqrt(d_head)) — **상수로 고정**, d에 무관
- cifar10은 Q/K/V에 `nn.Linear`, imagenet/DVS는 `nn.Conv1d(k=1)` 사용 (기능 동일)
- `attn_lif`의 `v_threshold=0.5` (기본값 1.0보다 낮음) — 어텐션 맵을 더 희소하게 유지
- `detach_reset=True` — BPTT 시 reset 경로 그래디언트 분리 (표준 SNN 학습 기법)

---

### 1-3. LIF / Surrogate

**파일**: 전 모델에서 동일 import
```python
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
```

**파라미터**:
- `tau=2.0` — 막전위 감쇠 상수 (leaky integrate, default)
- `detach_reset=True` — reset 분리 (ICLR 논문 권장)
- `backend='cupy'` — CUDA 가속 (cupy 없으면 'torch'로 변경)
- `v_threshold=1.0` (기본) 또는 `0.5` (attn_lif만)

**Surrogate function**: `MultiStepLIFNode` 기본 = `sigmoid` surrogate (알파 4.0).  
reference 코드는 surrogate를 명시적으로 overriding하지 않음 — 기본값 사용.

---

### 1-4. MLP

**파일**: `cifar10/model.py` 클래스 `MLP` (lines 12-38)

```
입력: (T, B, N, C)
fc1_linear(C → C*r) → BN1d → MultiStepLIF
fc2_linear(C*r → C) → BN1d → MultiStepLIF
출력: (T, B, N, C)  [같은 shape]
```

**특이점**: 최종 출력도 spike (LIF 뒤에 residual 연결 없음, Block에서 `x = x + mlp(x)`)

---

### 1-5. Block

**파일**: `cifar10/model.py` 클래스 `Block` (lines 92-106)

```python
x = x + self.attn(x)   # residual SSA
x = x + self.mlp(x)    # residual MLP
```

**주의**: `norm1/norm2 (LayerNorm)` 는 정의되어 있지만 **forward에서 호출되지 않음** — cifar10 변형.  
(DVS/ImageNet도 동일. LayerNorm이 dead code로 남아 있음.)

---

### 1-6. 입력 인코딩 / 타임스텝 T

**cifar10/imagenet**:
```python
def forward(self, x):                     # x: (B, C, H, W)
    x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)   # → (T, B, C, H, W)
    x = self.forward_features(x)          # → (T, B, C)
    x = self.head(x.mean(0))             # T평균 후 분류, → (B, num_classes)
```

**DVS**:
```python
def forward(self, x):                     # x: (B, T, C, H, W) — DVS에서 T는 데이터
    x = x.permute(1, 0, 2, 3, 4)        # → (T, B, C, H, W)
    ...
```

**인코딩 방식**: cifar10은 **rate coding 유사** — 동일 프레임을 T번 반복 입력. 각 타임스텝의 LIF가 서로 다른 spike를 출력 (막전위 누적이 다르므로). DVS는 **이벤트 프레임 자체가 T개 시계열** — 다른 도메인.

**T 기본값**: cifar10/imagenet=4, DVS=16 (데이터 T와 일치시킴)

---

### 1-7. Classification Head

**파일**: `cifar10/model.py` `Spikformer.__init__` line 200
```python
self.head = nn.Linear(embed_dims, num_classes)
```

`forward_features`의 출력 `(T, B, C)` → `.mean(0)` → `(B, C)` → Linear head → `(B, num_classes)`  
head는 **일반 Linear** (spike 아님), T 평균 후 연속값으로 분류.

---

### 1-8. 하이퍼파라미터 비교

| 항목 | cifar10 | cifar10dvs | imagenet |
|---|---|---|---|
| img_size | 32×32 | 128×128 | 224×224 |
| in_channels | 3 | 2 | 3 |
| embed_dims | 384 | 256 | 512 |
| num_heads | 12 | 16 | 8 |
| depths | 4 | 2 | 8 |
| patch_size | 4 | 16 | 16 |
| T | 4 | 16 | 4 |
| num_classes | 10 | 10 | 1000 |
| optimizer | AdamW | AdamW | AdamW |
| epochs | 300 | 96 | - |
| lr | 5e-4 | 1e-3 | - |

---

## 2. spikingjelly 사용 패턴

### 2-1. 핵심 import 패턴 (reference 기준)

```python
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from spikingjelly.clock_driven import functional
# DVS만 추가:
from spikingjelly.clock_driven import layer, surrogate
from spikingjelly.datasets import cifar10_dvs
```

### 2-2. reset_net 사용 패턴

```python
# 매 배치 forward/backward 후 반드시 호출
functional.reset_net(model)   # 전체 모델 LIF 막전위 초기화
```

**위치**: `train_one_epoch` → `loss.backward()` + `optimizer.step()` 직후  
**val loop**도 동일하게 호출

### 2-3. 설치 버전 vs reference 버전 차이

| 항목 | reference (0.0.0.0.12) | 설치됨 (0.0.0.0.14) | 호환 여부 |
|---|---|---|---|
| `clock_driven.neuron.MultiStepLIFNode` | 존재 | 존재 (DeprecationWarning 없음) | **OK** |
| `clock_driven.functional.reset_net` | 존재 | 존재 (확인) | **OK** |
| `MultiStepLIFNode(backend='cupy')` | 존재 | 존재 (확인) | **OK (cupy 필요)** |
| `MultiStepLIFNode` 시그니처 | `tau, detach_reset, backend` | `tau, decay_input, v_threshold, v_reset, surrogate_function, detach_reset, backend, lava_s_cale` | **OK, 새 파라미터는 default 사용** |
| `clock_driven.surrogate` | 존재 | 존재 | **OK** |
| `spikingjelly.datasets.cifar10_dvs` | 존재 | 미사용(레이더 불필요) | **N/A** |

**결론**: 0.0.0.0.14는 0.0.0.0.12와 `clock_driven` 경로 유지. 기존 import 그대로 사용 가능.  
단, `cupy` 미설치 시 `backend='cupy'` → `backend='torch'`로 변경 필요.

### 2-4. timm 버전 차이

| 항목 | reference (0.5.4) | 설치됨 (1.0.24) | 조치 |
|---|---|---|---|
| `timm.models.layers.to_2tuple` | 존재 | FutureWarning (→ `timm.layers`) | 경고 억제 or 새 경로 사용 |
| `timm.models.layers.trunc_normal_` | 존재 | FutureWarning | 동일 |
| `timm.models.layers.DropPath` | 존재 | FutureWarning | 동일 |
| `timm.models.registry.register_model` | 존재 | FutureWarning (→ `timm.models`) | 동일 |
| `timm.models.vision_transformer._cfg` | 존재 | **확인됨 OK** | 그대로 사용 가능 |
| `timm.optim.create_optimizer` (DVS) | 존재 | `create_optimizer_v2`로 rename | 본 프로젝트 학습루프 직접 구현 시 `create_optimizer_v2` 사용 |

**조치**: timm은 FutureWarning이지만 여전히 동작. 포팅 시 `timm.layers`로 migration 권장.

---

## 3. 포팅 노트 (레이더 도메인 적용)

### 3-1. 입력 형태 정의

| 항목 | reference (cifar10) | 본 프로젝트 |
|---|---|---|
| 원시 입력 shape | `(B, C=3, H=32, W=32)` | `(B, C=1, H=time=≈50~51, W=range_bin=361)` |
| SPS 입력 (T 반복 후) | `(T=4, B, 3, 32, 32)` | `(T, B, 1, H_t, 361)` |
| SPS 출력 | `(T, B, N=64, C=384)` | `(T, B, N, embed_dims)` |

**레이더 윈도우 크기**: 1 윈도우 ≈ 3s, UWB Fs=17Hz → **≈51프레임** (time 축).  
SPS 입력: `H=51, W=361, C=1`.

### 3-2. SPS 수정 사항 (가장 중요)

**변경 1: `in_channels=1`**
```python
# reference: in_channels=2 (DVS) or 3 (RGB)
SPS(img_size_h=51, img_size_w=361, patch_size=4, in_channels=1, embed_dims=256)
```

**변경 2: maxpool stride 재설계**
- reference cifar10: H=32 → MaxPool×2 → H//4=8, 따라서 N=8×8=64
- 레이더: H=51(time), W=361(bin)
- MaxPool2d(stride=2) 2회 → H//4=12 (51→25→12), W//4=90 (361→180→90)
- N = 12 × 90 = **1080 패치** — cifar10의 64보다 훨씬 큼
- 대안: patch_size 조정하여 N을 줄임. 예) stride=4 MaxPool 또는 patch_size=8
  - stride=4 MaxPool 1회: H//4≈12, W//4≈90 → N≈1080 (동일)
  - stride=2 MaxPool 2회 + stride=4 MaxPool 1회: H//16≈3, W//16≈22 → N≈66 (너무 작음)
  - **권장**: MaxPool 2회(DVS/imagenet 패턴), stride 2회 → H//4, W//4로 유지하되 `embed_dims` 줄이거나 N=1080 수용

**변경 3: RPE conv 출력 shape 수정**
cifar10 SPS는 `reshape(T, B, -1, H//4, W//4)`를 고정값 없이 동적으로 처리.  
DVS는 일부 고정값(`reshape(T,B,-1,64,64)`) 사용 — **레이더로 포팅 시 DVS의 하드코딩 제거**, cifar10 패턴(`-1` 동적 reshape) 따라야 함.

**권장 SPS 파라미터**:
```python
SPS(
    img_size_h=51,      # time 축 (UWB 윈도우 ≈51 프레임)
    img_size_w=361,     # range bin 축
    patch_size=4,       # MaxPool 2회 → ×1/4
    in_channels=1,      # 1채널 레이더
    embed_dims=256      # DVS 변형과 동일 (가벼운 크기)
)
# → N = (51//4) * (361//4) = 12 * 90 = 1080
# 메모리 고려: N=1080은 cifar10(N=64)의 17배. SSA 복잡도 O(N²) → 주의
# 실험: embed_dims=128 또는 num_patches 줄이기 고려
```

### 3-3. 입력 Spike 인코딩 방식 (미정, 3종 후보)

reference는 **rate coding**: 동일 프레임을 T번 repeat하여 각 LIF가 다른 spike 생성.

레이더의 경우 선택지:

| 방식 | 특징 | 구현 |
|---|---|---|
| **Rate coding (reference 동일)** | 간단, 검증됨. 연속값 반복 입력 | `x.unsqueeze(0).repeat(T, ...)` |
| **Threshold encoding** | 강한 신호만 spike. 이벤트성 강조 | 사전 임계화 후 binary 텐서 → repeat |
| **Delta (시간차분) encoding** | 인접 프레임 차이만 spike. 움직임 강조 | `diff = x[1:] - x[:-1]` → 양방향 binary |

**v1 결정**: 아직 미확정 (`ARCHITECTURE_v1.md` §5 열린항목). **Rate coding으로 시작해 ablation**.  
T 정의: `T` = SNN 시뮬레이션 스텝 (입력 반복 횟수). **레이더 time 축(≈51)과 다름**.  
추천 T 초기값: **4** (cifar10과 동일, 메모리 효율).

### 3-4. T 정의 명확화

| T 종류 | 의미 | 값 |
|---|---|---|
| **SNN T** (spiking timestep) | LIF 시뮬레이션 반복 횟수 | 4 (추천 시작값) |
| **레이더 time 프레임** | UWB 윈도우 내 raw 시간 샘플 | ≈51 (17Hz×3s) |
| **Temporal L** | Spikformer 위 Temporal Transformer 입력 윈도우 수 | {2,3,4,5} 스윕 |

SNN T ≠ 레이더 time ≠ Temporal L. **세 개를 명확히 분리해 config에서 관리**.

### 3-5. head 교체

reference:
```python
self.head = nn.Linear(embed_dims, num_classes)  # single linear
```

본 프로젝트 (Path A):
```python
# Head1: 14-class 위치 분류
self.head1 = nn.Linear(embed_dims, 14)   # CE loss

# Head2: 2-class 활동 분류 (정지/이동, 보조, 작은 β)
self.head2 = nn.Linear(embed_dims, 2)    # CE loss

# Path B: Context-Aware Gate + Head3 (호흡) 는 Spikformer 밖에 별도 모듈
```

**Temporal Transformer 연결 지점**:
```
Spikformer(window_t) → feat_t: (B, embed_dims)  [x.mean(0) after T-avg]
stack: [feat_{t-L+1}, ..., feat_t] → TemporalTransformer (causal)
→ out: (B, embed_dims) → Head1, Head2
```

### 3-6. torch 1.10 → 2.3 이슈

| 항목 | 위험도 | 조치 |
|---|---|---|
| `torch.distributed.launch` | 중간 | `torchrun`으로 교체 (단일 GPU면 무관) |
| `torch.cuda.amp.autocast` | 낮음 | 2.3에서 동일 API 존재, `torch.amp.autocast` 신API도 가능 |
| `contiguous()` 남용 | 낮음 | 2.3에서 대부분 불필요, 성능 패널티 없으나 코드에 유지 가능 |
| `view` vs `reshape` | 낮음 | 2.3 에서 reshape이 더 안전 (reference 이미 reshape 사용) |
| inplace 연산 autograd | 낮음 | 2.3에서 더 엄격, `+=` 연산 주의 (reference는 `x = x + ...` 패턴이므로 OK) |
| BN1d on (T*B, C, N) 텐서 | 낮음 | 동작 동일 |

---

## 4. 모듈별 분류: 그대로 / 고쳐서 / 버림

| 모듈 | 분류 | 이유 / 포팅 방법 |
|---|---|---|
| **SSA** (cifar10 버전) | **고쳐 사용** | 구조 그대로, `scale=0.125` 유지, `in_channels`/`embed_dims`만 설정 변경. N=1080일 때 O(N²) 메모리 주의 — `num_heads` 늘려 head당 N 분산 고려 |
| **MLP** (cifar10 버전) | **그대로 사용** | Linear+BN1d 구조 변경 없음. `in_features=embed_dims`만 맞추면 됨 |
| **Block** | **그대로 사용** | SSA+MLP residual 구조 변경 없음. `norm1/norm2` dead code는 제거 or 유지 |
| **SPS** (cifar10 기반) | **고쳐 사용** | `in_channels=1`, `img_size_h=51, img_size_w=361` 변경. DVS의 하드코딩 제거. RPE conv 유지. **`patch_size` 및 maxpool 설계 재검토** |
| **Spikformer.forward** (rate coding T-repeat) | **고쳐 사용** | `x.unsqueeze(0).repeat(T, ...)` 패턴 유지하되 입력 shape `(B,1,H_t,W_r)` 대응. `x.mean(0)` 후 `head` 교체 |
| **Spikformer.head** (단일 Linear) | **버림** | Head1(14-class) + Head2(2-class) 멀티태스크로 교체 |
| **functional.reset_net 호출 패턴** | **그대로 사용** | 매 배치 backward 후 동일하게 유지 |
| **MultiStepLIFNode(tau=2.0, detach_reset=True)** | **그대로 사용** | 설치 버전(0.0.0.0.14)에서 동일 시그니처 확인. `backend='cupy'`는 cupy 설치 여부에 따라 조건 분기 |
| **cifar10/train.py 학습루프** | **버림** | timm 의존 무거운 학습루프. 본 프로젝트는 멀티태스크 손실, LOSO split, 피험자별 DataLoader 필요 → 직접 구현 |
| **timm Mixup/AutoAugment** | **버림** | 이미지 증강. 레이더 데이터에 불적합 |
| **timm create_dataset/create_loader** | **버림** | .mat 파일 기반 커스텀 Dataset/DataLoader 직접 구현 |
| **timm create_optimizer_v2 / create_scheduler** | **조건부 사용** | AdamW + cosine scheduler는 직접 `torch.optim.AdamW` + `CosineAnnealingLR`로 대체 가능 |
| **Temporal Transformer** | **신규 구현** | reference에 없음. Spikformer 출력 feat 위에 causal self-attention (ANN, L 윈도우) |
| **Context-Aware Gate** | **신규 구현** | reference에 없음. SNR+위치예측 기반 레이더 선택 (Path B, 메인 novelty) |
| **Head3 (호흡 spike)** | **신규 구현** | reference에 없음. spike 인코딩 + 특징 손실 |
| **imagenet/model.py SSA `res_attn`** | **버림** | attention residual 전달 (`v` 반환). cifar10 변형이 더 단순하고 충분 |
| **DVS SPS 하드코딩 shape** | **버림** | `reshape(T,B,-1,64,64)` 등 이미지 크기 고정. cifar10 패턴(`-1` 동적) 사용 |

---

## 5. 파일 경로 매핑표 (모듈 → 역할 → 소스)

| 구현할 모듈 | 역할 | reference 소스 | 상태 |
|---|---|---|---|
| `src/model/sps.py::SPS` | 레이더 2D patch embedding (spike) | `cifar10/model.py::SPS` | 고쳐 사용 |
| `src/model/ssa.py::SSA` | Spike Self-Attention | `cifar10/model.py::SSA` | 고쳐 사용 |
| `src/model/mlp.py::SpikeMLP` | Spike MLP block | `cifar10/model.py::MLP` | 그대로 사용 |
| `src/model/block.py::SpikformerBlock` | SSA+MLP residual 블록 | `cifar10/model.py::Block` | 그대로 사용 |
| `src/model/spikformer.py::Spikformer` | 전체 SNN backbone (SPS→Blocks→feat) | `cifar10/model.py::Spikformer` | 고쳐 사용 |
| `src/model/temporal_transformer.py` | Causal temporal attention (L 윈도우) | **신규** | 신규 구현 |
| `src/model/heads.py` | Head1(14cls) + Head2(2cls) + Head3(호흡) | **신규** | 신규 구현 |
| `src/model/gate.py` | Context-Aware Radar Gate (Path B) | **신규** | 신규 구현 |
| `src/model/encoding.py` | 입력 spike 인코딩 (rate/threshold/delta) | **신규** | 신규 구현 |
| `src/train.py` | 학습 루프 (LOSO, 멀티태스크 손실) | `cifar10/train.py` (구조 참고) | 버리고 직접 구현 |
| `src/data/mat_dataset.py` | .mat 로더, 윈도우잉, 피험자별 split | **신규** | 신규 구현 |

---

## 6. 구현 주의사항 체크리스트

### SPS 구현 시
- [ ] `in_channels=1` 확인
- [ ] H=51, W=361 입력에서 MaxPool 2회 후 정확한 출력 크기 계산: `H_out = ceil(51/4)=13`, `W_out = ceil(361/4)=91` (ceil_mode=False이면 floor: 12, 90)
- [ ] `reshape(T, B, -1, H//4, W//4)` 동적 처리 (DVS 하드코딩 금지)
- [ ] N=1080 → SSA 메모리 O(N²T) 부담 확인, 필요시 patch_size 키우기

### SSA 구현 시
- [ ] `scale=0.125` 유지 (d_head 무관 상수)
- [ ] `attn_lif`의 `v_threshold=0.5` 유지
- [ ] `backend='cupy'`는 cupy 미설치 시 `'torch'`로 fallback 처리

### Spikformer forward 시
- [ ] `functional.reset_net(model)` 매 배치 backward 후 호출 필수
- [ ] T(SNN step), L(temporal window), H_t(레이더 time) 변수명 혼용 금지 — config에 명확히 분리

### 멀티태스크 헤드
- [ ] Spikformer의 `x.mean(0)` (T평균) 결과 `(B, embed_dims)`를 Temporal Transformer로 전달
- [ ] Temporal Transformer 출력으로 Head1/Head2 구동
- [ ] Path B Gate는 Spikformer 출력(위치예측) + SNR 스칼라를 입력받아 레이더 선택

### timm 의존성 정리
- [ ] `timm.models.layers` → `timm.layers`로 migration (FutureWarning 제거)
- [ ] `register_model` 사용 불필요 시 제거 (timm 의존성 최소화)
- [ ] `_cfg()` 는 그대로 사용 가능 (확인됨)

---

## 7. 환경 정리 (구현 전 확인사항)

```bash
# 확인됨 (2026-06-01)
python        3.9.12
torch         2.3.0+cu118
spikingjelly  0.0.0.0.14    # clock_driven API 유지
timm          1.0.24        # FutureWarning 있으나 기능 OK
scipy         1.13.1

# 미확인
cupy          # backend='cupy' 위해 cupy-cuda11x 필요. 없으면 backend='torch'
einops        # cifar10dvs만 사용, 본 프로젝트 불필요
```

cupy 설치 권장:
```bash
pip install cupy-cuda11x   # CUDA 11.8 (cu118) 기준
```
미설치 시 `MultiStepLIFNode(..., backend='torch')`로 모든 LIF 초기화. 속도 차이 있으나 기능 동일.
