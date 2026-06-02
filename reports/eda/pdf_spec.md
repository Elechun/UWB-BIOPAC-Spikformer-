# PDF 원설계 스펙 추출 & v1 정합 비교

## 1. PDF 원설계 구조 (Model_Architecture_Prototype.pdf)

### 1.1 입력 데이터 (.mat)

| 필드 | 형태 | 용도 | 비고 |
|---|---|---|---|
| `com_final` | (476, T) | COM 레이더 입력 | Path A/B 둘 다 사용 |
| `tv_final` | (476, T) | TV 레이더 입력 | Path A/B 둘 다 사용 |
| `snr_com` | per bin / window | SNR (COM) | Gate + 1D Extraction 가중 |
| `snr_tv` | per bin / window | SNR (TV) | Gate + 1D Extraction 가중 |
| `labels` | (W, 1) | 위치 GT (14 classes) | Head 1 지도신호 |
| `biopac_final` | (1D) | 호흡 GT | Head 3 지도신호 |

**Window processing**: Sliding window → `(2, 476, W) × N windows`

---

### 1.2 Path A — SNN (Spike Domain: Location & Activity)

#### Component Hierarchy

| 계층 | 입력 | 처리 | 출력 | 도메인 | Loss |
|---|---|---|---|---|---|
| **Spike Encoding** | `com_final` / `tv_final` | float32 → binary spike train | spike sequence | SNN (spike) | — |
| **Step 1: Spikformer (shared)** | spike sequence | 2D patch embed (bin×time) + Spike Self-Attention | `feat_t-2`, `feat_t-1`, `feat_t` | SNN (spike) | — |
| **Step 2: Temporal Transformer** | `feat_t-2~t` | causal mask + positional encoding | `context_t` | SNN (spike) | — |
| **Head 1: Location** | `context_t` | 14-class classifier | 14 class logits | SNN (spike) | **CE Loss** |
| **Head 2: Activity** | `context_t` | 3-class classifier (fall/sit/move) | 3 class logits | SNN (spike) | **CE Loss** |

**핵심 설정**:
- Binary spike pattern 충분 (공간분류용)
- 3s window 포함 = stationary + transition → causal attention 경계 모호성 해소
- Temporal attention: `[feat_t-2, feat_t-1, feat_t]` + causal mask

---

### 1.3 Path B — ANN (Continuous Domain: Respiration)

#### Context-Aware Radar Selection Gate

| 입력 | 로직 | 출력 | 용도 |
|---|---|---|---|
| `loc_pred` (Head 1) | `[loc_pred, act_pred, snr_com, snr_tv]` | α ∈ [0, 1] | 레이더 선택 |
| `act_pred` (Head 2) | → soft gate (학습 가능) | α→0: TV선택 / α→1: COM선택 | — |
| `snr_com` / `snr_tv` | — | **둘다 저SNR → imputation 분기** | 신뢰도 판단 |

**의도**: 위치·활동 예측과 신호품질을 함께 고려한 동적 레이더 선택.

#### SNR-weighted 1D Extraction

| 단계 | 계산 | 입력 | 출력 | 도메인 |
|---|---|---|---|---|
| **SNR Weighting** | `weight[i] = softmax(snr_bin)` | `snr_com`/`snr_tv` per bin | weight vector | ANN (continuous) |
| **1D Signal** | `signal_1d = Σ weight[i]·bin[i]` | 선택 레이더의 모든 bin | 1D 신호 | ANN (continuous) |
| **BPF** | 0.2~0.5Hz 밴드패스 | 1D 신호 | 호흡 파형 | ANN (continuous) |

**SNR per bin**: `P_resp(0.2~0.5Hz) / P_noise` → high-SNR bins 더 기여

#### Head 3 — Respiration Reconstruction

| 입력 | 조건부 | 처리 | 출력 | Loss |
|---|---|---|---|---|
| 1D respiration (BPF) | location + radar conditioned | ANN | 현재 윈도우 t만 출력 | **MSE vs biopac_final** |

---

### 1.4 Multitask Loss

```
L_total = α·CE(loc) + β·CE(act) + γ·MSE(resp)
```

- α, β, γ: 가중치 하이퍼파라미터
- 3개 Head 동시 최적화

---

### 1.5 Key Novelty (PDF 명시)

#### 1. Location-based Radar Gate
- **인과연쇄**: Location prediction ↑ → Gate selection ↑ → Signal quality ↑
- Causal chain으로 각 단계가 다음을 개선

#### 2. Dual SNR Utilization
- **윈도우 수준** (`snr_com`/`snr_tv`) — Gate에서 신뢰도
- **bin 수준** (`snr_per_bin`) — 1D extraction에서 가중
- SNR 기반 imputation (둘다 저품질시)

#### 3. Hybrid SNN-ANN
- **SNN**: 위치/활동 분류 (공간 특징)
- **ANN**: 호흡 신호 연속 추정 (시간 도메인)
- Temporal context 공유

---

## 2. PDF ↔ v1 정합 결정표

| 항목 | PDF 설계 | 실측/v1 확정 사항 | 상태 | 상세 |
|---|---|---|---|---|
| **레이더 입력** | (476, T) | (4998, 361)f32 → **361 bin만 사용** | ✓ 정합 | `com_final`/`tv_final` final 버전 사용 (크롭본) |
| **호흡 GT** | `biopac_final` (1D) | **`bpf_bio_final` (파형)** + **`rr_bio` (BPM)** | ✓ 결정 | Head3 GT = 밴드패스된 정렬 호흡. MSE 대신 특징손실 |
| **호흡 도메인** | ANN 연속 | **Spike (SNN 주목적)** | ⚠ 변경 | PDF는 ANN 연속 가정 → v1은 호흡도 spike 인코딩 + 특징손실 |
| **SNR 활용** | bin별 softmax 가중 | **세그먼트 스칼라** (W×1) | ⚠ 변경 | PDF: bin별 계산 → v1: `.mat`의 `snr_com`/`snr_tv` 세그먼트 SNR 사용. bin→1D는 `snr_peak_bin` 대표 |
| **활동 라벨** | fall/sit/move (3-class) | **정지/이동 (2-class), 파생 라벨** | ⚠ 변경 | PDF 3-class 없음 → v1에서 `labels` 연속성으로 파생(정지=연속, 이동=변화) |
| **Head2 역할** | 활동 분류 (주요) | **경량 보조 (위치 주목적)** | ⚠ 변경 | PDF: 3-class CE → v1: 2-class CE, 작은 β, 정지 집중 |
| **Temporal 길이** | L=3 (t-2~t) | **L ∈ {2,3,4,5} 스윕** | ⚠ 개방 | PDF: 고정 3 → v1: 하이퍼파라미터 실험 후 best 채택 |
| **Window** | 3s 고정 | **피험자별 가변** W개 | ✓ 정합 | sub01=98, sub04=113… (≈2.6~3.0s, 의도된 변동) |
| **피험자 수** | 46 | **45 (sub29 제외)** | ✓ 결정 | sub29 손상(처리필드 결측) → 사용 불가 |
| **두 레이더 결합** | Gate(α) 선택만 | **Gate 선택 + 위상정렬 블렌딩 둘다 구현** | ⚠ 확장 | PDF: 게이트만 → v1: 2가지 방식 ablation (naive 평균 폐기) |
| **SNR → Gate** | 글로벌 설계 | **메인 novelty #3: 위치조건 게이트** | ✓ 핵심 | PDF와 동일 의도. 위치예측 + 세그먼트SNR → α |

---

## 3. PDF에만 있고 v1에서 보류/폐기된 항목

| 항목 | PDF 설계 | v1 상태 | 사유 |
|---|---|---|---|
| **3-class Activity** | fall/sit/move 분류 | 폐기 → 2-class 파생 | 데이터에 fall/sit/move 라벨 없음. `labels` 위치로 정지/이동 파생만 가능 |
| **ANN 연속 호흡** | Path B = ANN 연속도메인 | 변경 → SNN spike | v1 방향: 호흡도 spike 도메인. 파형 완전일치 불가 전제 → 특징손실(peak interval/ZCR/BPM) |
| **bin별 SNR 가중** | softmax(snr_bin) | 폐기 | `.mat`의 세그먼트 스칼라 SNR 이미 계산됨. bin→1D는 peak bin 대표 사용 |
| **Temporal=3 고정** | [feat_t-2, t-1, t] | 변수화 → 스윕 실험 | {2,3,4,5} 최적값 탐색. 기본 3. |

---

## 4. v1에서 추가된 항목 (PDF에는 미명시)

| 항목 | v1 추가 | 설명 |
|---|---|---|
| **호흡 특징손실** | spike-vs-spike (van Rossum) + reconstruct→feature | PDF MSE 대신 위상무관 특징 비교(peak interval/ZCR/BPM) |
| **Head2 파생 라벨** | `labels[t]==labels[t-1]` → 정지/이동 | PDF에는 fall/sit/move 라벨 가정 → 실측에 맞춰 자동파생 |
| **Head3 조건부 출력** | location & radar conditioned | PDF도 "location & radar conditioned" 명시 있지만 v1에서 구체화 |
| **Imputation 분기** | 둘다 저SNR시 이전 윈도우/temporal context 복원 | PDF: 언급만 → v1: 구현 방식 개방(실험) |
| **Temporal context 재사용** | Head2 경계 모호성 해소 | PDF: 언급만 → v1: 보조 신호 역할 명확 |
| **위상정렬 블렌딩** | 역위상 상쇄 대비 2가지 방식 ablation | PDF: Gate만 → v1: 위상정렬 추가(EDA 검증 대기) |
| **Sub29 명시 제외** | 45명만 사용 | PDF: 46 전제 → v1: 실측 손상 파일 제외 |

---

## 5. 컴포넌트별 입출력 정리

### Path A (SNN - 위치/활동)

```
Input:
  com_final / tv_final: (4998, 361) float32
  labels: (W,) int [0~13]  [GT]

Processing:
  1. spike_encoding: float32 → binary spike train
  2. Spikformer (shared): spike → feat_t-2, feat_t-1, feat_t
  3. Temporal Transformer (causal): [feat_t-2~t] → context_t
  4. Head1: context_t → 14-class logits (CE Loss)
  5. Head2: context_t → 2-class logits (CE Loss, 경량)

Output:
  loc_pred: (W, 14) logits / softmax
  act_pred: (W, 2) logits / softmax
  feat_t: temporal context (Gate 입력)
```

### Path B (호흡 추정)

```
Input (Gate):
  loc_pred: (W, 14) from Head1
  act_pred: (W, 2) from Head2
  snr_com / snr_tv: (W,) scalar [세그먼트별 SNR]

Gate Processing:
  α = f(loc_embedding, snr_com, snr_tv) → ∈[0,1]
  if min(snr_com, snr_tv) < τ → imputation
  else: signal = α·COM + (1-α)·TV

Input (1D Extraction):
  선택 레이더의 (361,) bin signal
  snr_peak_bin_com / snr_peak_bin_tv: peak bin index

1D Extraction:
  peak_bin ± neighborhood → BPF(0.2~0.5Hz) → 1D resp signal

Head3 (호흡 추정):
  Input: 1D resp signal + location/radar conditioning
  Output: spike-encoded respiration (spike 도메인)
  GT: bpf_bio_final (spike 인코딩) + rr_bio (BPM)
  Loss: van Rossum spike distance / 특징손실(peak interval/ZCR/BPM)
```

---

## 6. 핵심 차이점 요약표

### 설계 의사결정 변화

| 측면 | PDF 원설계 | v1 정합/실험 | 변경유형 |
|---|---|---|---|
| **호흡 도메인** | ANN 연속 | SNN spike | 도메인 변경 |
| **호흡 Loss** | 파형 MSE | 특징손실(spike/BPM) | 손실함수 변경 |
| **SNR 활용 정밀도** | bin별 softmax | 세그먼트 스칼라(Gate) + peak bin(1D) | 세분화 조정 |
| **활동 분류** | 3-class (fall/sit/move) | 2-class 파생 (정지/이동) | 라벨 적응 |
| **Head2 중요도** | 주요 (3-class CE) | 경량 보조 (작은 β) | 가중치 조정 |
| **Temporal** | 고정 L=3 | L={2,3,4,5} 스윕 | 하이퍼파라미터화 |
| **레이더 결합** | Gate(α) 선택만 | Gate + 위상정렬 블렌딩 | 방식 확장 |
| **피험자** | 46명 | 45명 (sub29 제외) | 데이터 정제 |

---

## 7. 구현 영향도

### ★ 높음 (아키텍처 변경)
1. **호흡 도메인 전환** (ANN→SNN) — Head3 구조 재설계 필요
2. **특징손실 구현** — spike distance / BPM 회귀 surrogate 필수
3. **Temporal 스윕** — L={2,3,4,5} 모두 학습/평가 (4배 비용)
4. **위상정렬 구현** — 레이더 간 부호/지연 정렬 (EDA 검증 필수)

### ⚠ 중간 (데이터 적응)
5. **Head2 파생 라벨** — `labels` 순차분석으로 정지/이동 판정
6. **SNR 기반 Gate** — 세그먼트 스칼라로 다시 구현 (bin 가중 폐기)
7. **Imputation 로직** — 저SNR시 복원 방식 (실험 미정)

### ○ 낮음 (구성 조정)
8. **Sub29 제외** — 데이터 로더에 skip 로직 추가
9. **Head1/2 경량화** — Spikformer 공유로 이미 효율적
10. **Loss 가중치** — config로 α/β/γ 관리

---

## 8. 데이터 정렬 & 파이프라인 체크리스트

### 입력 필드 검증

| 필드 | 형태 | 확인사항 |
|---|---|---|
| `com_final`/`tv_final` | (T, 361) or (4998, 361) | (행=시간, 열=361 bin) 확인. 피험자별 T 가변 |
| `labels` | (W,) int [0~13] | 윈도우별, 피험자마다 W 가변. sub29 결측 |
| `snr_com`/`snr_tv` | (W,) float scalar | 윈도우별 세그먼트 SNR (not per-bin) |
| `snr_peak_bin_*` | (W,) int | 윈도우별 peak bin 인덱스 |
| `bpf_bio_final` | (T',) float | 호흡 GT (BPF됨). time_final과 정렬 |
| `rr_bio` | scalar | 호흡률(BPM) GT |
| `bio_time_final`/`time_final` | (T',)/(T,) float | 시간축. 정렬용 |

### 전처리 순서

1. **데이터 로드** — sub29 skip, alias 처리 (sub02·sub07 biopac_final→bio_final)
2. **Windowing** — 피험자별 labels 길이 W만큼, 시간 정렬
3. **정규화** — train 통계만으로 fit (test 누수 금지)
4. **Split** — 피험자 단위 (LOSO / grouped K-fold), window 레벨 split 금지
5. **Padding** — 시퀀스 시작부(t<L) mask 처리

---

## 9. 미결정 항목 (개발자/data-analyst 협력)

| 항목 | 선택지 | 의존성 | 예상 결정 |
|---|---|---|---|
| **호흡 비교 방식** | (A) van Rossum spike / (B) reconstruct→feature | EDA (호흡 spike 검증) | 실험 비교 |
| **L_resp surrogate** | spike거리 vs 위상불변 corr/soft-DTW+BPM | 구현 난이도 | (A)부터 시작, (B) 보강 |
| **bin→1D 전략** | peak bin 단독 vs 근방 결합(weighted) | 응답도 EDA | peak bin ± 2-3개 결합 |
| **Gate imputation** | 이전 윈도우 vs temporal context 평균 | 모델 학습 | temporal context 우선 |
| **Split 전략** | LOSO (46-fold) vs K-fold (5-fold grouped) | 계산비용 | K-fold 선호 (비용↓, 신뢰도 충분) |
| **Spike encoding** | rate / threshold / delta | SNN backbone 검증 | Spikformer 기본값 사용 |
| **L 최적값** | {2,3,4,5} 스윕 | 실험 시간 | 예상 L=3 또는 4 |
| **Head2 β값** | 0.1~0.5 범위 | 활동 보조 역할 | 0.2 기본, 스윕 |

---

## 10. 참고: PDF 원문 직접 인용 (검증용)

### Architecture Summary (PDF 명시)

```
Component         | Input from .mat          | Role                    | Domain
Spikformer        | com_final, tv_final     | Spatial feature extract | SNN (spike)
Temporal Tx       | feat_t-2~t              | Cross-window context    | SNN (spike)
Gate              | loc_pred, act_pred,     | Dual radar selection    | ANN
                  | snr_com, snr_tv         |                         |
SNR 1D Extract    | snr_com/tv per bin      | SNR-weighted bin→1D     | ANN
Head 1/2          | labels (GT)             | Location & Activity     | SNN (spike)
Head 3            | biopac_final (GT)       | Respiration recon       | ANN
```

### Key Novelty (PDF 박스)

**Location-based Radar Gate**: Location↑ → Gate↑ → Signal↑ (causal chain)

**Dual SNR Utilization**: Window-level (snr_com/tv) + bin-level (snr per bin) + imputation

**Hybrid SNN-ANN**: SNN(spatial) + ANN(temporal continuous) + temporal context

---

## 최종 판정: PDF → v1 마이그레이션 체크리스트

- [x] 레이더 입력 정합 (476→361 bin)
- [x] 호흡 GT 정보원 확정 (bpf_bio_final + rr_bio)
- [x] SNR 활용 방식 재정의 (bin→세그먼트)
- [x] 활동 라벨 파생화 (3-class→2-class)
- [x] 피험자 정제 (sub29 제외)
- [ ] 호흡 spike 인코딩 방식 구체화
- [ ] 특징손실 surrogate 구현 (van Rossum / soft-DTW)
- [ ] 두 레이더 결합 방식 ablation (게이트 vs 위상정렬)
- [ ] Temporal L 최적값 실험 스윕
- [ ] Gate imputation 임계값 / soft α 온도 τ 설정
- [ ] Split 전략 확정 (LOSO vs K-fold)

---

**문서 작성일**: 2026-06-01  
**출처**: `Model_Architecture_Prototype.pdf` ↔ `docs/ARCHITECTURE_v1.md`  
**역할**: pdf-analyst (추출만, 새 설계 제안 금지)
