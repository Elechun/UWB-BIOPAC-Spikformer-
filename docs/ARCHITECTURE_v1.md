# ARCHITECTURE v1 — UWB-SNN (Spikformer) Contract

> 이 문서는 **코드 작성 전 고정 계약(contract)**이다. 데이터↔PDF 정합 결과와 v1 결정을 담는다.
> PDF 원본 설계는 `Model_Architecture_Prototype.pdf`. 본 문서가 충돌 시 **우선**한다.
> 변경 시 반드시 이 문서를 먼저 갱신하고 관련 에이전트에 전파한다.

## 0. 데이터셋 개요
- 출처: `D:\UWB_BIOPAC_DATA_0601\SyncData_subXX_X_XXX.mat` (총 46명, v7.3/HDF5, 루트 그룹 `SyncData/`).
- 측정: 실내 코스 14칸(0~13 라벨) 5분 이동. UWB 레이더 2대(COM/TV) + BIOPAC 호흡 reference.
- 매핑: `D:\UWB_BIOPAC_DATA_0601\subject_mapping.csv` (`new_num` = sub01~46, `orig_num`/`orig_name` 보존).

## 1. 실측 `.mat` 필드 (sub01 기준, 피험자별 길이 상이)
| 필드 | shape | 의미 / 비고 |
|---|---|---|
| `com_final` / `tv_final` | (4998, 361) f32 | **[v1 입력]** (time × range_bin), 크롭본 |
| `com_preprocessed` / `tv_preprocessed` | (5035, 476) f32 | 크롭 전 476 bin (사용 안 함, 참조용) |
| `labels` | (W, 1) | **[위치 GT]** 윈도우별 14클래스(0~13). **W는 피험자마다 다름**(sub01=98, sub04=113…=zone 방문 횟수). 클래스 균형(각 칸 거의 동일 횟수). sub29만 결측 |
| `label_train` / `label_train_default` | (14, 1) | 14칸 템플릿 메타. 네이밍 혼재(`label_train` 4파일, `label_train_default` 42파일). **위치 GT는 `labels` 사용** |
| `biopac_resp` | (74056, 1) | 호흡 원신호 (전체, ~250Hz) |
| `bpf_bio` | (74056, 1) | 밴드패스 호흡 (전체, 미정렬) |
| **`bio_final`** | (73486, 1) | **[Head3 GT 후보]** `biopac_resp`를 UWB final 구간으로 크롭(offset 0, 동일값). `time_final`과 시간축 일치 |
| **`bpf_bio_final`** | (73486, 1) | **[Head3 GT 권장]** `bio_final`의 밴드패스본 = 정렬된 깨끗한 호흡 파형 |
| `bio_time_final` | (73486, 1) | `bio_final` 시간축 (0~293.9s, `time_final`과 동일 범위) |
| `bpf_com` / `bpf_tv` | (5035, 1) | 레이더 호흡 추정(BPF) |
| `snr_com` / `snr_tv` | (98, 1) | **[게이트]** 윈도우별 스칼라 SNR |
| `snr_peak_bin_com` / `snr_peak_bin_tv` | (98, 1) | 윈도우별 peak bin 인덱스 |
| `snr_window_centers` | (98, 1) | 윈도우 중심 시각 |
| `Fs_uwb` / `Fs_biopac` | (1,1) | 샘플레이트 **uwb=17Hz, biopac=250Hz** |
| `range_valid` | (476, 1) | 유효 bin 마스크 |
| `crop_bin_range` / `crop_time_range` | (1,2) | final이 preprocessed에서 크롭된 범위 |
| `time_final` / `uwb_time` / `biopac_time` | (4998/5035/74056, 1) | 시간축 |
| `subject_num` / `subject_name` | — | 피험자 식별 |
| `sync_peak_*_sec` / `time_shift` | (1,1) | UWB↔BIOPAC 동기 오프셋 |
| `rr_bio` / `rr_com` / `rr_tv` | (1,1) | 호흡률(BPM). **`rr_bio` = BPM GT(특징 손실/평가에 사용)** |
| `mae_*` | (1,1) | 레이더 호흡 오차 메타 |

## 2. PDF ↔ 실측 정합 결정
| 항목 | PDF | 실측 | **v1 결정** |
|---|---|---|---|
| 레이더 입력 | `(476, T)` | `(4998, 361)` | **`com_final`/`tv_final` (361 bin)** |
| 호흡 GT | `biopac_final` | `bpf_bio_final`(파형) + `rr_bio`(BPM) | **파형 GT=`bpf_bio_final`, BPM GT=`rr_bio`**. 비교는 **spike 도메인 + 호흡 특징(peak interval/ZCR/BPM)** |
| 호흡 도메인 | ANN 연속 | — | **spike(SNN 주목적)**. 파형 MSE 대신 **특징 손실**(위상 무관) |
| SNR | bin별 softmax 가중 | **세그먼트(윈도우) 스칼라가 이미 .mat에 존재** `snr_com`/`snr_tv`(W×1) + `snr_peak_bin_*` | 게이트는 **세그먼트 SNR 스칼라**로 레이더 선택(둘다/하나/복원). bin별 SNR 계산 **폐기**. bin→1D는 `snr_peak_bin` |
| 활동 라벨 | fall/sit/move | 없음 → **`labels` 전이로 파생 가능** | **Head 2 = 경량 보조**(정지/이동 2-class, 작은 β, 정지 집중) |
| Temporal 길이 | 3 (`t-2~t`) | — | **L ∈ {2,3,4,5} 스윕** 후 best (기본 3) |
| 윈도우 | 3s | **피험자별 W개**(sub01=98, sub04=113…) ≈ 2.6~3.0s | **피험자별 가변 윈도우**(W=len(labels)) |
| 피험자 수 | 46 | **sub29 손상**, **sub46·sub07 제외**(사용자 결정) | **sub29·sub46·sub07 제외 → 43명 사용** |

### 2-1. 데이터 이질성 주의 (스캔 46파일 결과)
로더는 아래 drift를 **정규화/방어**해야 한다(파일마다 필드셋이 다름):
- **sub29(`SyncData_sub29_38_CBG.mat`) 제외**: `com_final/tv_final/labels/snr_*/bio_final` 등 처리 필드 전부 결측, `*_preprocessed`+biopac만 존재 → v1 사용 불가.
- **sub46 제외(2026-06-05, 사용자 결정)**: 데이터 손상은 아니나 held-out에서 일관 붕괴(loc off-by-one + BPM collapse), COM/TV 최저 SNR 쌍, rr 극단값 → 코호트에서 영구 제외.
- **sub07 제외(2026-06-11, 사용자 결정)**: plot 확인 결과 원자료 사용불가 판단(시간축 alias 버그는 mat_loader 패치로 정정했으나 원본 데이터 자체 불량). 영구 제외. **이후 모든 학습·평가·split은 43명 기준.** `configs/data.yaml exclude_subjects: ["sub29","sub46","sub07"]`.
- **호흡 GT 네이밍 혼재**: 45파일은 `bio_final`/`bpf_bio_final`, **sub02·sub07은 `biopac_final`/`biopac_time_final`** → 로더에서 alias 처리.
- **라벨 네이밍 혼재**: 위치 GT는 `labels`(45파일) 사용. `label_train`(4파일)/`label_train_default`(42파일)는 14칸 템플릿(미사용).
- **길이 가변 (의도됨)**: 시간 길이 T(`com_final` 행수)도, 윈도우 수 W(`labels` 길이)도 피험자마다 다름. 쓸 수 있는 구간만 크롭한 결과 → 고정 길이 가정 금지. 배치는 가변 길이 처리(per-subject 윈도잉 후 윈도우 단위로 모음, 필요 시 시퀀스 pad+mask).
- 일부 파일에 `cycle_lengths`/`cycle_trains_concat`(호흡 주기 메타), `crop_bin_range_com/tv`(레이더별 크롭) 추가 존재 → 무시 가능(필요 시 활용).

## 3. v1 모델 (정합 후)
**Path A — SNN (위치):**
`com/tv_final` → 피험자별 W개 윈도우(≈3s) → spike encoding → **공유 Spikformer**(2D patch embed bin×time → Spike Self-Attention) → 윈도우별 feat → **Temporal Transformer**(causal, 최근 **L개** 윈도우 `[feat_{t-L+1}…feat_t]` + positional enc) → **Head1: 14-class CE (위치)** [+ Head2: 정지/이동 스캐폴드만, **v1 β=0 휴면**].
- **Temporal 길이 L = 하이퍼파라미터, {2,3,4,5} 스윕 후 best 채택** (config화). 기본 L=3.
- **Head2(활동)**: **v1 β=0 휴면 확정**(스캐폴드만, 학습 비활성). `labels` 전이 파생은 무효(R4: 순환구조)였고, 활동은 후속 데이터 과제. Head2 자리는 코드에 남겨 확장 대비.

**Path B — SNN (호흡, spike 도메인):**
**Context-Aware Gate**(세그먼트별, **메인 novelty #3**): `[snr_com, snr_tv(.mat W×1 스칼라), loc_pred 임베딩] → soft α∈[0,1]` (α→0 TV, α→1 COM, 중간=블렌딩). **둘 다 저SNR → imputation 분기**(이전 윈도우/temporal context 복원).
**두 레이더 결합** — *naive 평균 금지(자주 역위상→상쇄, EDA `reports/eda/resp_extraction_probe.md` 확인)*. **둘 다 구현해 ablation 후 best**:
  - (1) **게이트 선택**(더 나은 레이더, α) — baseline=SNR-only ↔ 제안=위치조건 학습 게이트.
  - (2) **위상정렬 후 블렌딩**(부호/지연 맞추고 가중합).
**bin→1D**: 선택 레이더에서 `snr_peak_bin_*` 대표 bin(또는 근방 결합) → BPF(0.2~0.5Hz).
**Head3(호흡, spike)**: 1D 호흡을 **spike로 인코딩**(SNN 주목적). 비교 방식 2종 실험:
  - (A) **spike-vs-spike**: BIOPAC GT(`bpf_bio_final`)도 동일 인코딩 → spike-train 거리(van Rossum 등).
  - (B) **reconstruct→feature**: spike→파형 복원 후 특징 비교.
**손실/평가 = 호흡 특징 오차** (파형 완전일치 불가 전제, **위상/부호 무관 → EDA의 위상뒤집힘 자동 해소**):
  - 지표: **peak-to-peak interval, zero-crossing, BPM**(`rr_bio` 스칼라 GT 활용; per-window GT BPM도 산출).
  - 학습은 **미분가능 surrogate**: (A) van Rossum spike 거리 / (B) 위상불변 corr·soft-DTW + 스펙트럴·BPM 회귀. 하드 특징 오차는 **평가 지표**.

**Loss:** `L = α·CE(loc) + β·CE(act) + γ·L_resp`  *(v1: **β=0**, Head2 휴면)*
- `L_resp` = 호흡 특징/스파이크 거리 손실(미분가능 surrogate). `α`,`γ` 가중 config.

## 3-1. v1 구체 데이터 흐름 (Phase 2 구현 확정, 2026-06-01)
> §3가 명시 안 한 부분을 코드 작성 위해 확정. 모두 config로 토글/ablation 가능하게 구현. backend: cupy 13.6 설치됨 → `backend` config(기본 'torch'(CPU 디버그 호환), GPU 학습 'cupy'). 변경 시 본 절 먼저 갱신.

**입력 계약(파이프라인 출력, `src/data/dataset.py`)**: 배치 dict — `input_spike (B,L,2,H_t=51,361)`(ch0=com,ch1=tv), `label (B,)`, `snr_com/tv (B,L)`, `pb_com/tv (B,L)`, `resp_gt (B,750)`, `resp_radar_com/tv (B,51)`, `rr_bio (B,)`, `seq_mask (B,L)`, `frame_mask (B,L,H_t)`.

**SNN T-repeat(인코딩 vs SNN스텝 분리)**: 데이터 인코딩(delta/threshold/rate)은 `(H_t,361)` 한 장의 2D map을 만든다. **모델 backbone이 이 map을 SNN_T=4회 repeat**(reference cifar10 `x.unsqueeze(0).repeat(T,...)` 패턴)해 LIF 시뮬레이션. 즉 인코딩≠SNN_T. SPS 입력 = `(snn_T, B, C=1, H_t=51, W=361)`.

**Path A 위치 — 공유 Spikformer + 2레이더 결합**:
- 백본은 **in_channels=1 공유 Spikformer**(reference cifar10 포팅). com·tv 각 윈도우를 **같은 가중치로** 통과 → `feat_com,(B,C)`, `feat_tv,(B,C)` (각 `forward_features`의 N·T 평균). **구현 주의(FIX C1, 2026-06-01)**: com→tv 연속 2회 호출 대신 `backbone(cat([com,tv],dim=0))` **1회 통과 후 split**(LIF 막전위가 com→tv 로 새지 않도록 레이더별 상태 독립 보장 + 효율). BN 통계는 com/tv 혼합되나 NormStats 채널공유라 의도 일치.
- 윈도우 결합 = **concat[feat_com;feat_tv] → Linear(2C→C)** (기본). ablation: mean. → 윈도우 feat `(B,C)`.
- L개 윈도우 feat → **Temporal Transformer**(ANN, causal mask + `seq_mask` 반영, positional enc) → `(B,C)` → **Head1: Linear(C,14) CE**. [Head2: Linear(C,2) 스캐폴드, β=0 휴면].
- **SPS 메모리 주의**: H=51,W=361 → maxpool 2회 후 N≈13×91=1183 (cifar10의 ~18배). O(N²) → `patch_size`/`embed_dims`/maxpool 횟수로 N 조절(기본 embed_dims=256, 필요시 maxpool 1회 추가해 N↓). 구현자가 1배치 메모리 측정 후 결정.

**Path B 호흡 — Gate(novelty #3) + Head3**:
- **Context-Aware Gate**(target t): 입력 `[snr_com_t, snr_tv_t, emb(softmax(Head1_logits))]` → MLP → `α=sigmoid(·)∈[0,1]`(α→1 COM). loc_pred은 **detach**(게이트가 위치를 신호로 쓰되 위치 그래디언트 오염 방지; ablation으로 non-detach도).
- **두 레이더 결합 2종(ablation, 둘 다 구현)**: (1) **gate blend** `resp = α·resp_com+(1−α)·resp_tv` (주의: 역위상36% → 위상 안 맞으면 상쇄, 그래서 (2) 필요); (2) **phase-aligned blend**: 부호(±)·지연 정렬 후 α 가중합. baseline 비교용 **SNR-only 게이트**(loc emb 제거)도 config로.
- **Imputation 분기**: `max(snr_com_t,snr_tv_t) < imputation_snr(12.2)` → 이전 유효 윈도우 resp 또는 temporal feat 기반 복원으로 대체(`seq_mask` 활용).
- **Head3(호흡, spike 도메인)**: 결합된 1D 호흡 → spike 인코딩 → spike train 출력. GT `resp_gt`(데이터에서 이미 spike 인코딩됨, threshold). **Head3 입력원 = `head3.resp_source` config(FIX H4, 2026-06-01)**: `{gate_blended(제안,§6(e)) | com_only(§6(a)) | tv_only(§6(b)) | mean(§6(c))}` — §6 호흡 ablation (a)(b)(c) 를 이 옵션으로 실행. (d)SNR-only/(e)위치게이트는 `gate.use_loc` 로 커버.
- **L_resp 위계 (★ H1, 2026-06-05 갱신, `reports/plans/resp_loss_redesign.md` §2):**
  - **주도 = dominant-frequency soft-argmax 매칭** `L_domfreq = (f̂(pred)−f̂(gt))²` (`L_domfreq`, resp.py). band[0.1,0.6]Hz rfft power 의 soft-argmax(temp) 로 기본주파수 f0 를 미분가능 회귀. 진단(`v21_resp_feature_eval.md`): `1−|corr|` 는 scale·sign 불변이라 고주파를 더해도 정규화가 흡수 → 학습 중 pred 가 GT(2.75s)보다 ~2배 빠르게 진동(1.1~1.3s)하는 구조적 드리프트 → corr 를 주도에서 강등하고 f0 직접 회귀로 차단.
  - **보조 = 위상불변 corr `(1−|corr(pred,gt)|)`** (파형 형태 anchor, 상수해/단일사인 붕괴방지로 `lambda_corr≥0.2`) + λ·BPM회귀 MSE(pred_bpm vs 전역 `rr_bio` z-score) + (선택)`L_freq` 스펙트럼 분포.
  - **★ per-window rate-tracking surrogate (H1', 2026-06-06, `reports/analysis/h1_perwindow_diag.md`):** L_domfreq 가 배치 *평균* f̂ 만 맞추고 per-window *추적*(corr)을 못 흘려 pred f̂ 이 변동은 하나 GT 와 무동기(corr −0.06). 두 항 추가(resp.py):
    - `L_ratecorr = 1 − pearson(f̂(pred), f̂(gt))` — 배치 내 윈도우별 dominant-freq 의 Pearson 상관 손실(어느 윈도우가 빠르고 느린지 GT 순서대로 정렬). f̂ 은 `_f_hat` 공유 헬퍼(L_domfreq 와 동일 정의). mask-aware, 유효표본<2 → 0. **★ 배치 상관이라 batch_size 8 이면 표본≤8 로 noisy → 큰 effective batch(≥16) 권장.**
    - `L_zcr = mean_w (zcr_soft(pred) − zcr_soft(gt))²`, `zcr_soft(x)=mean_t 0.5·|tanh(k·x̂_t)−tanh(k·x̂_{t+1})|` (x̂=zero-mean·RMS 정규화). 미분가능 영교차율 직접 타깃(리듬). zcr_soft ≈ hard ZCR(2f/fr), 2배 빠른 신호 ~2배(self-check 검증).
  - `resp_total = lambda_domfreq·L_domfreq + lambda_corr·(1−|corr|) + lambda_ratecorr·L_ratecorr + lambda_zcr·L_zcr + lambda_bpm·BPM + lambda_freq·L_freq`. **기본값 `lambda_domfreq=0, lambda_corr=1.0, lambda_ratecorr=0, lambda_zcr=0` → 기존 corr 주도 동작 그대로(backward-compat)**. H1 켜기 = `configs/model_v2_1_h1.yaml`. E4(첨예화만) = `model_v2_1_h1_e4.yaml`, E5(추적손실) = `model_v2_1_h1_e5.yaml`(lambda_ratecorr=1.0, lambda_zcr=0.5).
  - **★ 제약**: `L_domfreq`·`L_ratecorr`·`L_zcr` 는 concat(L2 6초+, `temporal_concat.enabled`) 경로에서만 적용 — 3초 단일윈도우는 f0·리듬특징 미정의(peak<1) → skip(0). corr 는 양 경로 공통.
  - ablation 훅: (A) van Rossum spike 거리, (B) soft-DTW (§5 열린항목, 스텁).
- **모델선택 규칙 (★ H2):** best.pt 기준은 `train.model_select_metric` config —
  - `loc_acc`(기본, 기존): max val loc_acc.
  - `rhythm_combo`: `loc_acc ≥ rhythm_loc_floor`(기본 0.85) 가드 하에서 `|PIM_pred_mean − PIM_gt_mean|`(peak-to-peak interval 오차) 최소 epoch 을 best 로 선택(드리프트 회피). `train.early_stop_patience>0` 이면 해당 기준 개선 정체 시 정지. PIM/ZCR 산출은 `src/eval/resp_features.py` 공용(eval 과 동일 로직).

**조립**: 최상위 `UWBSNNModel`이 배치 dict→ logits_loc(B,14), (act 스캐폴드), resp_pred/α/imputation_mask, pred_bpm 반환. 매 forward/backward 후 `functional.reset_net` 호출.

## 3-2. v2 재설계 — Learnable Location-Conditioned Adaptive Bin-Band Extractor (2026-06-03 확정)
> v1 §6 fold0 실험이 메인 novelty(SNR 기반 위치조건 게이트)를 **반증**한 뒤 사용자 지시로 Path B를 재설계. **§3·§3-1의 Path A(위치)는 유지**, Path B(호흡)만 교체. 근거: `reports/analysis/s6_*`, `reports/eda/resp_extraction_ceiling.md`, `reports/eda/resp_heatmap_*.png`. 모두 config 토글/ablation.

**v1 Path B를 교체하는 이유 (데이터 근거):**
- **게이트의 전제가 틀렸다**: `corr(SNR 우위, 호흡 recon 우위) ≈ 0`(전체 45명 0.005, fold0 0.11은 소표본). SNR은 "어느 레이더가 호흡을 더 잘 잡나"를 예측 못함 → SNR 입력 게이트는 mean을 못 이김(§6 6모델 전부 |corr| 0.44~0.48 천장 포화).
- **진짜 레버 = 영역 선택**: oracle(윈도우별 최적 레이더+추출) |corr| 중앙값 **0.768**(현재 0.52 대비 +0.25). 신호레벨 평균/SNR가중 fusion은 무효(~0.55). 단일-bin 추출이 천장 원인 — 히트맵상 호흡은 **연속된 여러 range bin에 분산**.
- 결론: **"어느 연속 bin 구간을 호흡 신호로 병합하는가"를 위치조건으로 학습**하는 것이 핵심. multi-bin 고정(±2)은 +0.045 보조 레버일 뿐, 학습형 적응 선택이 oracle 0.77을 노린다.

**Path B v2 데이터 흐름 (레이더별 band + 게이트 융합, 위치조건):**
1. **위치 임베딩**: Head1 logits(detach) → `loc_emb`. (위치 그래디언트 오염 방지, ablation으로 non-detach.)
2. **Adaptive Bin-Band Selector (★ 신규 novelty 핵심, 레이더별)**: `loc_emb → MLP → (μ_r, w_r)` (r∈{com,tv}). 361 bin 위 **soft 연속 band 마스크** `m_r[b] = σ((b−(μ_r−w_r/2))/τ_b)·σ((μ_r+w_r/2−b)/τ_b)` — μ,w에 대해 **미분가능**, 정의상 **연속 구간** 보장. μ,w는 학습으로 "window size(=폭)·위치"를 연속 조정. (초기화: μ≈데이터 peak-bin 평균, w≈±2~5 bin. 경계 클램프 [0,360].)
3. **bin→1D 병합**: `resp_1D_r(t) = Σ_b m_r[b]·X_r[t,b]` (X_r = com/tv_final, 윈도우 51프레임×361bin) → 레이더별 1D 호흡. 이후 0.2~0.5Hz BPF.
4. **위치조건 게이트 융합 (v1 게이트 유지·재활용)**: `loc_emb`(+선택적 보조 신호) → α → `resp_1D = α·resp_1D_com+(1−α)·resp_1D_tv` (또는 phase_align). **게이트 입력은 위치조건 유지**(SNR은 무효로 판명 → loc 중심, 후속 recon-품질 대리지표 추가 여지).
5. **1D → spike 인코딩 (사용자 요구)**: 융합된 1D 호흡을 **추출·1D화 후 spike로 인코딩**(surrogate gradient로 미분가능) → spike train.
6. **Head3**: spike train → 호흡 spike 출력 + BPM 회귀.

**위치 분류(Path A)**: §3-1 그대로 — 3초 윈도우의 **모든 bin(51×361)을 spike**로 공유 Spikformer가 평가(사용자 확인: "모든 bin·spike 데이터 사용"). 적응 band는 **호흡 경로에만** 적용.

**BPM 헤드 처방 (별도 치명결함 동시 수정)**: §6 진단 — pred_bpm이 5모델 전부 상수해 붕괴(≈train 평균 21.1, GT std 2.2). 수정: (a) rr_bio **z-score 정규화**(상수해 손실바닥 제거), (b) BPM 헤드 **bias init 21.1 제거**, (c) λ_bpm 스윕{0.1→0.5,1}. rr-stratified MAE로 재평가.

**계약 영향**: §6 novelty 판정기준 갱신(아래 §6 참조). off-by-one(sub46 class5-11 −1 시프트)은 별도 파이프라인 audit(§4 정렬). resp_source/gate config는 v2에서도 ablation 축으로 유지(고정 single-bin vs 적응 band 비교 = 신규 핵심 ablation).

### v2-hybrid (2026-06-05) — bin 선택 재설계: 위치 prior + energy attention
> loc_mlp(μ=MLP(loc_emb) 단독)이 호흡 아치 추적 약함(held-out corr COM 0.40/TV 0.73,
> `reports/analysis/adaptive_window_arch_sub24.png`: cyan μ 가 빨강 energy-centroid 를
> sluggish 추종, 진폭 압축). 실제 호흡 energy-centroid 는 데이터에 깨끗이 정의돼 완벽 추적됨
> → **에너지를 직접 attention 으로 보되 위치로 영역을 제한**하면 정밀+robust. config 토글.

**select_mode (`adaptive_band.select_mode`): `loc_mlp`(구, 보존) | `energy_attn` | `hybrid`(신규 기본)**
- **hybrid 흐름(레이더별 r)**: ① 위치 prior `loc_emb→MLP→(μ_prior_r,w_prior_r)`(기존 메커니즘
  재사용, 거친 영역 제한) → bias `bias_r[b]=−((b−μ_prior_r)/(w_prior_r·prior_k))²`. ② per-bin
  content 점수 `s_r[b]`(scorer: `energy`=log Σ_t x² affine, 또는 `conv`=작은 Conv1d(time)).
  ③ 결합 attention `a_r[b]=softmax_b(s_r[b]/τ_a + bias_r[b])`. ④ 추출 `resp_1D_r(t)=Σ_b a_r[b]·X_r[t,b]`.
  ⑤ 유효 μ `mu_eff_r=Σ_b b·a_r[b]`(attention centroid, viz/평가), `w_eff_r`=attention std.
- **L_band anchor**: hybrid 면 **μ_prior** 에 적용(prior 가 영역만 맞추도록). loc_mlp 면 μ 자체에
  (종전 동일). `lambda_band`/`lambda_w` 재사용. model.py `band_mu_*`=μ_prior(anchor 대상),
  `band_mu_eff_*`=mu_eff(viz). config 키: `select_mode, scorer_type, tau_a, prior_k, scorer_hidden, scorer_kernel`.
- **self-verify**(`scripts/verify_hybrid_band.py`, synthetic): 학습 전에도 energy_attn corr=1.00·hybrid
  corr=0.94 로 energy-centroid 추적(loc_mlp range 20bin vs hybrid 176/energy 276bin = loc_mlp 진폭
  압축 재현). fwd/bwd grad nonzero(prior MLP·scorer·attention), AMP fp32 가드 OK, NaN/Inf 없음.
- run config: `configs/model_v2hybrid.yaml`(base=v2r3b, select_mode=hybrid, init_width=40 거친 prior,
  λ_band 2→1·λ_w 0.05 약한 anchor). fold0 재학습 권장(experiment-runner).

### v2.1 (계획, 2026-06-04) — 시간축도 학습형: 2D Adaptive Window (bin × time)
> 사용자 원래 의도 = window 크기를 **bin축뿐 아니라 시간축도 모델이 학습**. v2는 시간 3초 고정(반쪽). R3(3초≈호흡 1주기→BPM 퇴화) 정면 해결. **bin-only 라운드2 검증(μ가 zone별 호흡 아치 추적) 후 구현.**

**데이터 chunk 모델(확정)**: **1 chunk = 1 input window = 51 frame = 3초 @17Hz.** 한 녹음 ≈ 100 chunk(W≈98). chunk는 `snr_window_centers` 연속 윈도우.

**시간 context 규칙**: 현재 3초만으론 호흡 판단 어려움 → **이전 1~2 chunk(=6/9초, 같은 피험자 연속)를 현재에 붙여 문맥으로 사용.** 녹음 시작부 등 history 없으면 mask(가용 chunk만).

**설계 결정 (2026-06-04 정정 — 사용자 의도: per-chunk 추출 후 concat)**:
- **per-chunk 추출 + concat (★ 핵심, 이전 "context-only" 폐기)**: 6초는 "front3s+back3s를 담은 하나의 큰 윈도우"가 아니라, **각 3초 chunk를 각자 적응 bin-band 추출**(chunk별 1D, 51 frame) → **시간순 concat → 6초(2 chunk)/9초(3 chunk) 연속 호흡 1D**. 이 **긴 신호로 호흡 특징 평가·손실**. (호흡 특징은 3초선 GT조차 미정의 — peak≤1, FFT 1bin; 6초면 peak≥2 61% → concat이 특징 정의의 전제. 근거 `reports/analysis/resp_feature_preservation.md`.)
- **★ in-model/in-loss concat**: concat은 모델 forward 안에서, **손실·GT도 concat된 6/9초 호흡 segment**. 그래야 chunk 경계 위상 연속성을 학습. (독립 학습된 3초 출력의 *사후* concat은 경계 불연속으로 악화 — 금지.)
- **학습형 시간 window 크기**: "몇 chunk(3/6/9초)를 쓸지"를 위치조건부 soft 가중 `g_l`(l=0..L−1, 최근=현재; 가용 history 없으면 seq_mask)로 **학습**. = 사용자 "시간축 크기도 모델이 학습". bin축 μ,w와 합쳐 **2D 적응 window**.
- **위치별 레이더 선택 유지**: chunk별로도 위치에 따라 COM/TV 적합도가 다름(EDA R5: zone0 COM+10dB, zone8 TV−6.5dB) → 게이트가 위치조건으로 레이더 선택(oracle 0.77 상한). 게이트 입력=위치/recon-품질(SNR 무효).
- **파이프라인 추가**: resp_bins를 **L-chunk history `(B,L,51,361)` per radar + 가용 mask + 대응 GT segment(concat 길이)** 제공(location용 L-시퀀스 인덱싱·피험자경계·누수규칙 §4 동일). temporal_L({2,3,4,5})이 concat 상한.
- **μ 진폭(라운드2 한계 처방)**: 라운드2서 μ corr 0.02→0.53(방향 추적) 했으나 진폭 압축(아치 range의 ~1/6). v2.1선 λ_band↑·band MLP 용량↑·w anchor·band warmup으로 μ가 아치를 **완전 추적**하게.

## 4. 데이터 파이프라인 필수 규칙
- **Subject-wise split**: 45명(sub29 제외) train/val/test 피험자 **교집합 ∅** (LOSO 또는 grouped K-fold). 윈도우 단위 랜덤 split 금지(누수).
- **Temporal 시퀀스**: causal attention용 최근 L개 윈도우는 **같은 피험자 내 연속 윈도우**에서만 구성. 피험자 경계 넘지 않음. 시작부(t<L)는 pad+mask.
- **라벨 그대로 사용**: `labels`의 **연속 중복(예: 1,2,2,3)은 의도된 것**(같은 칸 체류/재방문) → dedup·병합·스무딩 금지. 순서 그대로 윈도우 GT로.
- **정렬**: biopac(250Hz) ↔ uwb(17Hz)는 `*_time`(`bio_time_final`/`time_final`) + `sync_peak_*_sec`/`time_shift`로 시간정렬 후 윈도우(`snr_window_centers`)에 맞춰 리샘플.
- **정규화**: per-bin 또는 per-subject 표준화 기준은 train 통계로만 fit(test 누수 금지).
- **클래스 불균형**: 클래스 분포는 피험자마다 다름(균형 보장 X) → 분포 확인 후 weighted CE / sampler 검토.

## 5. 열린 항목 (데이터 에이전트가 확정)
- [x] **Head3 GT = `bpf_bio_final`** 확정(정렬·밴드패스, Path B의 BPF와 동일 도메인). `bio_final`은 폴백. (해결)
- [x] **호흡 GT 필드 존재 확인** — `bio_final`/`bpf_bio_final` (sub02·sub07은 `biopac_final` alias). (해결)
- [x] **SNR = .mat의 세그먼트 스칼라(`snr_com`/`snr_tv`) 사용**, 게이트가 레이더 선택. per-bin 계산 폐기. (해결)
- [x] **두 레이더 결합 = 게이트선택(1)+위상정렬블렌딩(2) 둘 다 구현해 ablation**. naive 평균 폐기. (해결)
- [x] **호흡 = spike 도메인 + 특징 손실(peak interval/ZCR/BPM, `rr_bio` 활용)**, 파형 MSE 폐기. (해결)
- [ ] 호흡 비교 방식: (A) spike-vs-spike(van Rossum) vs (B) reconstruct→feature — 실험 비교.
- [ ] `L_resp` 미분가능 surrogate 구체화(spike 거리 vs 위상불변 corr/soft-DTW + BPM 회귀 조합·가중).
- [ ] bin→1D 추출: `snr_peak_bin` 대표 bin vs 근방 결합.
- [ ] 게이트 imputation 임계값 / soft α 온도 τ.
- [ ] split 전략: LOSO vs grouped K-fold, fold 수.
- [ ] spike encoding 방식(입력·호흡): rate vs threshold vs delta(이벤트성 강조).
- [ ] Temporal L 스윕 {2,3,4,5} 최적값(실험으로).
- [ ] Head2 파생 라벨(정지/이동) 정의 확정 + β 값.

## 6. Novelty / 기여
저전력·무구속·실시간 헬스케어 모니터링 목적. **Backbone = Spikformer(`reference_model/spikformer` 포팅)**. 프레이밍 확정(2026-06-01).

### ★ 메인 기여 (#3) — Location-conditioned **Adaptive Bin-Band** + Radar Selection (v2, 2026-06-03)
> v1의 "SNR 기반 게이트"는 §6 fold0서 반증(SNR↔recon 무상관) → **위치조건 학습형 적응 bin-band**로 진화(§3-2). 데이터 근거: oracle(영역선택) |corr| 0.77 vs 현재 0.52, 호흡이 연속 bin에 분산(히트맵).
SNN의 **위치 예측 → 위치조건으로 (a) 각 레이더의 호흡-rich 연속 bin 구간을 학습 선택(μ,w 미분가능)·1D 병합 → spike화, (b) 두 레이더를 게이트 융합** → 호흡 추정. "사람이 어디 있는지를 알아서, **어느 영역의 어느 레이더로** 생체신호를 잰다". 단일-bin·고정융합·SNR게이트 대비 차별점. **모든 실험·ablation의 중심.**
- **v1→v2 핵심 변화**: 선택 대상이 "레이더(α)"에서 **"연속 bin 구간(μ,w) + 레이더(α)"**의 2단계로 확장. 게이트 입력은 SNR(무효 판명)→위치조건.

### 보조 기여
1. **Spikformer를 UWB 레이더에 적용** — 이미지/DVS→레이더(time×bin), 위치분류 경량화.
2. **Fully-spiking 멀티태스크 + 특징수준 호흡 지도** — 위치·호흡 모두 spike 도메인. 호흡은 파형 MSE가 아닌 **호흡 특징(peak interval/ZCR/BPM) 손실**로 학습 → 위상 모호성에 강건하고 SNN과 정합. (호흡 spike화는 EDA로 검증)
4. **세그먼트 SNR 기반 레이더 게이팅** — `.mat`의 윈도우 SNR(`snr_com`/`snr_tv`)로 레이더 선택. 게이트(#3)를 뒷받침.
5. **Cross-window Temporal context** — 정지+전이 경계 모호성 해소(Head2 보조 연결).
6. **효율성 정량화** — spike sparsity/SynOps/추정 에너지 vs ANN(저전력 근거). results-analyst가 측정.
7. **단일 backbone 멀티태스크** — 위치+활동+호흡 공유(엣지 효율).

### 실험 우선순위 (메인=#3 기준, v2 갱신)
- **v1 §6 결과(완료, fold0)**: (a)com (b)tv (c)mean (d)SNR-gate (e)위치게이트 (f)phase_align 6모델 **전부 |corr| 0.44~0.48 동률**(천장 포화), (e)>나머지 **미성립** → SNR게이트 반증. 상세 `reports/analysis/s6_*`.
- **v2 핵심 검증 (신규)**: **고정 single-bin 추출 vs 학습형 적응 bin-band(제안)** 비교가 1순위 ablation. (g) 고정 peak-bin (h) 고정 multi-bin(±2) (i) **위치조건 적응 band(제안)** — (i)가 oracle(0.77)에 얼마나 근접하는지. + 적응 band × {레이더별 게이트 융합 / 단일} × {위치조건 / data-driven} ablation.
- **목표 지표**: 호흡 |corr| 중앙값이 현재 0.52 천장 위로(목표 >0.6, oracle 0.77 상한). **per-zone·저SNR·역위상 strata서 이득 집중** 확인(글로벌 평균은 쉬운 다수에 가려짐 — §6 교훈).
- **BPM**: 정규화 처방(§3-2) 후 rr-stratified MAE로 상수해 탈출 확인.
- 보조 기여(SNN 경량화 #1·#6)는 효율성 지표로 별도 입증.

## 7. Phase 0 EDA 결과 반영 (2026-06-01, 45명 전수)
출처: `reports/eda/eda_full.md`, `reports/eda/pdf_spec.md`, `docs/reference_port_notes.md`.

**확정 수치**: T 3468~5808(중앙 4998), W 68~113(중앙 98, 합 4332 윈도우), rr_bio 12.8~27.5 BPM(평균 21.1, 전원 정상), SNR_com 평균 15.4dB(COM이 +2.7dB 우위), per-window |corr| COM 0.517/TV 0.525.

**리스크 & 결정:**
- **[R4 → 해결] Head2 β=0 휴면 확정**: 실측상 `labels`는 0→1→…→13→0 **순환**(연속중복≈0%)이라 전이 파생 무효였음. **v1은 Head2 스캐폴드만 두고 학습 비활성(β=0)**, 활동은 후속 데이터 과제. (사용자 기억한 "1,2,2,3 중복"과 데이터 불일치 건은 추후 원천 데이터 확인 시 재검토.)
- **[R5] 위치→레이더 우위 강한 비대칭**(label0 COM 91%/+10dB, label8 TV 81%/−6.5dB, 범위 16.5dB) → **novelty #3의 직접 데이터 근거 확보**. 게이트가 위치로 레이더를 고르는 게 실제로 유효.
- **[R6] raw peak-bin은 BPF 없이 무용**(|corr|~0.05) → bin→1D는 **반드시 0.2~0.5Hz BPF 후**, 또는 `bpf_com`/`bpf_tv` 직접 사용.
- **[R3] per-window BPM 불안정**(3s에 0.6~0.8주기뿐) → BPM 회귀 GT는 **전역 `rr_bio` 스칼라**만 신뢰. 윈도우 단위 BPM 지표는 보조.
- **위상**: 뒤집힘 COM 49%/TV 50%(랜덤), com-tv 역위상 36% → **특징손실 채택이 옳음**(위상 무관), naive 평균 금지 재확인.

**열린 항목 권고(EDA)**: split=**Grouped 9-fold(5명/fold)**, encoding=입력 delta·호흡 threshold(ablation), imputation 임계 SNR<12.2(하위10%)·τ≈2.0.

**reference 포팅 핵심**(`reference_port_notes.md`): 기준=cifar10 변형. **SPS만 크게 수정**(in_ch=1, H≈51, W=361 → 패치 N≈1080 = cifar10의 17배 → SSA O(N²) 메모리 주의, patch_size↑/embed_dims↓ 실험). spikingjelly **0.0.0.0.14 설치**(`clock_driven.*` 호환 OK, cupy 없으면 backend='torch'). **T 3종 분리 필수**: SNN 스텝 T(≈4) / 레이더 프레임(≈51) / Temporal L({2~5}).
