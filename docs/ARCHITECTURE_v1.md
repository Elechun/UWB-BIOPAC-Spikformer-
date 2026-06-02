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
| 피험자 수 | 46 | **sub29 손상**(처리 필드 결측) | **sub29 제외 → 45명 사용** |

### 2-1. 데이터 이질성 주의 (스캔 46파일 결과)
로더는 아래 drift를 **정규화/방어**해야 한다(파일마다 필드셋이 다름):
- **sub29(`SyncData_sub29_38_CBG.mat`) 제외**: `com_final/tv_final/labels/snr_*/bio_final` 등 처리 필드 전부 결측, `*_preprocessed`+biopac만 존재 → v1 사용 불가.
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
- **L_resp v1 기본 = 위상불변 corr 손실 `(1−|corr(pred,gt)|)` + λ·BPM회귀 MSE(pred_bpm vs 전역 `rr_bio`)**. ablation: (A) van Rossum spike 거리, (B) soft-DTW. (§5 열린항목 — 기본만 우선 구현, A/B 훅 남김.)

**조립**: 최상위 `UWBSNNModel`이 배치 dict→ logits_loc(B,14), (act 스캐폴드), resp_pred/α/imputation_mask, pred_bpm 반환. 매 forward/backward 후 `functional.reset_net` 호출.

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

### ★ 메인 기여 (#3) — Location-conditioned Radar Selection Gate
SNN의 **위치 예측 + 윈도우 SNR로 두 레이더를 동적 선택/혼합(α)**, 둘 다 저SNR이면 imputation.
**위치 예측 → 게이트 → 더 나은 레이더 → 호흡 추정**의 causal chain = "사람이 어디 있는지를 알아서 적합한 레이더로 생체신호를 잰다". 단일 레이더/고정 융합 대비 차별점. **모든 실험·ablation의 중심.**

### 보조 기여
1. **Spikformer를 UWB 레이더에 적용** — 이미지/DVS→레이더(time×bin), 위치분류 경량화.
2. **Fully-spiking 멀티태스크 + 특징수준 호흡 지도** — 위치·호흡 모두 spike 도메인. 호흡은 파형 MSE가 아닌 **호흡 특징(peak interval/ZCR/BPM) 손실**로 학습 → 위상 모호성에 강건하고 SNN과 정합. (호흡 spike화는 EDA로 검증)
4. **세그먼트 SNR 기반 레이더 게이팅** — `.mat`의 윈도우 SNR(`snr_com`/`snr_tv`)로 레이더 선택. 게이트(#3)를 뒷받침.
5. **Cross-window Temporal context** — 정지+전이 경계 모호성 해소(Head2 보조 연결).
6. **효율성 정량화** — spike sparsity/SynOps/추정 에너지 vs ANN(저전력 근거). results-analyst가 측정.
7. **단일 backbone 멀티태스크** — 위치+활동+호흡 공유(엣지 효율).

### 실험 우선순위 (메인=#3 기준)
- **핵심 검증**: 게이트 유무/방식별 **호흡 추정 성능** 비교 — (a) COM 단독 (b) TV 단독 (c) 고정 평균 융합 (d) SNR-only 게이트 (e) **위치조건 게이트(제안)**. (e)가 최고여야 메인 주장 성립.
- **causal chain 입증**: 위치 정확도↑ → 게이트 선택 정확도↑ → 호흡 오차↓ 상관 분석. 저SNR/경계 구역에서 이득 집중 확인.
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
