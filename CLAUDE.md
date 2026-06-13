# UWB-SNN (Spikformer) — 프로젝트 오케스트레이션 가이드

> ## ▶ RESUME (여기부터 이어서)
> **현재 상태(2026-06-02)**: Phase 0·1·2 + **Phase 3(학습 루프 구현·smoke 검증) 완료**. `src/train.py`(894줄) + `configs/train.yaml` + `docs/train_port_notes.md`. AdamW+CosineAnnealingLR+GradScaler(AMP, init_scale=2^14), grouped 9-fold 순회, NormStats train-only fit(누수 금지), MultiTaskLoss, **seed_everything(L1 해소: cudnn.deterministic, worker_init/generator 배선까지 완료)**, best=val loc_acc(best.pt)+best_loss.pt+last.pt+metrics.csv+train.log. code-auditor 리뷰 → runtime-debugger **실데이터 GPU smoke 통과**: M-6(smoke 6명 vs n_folds=9 충돌 → smoke 시 n_folds 동적 축소, 본 학습 경로 불변)·H-2(num_workers>0 worker seed 배선, bit-identical 결정성 확인)·cupy 블로커(spikingjelly가 tensorboard transitive import 실패로 cupy=None → **tensorboard 설치 필수**) 수정. smoke(fold0,3ep,B=4,cupy+AMP): loss 5.78→3.53, val loc_acc 0.42→0.66, 학습파라미터 108개 grad nonzero(Head2 2개만 None=β=0 의도), scaler 안정, NaN/Inf 없음.
> **다음 할 일 = Phase 3 본 학습 → Phase 4 평가**: `experiment-runner`로 본 학습(9-fold·L스윕·§6 ablation) 실행 → `results-analyst` 평가(CM/F1/per-subject·zone, 호흡 MAE/corr) → `hypothesis-planner` 다음 라운드. 본 학습 권장: **maxpool_count=2(N=1183, reference 충실)+`--batch-size 8`+`--amp`**(정확도 우선) 또는 maxpool_count=3(N=322)+B=16(속도/메모리 우선). **주의: data.yaml `loader.batch_size=16`은 N=1183에서 OOM → `--batch-size 8`로 낮출 것.** A6000 2장이라 fold/L을 cuda:0/cuda:1 분산 가능. num_workers는 결정성 보장되니 4~8 권장.
> **실행 방법(서버)**: `export UWB_DATA_DIR=/home/user1/Desktop/UWB_BIOPAC/UWB-BIOPAC-Spikformer-/data/UWB_BIOPAC_DATA_0601` 후 `python3 src/train.py --fold -1 --epochs 100 --batch-size 8 --amp --backend cupy`. smoke=`python3 src/train.py --smoke --backend cupy --amp`. ablation: `--resp-source {com_only|tv_only|mean|gate_blended}`, `--gate-use-loc {true|false}`, `--temporal-L {2..5}`.
> **모델 출력 계약**: `UWBSNNModel(batch)` → `{logits_loc(B,14), logits_act(B,2), resp_blended/resp_spike(B,51), alpha(B), imputation_mask(B), pred_bpm(B)}`. Loss=`MultiTaskLoss`(α_loc·CE + β=0·CE_act + γ·L_resp[1−|corr|+λ·BPM_MSE]). reset_net은 모델 forward 내부 자동(train loop 호출 금지).
> **§6 실험(메인 novelty #3 검증)**: resp_source/gate config로 ablation — (a)com_only (b)tv_only (c)mean (d)gate use_loc=False(SNR-only) (e)gate use_loc=True(위치조건, 제안). (e)>나머지여야 메인 주장 성립. Temporal L{2,3,4,5} 스윕.
> **★ 서버 환경(2026-06-02, 이전 완료)**: 더 이상 로컬 RTX 4080 아님. **NVIDIA RTX A6000 48GB × 2**, Ubuntu/Linux, python3.10.12(시스템, venv 없음), torch 2.10.0+cu128, **cupy 14.1.1(cuda12x)·spikingjelly 0.0.0.0.14·tensorboard 2.20.0 설치됨**, h5py 3.16/scipy 1.15.3/numpy 1.26.4. 데이터=`data/UWB_BIOPAC_DATA_0601/`(.mat 46개+csv, sub29 제외 45명; `.gitignore`에 `data/` 추가됨, git 미추적). 경로는 `UWB_DATA_DIR` env로 주입(yaml 수정 불요). 커스텀 에이전트 10종 활성.
> **메모리 실측(A6000 48GB, cupy+AMP)**: maxpool_count=2(N=1183) → B≤8 안전(B=10 OOM); maxpool_count=3(N=322) → B≤20 안전(B=24 OOM). O(N²) attention이 병목.
> **주의**: 설계 변경 시 `docs/ARCHITECTURE_v1.md`(§3-1) 먼저 갱신. BPM GT는 전역 `rr_bio`(R3). imputation은 v1에서 mask+loss가중0만(복원은 후속). λ_bpm 등 loss 가중은 results 단계 튜닝.

UWB 레이더 2대(COM/TV) + BIOPAC 호흡으로 **Spikformer(SNN) 위치 분류 + 호흡 재구성** 하이브리드 모델을 만드는 연구. 저전력·이벤트성·실시간성 강조.

**★ 메인 novelty = Location-conditioned Radar Selection Gate** (위치예측→게이트→레이더선택→호흡): 모든 실험·ablation의 중심. 자세한 기여/실험 우선순위는 `docs/ARCHITECTURE_v1.md` §6.

## 진실의 원천 (먼저 읽기)
- `docs/ARCHITECTURE_v1.md` — **계약**(데이터↔PDF 정합, v1 결정, 필드 맵, 파이프라인 규칙). 충돌 시 PDF보다 우선.
- `docs/ENV.md` — 환경/포팅 주의(torch 2.3 vs reference 1.10, spikingjelly).
- `Model_Architecture_Prototype.pdf` — 원 설계.
- 데이터: 서버 `data/UWB_BIOPAC_DATA_0601/SyncData_subXX_X_XXX.mat` (46개, sub29 제외 45명, **v7.3 → h5py 로드**), `subject_mapping.csv`. 경로는 `UWB_DATA_DIR` env로 주입(yaml 미수정). (구 개발환경 경로: `D:\UWB_BIOPAC_DATA_0601\`.)

## 데이터 핵심 (v1)
- 입력: `com_final`/`tv_final` (T×361, time×bin). · 위치 GT: `labels` (W×1, 14클래스).
- 호흡: **spike 도메인**(SNN 주목적). 파형 GT `bpf_bio_final` + BPM GT `rr_bio`. **손실/평가 = 호흡 특징(peak interval/ZCR/BPM)**, 파형 MSE 아님. sub02·sub07은 `biopac_final` alias.
- SNR: `snr_com`/`snr_tv` 윈도우 스칼라 + `snr_peak_bin_*`. · Fs: uwb=17Hz, biopac=250Hz.
- 윈도우 수 **W는 피험자마다 가변**(labels 길이). · `labels` 연속 중복(1,2,2,3)은 **의도된 것 → 그대로 사용**.
- **sub29 손상 → 제외(45명)**. · **Head2 = v1 β=0 휴면**(스캐폴드만, labels 순환구조라 파생 무효 R4; 활동은 후속 데이터). Loss = `α·CE(loc) + γ·L_resp` (β=0).
- Temporal 길이 **L ∈ {2,3,4,5} 스윕**(기본 3, config화). · **T 3종 분리**: SNN 스텝(≈4)/레이더 프레임(≈51)/Temporal L.
- **Phase 0 EDA 완료** → `reports/eda/eda_full.md`, `pdf_spec.md`, `docs/reference_port_notes.md`. 계약 §7 참조. R5가 novelty #3 데이터 근거 확보.
- 분할: **subject-wise**(누수 금지). 시퀀스 `[t-2,t-1,t]`는 같은 피험자 연속 윈도우만.

## 에이전트 팀 (`.claude/agents/`)
| 에이전트 | 모델 | 역할 |
|---|---|---|
| `data-analyst` | sonnet | .mat EDA·분포·누수·정렬 검증(read-only) |
| `pdf-analyst` | haiku | PDF 스펙 추출(read-only) |
| `reference-analyst` | sonnet | spikformer 레포 분석·포팅 노트(read-only) |
| `pipeline-engineer` | opus | 로더·윈도잉·인코딩·split·리샘플(read-write) |
| `model-implementer` | opus | Spikformer+Temporal+Gate+SNR+Head1/3+Loss(read-write) |
| `code-auditor` | opus | 정적 리뷰(찾기, read-only) |
| `runtime-debugger` | opus | 실행·데이터주입·grad·OOM 디버그(고치기, read-write) |
| `experiment-runner` | sonnet | 학습 실행·모니터·체크포인트 |
| `results-analyst` | opus | CM·F1·per-subject/zone 분해·약점 진단 |
| `hypothesis-planner` | opus | 가설·기법 제안·다음 실험 계획(web) |

오케스트레이터 = 메인 스레드. 단계 시퀀싱과 계약 유지를 담당.

## 실행 흐름
0. (병렬, 토큰최적) data-analyst + pdf-analyst + reference-analyst → 계약 확정.
1. pipeline-engineer 구현 → code-auditor 리뷰.
2. model-implementer 구현 → code-auditor 리뷰 → runtime-debugger 1배치 검증.
3. experiment-runner smoke → 본 학습.
4. results-analyst 평가 → hypothesis-planner 다음 라운드. (3↔4 반복)

## 규칙
- 데이터/설계 변경은 **먼저 `docs/ARCHITECTURE_v1.md`를 갱신**하고 전파.
- 라이브러리 API는 추측 금지 — context7(미연결 시 WebSearch)로 실제 시그니처 확인.
- 모델 코드는 아직 없음(스캐폴드 단계). 구현은 Phase 1~2에서 시작.
