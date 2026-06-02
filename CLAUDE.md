# UWB-SNN (Spikformer) — 프로젝트 오케스트레이션 가이드

> ## ▶ RESUME (여기부터 이어서)
> **현재 상태(2026-06-01)**: Phase 0·1 + **Phase 2(v1 모델 구현) 완료**. `src/models/`(sps·ssa·mlp·block·spikformer·temporal_transformer·gate·heads·model·config) + `src/losses/`(resp·multitask) + `configs/model.yaml` + `scripts/smoke_model.py`. code-auditor 리뷰 → runtime-debugger **실데이터 1배치 fwd/bwd 검증·수정 완료**: C1(com/tv 막전위 누수)=single-pass cat 수정, H2(bpm bias init 21.1→BPM_MSE 408→1.07), H4(resp_source ablation 4분기 §6 a/b/c/e), M3(phase_align corr=1.0), M5(assert_consistent data.yaml 연동). **모든 학습 파라미터 grad 정상·nonzero**(Head2만 None=의도, β=0), NaN/Inf 없음, ablation 분기 전부 통과. 메모리: N=1183@B=16 OOM → **maxpool_count=3(N=322) 또는 B≤2/AMP** 필요.
> **다음 할 일 = Phase 3 (학습 실행)**: 아직 **학습 루프(`src/train.py`)·옵티마이저·스케줄러·체크포인트·로깅 없음** → 먼저 구현 필요(reset_net은 모델 forward 내 처리됨, train loop은 AdamW+CosineLR, grouped 9-fold 순회, multitask loss, per-step 로깅). 그다음 `experiment-runner`(sonnet)로 **smoke 학습(1 fold 소수 epoch)** → 본 학습. global seed/cudnn deterministic은 train loop에서 설정(L1 미해결).
> **시작 방법**: 사용자가 "Phase 3 시작"이라고 하면 진행. 먼저 `docs/ARCHITECTURE_v1.md`(§3·§3-1·§6 실험우선순위)·`src/models/model.py`(UWBSNNModel 입출력)·`src/losses/multitask.py`·`configs/{data,model}.yaml`·`reference_model/spikformer/cifar10/train.py`(학습루프 구조 참고, timm 의존은 버림) 읽고 시작.
> **모델 출력 계약(Phase 3가 받는 것)**: `UWBSNNModel(batch)` → `{logits_loc(B,14), logits_act(B,2), resp_blended/resp_spike(B,51), alpha(B), imputation_mask(B), pred_bpm(B)}`. Loss=`MultiTaskLoss`(α_loc·CE + β=0·CE_act + γ·L_resp[1−|corr|+λ·BPM_MSE]). backend config('torch' 디버그/'cupy' 학습).
> **§6 실험(메인 novelty #3 검증)**: resp_source/gate config로 ablation — (a)com_only (b)tv_only (c)mean (d)gate use_loc=False(SNR-only) (e)gate use_loc=True(위치조건, 제안). (e)>나머지여야 메인 주장 성립. Temporal L{2,3,4,5} 스윕.
> **환경 메모**: context7 MCP + 커스텀 에이전트 10종 활성. cupy 13.6 설치됨. CUDA 가용.
> **서버 이전 준비 완료(2026-06-02)**: `requirements.txt`(핀 고정, torch/cupy는 서버 CUDA 맞춤) + `docs/MIGRATION.md`(체크리스트) + `.gitignore` 생성. `config.py`에 `UWB_DATA_DIR` 환경변수 경로 오버라이드 추가(yaml 수정 불요). 폴더(코드·.claude/agents·계약·RESUME)는 그대로 이동, 환경만 서버 재구성. 데이터 경로 외 코드 하드코딩 없음.
> **학습 환경 결정(2026-06-02)**: 로컬 GPU=**RTX 4080 SUPER 16GB**. 실측 — 기본 N=1183@B=2=17.6GB(sysmem로 살짝 spill, ~3s/step), B=4=35GB(thrashing, 27s/step 사용불가); maxpool_count=3(N=322)@B=2≈8GB 여유·B=4=16.3GB 경계·B≥8 OOM. → **로컬은 batch_size=2로 train loop 끝까지 도는지 검증(smoke)용만**, **본 학습(큰 batch·9-fold·L스윕)은 서버로 이전**. 서버 VRAM 확정 후 N(maxpool_count)·batch·AMP 재설정. data.yaml `loader.batch_size`는 로컬 검증 시 2로.
> **주의**: 설계 변경 시 `docs/ARCHITECTURE_v1.md`(§3-1) 먼저 갱신. BPM GT는 전역 `rr_bio`(R3). imputation은 v1에서 mask+loss가중0만(복원은 후속). λ_bpm 등 loss 가중은 results 단계 튜닝.

UWB 레이더 2대(COM/TV) + BIOPAC 호흡으로 **Spikformer(SNN) 위치 분류 + 호흡 재구성** 하이브리드 모델을 만드는 연구. 저전력·이벤트성·실시간성 강조.

**★ 메인 novelty = Location-conditioned Radar Selection Gate** (위치예측→게이트→레이더선택→호흡): 모든 실험·ablation의 중심. 자세한 기여/실험 우선순위는 `docs/ARCHITECTURE_v1.md` §6.

## 진실의 원천 (먼저 읽기)
- `docs/ARCHITECTURE_v1.md` — **계약**(데이터↔PDF 정합, v1 결정, 필드 맵, 파이프라인 규칙). 충돌 시 PDF보다 우선.
- `docs/ENV.md` — 환경/포팅 주의(torch 2.3 vs reference 1.10, spikingjelly).
- `Model_Architecture_Prototype.pdf` — 원 설계.
- 데이터: `D:\UWB_BIOPAC_DATA_0601\SyncData_subXX_X_XXX.mat` (46명, **v7.3 → h5py 로드**), `subject_mapping.csv`.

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
