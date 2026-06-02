# 서버 이전 체크리스트 (UWB-SNN)

> 작성 2026-06-02. 진실의 원천 = `CLAUDE.md`(RESUME 진행상태) + `docs/ARCHITECTURE_v1.md`(계약) + `docs/ENV.md`.
> 핵심: **프로젝트 폴더는 그대로 따라가고(코드·에이전트·계약·진행상태), 그 주변 환경만 서버에서 1회 재구성**한다.

---

## A. 폴더와 함께 따라가는 것 (복사/clone 하면 끝 — 추가 작업 없음)
- 전체 코드: `src/`, `configs/`, `scripts/`, `docs/`, `reference_model/`
- `CLAUDE.md` — 오케스트레이션 가이드 + **RESUME**(어디까지 했는지 = Phase 0·1·2 완료, 다음 Phase 3)
- `.claude/agents/*.md` — **선언된 커스텀 에이전트 10종**. 프로젝트 안에 있으므로 서버에서 Claude Code 를 이 폴더에서 실행하면 이름으로 그대로 호출됨(`data-analyst`, `pipeline-engineer`, `model-implementer`, `code-auditor`, `runtime-debugger`, `experiment-runner`, `results-analyst`, `hypothesis-planner`, `pdf-analyst`, `reference-analyst`).
- 코드에 하드코딩된 절대경로 없음(데이터 경로만 `configs/data.yaml`. → B-4 에서 처리).

> 진행 중 손실될 런타임 상태 없음: 학습 미시작·체크포인트 없음. 모든 산출물이 파일이라 100% 재현.

---

## B. 서버에서 재구성해야 하는 것 (폴더에 안 따라옴)

### B-1. 코드 전송
- git: `git init` 후 push/clone 권장. (현재 git repo 아님 → 서버 이전 김에 git 초기화 추천.)
- 또는 폴더 통째 복사 시 **`.claude/` 폴더 포함**(에이전트 정의), `__pycache__`/`checkpoints/*.ckpt` 는 제외 가능.

### B-2. Claude Code + 로그인
- 서버에 Claude Code 설치 + 로그인. 에이전트 `.md` 는 따라오지만 **실행에는 로그인 필요**.
- 헤드리스/SSH 환경이면 CLI 인증 절차 확인.

### B-3. context7 MCP 재등록 (선택이지만 권장)
- 유저/글로벌 레벨 설정이라 폴더에 안 따라옴(프로젝트에 `.mcp.json` 없음).
- `claude mcp add context7 ...` 로 재등록. 미등록 시 에이전트는 `WebSearch` 폴백(ENV.md §context7).

### B-4. 데이터 전송 + 경로 지정
1. `D:\UWB_BIOPAC_DATA_0601\` 의 **.mat 46개 + `subject_mapping.csv`** 를 서버로 전송(scp/rsync).
2. 경로 지정 — **둘 중 하나**:
   - (권장) 환경변수: `export UWB_DATA_DIR=/data/uwb_biopac`  ← yaml 수정 불필요. `mapping_csv` 는 같은 폴더의 `subject_mapping.csv` 로 자동 재배치. (다른 위치면 `export UWB_MAPPING_CSV=/path/subject_mapping.csv`)
   - 또는 `configs/data.yaml` 의 `paths.data_dir`/`mapping_csv` 두 줄 직접 수정.
3. 확인: `python src/data/config.py` → `Config OK` + 경로 출력. `python src/data/mat_loader.py` → `subjects (sub29 제외): 45`.

### B-5. Python 환경 / 의존성
1. Python 3.9.x venv/conda.
2. **PyTorch 먼저** (서버 CUDA 에 맞춰):
   - CUDA 11.8: `pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118`
   - CUDA 12.1: `--index-url https://download.pytorch.org/whl/cu121`
3. `pip install -r requirements.txt` (core: numpy/scipy/h5py/pyyaml/timm/spikingjelly).
4. (선택) cupy — 서버 CUDA 에 맞춰 `cupy-cuda11x` 또는 `cupy-cuda12x`. 없으면 `backend='torch'`.
5. 확인: `python scripts/smoke_model.py` → `[assert_consistent OK]` ... `SMOKE OK`.

### B-6. 자동 메모리 (선택)
- `C:\Users\kingw\.claude\projects\<경로해시>\memory\` 에 있음(유저 경로 + 프로젝트 절대경로 해시 기반 → 서버는 해시가 달라 자동 인식 안 됨).
- 핵심 결정은 `CLAUDE.md` RESUME 에도 있으므로 필수는 아님. 원하면 `memory/` 내용을 서버의 대응 경로로 수동 복사.

---

## C. OS 차이로 서버에서 재검토할 config 토글
| config | 현재(Windows) | 서버(Linux) 권장 | 위치 |
|---|---|---|---|
| `loader.num_workers` | 0 (Windows h5py+mp 충돌 회피) | 4~8 로 상향 가능 | `configs/data.yaml` |
| `backend` | 'torch' (CPU 디버그) | GPU 학습 시 'cupy' | `configs/model.yaml` |
| `loader.batch_size` | 2 (로컬 16GB 한계) | 서버 VRAM 따라 ↑ | `configs/data.yaml` |
| `backbone.maxpool_count` | 2 (N=1183) | VRAM 크면 2 유지, 작으면 3(N=322) | `configs/model.yaml` |

> 메모리 실측(2026-06-02, 로컬 RTX 4080S 16GB): N=1183@B=2=17.6GB(살짝 spill), B=4 thrashing. 서버 VRAM 확정 후 batch/N/AMP 재설정 — `CLAUDE.md` RESUME 학습환경 메모 참조.

---

## D. 서버 도착 후 한 줄 요약 순서
```
git clone https://github.com/Elechun/UWB-BIOPAC-Spikformer-.git && cd UWB-BIOPAC-Spikformer-
# PyTorch (서버 CUDA 맞춰) → pip install -r requirements.txt → (선택) cupy
export UWB_DATA_DIR=/data/uwb_biopac        # .mat + subject_mapping.csv 전송해 둔 경로
python src/data/mat_loader.py               # 45명 로드 확인
python scripts/smoke_model.py               # 모델 1배치 확인
# (선택) claude mcp add context7
# → 이어서 Phase 3 (학습 루프 구현) 진행
```
