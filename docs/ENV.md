# ENV — 환경 / 포팅 주의

## 설치 환경 (확인됨, 2026-06-01)
- Python: `3.9.12` (`C:\Users\kingw\AppData\Local\Programs\Python\Python39\python.exe`)
- `torch 2.3.0+cu118`
- `scipy 1.13.1`
- `spikingjelly` 설치됨 (정확한 버전 미확인 — 구현 전 `python -c "import spikingjelly; print(spikingjelly.__version__)"` 확인)
- OS: Windows 11, shell PowerShell (Bash도 사용 가능)

## reference 레포 기준 (`reference_model/spikformer`)
- `torch 1.10.0+cu111`, `timm 0.5.4`, `spikingjelly 0.0.0.0.12`, `cupy 10.3.1`, `pyyaml`
- 공식 Spikformer (ICLR 2023). cifar10/cifar10dvs/imagenet 예제 포함.

## 포팅 주의 (reference → 본 프로젝트)
- **torch 1.10 → 2.3**: `torch.distributed.launch` deprecated → `torchrun`. AMP/`autocast` API 변화. 일부 inplace/`view` 동작 차이.
- **spikingjelly 0.0.0.0.12**: 신버전과 모듈 경로/`functional.reset_net`, surrogate, `MultiStepLIFNode` 등 API가 다를 수 있음. 설치 버전에 맞춰 import 경로 확인(context7/문서 참조).
- **timm 0.5.4**: 신버전과 `create_model`, scheduler, mixup 등 시그니처 차이.
- **cupy**: 필수 아님(LIF CUDA 가속용). 미설치 시 순수 torch backend로 동작하도록.
- **데이터 도메인**: reference는 이미지(2D RGB / DVS 이벤트). 본 프로젝트는 (time × range_bin) 레이더 → patch embedding 차원/채널을 1ch 2D로 재정의 필요.

## 버전 정책
- 필요하면 **버전 업데이트 허용**(사용자 승인). 예: `spikingjelly`를 torch 2.3 호환 최신으로, `timm` 신버전으로. 단 업데이트 후 reference 코드 포팅 시 API 차이 재확인.
- 결정 시 `requirements.txt`에 핀 고정.

## 재현성
- 시드 고정(`torch`, `numpy`, `random`, cudnn deterministic) — config에 `seed` 명시. (※ train loop 미구현 → global seed 설정은 Phase 3에서.)
- **`requirements.txt` 생성 완료(2026-06-02)** — 실제 import 기준 핀 고정. torch/cupy 는 서버 CUDA 에 맞춰 설치(파일 내 주석 참조).

## 서버 이전
- **`docs/MIGRATION.md` 체크리스트 참조.** 폴더(코드·`.claude/agents`·계약·RESUME)는 그대로 따라가고, 환경(Claude Code 로그인·context7 MCP·의존성·CUDA·데이터+경로·자동메모리)만 서버에서 1회 재구성.
- 데이터 경로는 `UWB_DATA_DIR` 환경변수로 yaml 수정 없이 오버라이드 가능(`src/data/config.py`).

## context7 MCP
- 현재 세션 미연결. spikingjelly/timm/torch 라이브 문서 참조하려면 `claude mcp add context7` 등록.
- 미연결 시 `model-implementer`/`runtime-debugger`는 WebSearch/WebFetch로 폴백.
