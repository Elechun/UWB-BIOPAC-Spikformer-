"""
UWB-SNN 데이터 파이프라인 (Phase 1).

진실의 원천: docs/ARCHITECTURE_v1.md §4, reports/eda/eda_full.md, docs/reference_port_notes.md §3.

모듈:
    config        : YAML config 로드 + dataclass 검증.
    mat_loader    : .mat (v7.3/HDF5) 로더, alias/transpose/sub29 방어.
    windowing     : per-subject 가변 윈도잉 → (W, H_t, 361) per radar.
    encoding      : spike 인코딩 (rate/delta/threshold) — 입력·호흡. T 3종 분리.
    alignment     : biopac↔uwb 시간정렬, 윈도우 호흡 GT segment, bin→1D BPF.
    split         : subject-wise grouped K-fold / LOSO (누수 방지).
    sequence      : causal temporal 시퀀스 [t-L+1..t] + pad/mask (피험자 경계 준수).
    dataset       : SubjectWindowStore, UWBWindowDataset, collate_fn, 정규화 fit/transform.
"""
