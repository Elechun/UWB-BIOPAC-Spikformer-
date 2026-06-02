"""
UWB-SNN 모델 (Phase 2).

진실의 원천: docs/ARCHITECTURE_v1.md §3 / §3-1, docs/reference_port_notes.md.

모듈:
    sps                  : Spiking Patch Splitting (레이더 2D patch embed). reference cifar10 포팅.
    ssa                  : Spike Self-Attention. reference 포팅(scale=0.125, attn_lif v_th=0.5).
    mlp                  : Spike MLP (Linear+BN1d). reference 그대로.
    block                : SpikformerBlock (SSA+MLP residual). reference 그대로.
    spikformer           : 공유 SNN backbone (SPS→Blocks→feat (B,C)). head 없음.
    temporal_transformer : ANN causal temporal attention (L 윈도우 → context).
    gate                 : Context-Aware Radar Gate (메인 novelty #3).
    heads                : Head1(위치)/Head2(활동 스캐폴드)/Head3(호흡 spike).
    model                : UWBSNNModel 최상위 조립.

T 3종 분리(절대 혼용 금지):
    snn_T        = LIF 시뮬레이션 스텝 (입력 repeat, ≈4).
    radar_frames = 윈도우 내 UWB time 프레임 H_t (≈51).
    temporal_L   = Temporal Transformer 입력 윈도우 수 ({2,3,4,5}).
"""
