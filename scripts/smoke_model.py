"""
smoke_model.py — 더미 배치 dict 로 UWBSNNModel + MultiTaskLoss forward/backward shape 검증.
계약: 작업규칙 (가벼운 smoke만, CPU backend='torch', B=2,L=3).

실행: python scripts/smoke_model.py
출력: N 실제값, 파라미터 수, 출력 shape, backward 동작, 대략 메모리.
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "data"))

from models.config import load_model_config
from models.model import UWBSNNModel
from losses.multitask import MultiTaskLoss
# FIX M5: data.yaml 로드해 T 3종/윈도우 값을 assert_consistent 에 주입(리터럴 하드코딩 제거).
from config import load_config as load_data_config


def make_dummy_batch(B=2, L=3, H_t=51, W=361, T_resp=51, L_resp=750):
    g = torch.Generator().manual_seed(0)
    input_spike = (torch.rand(B, L, 2, H_t, W, generator=g) > 0.7).float()  # sparse spikes
    seq_mask = torch.ones(B, L, dtype=torch.bool)
    seq_mask[0, 0] = False  # 시작부 pad 케이스
    batch = {
        "input_spike": input_spike,
        "frame_mask": torch.ones(B, L, H_t, dtype=torch.bool),
        "seq_mask": seq_mask,
        "label": torch.randint(0, 14, (B,), generator=g),
        "snr_com": torch.rand(B, L, generator=g) * 20,
        "snr_tv": torch.rand(B, L, generator=g) * 20,
        "pb_com": torch.randint(0, 361, (B, L), generator=g),
        "pb_tv": torch.randint(0, 361, (B, L), generator=g),
        "resp_gt": (torch.rand(B, L_resp, generator=g) > 0.5).float(),
        "resp_radar_com": torch.randn(B, T_resp, generator=g),
        "resp_radar_tv": torch.randn(B, T_resp, generator=g),
        "rr_bio": torch.rand(B, generator=g) * 10 + 15,
    }
    return batch


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    cfg = load_model_config()
    # FIX M5: data.yaml 실제 값으로 T 3종/윈도우 정합 assert (리터럴 하드코딩 제거).
    #   data/model config 불일치를 실제로 잡는다.
    dcfg = load_data_config()
    cfg.assert_consistent(
        snn_T=dcfg.t_dims.snn_T,
        radar_frames=dcfg.window.target_radar_frames,
        temporal_L=dcfg.t_dims.temporal_L,
        n_bins=dcfg.window.n_bins)
    print(f"[assert_consistent OK] data.yaml: snn_T={dcfg.t_dims.snn_T} "
          f"radar_frames={dcfg.window.target_radar_frames} "
          f"temporal_L={dcfg.t_dims.temporal_L} n_bins={dcfg.window.n_bins}")
    print(f"backend={cfg.backend} embed_dims={cfg.backbone.embed_dims} "
          f"depths={cfg.backbone.depths} maxpool_count={cfg.backbone.maxpool_count}")

    model = UWBSNNModel(cfg, reset_each_forward=True)
    model.train()
    print(f"backbone num_patches N = {model.backbone.num_patches} "
          f"(H_out={model.backbone.patch_embed.H} W_out={model.backbone.patch_embed.W})")
    print(f"total params = {count_params(model)/1e6:.3f} M "
          f"(backbone {count_params(model.backbone)/1e6:.3f} M)")

    batch = make_dummy_batch(B=2, L=dcfg.t_dims.temporal_L)
    loss_fn = MultiTaskLoss(
        alpha_loc=cfg.loss.alpha_loc, beta_act=cfg.loss.beta_act,
        gamma_resp=cfg.loss.gamma_resp, lambda_bpm=cfg.loss.lambda_bpm,
        resp_method=cfg.loss.resp_method, van_rossum_tau=cfg.loss.van_rossum_tau)

    t0 = time.time()
    out = model(batch)
    fwd_t = time.time() - t0
    print(f"\n=== forward ({fwd_t:.2f}s) ===")
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:16s} {tuple(v.shape)} {v.dtype}")
    # gate α 범위 검증
    a = out["alpha"]
    assert (a >= 0).all() and (a <= 1).all(), "alpha out of [0,1]"
    print(f"  alpha range [{float(a.min()):.3f}, {float(a.max()):.3f}] OK")
    rs = out["resp_spike"]
    print(f"  resp_spike range [{float(rs.min()):.3f}, {float(rs.max()):.3f}]")

    total, logs = loss_fn(out, batch)
    print(f"\n=== loss === {logs}")
    t0 = time.time()
    total.backward()
    print(f"backward OK ({time.time()-t0:.2f}s)")

    # grad 존재 확인 (대표 파라미터)
    g_bb = model.backbone.patch_embed.proj_conv.weight.grad
    g_gate = next(model.gate.mlp.parameters()).grad
    g_h3 = model.head3.conv1.weight.grad
    print(f"grad backbone={g_bb is not None} gate={g_gate is not None} head3={g_h3 is not None}")

    if torch.cuda.is_available():
        print("\nCUDA available - for GPU training use backend='cupy'")
    print("\nSMOKE OK")


if __name__ == "__main__":
    main()
