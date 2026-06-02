"""
MultiTaskLoss — L = α_loc·CE(loc) + β·CE(act) + γ·L_resp.
계약: ARCHITECTURE §3 / §3-1 (v1 β=0 휴면).

  - CE(loc): logits_loc (B,14) vs label (B,). weighted CE 옵션 (data.class_weights()).
  - CE(act): 스캐폴드. β=0 → 그래디언트 기여 0 (forward 는 계산하되 0 가중).
             v1 act GT 없음 → β=0 일 때 act 항 완전 생략 (label 불요).
  - L_resp: src/losses/resp.py.

반환: (total, dict) — 항별 스칼라 로깅용.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resp import L_resp


class MultiTaskLoss(nn.Module):
    def __init__(self, alpha_loc: float = 1.0, beta_act: float = 0.0,
                 gamma_resp: float = 1.0, lambda_bpm: float = 0.1,
                 resp_method: str = "corr", van_rossum_tau: float = 5.0,
                 class_weights: torch.Tensor = None):
        super().__init__()
        self.alpha_loc = alpha_loc
        self.beta_act = beta_act
        self.gamma_resp = gamma_resp
        self.lambda_bpm = lambda_bpm
        self.resp_method = resp_method
        self.van_rossum_tau = van_rossum_tau
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, outputs: dict, batch: dict) -> tuple:
        device = outputs["logits_loc"].device
        label = batch["label"].to(device)
        rr_bio = batch["rr_bio"].to(device)
        resp_gt = batch["resp_gt"].to(device).float()

        ce_loc = F.cross_entropy(outputs["logits_loc"], label, weight=self.class_weights)

        # act: β=0 휴면 → 항 생략 (act GT 없음). β>0 일 때만 (후속) label_act 필요.
        if self.beta_act > 0 and "label_act" in batch:
            ce_act = F.cross_entropy(outputs["logits_act"], batch["label_act"].to(device))
        else:
            ce_act = torch.zeros((), device=device)

        l_resp = L_resp(
            outputs["resp_spike"], resp_gt, outputs["pred_bpm"], rr_bio,
            method=self.resp_method, lambda_bpm=self.lambda_bpm,
            van_rossum_tau=self.van_rossum_tau,
            imputation_mask=outputs.get("imputation_mask"))

        total = self.alpha_loc * ce_loc + self.beta_act * ce_act + self.gamma_resp * l_resp
        logs = {
            "loss": float(total.detach()),
            "ce_loc": float(ce_loc.detach()),
            "ce_act": float(ce_act.detach()),
            "l_resp": float(l_resp.detach()),
        }
        return total, logs
