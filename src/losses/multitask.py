"""
MultiTaskLoss — L = α_loc·CE(loc) + β·CE(act) + γ·L_resp + λ_band·L_band.
계약: ARCHITECTURE §3 / §3-1 (v1 β=0 휴면), §3-2 (v2 adaptive band).

  - CE(loc): logits_loc (B,14) vs label (B,). weighted CE 옵션 (data.class_weights()).
  - CE(act): 스캐폴드. β=0 → 그래디언트 기여 0 (forward 는 계산하되 0 가중).
             v1 act GT 없음 → β=0 일 때 act 항 완전 생략 (label 불요).
  - L_resp: src/losses/resp.py. (v2.1: temporal_concat=True + frame_mask_concat/resp_gt_seq
            존재 시 L_resp_concat — concat 6/9초 신호, pad chunk 프레임 마스크 제외.)
  - L_band (★ v2 라운드2): μ aux anchor. band μ 를 energy-centroid 타깃으로 지도.
            adaptive_band.enabled + outputs 에 band_mu/target 있고 λ_band>0 일 때만.
            λ_band=0 → 라운드1 동작과 동일(회귀 없음).

반환: (total, dict) — 항별 스칼라 로깅용.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resp import L_resp, L_resp_concat, L_band


class MultiTaskLoss(nn.Module):
    def __init__(self, alpha_loc: float = 1.0, beta_act: float = 0.0,
                 gamma_resp: float = 1.0, lambda_bpm: float = 0.1,
                 resp_method: str = "corr", van_rossum_tau: float = 5.0,
                 class_weights: torch.Tensor = None,
                 bpm_norm_mean: float = None, bpm_norm_std: float = None,
                 lambda_band: float = 0.0, n_bins: int = 361,
                 lambda_w: float = 0.0, temporal_concat: bool = False,
                 lambda_freq: float = 0.0, freq_band_lo: float = 0.1,
                 freq_band_hi: float = 0.6, freq_n_fft: int = None,
                 freq_mode: str = "mse", freq_frame_rate: float = 17.0,
                 lambda_domfreq: float = 0.0, domfreq_temp: float = 0.1,
                 lambda_corr: float = 1.0,
                 lambda_ratecorr: float = 0.0, lambda_zcr: float = 0.0,
                 zcr_k: float = 10.0):
        super().__init__()
        # ★ v2.1: L_freq 호흡대역 스펙트럼 매칭 항. 0 → 비활성(기존 corr 동작 보존).
        self.lambda_freq = lambda_freq
        self.freq_band_lo = freq_band_lo
        self.freq_band_hi = freq_band_hi
        self.freq_n_fft = freq_n_fft
        self.freq_mode = freq_mode
        self.freq_frame_rate = freq_frame_rate
        # ★ H1 (resp_loss_redesign §2): dominant-frequency soft-argmax 매칭(주도) + corr 강등.
        #   lambda_domfreq=0 → 기존 동작(corr 주도, lambda_corr 기본 1.0). concat 경로만 효과.
        self.lambda_domfreq = lambda_domfreq
        self.domfreq_temp = domfreq_temp
        self.lambda_corr = lambda_corr
        # ★ H1' (h1_perwindow_diag): per-window rate-tracking surrogate. concat 경로만 효과.
        #   lambda_ratecorr=per-window f_hat Pearson, lambda_zcr=soft-ZCR 직접타깃. 0=비활성.
        self.lambda_ratecorr = lambda_ratecorr
        self.lambda_zcr = lambda_zcr
        self.zcr_k = zcr_k
        # v2.1: longer-context concat 손실 라우팅. outputs 에 frame_mask_concat +
        #   batch 에 resp_gt_seq 가 있으면 L_resp_concat 사용. False(기본) → 기존 L_resp.
        self.temporal_concat = temporal_concat
        self.alpha_loc = alpha_loc
        self.beta_act = beta_act
        self.gamma_resp = gamma_resp
        self.lambda_bpm = lambda_bpm
        self.resp_method = resp_method
        self.van_rossum_tau = van_rossum_tau
        # v2 라운드2: μ aux anchor 가중. 0 → 비활성(라운드1 동작). n_bins=정규화 분모.
        self.lambda_band = lambda_band
        self.n_bins = n_bins
        # v2 라운드3: w anchor 상대가중(L_band 내부). 0 → μ 만 지도(라운드2).
        self.lambda_w = lambda_w
        # v2 BPM 처방(§3-2): rr_bio z-score 정규화 통계. None 이면 raw MSE(v1).
        self.bpm_norm_mean = bpm_norm_mean
        self.bpm_norm_std = bpm_norm_std
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, outputs: dict, batch: dict) -> tuple:
        device = outputs["logits_loc"].device
        label = batch["label"].to(device)
        rr_bio = batch["rr_bio"].to(device)

        ce_loc = F.cross_entropy(outputs["logits_loc"], label, weight=self.class_weights)

        # act: β=0 휴면 → 항 생략 (act GT 없음). β>0 일 때만 (후속) label_act 필요.
        if self.beta_act > 0 and "label_act" in batch:
            ce_act = F.cross_entropy(outputs["logits_act"], batch["label_act"].to(device))
        else:
            ce_act = torch.zeros((), device=device)

        # v2.1 longer-context concat 손실 vs 기존 단일-chunk 손실.
        use_concat = (self.temporal_concat and "frame_mask_concat" in outputs
                      and "resp_gt_seq" in batch)
        if use_concat:
            resp_gt_seq = batch["resp_gt_seq"].to(device).float()   # (B,L,750)
            l_resp, parts = L_resp_concat(
                outputs["resp_spike"], resp_gt_seq, outputs["pred_bpm"], rr_bio,
                frame_mask_concat=outputs["frame_mask_concat"],
                method=self.resp_method, lambda_bpm=self.lambda_bpm,
                van_rossum_tau=self.van_rossum_tau,
                imputation_mask=outputs.get("imputation_mask"),
                bpm_norm_mean=self.bpm_norm_mean, bpm_norm_std=self.bpm_norm_std,
                lambda_freq=self.lambda_freq, frame_rate=self.freq_frame_rate,
                freq_band_lo=self.freq_band_lo, freq_band_hi=self.freq_band_hi,
                freq_n_fft=self.freq_n_fft, freq_mode=self.freq_mode,
                lambda_domfreq=self.lambda_domfreq, domfreq_temp=self.domfreq_temp,
                lambda_corr=self.lambda_corr,
                lambda_ratecorr=self.lambda_ratecorr, lambda_zcr=self.lambda_zcr,
                zcr_k=self.zcr_k,
                return_parts=True)
        else:
            resp_gt = batch["resp_gt"].to(device).float()
            l_resp, parts = L_resp(
                outputs["resp_spike"], resp_gt, outputs["pred_bpm"], rr_bio,
                method=self.resp_method, lambda_bpm=self.lambda_bpm,
                van_rossum_tau=self.van_rossum_tau,
                imputation_mask=outputs.get("imputation_mask"),
                bpm_norm_mean=self.bpm_norm_mean, bpm_norm_std=self.bpm_norm_std,
                lambda_freq=self.lambda_freq, frame_rate=self.freq_frame_rate,
                freq_band_lo=self.freq_band_lo, freq_band_hi=self.freq_band_hi,
                freq_n_fft=self.freq_n_fft, freq_mode=self.freq_mode,
                lambda_domfreq=self.lambda_domfreq, domfreq_temp=self.domfreq_temp,
                lambda_corr=self.lambda_corr,
                lambda_ratecorr=self.lambda_ratecorr, lambda_zcr=self.lambda_zcr,
                zcr_k=self.zcr_k,
                return_parts=True)
        l_freq = parts["l_freq"]
        l_domfreq = parts["l_domfreq"]
        f_hat_pred = parts["f_hat_pred"]
        l_ratecorr = parts.get("l_ratecorr", torch.zeros((), device=device))
        l_zcr = parts.get("l_zcr", torch.zeros((), device=device))

        total = self.alpha_loc * ce_loc + self.beta_act * ce_act + self.gamma_resp * l_resp

        # ★ v2 라운드2: μ aux anchor. band_mu/target 이 outputs 에 있고 λ_band>0 일 때만.
        #   band_mu_* 는 grad 흐름(학습), band_target_* 는 detached(AdaptiveBinBand 에서).
        l_band = torch.zeros((), device=device)
        # l_w: w anchor 항만 따로 로깅(진단). μ 항 vs w 항 분해 추적용.
        l_w = torch.zeros((), device=device)
        if (self.lambda_band > 0 and "band_mu_com" in outputs
                and "band_target_com" in outputs):
            l_band = L_band(
                outputs["band_mu_com"], outputs["band_target_com"],
                outputs["band_mu_tv"], outputs["band_target_tv"],
                n_bins=self.n_bins,
                conc_com=outputs.get("band_conc_com"),
                conc_tv=outputs.get("band_conc_tv"),
                w_com=outputs.get("band_w_com"), wtarget_com=outputs.get("band_wtarget_com"),
                w_tv=outputs.get("band_w_tv"), wtarget_tv=outputs.get("band_wtarget_tv"),
                lambda_w=self.lambda_w)
            total = total + self.lambda_band * l_band
            # w 항 단독 산출(μ 만 vs μ+w 차이 = λ_w·w_term). λ_w>0 일 때만 의미.
            if self.lambda_w > 0 and "band_w_com" in outputs:
                l_mu_only = L_band(
                    outputs["band_mu_com"], outputs["band_target_com"],
                    outputs["band_mu_tv"], outputs["band_target_tv"],
                    n_bins=self.n_bins,
                    conc_com=outputs.get("band_conc_com"),
                    conc_tv=outputs.get("band_conc_tv"), lambda_w=0.0)
                l_w = (l_band - l_mu_only) / max(self.lambda_w, 1e-9)

        logs = {
            "loss": float(total.detach()),
            "ce_loc": float(ce_loc.detach()),
            "ce_act": float(ce_act.detach()),
            "l_resp": float(l_resp.detach()),
            "l_freq": float(l_freq.detach()),
            "l_domfreq": float(l_domfreq.detach()),
            "l_ratecorr": float(l_ratecorr.detach()),   # per-window f_hat Pearson 손실(1-r)
            "l_zcr": float(l_zcr.detach()),             # soft-ZCR 직접타깃 손실
            "f_hat_pred": float(f_hat_pred.detach()),   # Hz, dominant freq of pred(valid mean)
            "l_band": float(l_band.detach()),
            "l_w": float(l_w.detach()),
        }
        return total, logs
