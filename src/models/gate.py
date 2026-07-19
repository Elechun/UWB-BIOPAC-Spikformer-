"""
ContextAwareGate — Location-conditioned Radar Selection Gate (★ 메인 novelty #3).
신규 구현 (reference 없음; reference_port_notes §4 "신규 구현").

계약: ARCHITECTURE §3 / §3-1 (Path B), §6 (#3 메인 기여).
  입력: [snr_com_t, snr_tv_t, emb(softmax(Head1_logits).detach())] → MLP → α=sigmoid∈[0,1].
  (α→1 COM, α→0 TV, 중간=블렌딩.)
  - loc_pred **detach 기본** (게이트가 위치를 신호로 쓰되 위치 그래디언트 오염 방지).
    config detach_loc=False → non-detach ablation.
  - SNR-only baseline: use_loc=False → loc emb 제거 (SNR 스칼라 2개만).
  - 두 레이더 결합 2종(둘 다 구현, config combine_method):
      (1) gate     : resp = α·resp_com + (1-α)·resp_tv
      (2) phase_align : 부호(±)·정수 지연 정렬 후 α 가중합.
  - imputation: max(snr_com,snr_tv) < imputation_snr → imputation_mask=True.
      대체값은 model.py 가 seq_mask/이전 윈도우로 처리(여기선 마스크와 blended 둘 다 반환).

설계 결정(§3-1 미명시 → 구현자 기본, 근거):
  - loc emb: Linear(14 → loc_emb_dim=16) on softmax probs. 작게(게이트 보조 신호).
  - gate MLP: Linear(in → hidden=32) → GELU → Linear(hidden → 1). 경량.
  - α 온도 τ(soft_alpha_tau): sigmoid(logit/τ). τ↑ → α 더 부드럽게(0.5 근처). config.
  - phase_align: pred/com/tv 길이 동일(T_resp) 가정. 지연 = [-max_shift..max_shift] 정수
    탐색해 |corr| 최대 lag 로 tv 를 com 기준 정렬, 부호도 corr 부호로 맞춤. 미분 위해
    정렬은 그래디언트 안 통하는 인덱싱(roll)으로 하고 가중합 α 만 학습. max_shift 작게(5).

forward 입력:
  snr_com_t, snr_tv_t : (B,)   현재 t 윈도우 SNR 스칼라.
  loc_logits          : (B,14) Head1 출력 (현재 t).
  resp_com, resp_tv   : (B, T_resp) 두 레이더 1D 호흡.
forward 출력 dict:
  alpha          : (B,)        게이트 가중 ∈[0,1].
  resp_blended   : (B, T_resp) 결합 1D 호흡.
  imputation_mask: (B,) bool   둘 다 저SNR.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextAwareGate(nn.Module):
    """v1: SNR(+loc) 게이트. v2(use_snr=False): 위치조건 전용 게이트.

    v2 변경(§3-2 step4): SNR 이 호흡-recon 우위를 못 예측(무효 판명) → loc 중심.
      use_snr=False 면 게이트 입력에서 SNR 2개를 제거하고 loc emb 만 사용.
      use_snr=True(기본·v1) 면 종전대로 [snr_com, snr_tv, loc_emb].
    loc_emb 외부 주입(v2): forward 에 loc_emb_ext 를 주면 내부 self.loc_emb 대신 사용
      (AdaptiveBinBand 와 동일 loc 표현 공유). loc_logits 만 주면 v1 처럼 내부 임베딩.
    """

    def __init__(self, num_classes: int = 14, loc_emb_dim: int = 16, hidden: int = 32,
                 use_loc: bool = True, detach_loc: bool = True,
                 combine_method: str = "gate", imputation_snr: float = 12.2,
                 soft_alpha_tau: float = 2.0, max_shift: int = 5,
                 use_snr: bool = True, ext_emb_dim: int = 0,
                 use_residual: bool = False, residual_fs: float = 17.0):
        super().__init__()
        assert combine_method in ("gate", "phase_align"), combine_method
        self.use_loc = use_loc
        self.detach_loc = detach_loc
        self.combine_method = combine_method
        self.imputation_snr = imputation_snr
        self.tau = soft_alpha_tau
        self.max_shift = max_shift
        self.use_snr = use_snr
        # motion-residual 재가중: 레이더별 호흡대역 내 에너지비(0.1–0.6Hz/total)로 α 보정.
        #   probe(데이터-레벨): residual cue 가 oracle-pick 을 chance(+0.03) 보다 약간 예측.
        self.use_residual = use_residual
        self.residual_fs = residual_fs
        self.ext_emb_dim = ext_emb_dim   # >0 면 외부 loc_emb 차원 (내부 self.loc_emb 미사용)

        snr_in = 2 if use_snr else 0
        if use_loc:
            if ext_emb_dim > 0:
                self.loc_emb = None      # 외부 주입 emb 사용
                loc_in = ext_emb_dim
            else:
                self.loc_emb = nn.Linear(num_classes, loc_emb_dim)
                loc_in = loc_emb_dim
            gate_in = snr_in + loc_in
        else:
            self.loc_emb = None
            gate_in = snr_in  # SNR-only baseline (v1). use_snr=False+use_loc=False 는 무의미.
        assert gate_in > 0, "gate 입력 0차원 (use_snr=False & use_loc=False 금지)"

        self.mlp = nn.Sequential(
            nn.Linear(gate_in, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def compute_alpha(self, snr_com_t: torch.Tensor, snr_tv_t: torch.Tensor,
                      loc_logits: torch.Tensor,
                      loc_emb_ext: torch.Tensor = None) -> torch.Tensor:
        # snr_*: (B,), loc_logits: (B,14), loc_emb_ext: (B, ext_emb_dim) (v2 공유 emb).
        feats = []
        if self.use_snr:
            feats += [snr_com_t.unsqueeze(-1), snr_tv_t.unsqueeze(-1)]  # (B,1) each
        if self.use_loc:
            if self.ext_emb_dim > 0:
                assert loc_emb_ext is not None, "ext_emb_dim>0 인데 loc_emb_ext 없음"
                e = loc_emb_ext
                if self.detach_loc:
                    e = e.detach()
                feats.append(e)                                    # (B, ext_emb_dim)
            else:
                probs = F.softmax(loc_logits, dim=-1)
                if self.detach_loc:
                    probs = probs.detach()
                feats.append(self.loc_emb(probs))                  # (B, loc_emb_dim)
        g = torch.cat(feats, dim=-1)                               # (B, gate_in)
        logit = self.mlp(g).squeeze(-1)                            # (B,)
        alpha = torch.sigmoid(logit / self.tau)                    # (B,) ∈[0,1]
        return alpha

    @staticmethod
    def _inband_ratio(x: torch.Tensor, fs: float):
        """호흡대역(0.1–0.6Hz) 에너지 / 전체 에너지 비 (B,). 높을수록 깨끗한 호흡.
        미분 통과(α 재가중에 grad 흐름). 정렬·선택용 신뢰도 cue (probe residual)."""
        xc = x - x.mean(-1, keepdim=True)
        n = x.shape[-1]
        X = torch.fft.rfft(xc, dim=-1)
        p = (X.real ** 2 + X.imag ** 2)                              # (B, n//2+1)
        f = torch.fft.rfftfreq(n, d=1.0 / fs).to(x.device)
        band = (f >= 0.1) & (f <= 0.6)
        tot = p[:, 1:].sum(-1) + 1e-6
        return (p[:, band].sum(-1) / tot).clamp(1e-3, 1.0)           # (B,)

    @staticmethod
    def _phase_align(resp_com: torch.Tensor, resp_tv: torch.Tensor, max_shift: int):
        """tv 를 com 기준으로 부호·정수 지연 정렬. roll(미분 X) 로 정렬, 부호 corr 로 결정.
        반환: 정렬된 tv (B, T_resp)."""
        B, T = resp_com.shape
        # zero-mean
        c = resp_com - resp_com.mean(-1, keepdim=True)
        v = resp_tv - resp_tv.mean(-1, keepdim=True)
        with torch.no_grad():
            # FIX M3: |corr| 최대인 lag 선택. best_abs(=|corr| 최댓값) 별도 추적해야
            #   abs/raw 혼용 버그가 없다. best_corr 에는 그 lag 의 부호있는 raw corr 보관(부호용).
            best_abs = torch.full((B,), -1.0, device=c.device)   # |corr| 누적 최댓값 (>=0)
            best_corr = torch.zeros(B, device=c.device)          # 선택 lag 의 raw corr (부호용)
            best_shift = torch.zeros(B, dtype=torch.long, device=c.device)
            cn = c / (c.norm(dim=-1, keepdim=True) + 1e-8)
            for s in range(-max_shift, max_shift + 1):
                vs = torch.roll(v, shifts=s, dims=-1)
                vn = vs / (vs.norm(dim=-1, keepdim=True) + 1e-8)
                corr = (cn * vn).sum(-1)            # (B,) ∈[-1,1]
                cabs = corr.abs()
                mask = cabs > best_abs             # |corr| 더 큰 lag
                best_abs = torch.where(mask, cabs, best_abs)
                best_corr = torch.where(mask, corr, best_corr)
                best_shift = torch.where(mask, torch.full_like(best_shift, s), best_shift)
        # 정렬 적용 (배치별 shift). gather 대신 per-sample roll.
        aligned = torch.empty_like(resp_tv)
        for b in range(B):
            s = int(best_shift[b].item())
            sign = 1.0 if best_corr[b] >= 0 else -1.0
            aligned[b] = sign * torch.roll(resp_tv[b], shifts=s, dims=-1)
        return aligned

    def forward(self, snr_com_t: torch.Tensor, snr_tv_t: torch.Tensor,
                loc_logits: torch.Tensor, resp_com: torch.Tensor,
                resp_tv: torch.Tensor, loc_emb_ext: torch.Tensor = None) -> dict:
        alpha = self.compute_alpha(snr_com_t, snr_tv_t, loc_logits, loc_emb_ext)  # (B,)
        # ── motion-residual 재가중: 호흡대역 에너지비가 큰(=깨끗한) 레이더로 α 이동 ──
        if self.use_residual:
            rc = self._inband_ratio(resp_com, self.residual_fs)      # (B,)
            rv = self._inband_ratio(resp_tv, self.residual_fs)
            num = alpha * rc
            alpha = num / (num + (1 - alpha) * rv + 1e-6)            # 신뢰도-재정규화
        a = alpha.unsqueeze(-1)                                       # (B,1)

        if self.combine_method == "gate":
            resp_blended = a * resp_com + (1 - a) * resp_tv
        else:  # phase_align
            tv_aligned = self._phase_align(resp_com, resp_tv, self.max_shift)
            resp_blended = a * resp_com + (1 - a) * tv_aligned

        max_snr = torch.maximum(snr_com_t, snr_tv_t)                  # (B,)
        imputation_mask = max_snr < self.imputation_snr              # (B,) bool

        return {"alpha": alpha, "resp_blended": resp_blended,
                "imputation_mask": imputation_mask}
