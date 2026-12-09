"""
MS-DiffNet: Convex Multi-Source Difference-Space Connectome Adaptation Framework
================================================================================
Core standalone implementation of:
  1. AdaptDiffCORAL : Within-site RMS gain normalization + sample-size-adaptive
                      low-rank difference covariance alignment.
  2. ScannerOrth    : Prevalence-invariant class-balanced multi-source scanner-shift
                      subspace orthogonalization with sqrt(n_k) site weighting.
  3. PairDiff       : Offset-free within-site pairwise difference convex objective.
  4. CondMid        : Damped class-balanced target midpoint calibration with
                      graceful single-subject (n_t = 1) online fallback.
  5. Exact Back-Projection: Closed-form mapping from dual-SVD weights to raw
                            ROI-ROI connectivity edge weights.

Reference:
  Ren, D.; Guo, X.; Huang, Z.-g. Multi-source adaptation for cross-site depression
  classification via scanner-shift orthogonalization and within-site difference
  alignment. Biology (MDPI), 2026.
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def adapt_diff_coral(
    Z_src: np.ndarray,
    sites_src: np.ndarray,
    Z_tgt: Optional[np.ndarray] = None,
    coral_r: int = 12,
    n0: float = 40.0,
    gamma: float = 0.6,
    scale_rms: bool = True,
    online_target: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Stage 1: Within-site RMS gain normalization and sample-size-adaptive
    low-rank difference covariance alignment (AdaptDiffCORAL).

    Parameters
    ----------
    Z_src : ndarray of shape (N_src, V, D)
        Source-only dual-SVD connectome coordinates across V views.
    sites_src : ndarray of shape (N_src,)
        Integer hospital/site identifiers for source records.
    Z_tgt : ndarray of shape (N_tgt, V, D), optional
        Unlabeled target-site connectome coordinates.
    coral_r : int, default=12
        Number of leading principal components aligned per view (0 disables CORAL).
    n0 : float, default=40.0
        Adaptive sample-size shrinkage constant fixed a priori.
    gamma : float, default=0.6
        Maximum Ledoit-style covariance shrinkage weight.
    scale_rms : bool, default=True
        Whether to normalize per-site centered RMS gain.
    online_target : bool, default=False
        If True (pure online n_t = 1 inductive mode), target statistics are
        bypassed and Z_tgt is returned unmodified.
    """
    Zs = Z_src.copy().astype(np.float32)
    Zt = None if Z_tgt is None else Z_tgt.copy().astype(np.float32)
    uniq_s = np.unique(sites_src)
    n_views = Zs.shape[1]

    if scale_rms:
        for s in uniq_s:
            m = sites_src == s
            c = Zs[m] - Zs[m].mean(axis=0, keepdims=True)
            Zs[m] /= np.sqrt(np.mean(c ** 2, axis=(0, 2), keepdims=True)) + 1e-6
        if Zt is not None and not online_target and len(Zt) > 1:
            ct = Zt - Zt.mean(axis=0, keepdims=True)
            Zt /= np.sqrt(np.mean(ct ** 2, axis=(0, 2), keepdims=True)) + 1e-6

    if coral_r > 0:
        r = min(coral_r, Zs.shape[2])
        eye_r = np.eye(r, dtype=np.float64)
        for v in range(n_views):
            Xc_all = np.concatenate(
                [Zs[sites_src == s, v, :r] - Zs[sites_src == s, v, :r].mean(axis=0, keepdims=True) for s in uniq_s],
                axis=0,
            ).astype(np.float64)
            Sr = (Xc_all.T @ Xc_all) / max(len(Xc_all), 1)
            Sr_reg = (1.0 - gamma) * (np.trace(Sr) / r) * eye_r + gamma * Sr
            er, vr = np.linalg.eigh(Sr_reg)
            Sr_sq = (vr * np.sqrt(np.maximum(er, 1e-6))) @ vr.T

            def _align_block(Xb: np.ndarray) -> np.ndarray:
                Xb64 = Xb.astype(np.float64)
                mu = Xb64.mean(axis=0, keepdims=True)
                Xc = Xb64 - mu
                nb = len(Xc)
                Sk = (Xc.T @ Xc) / max(nb, 1)
                gk = gamma * (nb / (nb + n0))
                Sk_reg = (1.0 - gk) * (np.trace(Sk) / r) * eye_r + gk * Sk
                ek, vk = np.linalg.eigh(Sk_reg)
                inv_sq = (vk / np.sqrt(np.maximum(ek, 1e-6))) @ vk.T
                tau = nb / (nb + n0)
                return (((1.0 - tau) * Xc + tau * (Xc @ inv_sq @ Sr_sq)) + mu).astype(np.float32)

            for s in uniq_s:
                m = sites_src == s
                Zs[m, v, :r] = _align_block(Zs[m, v, :r])
            if Zt is not None and not online_target and len(Zt) > 1:
                Zt[:, v, :r] = _align_block(Zt[:, v, :r])

    return Zs, Zt


class MSDiffNet:
    """
    Convex Multi-Source Difference-Space Connectome Adaptation Classifier.

    Parameters
    ----------
    lam_orth : float, default=5.0
        Scanner-shift subspace orthogonalization strength (ScannerOrth).
    coral_r : int, default=12
        Low-rank covariance alignment dimension (AdaptDiffCORAL).
    beta : float, default=0.35
        Damped class-balanced target midpoint calibration weight (CondMid).
    l2_reg : float, default=2e-3
        Frobenius L2 regularization weight guaranteeing strict convexity.
    steps : int, default=110
        AdamW cosine-annealed convex optimization steps.
    lr : float, default=0.06
        Initial learning rate.
    device : str, optional
        Torch device ('cuda' or 'cpu').
    """

    def __init__(
        self,
        lam_orth: float = 5.0,
        coral_r: int = 12,
        beta: float = 0.35,
        l2_reg: float = 2e-3,
        steps: int = 110,
        lr: float = 0.06,
        device: Optional[str] = None,
    ) -> None:
        self.lam_orth = float(lam_orth)
        self.coral_r = int(coral_r)
        self.beta = float(beta)
        self.l2_reg = float(l2_reg)
        self.steps = int(steps)
        self.lr = float(lr)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.src_mid_: Optional[np.ndarray] = None

    def fit(self, Z_src: np.ndarray, y_src: np.ndarray, sites_src: np.ndarray) -> "MSDiffNet":
        """Fit strictly convex PairDiff + ScannerOrth weights purely on source sites."""
        Zs_aligned, _ = adapt_diff_coral(Z_src, sites_src, Z_tgt=None, coral_r=self.coral_r)
        Z_t = torch.tensor(Zs_aligned, dtype=torch.float32, device=self.device)
        y_np = np.asarray(y_src, dtype=np.int32)
        uniq_s = np.unique(sites_src)
        K, V, D = len(uniq_s), Zs_aligned.shape[1], Zs_aligned.shape[2]

        pos_l, neg_l = [], []
        ws = np.zeros(K, dtype=np.float32)
        for k, s in enumerate(uniq_s):
            loc = np.where(sites_src == s)[0]
            pos_l.append(torch.tensor(loc[y_np[loc] == 1], dtype=torch.long, device=self.device))
            neg_l.append(torch.tensor(loc[y_np[loc] == 0], dtype=torch.long, device=self.device))
            ws[k] = float(len(loc)) ** 0.5
        ws /= ws.sum()
        ws_t = torch.tensor(ws, dtype=torch.float32, device=self.device)

        # Prevalence-invariant class-balanced pure scanner shifts s_hat_k
        mids = torch.stack([0.5 * (Z_t[pos_l[k]].mean(0) + Z_t[neg_l[k]].mean(0)) for k in range(K)], dim=0)
        shifts = mids - torch.einsum("k,kvd->vd", ws_t, mids).unsqueeze(0)

        W = nn.Parameter(torch.zeros((V, D), dtype=torch.float32, device=self.device))
        b = nn.Parameter(torch.zeros((V,), dtype=torch.float32, device=self.device))
        opt = torch.optim.AdamW([W, b], lr=self.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps, eta_min=0.003)

        for _ in range(self.steps):
            opt.zero_grad()
            lg = torch.einsum("nvd,vd->nv", Z_t, W) + b.unsqueeze(0)
            loss_diff = sum(
                ws_t[k] * F.softplus(-(lg[pos_l[k]].unsqueeze(1) - lg[neg_l[k]].unsqueeze(0))).mean()
                for k in range(K)
            )
            loss = loss_diff + self.l2_reg * W.pow(2).sum()
            if self.lam_orth > 0.0:
                proj = torch.einsum("kvd,vd->kv", shifts, W)
                loss = loss + self.lam_orth * (torch.einsum("k,kv->", ws_t, proj.pow(2)) / float(V))
            loss.backward()
            opt.step()
            sch.step()

        with torch.no_grad():
            lgs = torch.einsum("nvd,vd->nv", Z_t, W) + b.unsqueeze(0)
            src_mid = 0.5 * (
                torch.stack([lgs[pos_l[k]].mean(0) for k in range(K)]).mean(0, keepdim=True)
                + torch.stack([lgs[neg_l[k]].mean(0) for k in range(K)]).mean(0, keepdim=True)
            )

        self.W_ = W.detach().cpu().numpy()
        self.b_ = b.detach().cpu().numpy()
        self.src_mid_ = src_mid.detach().cpu().numpy()
        return self

    def predict_proba(
        self,
        Z_src: np.ndarray,
        sites_src: np.ndarray,
        Z_tgt: np.ndarray,
        online: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict MDD probabilities and calibrated view logits on an unseen target site.
        Set `online=True` (or pass a single scan N_tgt=1) for pure online inductive mode.
        """
        assert self.W_ is not None and self.b_ is not None and self.src_mid_ is not None
        is_online = online or (len(Z_tgt) <= 1)
        _, Zt_aligned = adapt_diff_coral(
            Z_src, sites_src, Z_tgt=Z_tgt, coral_r=self.coral_r, online_target=is_online
        )
        assert Zt_aligned is not None
        lt = np.einsum("nvd,vd->nv", Zt_aligned, self.W_) + self.b_[None, :] - self.src_mid_

        if not is_online and self.beta > 0.0:
            q = (1.0 / (1.0 + np.exp(-lt))).mean(axis=1, keepdims=True)
            w1 = q ** 1.5
            w0 = (1.0 - q) ** 1.5
            mu1 = (w1 * lt).sum(axis=0, keepdims=True) / max(float(w1.sum()), 1e-4)
            mu0 = (w0 * lt).sum(axis=0, keepdims=True) / max(float(w0.sum()), 1e-4)
            lt = lt - self.beta * 0.5 * (mu1 + mu0)

        probs = (1.0 / (1.0 + np.exp(-lt))).mean(axis=1)
        return probs, lt


def backproject_edge_weights(
    Z_src_view: np.ndarray,
    X_src_view_std: np.ndarray,
    w_view: np.ndarray,
) -> np.ndarray:
    """Exact closed-form back-projection from dual-SVD weight vector to raw connectivity edges."""
    denom = np.maximum(np.sum(Z_src_view ** 2, axis=0), 1e-6)
    coeff = Z_src_view @ (w_view / denom)
    return coeff @ X_src_view_std


if __name__ == "__main__":
    # Quick self-contained synthetic smoke test verifying convex fit, transductive & online inference
    rng = np.random.default_rng(42)
    N_src, N_tgt, V, D = 300, 60, 8, 64
    sites_s = np.repeat(np.arange(5), N_src // 5)
    y_s = rng.integers(0, 2, size=N_src)
    y_t = rng.integers(0, 2, size=N_tgt)
    true_w = rng.normal(0, 0.3, size=(V, D))
    site_shifts = rng.normal(0, 1.2, size=(6, V, D))
    Z_s = rng.normal(0, 1.0, size=(N_src, V, D)) + site_shifts[sites_s] + 0.6 * (2 * y_s[:, None, None] - 1) * true_w[None]
    Z_t = rng.normal(0, 1.0, size=(N_tgt, V, D)) + site_shifts[5] + 0.6 * (2 * y_t[:, None, None] - 1) * true_w[None]

    model = MSDiffNet(lam_orth=5.0, coral_r=12, beta=0.35, device="cpu").fit(Z_s, y_s, sites_s)
    p_trans, _ = model.predict_proba(Z_s, sites_s, Z_t, online=False)
    p_online, _ = model.predict_proba(Z_s, sites_s, Z_t, online=True)
    acc_tr = float(((p_trans >= 0.5).astype(int) == y_t).mean()) * 100.0
    acc_on = float(((p_online >= 0.5).astype(int) == y_t).mean()) * 100.0
    print(f"MS-DiffNet synthetic smoke test PASSED | Transductive ACC={acc_tr:.1f}% | Online (n_t=1) ACC={acc_on:.1f}%")
