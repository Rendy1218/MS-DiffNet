import os, time, math, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score
from scipy.stats import wilcoxon, norm

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
NESTED_DIR = os.path.join(CACHE_DIR, "nested_639_oof")
INNER_DIR = os.path.join(CACHE_DIR, "inner120_svd_ev7")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [3109, 7121, 12203, 19009, 25117, 33613, 41719, 46021, 59009, 65063]
D_FULL = 1024
D_IN = 8 * D_FULL  # 8192 unified dual-geometry multi-atlas connectome features
D_H1 = 128
D_REP = 64
EPOCHS = 60
EVAL_EPOCHS = [10, 20, 30, 40, 50, 60]

pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
N = len(y)
svd_pack = np.load(os.path.join(CACHE_DIR, f"outer16_exact_svd{D_FULL}.npz"))

OUTER = {}
for h in UNIQUE_SITES:
    d = np.load(os.path.join(NESTED_DIR, f"outer_S{h:02d}.npz"))
    Z_s = svd_pack[f"Z_src_S{h:02d}"].copy().astype(np.float32)
    Z_t = svd_pack[f"Z_tgt_S{h:02d}"].copy().astype(np.float32)
    for v in range(8):
        rms_v = float(np.sqrt(np.mean(Z_s[:, v, :] ** 2)) + 1e-8)
        Z_s[:, v, :] /= rms_v
        Z_t[:, v, :] /= rms_v
    OUTER[h] = {
        "tgt_idx": d["tgt_idx"],
        "X_src": torch.tensor(Z_s.reshape(len(Z_s), -1), dtype=torch.float32, device=DEVICE),
        "X_tgt": torch.tensor(Z_t.reshape(len(Z_t), -1), dtype=torch.float32, device=DEVICE),
        "y_src": torch.tensor(d["y_src"], dtype=torch.float32, device=DEVICE),
        "y_tgt": d["y_tgt"].astype(np.int32),
        "sites_src": d["sites_src"].astype(np.int32),
    }


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grl(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


def fast_rbf_mmd(x, y_t):
    xx = torch.cdist(x, x).pow(2)
    yy = torch.cdist(y_t, y_t).pow(2)
    xy = torch.cdist(x, y_t).pow(2)
    # Use mean squared distance (zero CPU-GPU sync, smooth & fast!)
    scale = xy.mean().detach().clamp(min=1e-4)
    k_xx = (torch.exp(-xx / (0.5 * scale)) + torch.exp(-xx / scale) + torch.exp(-xx / (2.0 * scale))) / 3.0
    k_yy = (torch.exp(-yy / (0.5 * scale)) + torch.exp(-yy / scale) + torch.exp(-yy / (2.0 * scale))) / 3.0
    k_xy = (torch.exp(-xy / (0.5 * scale)) + torch.exp(-xy / scale) + torch.exp(-xy / (2.0 * scale))) / 3.0
    return k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()


def fast_jmmd(hs, ps, ht, pt):
    xx = torch.cdist(hs, hs).pow(2)
    yy = torch.cdist(ht, ht).pow(2)
    xy = torch.cdist(hs, ht).pow(2)
    scale = xy.mean().detach().clamp(min=1e-4)
    kh_xx = (torch.exp(-xx / (0.5 * scale)) + torch.exp(-xx / scale) + torch.exp(-xx / (2.0 * scale))) / 3.0
    kh_yy = (torch.exp(-yy / (0.5 * scale)) + torch.exp(-yy / scale) + torch.exp(-yy / (2.0 * scale))) / 3.0
    kh_xy = (torch.exp(-xy / (0.5 * scale)) + torch.exp(-xy / scale) + torch.exp(-xy / (2.0 * scale))) / 3.0
    ps2 = torch.stack([ps, 1.0 - ps], dim=1)
    pt2 = torch.stack([pt, 1.0 - pt], dim=1)
    kp_xx = torch.exp(-torch.cdist(ps2, ps2).pow(2) / 0.5)
    kp_yy = torch.exp(-torch.cdist(pt2, pt2).pow(2) / 0.5)
    kp_xy = torch.exp(-torch.cdist(ps2, pt2).pow(2) / 0.5)
    return (kh_xx * kp_xx).mean() + (kh_yy * kp_yy).mean() - 2.0 * (kh_xy * kp_xy).mean()


def coral_loss(hs, ht):
    ns, d = hs.shape
    nt = ht.shape[0]
    hs_c = hs - hs.mean(dim=0, keepdim=True)
    ht_c = ht - ht.mean(dim=0, keepdim=True)
    cs = (hs_c.T @ hs_c) / max(ns - 1, 1)
    ct = (ht_c.T @ ht_c) / max(nt - 1, 1)
    return (cs - ct).pow(2).sum() / (4.0 * d * d)


class StandardSharedEncoder(nn.Module):
    """
    Faithful standard single-path shared encoder (8192 -> 128 -> 64 -> 1) used across all canonical DG/UDA papers.
    No artificial 8-view linear bypass shortcut!
    """
    def __init__(self, dual_head=False):
        super().__init__()
        self.fc1 = nn.Linear(D_IN, D_H1)
        self.ln1 = nn.LayerNorm(D_H1)
        self.drop1 = nn.Dropout(0.40)
        self.fc2 = nn.Linear(D_H1, D_REP)
        self.ln2 = nn.LayerNorm(D_REP)
        self.drop2 = nn.Dropout(0.30)
        self.clf1 = nn.Linear(D_REP, 1)
        self.dual_head = dual_head
        if dual_head:
            self.clf2 = nn.Linear(D_REP, 1)

    def encode(self, x):
        h1 = self.drop1(F.relu(self.ln1(self.fc1(x))))
        h2 = self.drop2(F.relu(self.ln2(self.fc2(h1))))
        return h2

    def forward(self, x):
        h = self.encode(x)
        lg1 = self.clf1(h).squeeze(-1)
        if self.dual_head:
            lg2 = self.clf2(h).squeeze(-1)
            return h, lg1, lg2
        return h, lg1


def train_std_comparator(method, X_s, y_s, s_s, X_t, lam=0.1, seed=3109):
    torch.manual_seed(seed)
    np.random.seed(seed)
    uniq_s = sorted(np.unique(s_s).tolist())
    K = len(uniq_s)
    s2k = {s: k for k, s in enumerate(uniq_s)}
    dom_s = torch.tensor([s2k[s] for s in s_s], dtype=torch.long, device=DEVICE)
    N_s = len(s_s)
    M_site = torch.zeros(K, N_s, device=DEVICE)
    M_site[dom_s, torch.arange(N_s, device=DEVICE)] = 1.0
    cnt_k = M_site.sum(dim=1, keepdim=True).clamp(min=1.0)
    W_site = M_site / cnt_k  # (K, N_s)

    # Unsupervised Empirical-Bayes location-scale harmonization (ComBat_Unsup)
    if method == "ComBat_Unsup":
        X_s = X_s.clone(); X_t = X_t.clone()
        g_mu = X_s.mean(dim=0, keepdim=True)
        g_sd = X_s.std(dim=0, keepdim=True).clamp(min=1e-4)
        mu_k = W_site @ X_s
        var_k = (W_site @ X_s.pow(2) - mu_k.pow(2)).clamp(min=1e-6)
        sd_k = torch.sqrt(var_k)
        w_eb = (cnt_k / (cnt_k + 25.0))  # (K, 1)
        X_s = (X_s - w_eb[dom_s] * (mu_k[dom_s] - g_mu)) * ((1.0 - w_eb[dom_s]) + w_eb[dom_s] * (g_sd / sd_k[dom_s]))
        nt = float(len(X_t))
        wt = nt / (nt + 25.0)
        mu_t = X_t.mean(dim=0, keepdim=True)
        sd_t = X_t.std(dim=0, keepdim=True).clamp(min=1e-4)
        X_t = (X_t - wt * (mu_t - g_mu)) * ((1.0 - wt) + wt * (g_sd / sd_t))

    model = StandardSharedEncoder(dual_head=(method == "MCD")).to(DEVICE)
    extra_params = []
    disc = None

    if method == "DANN":
        disc = nn.Sequential(nn.Linear(D_REP, 32), nn.ReLU(), nn.Linear(32, 1)).to(DEVICE)
        extra_params = list(disc.parameters())
    elif method == "CDAN":
        disc = nn.Sequential(nn.Linear(D_REP * 2, 32), nn.ReLU(), nn.Linear(32, 1)).to(DEVICE)
        extra_params = list(disc.parameters())
    elif method == "M2DC":
        disc = nn.Sequential(nn.Linear(D_REP, 32), nn.ReLU(), nn.Linear(32, K)).to(DEVICE)
        extra_params = list(disc.parameters())
    elif method == "Soft-MDAN":
        D_W1 = nn.Parameter(torch.randn(K, D_REP, 24, device=DEVICE) * 0.08)
        D_b1 = nn.Parameter(torch.zeros(K, 24, device=DEVICE))
        D_W2 = nn.Parameter(torch.randn(K, 24, device=DEVICE) * 0.10)
        D_b2 = nn.Parameter(torch.zeros(K, device=DEVICE))
        extra_params = [D_W1, D_b1, D_W2, D_b2]
    elif method == "MFSAN":
        B_W1 = nn.Parameter(torch.randn(5, D_REP, 32, device=DEVICE) * 0.08)
        B_b1 = nn.Parameter(torch.zeros(5, 32, device=DEVICE))
        B_W2 = nn.Parameter(torch.randn(5, 32, device=DEVICE) * 0.10)
        B_b2 = nn.Parameter(torch.zeros(5, device=DEVICE))
        extra_params = [B_W1, B_b1, B_W2, B_b2]
        branch_id = dom_s % 5
        branch_locs = [torch.where(branch_id == b_i)[0] for b_i in range(5)]
    elif method == "UFA-Net":
        # View-level frequency/feature gating before shared encoder + target moment/entropy alignment
        view_gate = nn.Parameter(torch.zeros(8, device=DEVICE))
        extra_params = [view_gate]

    if method == "MCD":
        enc_params = [p for n, p in model.named_parameters() if not n.startswith("clf")]
        clf_params = list(model.clf1.parameters()) + list(model.clf2.parameters())
        opt_f = torch.optim.AdamW(enc_params, lr=3e-3, weight_decay=2e-2)
        opt_c = torch.optim.AdamW(clf_params, lr=3e-3, weight_decay=1e-2)
    else:
        opt = torch.optim.AdamW(list(model.parameters()) + extra_params, lr=3e-3, weight_decay=2e-2)

    q_dro = torch.full((K,), 1.0 / K, device=DEVICE)
    out_probs = {}

    for ep in range(1, EPOCHS + 1):
        model.train()
        if disc is not None:
            disc.train()
        prog = ep / float(EPOCHS)
        grl_lam = 2.0 / (1.0 + math.exp(-5.0 * prog)) - 1.0

        if method == "MCD":
            # Step A: supervised source
            opt_f.zero_grad(); opt_c.zero_grad()
            _, lg1, lg2 = model(X_s)
            (0.5 * (F.binary_cross_entropy_with_logits(lg1, y_s) + F.binary_cross_entropy_with_logits(lg2, y_s))).backward()
            opt_f.step(); opt_c.step()
            # Step B: max discrepancy updating C1, C2
            opt_c.zero_grad()
            _, lg1, lg2 = model(X_s)
            _, t1, t2 = model(X_t)
            l_b = 0.5 * (F.binary_cross_entropy_with_logits(lg1, y_s) + F.binary_cross_entropy_with_logits(lg2, y_s)) - lam * torch.abs(torch.sigmoid(t1) - torch.sigmoid(t2)).mean()
            l_b.backward(); opt_c.step()
            # Step C: min discrepancy updating F
            opt_f.zero_grad()
            _, t1, t2 = model(X_t)
            (lam * torch.abs(torch.sigmoid(t1) - torch.sigmoid(t2)).mean()).backward()
            opt_f.step()

        elif method == "MLDG":
            perm_k = np.random.permutation(K)
            m_tr = torch.isin(dom_s, torch.tensor(perm_k[:12], device=DEVICE))
            m_te = ~m_tr
            opt.zero_grad()
            _, lg_tr = model(X_s[m_tr])
            loss_mtr = F.binary_cross_entropy_with_logits(lg_tr, y_s[m_tr])
            grads = torch.autograd.grad(loss_mtr, list(model.parameters()), create_graph=False)
            saved = [p.data.clone() for p in model.parameters()]
            with torch.no_grad():
                for p, g in zip(model.parameters(), grads):
                    p.data.sub_(0.005 * g)
            _, lg_te = model(X_s[m_te])
            loss_mte = F.binary_cross_entropy_with_logits(lg_te, y_s[m_te])
            grads_te = torch.autograd.grad(loss_mte, list(model.parameters()), create_graph=False)
            with torch.no_grad():
                for p, s_old, g1, g2 in zip(model.parameters(), saved, grads, grads_te):
                    p.data.copy_(s_old)
                    p.grad = g1 + lam * g2
            opt.step()

        else:
            opt.zero_grad()
            if method == "UFA-Net":
                vg = (F.softmax(view_gate, dim=0) * 8.0).repeat_interleave(D_FULL)
                hs, lg_s = model(X_s * vg.unsqueeze(0))
                ht, lg_t = model(X_t * vg.unsqueeze(0))
                l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                l_mom = (hs.mean(0) - ht.mean(0)).pow(2).mean() + (hs.var(0, unbiased=False) - ht.var(0, unbiased=False)).pow(2).mean()
                pt = torch.sigmoid(lg_t).clamp(1e-5, 1.0 - 1e-5)
                l_ent = -(pt * torch.log(pt) + (1.0 - pt) * torch.log(1.0 - pt)).mean()
                loss = l_sup + lam * (l_mom + 0.2 * l_ent)
            else:
                hs, lg_s = model(X_s)
                if method in ("Shared_ERM", "ComBat_Unsup"):
                    loss = F.binary_cross_entropy_with_logits(lg_s, y_s)
                elif method == "GroupDRO":
                    per_s = F.binary_cross_entropy_with_logits(lg_s, y_s, reduction="none")
                    lt = W_site @ per_s  # (K,)
                    with torch.no_grad():
                        q_dro = q_dro * torch.exp(lam * lt.detach())
                        q_dro = q_dro / q_dro.sum()
                    loss = (q_dro * lt).sum()
                elif method == "V-REx":
                    per_s = F.binary_cross_entropy_with_logits(lg_s, y_s, reduction="none")
                    lt = W_site @ per_s
                    loss = lt.mean() + lam * lt.var(unbiased=False)
                elif method == "M2DC":
                    l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                    l_adv = F.cross_entropy(disc(grl(hs, grl_lam)), dom_s)
                    loss = l_sup + lam * l_adv
                elif method == "DANN":
                    ht, _ = model(X_t)
                    l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                    ds = disc(grl(hs, grl_lam)).squeeze(-1)
                    dt = disc(grl(ht, grl_lam)).squeeze(-1)
                    l_adv = 0.5 * (F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds)) + F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt)))
                    loss = l_sup + lam * l_adv
                elif method == "CDAN":
                    ht, lg_t = model(X_t)
                    l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                    ps = torch.sigmoid(lg_s).detach().unsqueeze(1)
                    pt = torch.sigmoid(lg_t).detach().unsqueeze(1)
                    ds = disc(grl(torch.cat([hs * ps, hs * (1.0 - ps)], dim=1), grl_lam)).squeeze(-1)
                    dt = disc(grl(torch.cat([ht * pt, ht * (1.0 - pt)], dim=1), grl_lam)).squeeze(-1)
                    l_adv = 0.5 * (F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds)) + F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt)))
                    loss = l_sup + lam * l_adv
                elif method == "Deep_CORAL":
                    ht, _ = model(X_t)
                    loss = F.binary_cross_entropy_with_logits(lg_s, y_s) + lam * coral_loss(hs, ht)
                elif method == "DAN":
                    ht, _ = model(X_t)
                    sub = torch.randperm(len(hs), device=DEVICE)[:128]
                    loss = F.binary_cross_entropy_with_logits(lg_s, y_s) + lam * fast_rbf_mmd(hs[sub], ht)
                elif method == "JAN":
                    ht, lg_t = model(X_t)
                    sub = torch.randperm(len(hs), device=DEVICE)[:128]
                    loss = F.binary_cross_entropy_with_logits(lg_s, y_s) + lam * fast_jmmd(hs[sub], torch.sigmoid(lg_s[sub]), ht, torch.sigmoid(lg_t))
                elif method == "Soft-MDAN":
                    ht, _ = model(X_t)
                    l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                    hs_g = grl(hs, grl_lam); ht_g = grl(ht, grl_lam)
                    h1_s = F.relu(torch.einsum("nd,ndh->nh", hs_g, D_W1[dom_s]) + D_b1[dom_s])
                    ds = (h1_s * D_W2[dom_s]).sum(dim=1) + D_b2[dom_s]
                    l_ds_k = W_site @ F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds), reduction="none")
                    h1_t = F.relu(torch.einsum("nd,kdh->nkh", ht_g, D_W1) + D_b1.unsqueeze(0))
                    dt = torch.einsum("nkh,kh->nk", h1_t, D_W2) + D_b2.unsqueeze(0)
                    l_dt_k = F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt), reduction="none").mean(dim=0)
                    adv_k = 0.5 * (l_ds_k + l_dt_k)
                    l_mdan = torch.logsumexp(5.0 * adv_k, dim=0) / 5.0 - math.log(K) / 5.0
                    loss = l_sup + lam * l_mdan
                elif method == "M3SDA":
                    ht, _ = model(X_t)
                    l_sup = F.binary_cross_entropy_with_logits(lg_s, y_s)
                    mu_k = W_site @ hs
                    var_k = (W_site @ hs.pow(2) - mu_k.pow(2)).clamp(min=0.0)
                    mu_t = ht.mean(0, keepdim=True); var_t = ht.var(0, unbiased=False, keepdim=True)
                    l_st = (mu_k - mu_t).pow(2).mean() + (var_k - var_t).pow(2).mean()
                    l_ss = mu_k.var(0, unbiased=False).mean() + var_k.var(0, unbiased=False).mean()
                    loss = l_sup + lam * (l_st + 0.5 * l_ss)
                elif method == "MFSAN":
                    ht, _ = model(X_t)
                    hb_s = F.relu(torch.einsum("nd,ndh->nh", hs, B_W1[branch_id]) + B_b1[branch_id])
                    lg_bs = (hb_s * B_W2[branch_id]).sum(dim=1) + B_b2[branch_id]
                    l_sup = F.binary_cross_entropy_with_logits(lg_bs, y_s)
                    hb_t = F.relu(torch.einsum("nd,bdh->nbh", ht, B_W1) + B_b1.unsqueeze(0))
                    lg_bt = torch.einsum("nbh,bh->nb", hb_t, B_W2) + B_b2.unsqueeze(0)
                    pt_b = torch.sigmoid(lg_bt)
                    l_disc = (pt_b - pt_b.mean(dim=1, keepdim=True)).abs().mean()
                    # Fast 1st+2nd moment + RBF MMD on subsampled 48 per branch
                    sub_t = torch.randperm(len(ht), device=DEVICE)[:min(48, len(ht))]
                    l_mmd = 0.0
                    for b_i in range(5):
                        loc = branch_locs[b_i]
                        sub_s = loc[torch.randperm(len(loc), device=DEVICE)[:min(48, len(loc))]]
                        l_mmd = l_mmd + fast_rbf_mmd(hb_s[sub_s], hb_t[sub_t, b_i]) / 5.0
                    loss = l_sup + lam * (l_mmd + l_disc)

            loss.backward()
            opt.step()

        if ep in EVAL_EPOCHS:
            model.eval()
            with torch.no_grad():
                if method == "MCD":
                    _, t1, t2 = model(X_t)
                    p = 0.5 * (torch.sigmoid(t1) + torch.sigmoid(t2))
                elif method == "MFSAN":
                    ht_e, _ = model(X_t)
                    hbt = F.relu(torch.einsum("nd,bdh->nbh", ht_e, B_W1) + B_b1.unsqueeze(0))
                    lbt = torch.einsum("nbh,bh->nb", hbt, B_W2) + B_b2.unsqueeze(0)
                    p = torch.sigmoid(lbt).mean(dim=1)
                elif method == "UFA-Net":
                    vg = (F.softmax(view_gate, dim=0) * 8.0).repeat_interleave(D_FULL)
                    _, lt = model(X_t * vg.unsqueeze(0))
                    p = torch.sigmoid(lt)
                else:
                    _, lt = model(X_t)
                    p = torch.sigmoid(lt)
                out_probs[ep] = p.cpu().numpy()
    return out_probs


COMPARATORS = [
    ("Shared_ERM",   [0.0]),
    ("MLDG",         [0.2, 0.5]),
    ("GroupDRO",     [0.05, 0.2]),
    ("V-REx",        [0.5, 2.0]),
    ("M2DC",         [0.05, 0.2]),
    ("ComBat_Unsup", [0.0]),
    ("DANN",         [0.05, 0.2]),
    ("CDAN",         [0.05, 0.2]),
    ("Deep_CORAL",   [0.2, 1.0]),
    ("DAN",          [0.05, 0.2]),
    ("JAN",          [0.05, 0.2]),
    ("MCD",          [0.05, 0.2]),
    ("MFSAN",        [0.05, 0.2]),
    ("Soft-MDAN",    [0.05, 0.2]),
    ("M3SDA",        [0.05, 0.2]),
    ("UFA-Net",      [0.05, 0.2]),
]
NO_TGT = {"Shared_ERM", "MLDG", "GroupDRO", "V-REx", "M2DC"}

print("=== Preloading 120 inner pairs into RAM ===")
INNER_CACHE = {}
for i, a in enumerate(UNIQUE_SITES):
    for j in range(i + 1, len(UNIQUE_SITES)):
        b = UNIQUE_SITES[j]
        pf = np.load(os.path.join(INNER_DIR, f"pair_S{a:02d}_S{b:02d}.npz"))
        INNER_CACHE[(a, b)] = {
            "X_src": pf["Z_src"].reshape(len(pf["y_src"]), -1).astype(np.float16),
            "y_src": pf["y_src"].astype(np.float32),
            "sites_src": pf["sites_src"].astype(np.int32),
            "X_a": pf["Z_tgt_a"].reshape(len(pf["y_tgt_a"]), -1).astype(np.float16),
            "y_a": pf["y_tgt_a"].astype(np.int32),
            "X_b": pf["Z_tgt_b"].reshape(len(pf["y_tgt_b"]), -1).astype(np.float16),
            "y_b": pf["y_tgt_b"].astype(np.int32),
        }
print(f"Preloaded 120 inner pairs in {time.time()-t0:.1f}s\n")

all_formal, all_oracle, all_sel = {}, {}, {}

print("Method           | Formal Mac ACC /  AUC  /  BA          | Formal Pool ACC /  AUC  /  BA         | Oracle MacAUC / PoolAUC | Time")
print("-" * 134)

for method, lam_grid in COMPARATORS:
    tm0 = time.time()
    inner_aucs = {(lam, ep): {} for lam in lam_grid for ep in EVAL_EPOCHS}
    for lam in lam_grid:
        for (a, b), pf in INNER_CACHE.items():
            Xs_t = torch.tensor(pf["X_src"].astype(np.float32), device=DEVICE)
            ys_t = torch.tensor(pf["y_src"], device=DEVICE)
            ss = pf["sites_src"]
            Xa_t = torch.tensor(pf["X_a"].astype(np.float32), device=DEVICE)
            Xb_t = torch.tensor(pf["X_b"].astype(np.float32), device=DEVICE)
            if method in NO_TGT:
                Xab = torch.cat([Xa_t, Xb_t], dim=0); na = len(Xa_t)
                rab = train_std_comparator(method, Xs_t, ys_t, ss, Xab, lam=lam, seed=3109)
                for ep in EVAL_EPOCHS:
                    inner_aucs[(lam, ep)][(b, a)] = roc_auc_score(pf["y_a"], rab[ep][:na])
                    inner_aucs[(lam, ep)][(a, b)] = roc_auc_score(pf["y_b"], rab[ep][na:])
            else:
                ra = train_std_comparator(method, Xs_t, ys_t, ss, Xa_t, lam=lam, seed=3109)
                rb = train_std_comparator(method, Xs_t, ys_t, ss, Xb_t, lam=lam, seed=3109)
                for ep in EVAL_EPOCHS:
                    inner_aucs[(lam, ep)][(b, a)] = roc_auc_score(pf["y_a"], ra[ep])
                    inner_aucs[(lam, ep)][(a, b)] = roc_auc_score(pf["y_b"], rb[ep])

    sel_h = {}
    for h in UNIQUE_SITES:
        best_val, best_cfg = -1.0, None
        for ep in EVAL_EPOCHS:
            for lam in lam_grid:
                m_auc = float(np.mean([inner_aucs[(lam, ep)][(h, v)] for v in UNIQUE_SITES if v != h]))
                if m_auc > best_val + 1e-9:
                    best_val = m_auc; best_cfg = (lam, ep)
        sel_h[h] = best_cfg
    all_sel[method] = {f"S{h:02d}": [sel_h[h][0], sel_h[h][1]] for h in UNIQUE_SITES}

    formal_mat = np.zeros((len(SEEDS), N), dtype=np.float64)
    oracle_mat = np.zeros((len(SEEDS), N), dtype=np.float64)
    for si, sd in enumerate(SEEDS):
        for h in UNIQUE_SITES:
            d = OUTER[h]
            lam_star, ep_star = sel_h[h]
            rh = train_std_comparator(method, d["X_src"], d["y_src"], d["sites_src"], d["X_tgt"], lam=lam_star, seed=sd)
            formal_mat[si, d["tgt_idx"]] = rh[ep_star]
            best_eo = max(EVAL_EPOCHS, key=lambda e: roc_auc_score(d["y_tgt"], rh[e]))
            oracle_mat[si, d["tgt_idx"]] = rh[best_eo]

    all_formal[method] = formal_mat
    all_oracle[method] = oracle_mat

    def s10(mat):
        ma, mu, mb, pa, pu, pb = [], [], [], [], [], []
        for si in range(len(SEEDS)):
            pr = mat[si]; yp = (pr >= 0.5).astype(int)
            pa.append(accuracy_score(y, yp) * 100); pu.append(roc_auc_score(y, pr) * 100); pb.append(balanced_accuracy_score(y, yp) * 100)
            sa, sau, sba = [], [], []
            for h in UNIQUE_SITES:
                m = (sites == h)
                sa.append(accuracy_score(y[m], yp[m]) * 100); sau.append(roc_auc_score(y[m], pr[m]) * 100); sba.append(balanced_accuracy_score(y[m], yp[m]) * 100)
            ma.append(np.mean(sa)); mu.append(np.mean(sau)); mb.append(np.mean(sba))
        return [(np.mean(x), np.std(x, ddof=1)) for x in (ma, mu, mb, pa, pu, pb)]

    sf = s10(formal_mat); so = s10(oracle_mat)
    print(f"{method:16s} | {sf[0][0]:5.2f}±{sf[0][1]:4.2f} / {sf[1][0]:5.2f}±{sf[1][1]:4.2f} / {sf[2][0]:5.2f}±{sf[2][1]:4.2f} | {sf[3][0]:5.2f}±{sf[3][1]:4.2f} / {sf[4][0]:5.2f}±{sf[4][1]:4.2f} / {sf[5][0]:5.2f}±{sf[5][1]:4.2f} | {so[1][0]:5.2f}±{so[1][1]:4.2f} / {so[4][0]:5.2f}±{so[4][1]:4.2f} | {time.time()-tm0:5.1f}s")

    np.savez(
        os.path.join(OUT_DIR, "std_comparators_10seeds_nested.npz"),
        **{f"formal_{k}": v for k, v in all_formal.items()},
        **{f"oracle_{k}": v for k, v in all_oracle.items()},
        seeds=np.array(SEEDS), sites=sites, y=y,
    )
    with open(os.path.join(OUT_DIR, "std_comparators_nested_selection.json"), "w") as f:
        json.dump(all_sel, f, indent=2)


# === FULL 18-METHOD SCOREBOARD + EXACT STATISTICAL TESTS vs MS-DiffNet ===
msd = np.load(os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"))
p_gmve = msd["gmve"]
p_msd_comp = msd["nested_comp"]
p_msd_mac = msd["nested_mac"]

def delong_pvalue(y_true, p1, p2):
    y_true = np.asarray(y_true, dtype=int)
    pos = (y_true == 1); neg = (y_true == 0)
    m, n = pos.sum(), neg.sum()
    def pl(s):
        sp = s[pos][:, None]; sn = s[neg][None, :]
        cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        return cmp.mean(), cmp.mean(axis=1), cmp.mean(axis=0)
    a1, v10_1, v01_1 = pl(p1); a2, v10_2, v01_2 = pl(p2)
    S = np.cov(v10_1, v10_2) / m + np.cov(v01_1, v01_2) / n
    vd = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if vd <= 1e-12: return (a1 - a2) * 100, 1.0
    return (a1 - a2) * 100, 2.0 * (1.0 - norm.cdf(abs((a1 - a2) / math.sqrt(vd))))

def site_metrics_mean(arr):
    mat = arr[None, :] if arr.ndim == 1 else arr
    s_acc, s_auc, s_ba = np.zeros(16), np.zeros(16), np.zeros(16)
    ma, mu, mb, pa, pu, pb = [], [], [], [], [], []
    for si in range(len(mat)):
        pr = mat[si]; yp = (pr >= 0.5).astype(int)
        pa.append(accuracy_score(y, yp) * 100); pu.append(roc_auc_score(y, pr) * 100); pb.append(balanced_accuracy_score(y, yp) * 100)
        sa, sau, sba = [], [], []
        for hi, h in enumerate(UNIQUE_SITES):
            m = (sites == h)
            a = accuracy_score(y[m], yp[m]) * 100; u = roc_auc_score(y[m], pr[m]) * 100; b = balanced_accuracy_score(y[m], yp[m]) * 100
            sa.append(a); sau.append(u); sba.append(b)
            s_acc[hi] += a / len(mat); s_auc[hi] += u / len(mat); s_ba[hi] += b / len(mat)
        ma.append(np.mean(sa)); mu.append(np.mean(sau)); mb.append(np.mean(sba))
    sm = {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
          for k, v in [("m_acc", ma), ("m_auc", mu), ("m_ba", mb), ("p_acc", pa), ("p_auc", pu), ("p_ba", pb)]}
    return sm, s_acc, s_auc, s_ba, mat.mean(axis=0)

msd_sum, msd_sa, msd_sau, msd_sba, _ = site_metrics_mean(p_msd_comp)

print("\n" + "=" * 158)
print("COMPLETE STANDARD-BACKBONE UNIFIED-INPUT 18-METHOD FORMAL NESTED LOSO BENCHMARK (16 SITES, N=1,563, 10 SEEDS)")
print("=" * 158)
print(f"{'Method':18s} | {'Mac ACC':>11s} {'Mac AUC':>11s} {'Mac BA':>11s} | {'Pool ACC':>11s} {'Pool AUC':>11s} {'Pool BA':>11s} | {'DeLong PoolAUC':>17s} | {'Wilcox AUC(p)':>14s} | {'Wilcox BA(p)':>13s}")
print("-" * 158)

ORDER = [
    ("Fixed GMVE", p_gmve),
    ("Shared_ERM", all_formal["Shared_ERM"]),
    ("MLDG", all_formal["MLDG"]),
    ("GroupDRO", all_formal["GroupDRO"]),
    ("V-REx", all_formal["V-REx"]),
    ("M2DC", all_formal["M2DC"]),
    ("ComBat_Unsup", all_formal["ComBat_Unsup"]),
    ("DANN", all_formal["DANN"]),
    ("CDAN", all_formal["CDAN"]),
    ("Deep_CORAL", all_formal["Deep_CORAL"]),
    ("DAN", all_formal["DAN"]),
    ("JAN", all_formal["JAN"]),
    ("MCD", all_formal["MCD"]),
    ("MFSAN", all_formal["MFSAN"]),
    ("Soft-MDAN", all_formal["Soft-MDAN"]),
    ("M3SDA", all_formal["M3SDA"]),
    ("UFA-Net", all_formal["UFA-Net"]),
    ("MS-DiffNet (Mac)", p_msd_mac),
    ("MS-DiffNet (Full)", p_msd_comp),
]

def fmt(t):
    return f"{t[0]:5.2f}" if t[1] == 0.0 else f"{t[0]:5.2f}±{t[1]:4.2f}"

for name, arr in ORDER:
    sm, sa, sau, sba, pmean = site_metrics_mean(arr)
    if name.startswith("MS-DiffNet"):
        dl_s, wu_s, wb_s = "       ---       ", "      ---     ", "     ---     "
    else:
        da, pd = delong_pvalue(y, p_msd_comp, pmean)
        diff_u = msd_sau - sau
        diff_b = msd_sba - sba
        _, pu_w = wilcoxon(diff_u, alternative="two-sided", method="exact")
        _, pb_w = wilcoxon(diff_b, alternative="two-sided", method="exact")
        dl_s = f"{da:+5.2f}% (p={pd:.4f})"
        wu_s = f"{diff_u.mean():+5.2f}%({pu_w:.4f})"
        wb_s = f"{diff_b.mean():+5.2f}%({pb_w:.4f})"
    print(f"{name:18s} | {fmt(sm['m_acc']):>11s} {fmt(sm['m_auc']):>11s} {fmt(sm['m_ba']):>11s} | {fmt(sm['p_acc']):>11s} {fmt(sm['p_auc']):>11s} {fmt(sm['p_ba']):>11s} | {dl_s:>17s} | {wu_s:>14s} | {wb_s:>13s}")

print(f"\nALL COMPLETED in {time.time()-t0:.1f}s!")
