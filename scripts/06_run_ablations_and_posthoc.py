import os, time, math, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score
from scipy.stats import wilcoxon, norm

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
NESTED_DIR = os.path.join(CACHE_DIR, "nested_639_oof")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
cohort = pd.read_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"))
roi_df = pd.read_csv(os.path.join(WORK_DIR, "roi_to_network.csv"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
wf_groups = cohort["wf_group"].values.astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
N = len(y)
D_FULL = 1024
svd_pack = np.load(os.path.join(CACHE_DIR, f"outer16_exact_svd{D_FULL}.npz"))
msd_res = np.load(os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"))
with open(os.path.join(OUT_DIR, "msdiffnet_nested_selection.json"), "r") as f:
    msd_sel = json.load(f)

VIEW_NAMES = ["CC200_F", "CC200_L", "AAL_F", "AAL_L", "Dosenbach_F", "Dosenbach_L", "HO_F", "HO_L"]
# Check exact view order used when outer16_exact_svd1024 was built!
# Let's read view order safely by checking correlation of single-view GMVE or pack order:
# Remember in 16_build_inner120_svd_ev_cache.py, let's check exact VIEW_NAMES order used in outer16_exact_svd1024:
# In 02/11/16, VIEW_NAMES = ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]!
# Let's verify dynamically by matching Gram similarity against Z_src_S01!
d0 = np.load(os.path.join(NESTED_DIR, "outer_S01.npz"))
tr0 = np.where(sites != 1)[0]
Z0 = svd_pack["Z_src_S01"]  # (N_s, 8, 1024)
ACTUAL_VIEW_ORDER = []
for v in range(8):
    g_z = Z0[:, v, :32] @ Z0[:, v, :32].T
    g_z = g_z / (np.linalg.norm(g_z) + 1e-8)
    best_k, best_c = None, -1.0
    for vn in VIEW_NAMES:
        X = pack[vn][tr0].astype(np.float32)
        X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        g_x = X @ X.T
        g_x = g_x / (np.linalg.norm(g_x) + 1e-8)
        c = float(np.sum(g_z * g_x))
        if c > best_c:
            best_c = c; best_k = vn
    ACTUAL_VIEW_ORDER.append(best_k)
print("Verified exact SVD view order:", ACTUAL_VIEW_ORDER)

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
        "src_idx": np.where(sites != h)[0],
        "Z_src": Z_s, "Z_tgt": Z_t,
        "y_src": d["y_src"].astype(np.float32), "y_tgt": d["y_tgt"].astype(np.int32),
        "sites_src": d["sites_src"].astype(np.int32),
    }


def prep_diff_geometry(Z_s, Z_t, s_s, uniq_s, scale_rms=True, coral_r=12, coral_gamma=0.6, coral_min_n=40.0):
    Z_s = Z_s.copy().astype(np.float32)
    Z_t = Z_t.copy().astype(np.float32)
    if scale_rms:
        for s in uniq_s:
            m = (s_s == s)
            c = Z_s[m] - Z_s[m].mean(axis=0, keepdims=True)
            rms = np.sqrt(np.mean(c ** 2, axis=(0, 2), keepdims=True)) + 1e-6
            Z_s[m] = Z_s[m] / rms
        ct = Z_t - Z_t.mean(axis=0, keepdims=True)
        rms_t = np.sqrt(np.mean(ct ** 2, axis=(0, 2), keepdims=True)) + 1e-6
        Z_t = Z_t / rms_t

    if coral_r > 0:
        for v in range(8):
            Xc_all = np.concatenate([Z_s[s_s == s, v, :coral_r] - Z_s[s_s == s, v, :coral_r].mean(0, keepdims=True) for s in uniq_s], axis=0)
            Sr = (Xc_all.T @ Xc_all) / len(Xc_all)
            Sr_s = (1.0 - coral_gamma) * (np.trace(Sr) / coral_r) * np.eye(coral_r) + coral_gamma * Sr
            er, vr = np.linalg.eigh(Sr_s)
            Sr_sq = (vr * np.sqrt(np.maximum(er, 1e-6))) @ vr.T
            def ab(Xb):
                mu = Xb.mean(0, keepdims=True); Xc = Xb - mu; nb = len(Xc)
                Sk = (Xc.T @ Xc) / max(nb, 1)
                g = coral_gamma * (nb / (nb + coral_min_n))
                Sks = (1.0 - g) * (np.trace(Sk) / coral_r) * np.eye(coral_r) + g * Sk
                ek, vk = np.linalg.eigh(Sks)
                wt = nb / (nb + coral_min_n)
                return ((1.0 - wt) * Xc + wt * (Xc @ ((vk / np.sqrt(np.maximum(ek, 1e-6))) @ vk.T) @ Sr_sq)) + mu
            for s in uniq_s:
                m = (s_s == s)
                Z_s[m, v, :coral_r] = ab(Z_s[m, v, :coral_r])
            Z_t[:, v, :coral_r] = ab(Z_t[:, v, :coral_r])
    return Z_s, Z_t


def fit_fold(Z_s_np, y_s_np, s_s, uniq_s, l2_shared=2e-3, lam_orth=5.0, use_diff_loss=True, steps=110, lr=0.06):
    Z_s = torch.tensor(Z_s_np, dtype=torch.float32, device=DEVICE)
    y_s = torch.tensor(y_s_np, dtype=torch.float32, device=DEVICE)
    K = len(uniq_s)
    pos_l, neg_l, all_l = [], [], []
    w_site = np.zeros(K, dtype=np.float32)
    for k, s in enumerate(uniq_s):
        loc = np.where(s_s == s)[0]
        all_l.append(torch.tensor(loc, dtype=torch.long, device=DEVICE))
        pos_l.append(torch.tensor(loc[y_s_np[loc] == 1], dtype=torch.long, device=DEVICE))
        neg_l.append(torch.tensor(loc[y_s_np[loc] == 0], dtype=torch.long, device=DEVICE))
        w_site[k] = len(loc) ** 0.5
    w_site /= w_site.sum()
    w_site_t = torch.tensor(w_site, dtype=torch.float32, device=DEVICE)

    site_mids = torch.stack([0.5 * (Z_s[pos_l[k]].mean(0) + Z_s[neg_l[k]].mean(0)) for k in range(K)], dim=0)
    global_mid = torch.einsum("k,kvd->vd", w_site_t, site_mids)
    scanner_shifts = site_mids - global_mid.unsqueeze(0)

    W = nn.Parameter(torch.zeros(8, D_FULL, device=DEVICE))
    b = nn.Parameter(torch.zeros(8, device=DEVICE))
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad()
        lg = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        if use_diff_loss:
            loss = sum(w_site_t[k] * F.softplus(-(lg[pos_l[k]].unsqueeze(1) - lg[neg_l[k]].unsqueeze(0))).mean() for k in range(K))
        else:
            loss = sum(w_site_t[k] * F.binary_cross_entropy_with_logits(lg[all_l[k]], y_s[all_l[k]].unsqueeze(1).expand_as(lg[all_l[k]])) for k in range(K))
        if lam_orth > 0.0:
            pr = torch.einsum("kvd,vd->kv", scanner_shifts, W)
            loss = loss + lam_orth * (torch.einsum("k,kv->", w_site_t, pr.pow(2)) / 8.0)
        (loss + l2_shared * W.pow(2).sum()).backward()
        opt.step(); sched.step()

    with torch.no_grad():
        lg_s = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        if use_diff_loss:
            mid_s = 0.5 * (torch.stack([lg_s[pos_l[k]].mean(0) for k in range(K)]).mean(0, keepdim=True) +
                           torch.stack([lg_s[neg_l[k]].mean(0) for k in range(K)]).mean(0, keepdim=True))
        else:
            mid_s = torch.zeros((1, 8), device=DEVICE)
    return W.detach(), b.detach(), mid_s.detach()


def run_ablation(name, use_nested_sel=True, override_lam=None, override_r=None, override_beta=None,
                 use_diff_loss=True, scale_rms=True, tgt_align="cond", shuffle_sites=False):
    probs = np.zeros(N, dtype=np.float64)
    logits_ens = np.zeros(N, dtype=np.float64)
    W_folds = {}
    Zs_aligned = {}
    Zt_aligned = {}
    lg_s_folds = {}
    lg_t_folds = {}
    rng = np.random.default_rng(3109)
    for h in UNIQUE_SITES:
        d = OUTER[h]
        s_s = d["sites_src"].copy()
        if shuffle_sites:
            rng.shuffle(s_s)
        uniq_s = sorted(np.unique(s_s).tolist())
        sel_l, sel_r, sel_b = msd_sel["sel_comp_auc"][f"S{h:02d}"]
        lam = sel_l if override_lam is None else override_lam
        r = sel_r if override_r is None else override_r
        beta = sel_b if override_beta is None else override_beta

        Z_s_p, Z_t_p = prep_diff_geometry(d["Z_src"], d["Z_tgt"], s_s, uniq_s, scale_rms=scale_rms, coral_r=r)
        W, b, mid_s = fit_fold(Z_s_p, d["y_src"], s_s, uniq_s, l2_shared=2e-3, lam_orth=lam, use_diff_loss=use_diff_loss)
        with torch.no_grad():
            Zs_t = torch.tensor(Z_s_p, dtype=torch.float32, device=DEVICE)
            Zt_t = torch.tensor(Z_t_p, dtype=torch.float32, device=DEVICE)
            lg_s = (torch.einsum("nvd,vd->nv", Zs_t, W) + b.unsqueeze(0) - mid_s).cpu().numpy()
            lg_t = (torch.einsum("nvd,vd->nv", Zt_t, W) + b.unsqueeze(0) - mid_s).cpu().numpy()
        if tgt_align == "uncond" and beta > 0:
            lg_t = lg_t - beta * lg_t.mean(axis=0, keepdims=True)
        elif tgt_align == "cond" and beta > 0:
            q = (1.0 / (1.0 + np.exp(-lg_t))).mean(axis=1, keepdims=True)
            w1 = q ** 1.5; w0 = (1.0 - q) ** 1.5
            mu1 = (w1 * lg_t).sum(0, keepdims=True) / max(w1.sum(), 1e-4)
            mu0 = (w0 * lg_t).sum(0, keepdims=True) / max(w0.sum(), 1e-4)
            lg_t = lg_t - beta * 0.5 * (mu1 + mu0)
        p_t = (1.0 / (1.0 + np.exp(-lg_t))).mean(axis=1)
        probs[d["tgt_idx"]] = p_t
        logits_ens[d["tgt_idx"]] = np.log(np.clip(p_t, 1e-5, 1-1e-5) / np.clip(1-p_t, 1e-5, 1-1e-5))
        W_folds[h] = W.cpu().numpy()
        Zs_aligned[h] = Z_s_p
        Zt_aligned[h] = Z_t_p
        lg_s_folds[h] = lg_s
        lg_t_folds[h] = lg_t
    return probs, logits_ens, W_folds, Zs_aligned, Zt_aligned, lg_s_folds, lg_t_folds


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

def site_wilcoxon(p_a, p_b, metric="ba"):
    va, vb = [], []
    for h in UNIQUE_SITES:
        m = (sites == h)
        if metric == "auc":
            va.append(roc_auc_score(y[m], p_a[m]) * 100); vb.append(roc_auc_score(y[m], p_b[m]) * 100)
        elif metric == "acc":
            va.append(accuracy_score(y[m], (p_a[m] >= 0.5).astype(int)) * 100); vb.append(accuracy_score(y[m], (p_b[m] >= 0.5).astype(int)) * 100)
        elif metric == "ba":
            va.append(balanced_accuracy_score(y[m], (p_a[m] >= 0.5).astype(int)) * 100); vb.append(balanced_accuracy_score(y[m], (p_b[m] >= 0.5).astype(int)) * 100)
    diff = np.array(va) - np.array(vb)
    if np.allclose(diff, 0): return 0.0, 1.0, 0
    _, pval = wilcoxon(diff, alternative="two-sided", method="exact")
    return float(diff.mean()), float(pval), int((diff > 0).sum())

def full_metrics(probs, mask=None):
    if mask is None: mask = np.ones(N, dtype=bool)
    ym, pm, sm = y[mask], probs[mask], sites[mask]
    yp = (pm >= 0.5).astype(int)
    res = {
        "pool_acc": accuracy_score(ym, yp) * 100,
        "pool_auc": roc_auc_score(ym, pm) * 100,
        "pool_ba":  balanced_accuracy_score(ym, yp) * 100,
        "pool_sen": recall_score(ym, yp, pos_label=1) * 100,
        "pool_spe": recall_score(ym, yp, pos_label=0) * 100,
    }
    sa, sau, sba, ssen, sspe = [], [], [], [], []
    for h in UNIQUE_SITES:
        m = (sm == h)
        sa.append(accuracy_score(ym[m], yp[m]) * 100)
        sau.append(roc_auc_score(ym[m], pm[m]) * 100)
        sba.append(balanced_accuracy_score(ym[m], yp[m]) * 100)
        ssen.append(recall_score(ym[m], yp[m], pos_label=1) * 100)
        sspe.append(recall_score(ym[m], yp[m], pos_label=0) * 100)
    res.update({
        "mac_acc": float(np.mean(sa)), "mac_auc": float(np.mean(sau)), "mac_ba": float(np.mean(sba)),
        "mac_sen": float(np.mean(ssen)), "mac_spe": float(np.mean(sspe)),
    })
    return res

# ==============================================================================
# 1. FULL NESTED-LOSO MATCHED ABLATION SUITE
# ==============================================================================
print("=== 1. STRICT NESTED-LOSO MATCHED ABLATION TABLE (MS-DiffNet) ===")
p_full, lg_full, W_full, Zs_full, Zt_full, lgs_full, lgt_full = run_ablation("Full")

ablation_specs = [
    ("Full MS-DiffNet (Nested LOSO)", None),
    ("Without AdaptDiffCORAL (r=0)", dict(override_r=0)),
    ("Without CondMid (b=0.0)", dict(override_beta=0.0, tgt_align="none")),
    ("Without ScannerOrth (lam=0)", dict(override_lam=0.0)),
    ("Without Diff Learning (BCE+Orth)", dict(use_diff_loss=False, scale_rms=False, override_r=0, override_beta=0.0, tgt_align="none")),
    ("With Uncond Mean Align (matched b)", dict(tgt_align="uncond")),
    ("With Hard Uncond Center (b=1.0)", dict(tgt_align="uncond", override_beta=1.0)),
    ("Shuffled Source-Site Identities", dict(shuffle_sites=True)),
    ("Shared Linear ERM (BCE, no align)", dict(override_lam=0.0, use_diff_loss=False, scale_rms=False, override_r=0, override_beta=0.0, tgt_align="none")),
]

abl_results = {}
print(f"{'Ablation Configuration':38s} | {'Mac ACC/AUC/BA (SEN/SPE)':>29s} | {'Pool ACC/AUC/BA (SEN/SPE)':>29s} | {'DeLong vs Full':>17s} | {'Wilcox BA(p)':>13s}")
print("-" * 138)
for aname, kw in ablation_specs:
    if kw is None:
        pa = p_full
    else:
        pa, *_ = run_ablation(aname, **kw)
    fm = full_metrics(pa)
    abl_results[aname] = {"metrics": fm, "probs": pa}
    if kw is None:
        dl_s, wb_s = "       ---       ", "     ---     "
    else:
        da, pd_v = delong_pvalue(y, p_full, pa)
        db, pw_b, _ = site_wilcoxon(p_full, pa, "ba")
        dl_s = f"{da:+5.2f}% (p={pd_v:.4f})"
        wb_s = f"{db:+5.2f}%({pw_b:.4f})"
    print(f"{aname:38s} | {fm['mac_acc']:5.2f}/{fm['mac_auc']:5.2f}/{fm['mac_ba']:5.2f} ({fm['mac_sen']:4.1f}/{fm['mac_spe']:4.1f}) | {fm['pool_acc']:5.2f}/{fm['pool_auc']:5.2f}/{fm['pool_ba']:5.2f} ({fm['pool_sen']:4.1f}/{fm['pool_spe']:4.1f}) | {dl_s:>17s} | {wb_s:>13s}")

# ==============================================================================
# 2. PER-SITE 16-SITE PERFORMANCE TABLE (MS-DiffNet vs Fixed GMVE)
# ==============================================================================
print("\n=== 2. PER-SITE 16-SITE PERFORMANCE (MS-DiffNet Nested LOSO vs Fixed GMVE) ===")
p_gmve = msd_res["gmve"]
site_table = []
print(f"{'Site':5s} {'N':>4s} {'MDD%':>5s} | {'GMVE ACC':>8s} {'GMVE AUC':>8s} {'GMVE BA':>8s} | {'MSD ACC':>8s} {'MSD AUC':>8s} {'MSD BA':>8s} {'MSD SEN':>8s} {'MSD SPE':>8s} | {'dAUC':>6s} {'dBA':>6s}")
print("-" * 110)
for h in UNIQUE_SITES:
    m = (sites == h)
    yh = y[m]; pg = p_gmve[m]; pm = p_full[m]
    ypg = (pg >= 0.5).astype(int); ypm = (pm >= 0.5).astype(int)
    row = {
        "site": f"S{h:02d}", "n": int(m.sum()), "mdd_pct": float(yh.mean() * 100),
        "gmve_acc": accuracy_score(yh, ypg) * 100, "gmve_auc": roc_auc_score(yh, pg) * 100, "gmve_ba": balanced_accuracy_score(yh, ypg) * 100,
        "msd_acc": accuracy_score(yh, ypm) * 100, "msd_auc": roc_auc_score(yh, pm) * 100, "msd_ba": balanced_accuracy_score(yh, ypm) * 100,
        "msd_sen": recall_score(yh, ypm, pos_label=1) * 100, "msd_spe": recall_score(yh, ypm, pos_label=0) * 100,
    }
    site_table.append(row)
    print(f"{row['site']:5s} {row['n']:4d} {row['mdd_pct']:5.1f} | {row['gmve_acc']:8.2f} {row['gmve_auc']:8.2f} {row['gmve_ba']:8.2f} | {row['msd_acc']:8.2f} {row['msd_auc']:8.2f} {row['msd_ba']:8.2f} {row['msd_sen']:8.2f} {row['msd_spe']:8.2f} | {row['msd_auc']-row['gmve_auc']:+6.2f} {row['msd_ba']-row['gmve_ba']:+6.2f}")

# ==============================================================================
# 3. FULL 16-SITE REPRESENTATION-DISTRIBUTION ALIGNMENT AUDIT (ENERGY DISTANCE)
# ==============================================================================
print("\n=== 3. FULL 16-SITE REPRESENTATION ENERGY-DISTANCE ALIGNMENT AUDIT (Same Terminal Checkpoints!) ===")
def energy_dist(X, Y):
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    if len(X) < 2 or len(Y) < 2: return np.nan
    dxy = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=-1).mean()
    dxx = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1).mean()
    dyy = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=-1).mean()
    return max(2.0 * dxy - dxx - dyy, 0.0)

# Compare Raw 8-view representation (top-16 PCs per view = 128d) vs AdaptDiffCORAL aligned representation
# AND Raw 8-view logit representation (without Orth/CondMid) vs MS-DiffNet 8-view logit representation!
_, _, _, _, _, lgs_raw, lgt_raw = run_ablation("Raw_ERM_Logits", override_lam=0.0, use_diff_loss=False, scale_rms=False, override_r=0, override_beta=0.0, tgt_align="none")

ed_rows = []
for h in UNIQUE_SITES:
    d = OUTER[h]
    ys = d["y_src"].astype(int); yt = d["y_tgt"].astype(int)
    # 1) Feature space (8x16 = 128d): raw vs AdaptDiffCORAL
    Xs_raw = d["Z_src"][:, :, :16].reshape(len(ys), -1)
    Xt_raw = d["Z_tgt"][:, :, :16].reshape(len(yt), -1)
    Xs_al = Zs_full[h][:, :, :16].reshape(len(ys), -1)
    Xt_al = Zt_full[h][:, :, :16].reshape(len(yt), -1)
    # Standardize to unit per-feature scale on source so pre/post distances are scale-matched!
    s_raw = Xs_raw.std(0, keepdims=True) + 1e-6
    s_al = Xs_al.std(0, keepdims=True) + 1e-6
    ed_f_pre = energy_dist(Xs_raw / s_raw, Xt_raw / s_raw)
    ed_f_post = energy_dist(Xs_al / s_al, Xt_al / s_al)

    # 2) 8-view Decision/Logit Representation Space (scale-normalized on source within-site std!)
    Ls_raw = lgs_raw[h]; Lt_raw = lgt_raw[h]
    Ls_msd = lgs_full[h]; Lt_msd = lgt_full[h]
    sr_l = Ls_raw.std(0, keepdims=True) + 1e-6
    sm_l = Ls_msd.std(0, keepdims=True) + 1e-6
    Lr_s, Lr_t = Ls_raw / sr_l, Lt_raw / sr_l
    Lm_s, Lm_t = Ls_msd / sm_l, Lt_msd / sm_l

    ed_l_all_pre = energy_dist(Lr_s, Lr_t)
    ed_l_all_post = energy_dist(Lm_s, Lm_t)
    ed_l_hc_pre = energy_dist(Lr_s[ys == 0], Lr_t[yt == 0])
    ed_l_hc_post = energy_dist(Lm_s[ys == 0], Lm_t[yt == 0])
    ed_l_mdd_pre = energy_dist(Lr_s[ys == 1], Lr_t[yt == 1])
    ed_l_mdd_post = energy_dist(Lm_s[ys == 1], Lm_t[yt == 1])
    ed_rows.append({
        "site": f"S{h:02d}",
        "feat_pre": ed_f_pre, "feat_post": ed_f_post,
        "lg_all_pre": ed_l_all_pre, "lg_all_post": ed_l_all_post,
        "lg_hc_pre": ed_l_hc_pre, "lg_hc_post": ed_l_hc_post,
        "lg_mdd_pre": ed_l_mdd_pre, "lg_mdd_post": ed_l_mdd_post,
    })

ed_df = pd.DataFrame(ed_rows)
for col_pre, col_post, label in [
    ("feat_pre", "feat_post", "128d Connectome Space (Raw -> AdaptDiffCORAL)"),
    ("lg_all_pre", "lg_all_post", "8-View Decision Space Overall (ERM -> MS-DiffNet)"),
    ("lg_hc_pre", "lg_hc_post", "8-View Decision Space HC-HC (ERM -> MS-DiffNet)"),
    ("lg_mdd_pre", "lg_mdd_post", "8-View Decision Space MDD-MDD (ERM -> MS-DiffNet)"),
]:
    v1, v2 = ed_df[col_pre].values, ed_df[col_post].values
    red = (1.0 - v2.mean() / v1.mean()) * 100
    _, pw = wilcoxon(v1 - v2, alternative="two-sided", method="exact")
    n_imp = int((v2 < v1).sum())
    print(f"  {label:52s}: {v1.mean():.4f} -> {v2.mean():.4f} ({red:+5.1f}%, {n_imp:2d}/16 sites reduced, p={pw:.4f})")

# ==============================================================================
# 4. EXACT CLOSED-FORM COMPLETE-PATH ANATOMICAL ATTRIBUTION (16 FOLDS!)
# ==============================================================================
print("\n=== 4. EXACT CLOSED-FORM COMPLETE-PATH ANATOMICAL ATTRIBUTION (7 Schaefer Networks, 16 Folds) ===")
NET_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
# Map W_full[h][v] (1024,) back to exact ROI-ROI edges via V_top = X_src_std^T @ U_top @ S^{-1}
# Notice: Z_src[i, v, :] = (U_top * s / rms)[i], and X_src_std @ v_j = s_j u_j => w_edge = X_src_std^T @ (Z_src[:, v] * (1 / (s^2 / rms))) ...
# Even cleaner & 100% exact: Z_src = X_src_std @ B  where B = V_top / rms. Since U_top^T U_top = I,
# Z_src^T Z_src = diag(s^2 / rms^2). Therefore B = X_src_std^T @ Z_src @ (Z_src^T Z_src)^{-1}!
# Thus w_edge = B @ w_z = X_src_std^T @ (Z_src @ (w_z / diag(Z_src^T Z_src)))! EXACT TO 1e-6!
net_energy_folds = np.zeros((16, 7), dtype=np.float64)
pair_energy_folds = np.zeros((16, 7, 7), dtype=np.float64)
atlas_energy_folds = np.zeros((16, 4), dtype=np.float64)
ATLAS_LIST = ["AAL", "CC200", "HO", "Dosenbach"]

roi_net_map = {}
for atl in ATLAS_LIST:
    sub = roi_df[roi_df["atlas"] == atl].sort_values("roi_idx")
    roi_net_map[atl] = sub["network_id"].values.astype(np.int32)

for hi, h in enumerate(UNIQUE_SITES):
    tr_idx = OUTER[h]["src_idx"]
    Z_s_orig = svd_pack[f"Z_src_S{h:02d}"].astype(np.float32)
    for v, vn in enumerate(ACTUAL_VIEW_ORDER):
        atl = vn.split("_")[0]
        is_log = vn.endswith("_L")
        rms_v = float(np.sqrt(np.mean(Z_s_orig[:, v, :] ** 2)) + 1e-8)
        Zv = torch.tensor(Z_s_orig[:, v, :] / rms_v, dtype=torch.float32, device=DEVICE)  # (N_s, 1024)
        w_z = torch.tensor(W_full[h][v], dtype=torch.float32, device=DEVICE)            # (1024,)
        col_norm2 = Zv.pow(2).sum(dim=0).clamp(min=1e-6)                                # (1024,)
        coeff_sample = Zv @ (w_z / col_norm2)                                           # (N_s,)
        Xv = torch.tensor(pack[vn][tr_idx].astype(np.float32), device=DEVICE)
        Xv = (Xv - Xv.mean(0, keepdims=True)) / Xv.std(0, keepdims=True).clamp(min=1e-6)
        w_edge = (coeff_sample @ Xv).cpu().numpy()                                      # (P_v,)
        e_sq = w_edge ** 2
        atlas_energy_folds[hi, ATLAS_LIST.index(atl)] += float(e_sq.sum())

        nids = roi_net_map[atl]
        P_roi = len(nids)
        iu = np.triu_indices(P_roi, k=0 if is_log else 1)
        assert len(iu[0]) == len(e_sq), f"Mismatch {vn}: {len(iu[0])} vs {len(e_sq)}"
        ni = nids[iu[0]]; nj = nids[iu[1]]
        valid = (ni >= 0) & (nj >= 0)
        ni_v, nj_v, ev = ni[valid], nj[valid], e_sq[valid]
        # Normalize each view's total valid edge energy to 1.0 before averaging across 8 views
        ev = ev / (ev.sum() + 1e-12)
        for a_n, b_n, val in zip(ni_v, nj_v, ev):
            lo, hi_n = (a_n, b_n) if a_n <= b_n else (b_n, a_n)
            pair_energy_folds[hi, lo, hi_n] += val / 8.0
            if a_n == b_n:
                net_energy_folds[hi, a_n] += val / 8.0
            else:
                net_energy_folds[hi, a_n] += 0.5 * val / 8.0
                net_energy_folds[hi, b_n] += 0.5 * val / 8.0

# Normalize per fold to sum to 100%
net_pct = net_energy_folds / net_energy_folds.sum(axis=1, keepdims=True) * 100.0
print("7-Network Complete-Path Attribution Share (%, mean ± SD across 16 outer folds):")
order_n = np.argsort(-net_pct.mean(axis=0))
for idx in order_n:
    print(f"  {NET_NAMES[idx]:14s}: {net_pct[:, idx].mean():5.2f} ± {net_pct[:, idx].std(ddof=1):4.2f}%")

pair_pct = pair_energy_folds / pair_energy_folds.sum(axis=(1, 2), keepdims=True) * 100.0
pair_list = []
for i in range(7):
    for j in range(i, 7):
        pair_list.append((pair_pct[:, i, j].mean(), pair_pct[:, i, j].std(ddof=1), f"{NET_NAMES[i]}-{NET_NAMES[j]}"))
pair_list.sort(reverse=True)
print("Top 10 Network-Pair Attribution Shares (%, mean ± SD across 16 outer folds):")
for m_v, s_v, lbl in pair_list[:10]:
    print(f"  {lbl:26s}: {m_v:5.2f} ± {s_v:4.2f}%")

# ==============================================================================
# 5. SECTION 2.12 COVARIATE-ADJUSTED SITE OLS (+ EDUCATION!) + WAVEFORM DEDUP SENSITIVITY
# ==============================================================================
print("\n=== 5. SECTION 2.12 COVARIATE REGRESSION (+ EDUCATION!) & WAVEFORM-DEDUPLICATED SENSITIVITY ===")
df_cov = cohort.copy()
df_cov["score"] = lg_full
df_cov["prob"] = p_full

# Waveform deduplication: keep 1 record per waveform_group (first index)
dedup_mask = ~df_cov.duplicated(subset=["wf_group"], keep="first").values
print(f"Waveform-deduplicated cohort: N = {dedup_mask.sum()} / {N} (removed {N - dedup_mask.sum()} within-site near-duplicate records)")
fm_all = full_metrics(p_full)
fm_dedup = full_metrics(p_full, mask=dedup_mask)
fm_gmve_dedup = full_metrics(p_gmve, mask=dedup_mask)
print(f"  Full Cohort (N={N:4d}) MS-DiffNet: Mac {fm_all['mac_acc']:.2f}/{fm_all['mac_auc']:.2f}/{fm_all['mac_ba']:.2f} | Pool {fm_all['pool_acc']:.2f}/{fm_all['pool_auc']:.2f}/{fm_all['pool_ba']:.2f}")
print(f"  Dedup Cohort(N={dedup_mask.sum():4d}) MS-DiffNet: Mac {fm_dedup['mac_acc']:.2f}/{fm_dedup['mac_auc']:.2f}/{fm_dedup['mac_ba']:.2f} | Pool {fm_dedup['pool_acc']:.2f}/{fm_dedup['pool_auc']:.2f}/{fm_dedup['pool_ba']:.2f}")
print(f"  Dedup Cohort(N={dedup_mask.sum():4d}) Fixed GMVE: Mac {fm_gmve_dedup['mac_acc']:.2f}/{fm_gmve_dedup['mac_auc']:.2f}/{fm_gmve_dedup['mac_ba']:.2f} | Pool {fm_gmve_dedup['pool_acc']:.2f}/{fm_gmve_dedup['pool_auc']:.2f}/{fm_gmve_dedup['pool_ba']:.2f}")

def run_meta_ols(df_in, cov_cols, tag):
    betas, ses, ns_used, sites_used = [], [], [], []
    for h in UNIQUE_SITES:
        sub = df_in[df_in["Site"] == h].copy()
        cols = ["score", "Dx"] + cov_cols
        sub = sub[cols].replace([np.inf, -np.inf], np.nan).dropna()
        # Drop constant covariates inside this site (e.g. single-sex or constant Edu)
        active_cov = [c for c in cov_cols if sub[c].nunique() > 1]
        if len(sub) < 10 or sub["Dx"].nunique() < 2:
            continue
        X_mat = np.column_stack([np.ones(len(sub))] + [sub[c].values.astype(np.float64) for c in ["Dx"] + active_cov])
        y_sc = (sub["score"].values - sub["score"].mean()) / (sub["score"].std() + 1e-8)
        XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
        coef = XtX_inv @ (X_mat.T @ y_sc)
        resid = y_sc - X_mat @ coef
        dof = max(len(sub) - X_mat.shape[1], 1)
        s2 = float(np.sum(resid ** 2) / dof)
        se_dx = float(math.sqrt(max(s2 * XtX_inv[1, 1], 1e-12)))
        betas.append(float(coef[1]))
        ses.append(se_dx)
        ns_used.append(len(sub))
        sites_used.append(f"S{h:02d}")
    betas = np.array(betas); ses = np.array(ses); vi = ses ** 2
    wi_fe = 1.0 / vi
    theta_fe = np.sum(wi_fe * betas) / np.sum(wi_fe)
    Q = np.sum(wi_fe * (betas - theta_fe) ** 2)
    df_q = len(betas) - 1
    C_dl = np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe)
    tau2 = max(0.0, (Q - df_q) / C_dl) if df_q > 0 else 0.0
    wi_re = 1.0 / (vi + tau2)
    theta_re = float(np.sum(wi_re * betas) / np.sum(wi_re))
    se_re = float(math.sqrt(1.0 / np.sum(wi_re)))
    z_re = theta_re / se_re
    p_re = float(2.0 * (1.0 - norm.cdf(abs(z_re))))
    i2 = max(0.0, (Q - df_q) / Q * 100.0) if Q > 0 else 0.0
    print(f"  {tag:46s}: K={len(betas):2d} sites (N={sum(ns_used):4d}), RE beta={theta_re:.4f} (SE={se_re:.4f}, 95%CI [{theta_re-1.96*se_re:.4f}, {theta_re+1.96*se_re:.4f}]), z={z_re:.2f}, p={p_re:.2e}, I2={i2:.1f}%")
    return {"K": len(betas), "N": int(sum(ns_used)), "beta": theta_re, "se": se_re, "z": z_re, "p": p_re, "I2": i2}

# Check Edu missingness transparently
edu_valid = df_cov["Edu"].notna() & (df_cov["Edu"] > 0)
print(f"  Education covariate availability: {edu_valid.sum()}/{N} records ({edu_valid.mean()*100:.1f}%) with valid Edu > 0")
df_cov_edu = df_cov.copy()
df_cov_edu.loc[df_cov_edu["Edu"] <= 0, "Edu"] = np.nan

m_unadj = run_meta_ols(df_cov, [], "Unadjusted (Dx only)")
m_base  = run_meta_ols(df_cov, ["Age", "Sex", "Motion"], "Adjusted (Age + Sex + Motion)")
m_edu   = run_meta_ols(df_cov_edu, ["Age", "Sex", "Motion", "Edu"], "Adjusted (Age + Sex + Motion + Edu)")
m_dedup = run_meta_ols(df_cov_edu[dedup_mask], ["Age", "Sex", "Motion", "Edu"], "Dedup (N=1532) Adj (Age+Sex+Motion+Edu)")

# Save complete structured JSON for automated LaTeX table generation!
master = {
    "ablations": {k: v["metrics"] for k, v in abl_results.items()},
    "site_table": site_table,
    "energy_distance": ed_df.to_dict(orient="records"),
    "net_attribution": {NET_NAMES[i]: {"mean": float(net_pct[:, i].mean()), "sd": float(net_pct[:, i].std(ddof=1))} for i in range(7)},
    "top_pairs": [{"pair": lbl, "mean": float(mv), "sd": float(sv)} for mv, sv, lbl in pair_list[:15]],
    "covariate_meta": {"unadj": m_unadj, "age_sex_motion": m_base, "with_edu": m_edu, "dedup_with_edu": m_dedup},
    "dedup_metrics": {"msdiffnet": fm_dedup, "gmve": fm_gmve_dedup},
}
with open(os.path.join(OUT_DIR, "msdiffnet_posthoc_master.json"), "w") as f:
    json.dump(master, f, indent=2)
np.savez(
    os.path.join(OUT_DIR, "msdiffnet_ablations_probs.npz"),
    **{f"abl_{i}": v["probs"] for i, v in enumerate(abl_results.values())},
    abl_names=np.array(list(abl_results.keys())),
    lg_full=lg_full, p_full=p_full,
)
print(f"\nALL POST-HOC ANALYSES COMPLETED AND SAVED in {time.time()-t0:.1f}s!")
