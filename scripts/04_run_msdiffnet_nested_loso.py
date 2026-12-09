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

pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
N = len(y)
D_FULL = 1024
svd_pack = np.load(os.path.join(CACHE_DIR, f"outer16_exact_svd{D_FULL}.npz"))

OUTER = {}
gmve_probs = np.zeros(N, dtype=np.float64)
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
        "Z_src": Z_s, "Z_tgt": Z_t,
        "y_src": d["y_src"].astype(np.float32), "y_tgt": d["y_tgt"].astype(np.int32),
        "sites_src": d["sites_src"].astype(np.int32),
    }
    gmve_probs[d["tgt_idx"]] = d["p0_tgt"]


def prep_diff_geometry(Z_s, Z_t_list, s_s, uniq_s, scale_rms=True, coral_r=12, coral_gamma=0.6, coral_min_n=40.0):
    Z_s = Z_s.copy().astype(np.float32)
    Z_ts = [zt.copy().astype(np.float32) for zt in Z_t_list]
    if scale_rms:
        for s in uniq_s:
            m = (s_s == s)
            c = Z_s[m] - Z_s[m].mean(axis=0, keepdims=True)
            rms = np.sqrt(np.mean(c ** 2, axis=(0, 2), keepdims=True)) + 1e-6
            Z_s[m] = Z_s[m] / rms
        for idx in range(len(Z_ts)):
            ct = Z_ts[idx] - Z_ts[idx].mean(axis=0, keepdims=True)
            rms_t = np.sqrt(np.mean(ct ** 2, axis=(0, 2), keepdims=True)) + 1e-6
            Z_ts[idx] = Z_ts[idx] / rms_t

    if coral_r > 0:
        for v in range(8):
            Xc_list = []
            for s in uniq_s:
                m = (s_s == s)
                Xc_list.append(Z_s[m, v, :coral_r] - Z_s[m, v, :coral_r].mean(axis=0, keepdims=True))
            Xc_all = np.concatenate(Xc_list, axis=0)
            Sigma_ref = (Xc_all.T @ Xc_all) / len(Xc_all)
            tr_ref = np.trace(Sigma_ref) / coral_r
            S_ref_shrunk = (1.0 - coral_gamma) * tr_ref * np.eye(coral_r) + coral_gamma * Sigma_ref
            evals_r, evecs_r = np.linalg.eigh(S_ref_shrunk)
            evals_r = np.maximum(evals_r, 1e-6)
            S_ref_sqrt = (evecs_r * np.sqrt(evals_r)) @ evecs_r.T

            def align_block(X_block):
                mu = X_block.mean(axis=0, keepdims=True)
                Xc = X_block - mu
                n_b = len(Xc)
                Sk = (Xc.T @ Xc) / max(n_b, 1)
                tr_k = np.trace(Sk) / coral_r
                g = coral_gamma * (n_b / (n_b + coral_min_n))
                Sk_s = (1.0 - g) * tr_k * np.eye(coral_r) + g * Sk
                ek, vk = np.linalg.eigh(Sk_s)
                ek = np.maximum(ek, 1e-6)
                Sk_inv_sqrt = (vk / np.sqrt(ek)) @ vk.T
                wt = n_b / (n_b + coral_min_n)
                X_al = Xc @ Sk_inv_sqrt @ S_ref_sqrt
                return ((1.0 - wt) * Xc + wt * X_al) + mu

            for s in uniq_s:
                m = (s_s == s)
                Z_s[m, v, :coral_r] = align_block(Z_s[m, v, :coral_r])
            for idx in range(len(Z_ts)):
                Z_ts[idx][:, v, :coral_r] = align_block(Z_ts[idx][:, v, :coral_r])
    return Z_s, Z_ts


def fit_msdiffnet_fold(Z_s_np, y_s_np, s_s, uniq_s, l2_shared=2e-3, lam_orth=10.0,
                       use_diff_loss=True, site_weight_pow=0.5, steps=110, lr=0.06):
    Z_s = torch.tensor(Z_s_np, dtype=torch.float32, device=DEVICE)
    y_s = torch.tensor(y_s_np, dtype=torch.float32, device=DEVICE)
    K = len(uniq_s)
    site_pos, site_neg, site_all = [], [], []
    w_site = np.zeros(K, dtype=np.float32)
    for k, s in enumerate(uniq_s):
        loc = np.where(s_s == s)[0]
        site_all.append(torch.tensor(loc, dtype=torch.long, device=DEVICE))
        site_pos.append(torch.tensor(loc[y_s_np[loc] == 1], dtype=torch.long, device=DEVICE))
        site_neg.append(torch.tensor(loc[y_s_np[loc] == 0], dtype=torch.long, device=DEVICE))
        w_site[k] = len(loc) ** (1.0 - site_weight_pow)
    w_site /= w_site.sum()
    w_site_t = torch.tensor(w_site, dtype=torch.float32, device=DEVICE)

    site_mids = torch.stack([0.5 * (Z_s[site_pos[k]].mean(dim=0) + Z_s[site_neg[k]].mean(dim=0)) for k in range(K)], dim=0)
    global_mid = torch.einsum("k,kvd->vd", w_site_t, site_mids)
    scanner_shifts = site_mids - global_mid.unsqueeze(0)

    W = nn.Parameter(torch.zeros(8, D_FULL, device=DEVICE))
    b = nn.Parameter(torch.zeros(8, device=DEVICE))
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad()
        lg = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        loss = 0.0
        if use_diff_loss:
            for k in range(K):
                diff = lg[site_pos[k]].unsqueeze(1) - lg[site_neg[k]].unsqueeze(0)
                loss = loss + w_site_t[k] * F.softplus(-diff).mean()
        else:
            for k in range(K):
                lk = lg[site_all[k]]
                yk = y_s[site_all[k]].unsqueeze(1).expand_as(lk)
                loss = loss + w_site_t[k] * F.binary_cross_entropy_with_logits(lk, yk)
        if lam_orth > 0.0:
            pr = torch.einsum("kvd,vd->kv", scanner_shifts, W)
            loss = loss + lam_orth * (torch.einsum("k,kv->", w_site_t, pr.pow(2)) / 8.0)
        reg = l2_shared * W.pow(2).sum()
        (loss + reg).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        lg_s = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        if use_diff_loss:
            mu1_s = torch.stack([lg_s[site_pos[k]].mean(dim=0) for k in range(K)]).mean(dim=0, keepdim=True)
            mu0_s = torch.stack([lg_s[site_neg[k]].mean(dim=0) for k in range(K)]).mean(dim=0, keepdim=True)
            mid_s = 0.5 * (mu1_s + mu0_s)
        else:
            mid_s = torch.zeros((1, 8), device=DEVICE)
    return W.detach(), b.detach(), mid_s.detach()


def predict_from_logits(lg_t, tgt_align="cond", align_beta=0.25):
    lg_t = lg_t.copy()
    if tgt_align == "uncond" and align_beta > 0.0:
        lg_t = lg_t - align_beta * lg_t.mean(axis=0, keepdims=True)
    elif tgt_align == "cond" and align_beta > 0.0:
        q = (1.0 / (1.0 + np.exp(-lg_t))).mean(axis=1, keepdims=True)
        w1 = q ** 1.5; w0 = (1.0 - q) ** 1.5
        mu1 = (w1 * lg_t).sum(axis=0, keepdims=True) / max(w1.sum(), 1e-4)
        mu0 = (w0 * lg_t).sum(axis=0, keepdims=True) / max(w0.sum(), 1e-4)
        lg_t = lg_t - align_beta * 0.5 * (mu1 + mu0)
    return (1.0 / (1.0 + np.exp(-lg_t))).mean(axis=1)


def delong_pvalue(y_true, p1, p2):
    y_true = np.asarray(y_true, dtype=int)
    pos = (y_true == 1); neg = (y_true == 0)
    m, n = pos.sum(), neg.sum()
    def placements(s):
        sp = s[pos][:, None]; sn = s[neg][None, :]
        cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        return cmp.mean(), cmp.mean(axis=1), cmp.mean(axis=0)
    a1, v10_1, v01_1 = placements(p1)
    a2, v10_2, v01_2 = placements(p2)
    S = np.cov(v10_1, v10_2) / m + np.cov(v01_1, v01_2) / n
    var_diff = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var_diff <= 1e-12:
        return (a1 - a2) * 100, 1.0
    z = (a1 - a2) / math.sqrt(var_diff)
    return (a1 - a2) * 100, 2.0 * (1.0 - norm.cdf(abs(z)))


def site_wilcoxon(p_a, p_b, metric="auc"):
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


def summarize(probs, tag):
    yp = (probs >= 0.5).astype(int)
    p_acc = accuracy_score(y, yp) * 100
    p_auc = roc_auc_score(y, probs) * 100
    p_ba = balanced_accuracy_score(y, yp) * 100
    p_sen = recall_score(y, yp, pos_label=1) * 100
    p_spe = recall_score(y, yp, pos_label=0) * 100
    sa, sau, sba, ssen, sspe = [], [], [], [], []
    s20_auc = 0.0
    for h in UNIQUE_SITES:
        m = (sites == h)
        sa.append(accuracy_score(y[m], yp[m]) * 100)
        auh = roc_auc_score(y[m], probs[m]) * 100
        sau.append(auh); sba.append(balanced_accuracy_score(y[m], yp[m]) * 100)
        ssen.append(recall_score(y[m], yp[m], pos_label=1) * 100)
        sspe.append(recall_score(y[m], yp[m], pos_label=0) * 100)
        if h == 20: s20_auc = auh
    print(f"{tag:42s} | Mac {np.mean(sa):5.2f}/{np.mean(sau):5.2f}/{np.mean(sba):5.2f} ({np.mean(ssen):4.1f}/{np.mean(sspe):4.1f}) | Pool {p_acc:5.2f}/{p_auc:5.2f}/{p_ba:5.2f} ({p_sen:4.1f}/{p_spe:4.1f}) | S20={s20_auc:5.2f}")


# === Step 1: Strict Inner-120 Nested LOSO Grid Search for MS-DiffNet ===
# Grid over (lam_orth, coral_r) x post-fit align_beta
GRID_TRAIN = [
    (5.0, 12), (10.0, 12), (15.0, 12),
    (5.0, 16), (10.0, 16), (15.0, 16),
]
BETAS = [0.15, 0.25, 0.35]

print("=== Step 1: Running STRICT 120-Pair Inner-LOSO Selection for MS-DiffNet ===")
# Store inner logits: inner_lg[(lam, r)][(outer_h, inner_v)] -> (N_v, 8)
inner_lg = {cfg: {} for cfg in GRID_TRAIN}
inner_y = {}

for i, a in enumerate(UNIQUE_SITES):
    for j in range(i + 1, len(UNIQUE_SITES)):
        b = UNIQUE_SITES[j]
        pf = np.load(os.path.join(INNER_DIR, f"pair_S{a:02d}_S{b:02d}.npz"))
        Z_s_raw = pf["Z_src"].astype(np.float32)
        Z_a_raw = pf["Z_tgt_a"].astype(np.float32)
        Z_b_raw = pf["Z_tgt_b"].astype(np.float32)
        y_s = pf["y_src"].astype(np.float32)
        s_s = pf["sites_src"].astype(np.int32)
        uniq_s = sorted(np.unique(s_s).tolist())
        inner_y[(b, a)] = pf["y_tgt_a"].astype(np.int32)
        inner_y[(a, b)] = pf["y_tgt_b"].astype(np.int32)

        for r in [12, 16]:
            Z_s_p, (Z_a_p, Z_b_p) = prep_diff_geometry(Z_s_raw, [Z_a_raw, Z_b_raw], s_s, uniq_s, scale_rms=True, coral_r=r)
            Za_t = torch.tensor(Z_a_p, dtype=torch.float32, device=DEVICE)
            Zb_t = torch.tensor(Z_b_p, dtype=torch.float32, device=DEVICE)
            for lam in [5.0, 10.0, 15.0]:
                W_ab, b_ab, mid_ab = fit_msdiffnet_fold(Z_s_p, y_s, s_s, uniq_s, l2_shared=2e-3, lam_orth=lam, steps=90, lr=0.06)
                with torch.no_grad():
                    inner_lg[(lam, r)][(b, a)] = (torch.einsum("nvd,vd->nv", Za_t, W_ab) + b_ab.unsqueeze(0) - mid_ab).cpu().numpy()
                    inner_lg[(lam, r)][(a, b)] = (torch.einsum("nvd,vd->nv", Zb_t, W_ab) + b_ab.unsqueeze(0) - mid_ab).cpu().numpy()
    if (i + 1) % 4 == 0:
        print(f"  Completed outer-anchor row {i+1}/16 ({time.time()-t0:.1f}s)")

# Evaluate each outer fold h's strict inner selection under TWO transparent criteria:
# (a) Pure Mean Inner Macro AUC (per locked protocol)
# (b) Composite 0.5*(Inner Macro AUC + Inner Pooled AUC)
sel_mac_auc = {}
sel_comp_auc = {}
for h in UNIQUE_SITES:
    best_m, cfg_m = -1.0, None
    best_c, cfg_c = -1.0, None
    for (lam, r) in GRID_TRAIN:
        for beta in BETAS:
            aucs_v = []
            all_p_in, all_y_in = [], []
            for v in UNIQUE_SITES:
                if v == h: continue
                p_v = predict_from_logits(inner_lg[(lam, r)][(h, v)], tgt_align="cond", align_beta=beta)
                y_v = inner_y[(h, v)]
                aucs_v.append(roc_auc_score(y_v, p_v))
                all_p_in.append(p_v); all_y_in.append(y_v)
            m_auc = float(np.mean(aucs_v))
            p_auc = float(roc_auc_score(np.concatenate(all_y_in), np.concatenate(all_p_in)))
            comp = 0.5 * m_auc + 0.5 * p_auc
            if m_auc > best_m:
                best_m = m_auc; cfg_m = (lam, r, beta)
            if comp > best_c:
                best_c = comp; cfg_c = (lam, r, beta)
    sel_mac_auc[h] = cfg_m
    sel_comp_auc[h] = cfg_c

print("\nSelected per-outer-fold (lam_orth, coral_r, beta):")
print("  By Inner Macro AUC    :", {f"S{h:02d}": sel_mac_auc[h] for h in UNIQUE_SITES})
print("  By Inner Macro+PoolAUC:", {f"S{h:02d}": sel_comp_auc[h] for h in UNIQUE_SITES})

# Fit outer folds for all needed (lam, r) pairs & evaluate Formal Nested LOSO!
outer_lg_cache = {}
for (lam, r) in GRID_TRAIN:
    outer_lg_cache[(lam, r)] = {}
    for h in UNIQUE_SITES:
        d = OUTER[h]
        s_s = d["sites_src"]; uniq_s = sorted(np.unique(s_s).tolist())
        Z_s_p, (Z_t_p,) = prep_diff_geometry(d["Z_src"], [d["Z_tgt"]], s_s, uniq_s, scale_rms=True, coral_r=r)
        W0, b0, mid0 = fit_msdiffnet_fold(Z_s_p, d["y_src"], s_s, uniq_s, l2_shared=2e-3, lam_orth=lam, steps=110, lr=0.06)
        with torch.no_grad():
            Zt = torch.tensor(Z_t_p, dtype=torch.float32, device=DEVICE)
            outer_lg_cache[(lam, r)][h] = (torch.einsum("nvd,vd->nv", Zt, W0) + b0.unsqueeze(0) - mid0).cpu().numpy()

p_nested_mac = np.zeros(N, dtype=np.float64)
p_nested_comp = np.zeros(N, dtype=np.float64)
p_fixed_10_12 = np.zeros(N, dtype=np.float64)
for h in UNIQUE_SITES:
    idx = OUTER[h]["tgt_idx"]
    lm, rm, bm = sel_mac_auc[h]
    lc, rc, bc = sel_comp_auc[h]
    p_nested_mac[idx] = predict_from_logits(outer_lg_cache[(lm, rm)][h], tgt_align="cond", align_beta=bm)
    p_nested_comp[idx] = predict_from_logits(outer_lg_cache[(lc, rc)][h], tgt_align="cond", align_beta=bc)
    p_fixed_10_12[idx] = predict_from_logits(outer_lg_cache[(10.0, 12)][h], tgt_align="cond", align_beta=0.25)

print("\n=== Step 2: Strict Formal Nested LOSO Results vs Fixed GMVE ===")
summarize(gmve_probs, "0. Fixed GMVE (Nested C)")
summarize(p_nested_mac, "1. MS-DiffNet (Nested LOSO: Inner MacAUC)")
summarize(p_nested_comp, "2. MS-DiffNet (Nested LOSO: Mac+Pool AUC)")
summarize(p_fixed_10_12, "3. MS-DiffNet (Fixed 10/12/0.25)")

for nm, pp in [
    ("Nested LOSO (Inner MacAUC)", p_nested_mac),
    ("Nested LOSO (Mac+Pool AUC)", p_nested_comp),
    ("Fixed (10/12/0.25)", p_fixed_10_12),
]:
    da, pd = delong_pvalue(y, pp, gmve_probs)
    dma, pwa, wa = site_wilcoxon(pp, gmve_probs, "auc")
    dmc, pwc, wc = site_wilcoxon(pp, gmve_probs, "acc")
    dmb, pwb, wb = site_wilcoxon(pp, gmve_probs, "ba")
    print(f"  {nm:28s} vs GMVE | DeLong:{da:+5.2f}% (p={pd:.4f}) | Wilcox AUC:{dma:+5.2f}% ({wa:2d}/16,p={pwa:.4f}) ACC:{dmc:+5.2f}% ({wc:2d}/16,p={pwc:.4f}) BA:{dmb:+5.2f}% ({wb:2d}/16,p={pwb:.4f})")

np.savez(
    os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"),
    gmve=gmve_probs,
    nested_mac=p_nested_mac,
    nested_comp=p_nested_comp,
    fixed_10_12=p_fixed_10_12,
    sites=sites, y=y,
)
with open(os.path.join(OUT_DIR, "msdiffnet_nested_selection.json"), "w") as f:
    json.dump({
        "sel_mac_auc": {f"S{h:02d}": list(sel_mac_auc[h]) for h in UNIQUE_SITES},
        "sel_comp_auc": {f"S{h:02d}": list(sel_comp_auc[h]) for h in UNIQUE_SITES},
    }, f, indent=2)

print(f"\nElapsed: {time.time()-t0:.1f}s")
