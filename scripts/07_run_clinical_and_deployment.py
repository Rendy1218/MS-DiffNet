import os, time, math, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score
from scipy.stats import wilcoxon, norm, spearmanr, mannwhitneyu

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
NESTED_DIR = os.path.join(CACHE_DIR, "nested_639_oof")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
PHENO_XLSX = os.environ.get("REST_META_MDD_PHENO_XLSX", "./data/REST_meta_MDD/REST-meta-MDD-PhenotypicData_WithHAMDSubItem_V4.xlsx")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [3109, 7121, 12203, 19009, 25117, 33613, 41719, 46021, 59009, 65063]
pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
cohort = pd.read_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
N = len(y)
D_FULL = 1024
svd_pack = np.load(os.path.join(CACHE_DIR, f"outer16_exact_svd{D_FULL}.npz"))
abl_npz = np.load(os.path.join(OUT_DIR, "msdiffnet_ablations_probs.npz"))
msd_res = np.load(os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"))
with open(os.path.join(OUT_DIR, "msdiffnet_nested_selection.json"), "r") as f:
    msd_sel = json.load(f)

p_full = abl_npz["p_full"]
lg_full = abl_npz["lg_full"]
p_gmve = msd_res["gmve"]

def delong_p(y_true, p1, p2):
    y_true = np.asarray(y_true, dtype=int)
    pos = (y_true == 1); neg = (y_true == 0)
    m, n = pos.sum(), neg.sum()
    def pl(s):
        sp = s[pos][:, None]; sn = s[neg][None, :]
        c = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        return c.mean(), c.mean(1), c.mean(0)
    a1, v10_1, v01_1 = pl(p1); a2, v10_2, v01_2 = pl(p2)
    S = np.cov(v10_1, v10_2) / m + np.cov(v01_1, v01_2) / n
    vd = S[0,0] + S[1,1] - 2*S[0,1]
    if vd <= 1e-12: return (a1-a2)*100, 1.0
    return (a1-a2)*100, 2.0*(1.0 - norm.cdf(abs((a1-a2)/math.sqrt(vd))))

def site_w(p1, p2, metric="auc"):
    v1, v2 = [], []
    for h in UNIQUE_SITES:
        m = (sites == h)
        if metric == "auc":
            v1.append(roc_auc_score(y[m], p1[m])*100); v2.append(roc_auc_score(y[m], p2[m])*100)
        elif metric == "ba":
            v1.append(balanced_accuracy_score(y[m], (p1[m]>=0.5).astype(int))*100); v2.append(balanced_accuracy_score(y[m], (p2[m]>=0.5).astype(int))*100)
    d = np.array(v1) - np.array(v2)
    if np.allclose(d, 0): return 0.0, 1.0
    _, p = wilcoxon(d, alternative="two-sided", method="exact")
    return float(d.mean()), float(p)

def eval_all(probs):
    yp = (probs >= 0.5).astype(int)
    sa, sau, sba, ssen, sspe = [], [], [], [], []
    for h in UNIQUE_SITES:
        m = (sites == h)
        sa.append(accuracy_score(y[m], yp[m])*100)
        sau.append(roc_auc_score(y[m], probs[m])*100)
        sba.append(balanced_accuracy_score(y[m], yp[m])*100)
        ssen.append(recall_score(y[m], yp[m], pos_label=1)*100)
        sspe.append(recall_score(y[m], yp[m], pos_label=0)*100)
    return {
        "mac_acc": float(np.mean(sa)), "mac_auc": float(np.mean(sau)), "mac_ba": float(np.mean(sba)),
        "mac_sen": float(np.mean(ssen)), "mac_spe": float(np.mean(sspe)),
        "pool_acc": accuracy_score(y, yp)*100, "pool_auc": roc_auc_score(y, probs)*100,
        "pool_ba": balanced_accuracy_score(y, yp)*100,
        "pool_sen": recall_score(y, yp, pos_label=1)*100, "pool_spe": recall_score(y, yp, pos_label=0)*100,
    }

# ==============================================================================
# STUDY 1: CLINICAL CONFOUNDER & SUBGROUP ANALYSIS (WithHAMDSubItem_V4.xlsx)
# ==============================================================================
print("=== STUDY 1: CLINICAL CONFOUNDER & SUBGROUP ANALYSIS (FEDN vs Medicated/Recurrent, HAMD, Duration) ===")
mdd_ph = pd.read_excel(PHENO_XLSX, sheet_name="MDD")
mdd_ph["ID_clean"] = mdd_ph["ID"].astype(str).str.strip()
df_c = cohort.copy()
df_c["SubID_clean"] = df_c["SubID"].astype(str).str.strip()
df_c["prob_msd"] = p_full
df_c["logit_msd"] = lg_full
df_c["prob_gmve"] = p_gmve

merged = df_c.merge(
    mdd_ph[["ID_clean", "If first episode?", "On medication?", "Illness duration (months)", "HAMD", "HAMA"]],
    left_on="SubID_clean", right_on="ID_clean", how="left"
)
mdd_sub = merged[merged["Dx"] == 1].copy()
hc_sub = merged[merged["Dx"] == 0].copy()
print(f"MDD matched in phenotypic Excel: {mdd_sub['ID_clean'].notna().sum()} / {len(mdd_sub)}")
for col in ["If first episode?", "On medication?"]:
    print(f"  Value counts of '{col}':", mdd_sub[col].value_counts(dropna=False).to_dict())

# Clean numeric clinical fields (in REST-meta-MDD V4: -1 or negative often means missing/N/A; First episode: 1=FE, 2=Recurrent; Medication: 1=Yes, -1=No or 0=No)
# Let's check exact values first and parse safely!
fe_vals = pd.to_numeric(mdd_sub["If first episode?"], errors="coerce")
med_vals = pd.to_numeric(mdd_sub["On medication?"], errors="coerce")
dur_vals = pd.to_numeric(mdd_sub["Illness duration (months)"], errors="coerce")
hamd_vals = pd.to_numeric(mdd_sub["HAMD"], errors="coerce")
hama_vals = pd.to_numeric(mdd_sub["HAMA"], errors="coerce")
# Standard REST-meta-MDD coding: First episode: 1=First Episode, 2=Recurrent; On medication: 1=On med, -1 or 0=Drug-naive (let's inspect!)
mdd_sub["fe_num"] = fe_vals
mdd_sub["med_num"] = med_vals
mdd_sub["dur_num"] = dur_vals.where(dur_vals >= 0, np.nan)
mdd_sub["hamd_num"] = hamd_vals.where(hamd_vals >= 0, np.nan)
mdd_sub["hama_num"] = hama_vals.where(hama_vals >= 0, np.nan)

# Detect drug-naive coding (usually 0 or -1 vs 1)
uniq_med = sorted(mdd_sub["med_num"].dropna().unique().tolist())
print("  Numeric unique med_num:", uniq_med, "| unique fe_num:", sorted(mdd_sub["fe_num"].dropna().unique().tolist()))
# In REST-meta-MDD V4: On medication?: 1 = Yes, -1 = No (or 0 = No). Check if 0 exists!
no_med_val = 0 if 0 in uniq_med else (-1 if -1 in uniq_med else 2)
rec_val = -1 if -1 in mdd_sub["fe_num"].dropna().unique() else 2

subgroups = {
    "First-Episode Drug-Naive (FEDN)": (mdd_sub["fe_num"] == 1) & (mdd_sub["med_num"] == no_med_val),
    "First-Episode (all)":             (mdd_sub["fe_num"] == 1),
    "Recurrent MDD":                   (mdd_sub["fe_num"] == rec_val),
    "Drug-Naive MDD (all)":            (mdd_sub["med_num"] == no_med_val),
    "Medicated MDD (all)":             (mdd_sub["med_num"] == 1),
}

clin_summary = {}
print(f"\n{'MDD Subgroup':34s} | {'N_MDD':>5s} {'Sites':>5s} | {'MSD SEN':>8s} {'MSD PoolAUC':>11s} {'MSD MacAUC':>10s} | {'GMVE SEN':>8s} {'GMVE PoolAUC':>12s}")
print("-" * 112)
for sname, mask_s in subgroups.items():
    sub_m = mdd_sub[mask_s]
    if len(sub_m) == 0:
        continue
    s_sites = sorted(sub_m["Site"].unique().tolist())
    # Compare subgroup MDD against HCs from the SAME sites (fair site-matched control comparison!)
    sub_h = hc_sub[hc_sub["Site"].isin(s_sites)]
    y_pair = np.concatenate([np.ones(len(sub_m), dtype=int), np.zeros(len(sub_h), dtype=int)])
    p_pair_msd = np.concatenate([sub_m["prob_msd"].values, sub_h["prob_msd"].values])
    p_pair_gmve = np.concatenate([sub_m["prob_gmve"].values, sub_h["prob_gmve"].values])
    sen_msd = (sub_m["prob_msd"].values >= 0.5).mean() * 100
    sen_gmve = (sub_m["prob_gmve"].values >= 0.5).mean() * 100
    pauc_msd = roc_auc_score(y_pair, p_pair_msd) * 100
    pauc_gmve = roc_auc_score(y_pair, p_pair_gmve) * 100
    site_aucs = []
    for sh in s_sites:
        sm_h = sub_m[sub_m["Site"] == sh]["prob_msd"].values
        sh_h = sub_h[sub_h["Site"] == sh]["prob_msd"].values
        if len(sm_h) >= 3 and len(sh_h) >= 3:
            site_aucs.append(roc_auc_score(np.r_[np.ones(len(sm_h)), np.zeros(len(sh_h))], np.r_[sm_h, sh_h]) * 100)
    mauc_msd = float(np.mean(site_aucs)) if site_aucs else np.nan
    clin_summary[sname] = {
        "n_mdd": int(len(sub_m)), "n_hc_matched": int(len(sub_h)), "n_sites": len(s_sites),
        "msd_sen": float(sen_msd), "msd_pool_auc": float(pauc_msd), "msd_mac_auc": float(mauc_msd),
        "gmve_sen": float(sen_gmve), "gmve_pool_auc": float(pauc_gmve),
        "mean_logit": float(sub_m["logit_msd"].mean()),
    }
    print(f"{sname:34s} | {len(sub_m):5d} {len(s_sites):5d} | {sen_msd:7.2f}% {pauc_msd:10.2f}% {mauc_msd:9.2f}% | {sen_gmve:7.2f}% {pauc_gmve:11.2f}%")

# Direct confound check INSIDE MDD: Does MS-DiffNet logit differ between Medicated vs Drug-Naive, or FE vs Recurrent?
med_m = mdd_sub[mdd_sub["med_num"] == 1]["logit_msd"].values
unmed_m = mdd_sub[mdd_sub["med_num"] == no_med_val]["logit_msd"].values
if len(med_m) > 5 and len(unmed_m) > 5:
    _, p_med = mannwhitneyu(med_m, unmed_m, alternative="two-sided")
    print(f"  Medicated vs Drug-Naive MDD logit: {med_m.mean():.3f} vs {unmed_m.mean():.3f} (Mann-Whitney p={p_med:.4f})")
    clin_summary["med_vs_unmed_p"] = float(p_med)

fe_m = mdd_sub[mdd_sub["fe_num"] == 1]["logit_msd"].values
rec_m = mdd_sub[mdd_sub["fe_num"] == rec_val]["logit_msd"].values
if len(fe_m) > 5 and len(rec_m) > 5:
    _, p_fe = mannwhitneyu(fe_m, rec_m, alternative="two-sided")
    print(f"  First-Episode vs Recurrent MDD logit: {fe_m.mean():.3f} vs {rec_m.mean():.3f} (Mann-Whitney p={p_fe:.4f})")
    clin_summary["fe_vs_rec_p"] = float(p_fe)

# Correlations with HAMD, HAMA, Duration inside MDD (both raw & site-demeaned!)
for col, lbl in [("hamd_num", "HAMD total"), ("hama_num", "HAMA total"), ("dur_num", "Illness duration (mo)")]:
    sub_v = mdd_sub[["Site", "logit_msd", col]].dropna()
    if len(sub_v) > 20:
        r_raw, p_raw = spearmanr(sub_v["logit_msd"], sub_v[col])
        # Within-site demeaned Spearman (controls for site!)
        l_dm = sub_v["logit_msd"] - sub_v.groupby("Site")["logit_msd"].transform("mean")
        c_dm = sub_v[col] - sub_v.groupby("Site")[col].transform("mean")
        r_ws, p_ws = spearmanr(l_dm, c_dm)
        print(f"  {lbl:22s} (n={len(sub_v):3d}): raw rho={r_raw:+.4f} (p={p_raw:.4f}) | within-site rho={r_ws:+.4f} (p={p_ws:.4f})")
        clin_summary[col] = {"n": int(len(sub_v)), "raw_rho": float(r_raw), "raw_p": float(p_raw), "ws_rho": float(r_ws), "ws_p": float(p_ws)}


# ==============================================================================
# STUDY 2: MULTI-ATLAS x DUAL-GEOMETRY INPUT ABLATION TABLE (table_inputs.tex)
# ==============================================================================
print("\n=== STUDY 2: MULTI-ATLAS x DUAL-GEOMETRY INPUT ABLATION (MS-DiffNet Protocol) ===")
OUTER = {}
for h in UNIQUE_SITES:
    d = np.load(os.path.join(NESTED_DIR, f"outer_S{h:02d}.npz"))
    Z_s = svd_pack[f"Z_src_S{h:02d}"].copy().astype(np.float32)
    Z_t = svd_pack[f"Z_tgt_S{h:02d}"].copy().astype(np.float32)
    for v in range(8):
        rv = float(np.sqrt(np.mean(Z_s[:, v, :] ** 2)) + 1e-8)
        Z_s[:, v, :] /= rv; Z_t[:, v, :] /= rv
    OUTER[h] = {
        "tgt_idx": d["tgt_idx"], "Z_src": Z_s, "Z_tgt": Z_t,
        "y_src": d["y_src"].astype(np.float32), "y_tgt": d["y_tgt"].astype(np.int32),
        "sites_src": d["sites_src"].astype(np.int32),
    }

def prep_subset(Z_s, Z_t, s_s, uniq_s, v_idx, coral_r=12, fit_tgt=True):
    Zs = Z_s[:, v_idx, :].copy(); Zt = Z_t[:, v_idx, :].copy()
    V = len(v_idx)
    # Source RMS
    rms_s_list = []
    for s in uniq_s:
        m = (s_s == s); c = Zs[m] - Zs[m].mean(0, keepdims=True)
        rms = np.sqrt(np.mean(c ** 2, axis=(0, 2), keepdims=True)) + 1e-6
        Zs[m] /= rms; rms_s_list.append(rms)
    if fit_tgt:
        ct = Zt - Zt.mean(0, keepdims=True)
        Zt /= (np.sqrt(np.mean(ct ** 2, axis=(0, 2), keepdims=True)) + 1e-6)
    else:
        Zt /= np.mean(rms_s_list, axis=0)

    if coral_r > 0:
        for v in range(V):
            Xc_all = np.concatenate([Zs[s_s==s, v, :coral_r] - Zs[s_s==s, v, :coral_r].mean(0, keepdims=True) for s in uniq_s], axis=0)
            Sr = (Xc_all.T @ Xc_all) / len(Xc_all)
            er, vr = np.linalg.eigh(0.4*(np.trace(Sr)/coral_r)*np.eye(coral_r) + 0.6*Sr)
            Sr_sq = (vr*np.sqrt(np.maximum(er,1e-6)))@vr.T
            def ab(Xb):
                mu = Xb.mean(0, keepdims=True); Xc = Xb - mu; nb = len(Xc)
                Sk = (Xc.T @ Xc)/max(nb, 1); g = 0.6*(nb/(nb+40.0))
                ek, vk = np.linalg.eigh((1-g)*(np.trace(Sk)/coral_r)*np.eye(coral_r) + g*Sk)
                wt = nb/(nb+40.0)
                return ((1-wt)*Xc + wt*(Xc@((vk/np.sqrt(np.maximum(ek,1e-6)))@vk.T)@Sr_sq)) + mu
            for s in uniq_s:
                m = (s_s == s); Zs[m, v, :coral_r] = ab(Zs[m, v, :coral_r])
            if fit_tgt:
                Zt[:, v, :coral_r] = ab(Zt[:, v, :coral_r])
    return Zs, Zt

def run_view_subset(v_idx):
    V = len(v_idx)
    probs = np.zeros(N, dtype=np.float64)
    for h in UNIQUE_SITES:
        d = OUTER[h]; s_s = d["sites_src"]; uniq_s = sorted(np.unique(s_s).tolist()); K = len(uniq_s)
        sel_l, sel_r, sel_b = msd_sel["sel_comp_auc"][f"S{h:02d}"]
        Zs, Zt = prep_subset(d["Z_src"], d["Z_tgt"], s_s, uniq_s, v_idx, coral_r=sel_r, fit_tgt=True)
        Zs_t = torch.tensor(Zs, device=DEVICE); Zt_t = torch.tensor(Zt, device=DEVICE)
        y_s = d["y_src"]
        pos_l = [torch.tensor(np.where((s_s==s)&(y_s==1))[0], dtype=torch.long, device=DEVICE) for s in uniq_s]
        neg_l = [torch.tensor(np.where((s_s==s)&(y_s==0))[0], dtype=torch.long, device=DEVICE) for s in uniq_s]
        ws = np.array([np.sum(s_s==s)**0.5 for s in uniq_s], dtype=np.float32); ws /= ws.sum()
        ws_t = torch.tensor(ws, device=DEVICE)
        mids = torch.stack([0.5*(Zs_t[pos_l[k]].mean(0)+Zs_t[neg_l[k]].mean(0)) for k in range(K)], dim=0)
        sh = mids - torch.einsum("k,kvd->vd", ws_t, mids).unsqueeze(0)
        W = nn.Parameter(torch.zeros(V, D_FULL, device=DEVICE))
        opt = torch.optim.AdamW([W], lr=0.06)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110, eta_min=0.003)
        for _ in range(110):
            opt.zero_grad()
            lg = torch.einsum("nvd,vd->nv", Zs_t, W)
            loss = sum(ws_t[k]*F.softplus(-(lg[pos_l[k]].unsqueeze(1)-lg[neg_l[k]].unsqueeze(0))).mean() for k in range(K))
            pr = torch.einsum("kvd,vd->kv", sh, W)
            # Scale L2 per view consistently (l2_shared * (8/V) matches per-view penalty when loss is mean over V views!)
            (loss + sel_l*(torch.einsum("k,kv->", ws_t, pr.pow(2))/float(V)) + (2e-3 * 8.0 / float(V))*W.pow(2).sum()).backward()
            opt.step(); sch.step()
        with torch.no_grad():
            lgs = torch.einsum("nvd,vd->nv", Zs_t, W); lgt = torch.einsum("nvd,vd->nv", Zt_t, W)
            mid_s = 0.5*(torch.stack([lgs[pos_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True)+torch.stack([lgs[neg_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True))
            lgt = (lgt - mid_s).cpu().numpy()
            q = (1.0/(1.0+np.exp(-lgt))).mean(1, keepdims=True)
            w1 = q**1.5; w0 = (1.0-q)**1.5
            mu1 = (w1*lgt).sum(0,keepdims=True)/max(w1.sum(),1e-4); mu0 = (w0*lgt).sum(0,keepdims=True)/max(w0.sum(),1e-4)
            lgt = lgt - sel_b * 0.5 * (mu1 + mu0)
            probs[d["tgt_idx"]] = (1.0/(1.0+np.exp(-lgt))).mean(1)
    return probs

# Verified order: ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]
INPUT_SETS = [
    ("AAL-116 only (2 views)",          [0, 1]),
    ("CC200 only (2 views)",            [2, 3]),
    ("HO-112 only (2 views)",           [4, 5]),
    ("Dosenbach-160 only (2 views)",    [6, 7]),
    ("Fisher-z only (4 atlases)",       [0, 2, 4, 6]),
    ("Log-Euclidean only (4 atlases)",  [1, 3, 5, 7]),
    ("Full Dual-Geo Multi-Atlas (8v)",  [0, 1, 2, 3, 4, 5, 6, 7]),
]
input_results = {}
print(f"{'Input View Subset':34s} | {'Mac ACC/AUC/BA':>20s} | {'Pool ACC/AUC/BA':>20s} | {'DeLong vs Full':>17s} | {'Wilcox AUC(p)':>14s}")
print("-" * 116)
for iname, vidx in INPUT_SETS:
    pi = p_full if len(vidx) == 8 else run_view_subset(vidx)
    ev = eval_all(pi)
    input_results[iname] = ev
    if len(vidx) == 8:
        dl_s, wu_s = "       ---       ", "      ---     "
    else:
        da, pd_v = delong_p(y, p_full, pi)
        wu, pwu = site_w(p_full, pi, "auc")
        dl_s = f"{da:+5.2f}% (p={pd_v:.4f})"
        wu_s = f"{wu:+5.2f}%({pwu:.4f})"
    print(f"{iname:34s} | {ev['mac_acc']:5.2f}/{ev['mac_auc']:5.2f}/{ev['mac_ba']:5.2f}   | {ev['pool_acc']:5.2f}/{ev['pool_auc']:5.2f}/{ev['pool_ba']:5.2f}   | {dl_s:>17s} | {wu_s:>14s}")


# ==============================================================================
# STUDY 3: CLINICAL DEPLOYMENT SENSITIVITY (Online Inductive n_t=1 vs Small Unlabeled Batches n_t=16,32,64,Full)
# ==============================================================================
print("\n=== STUDY 3: CLINICAL DEPLOYMENT SENSITIVITY (Online Single-Subject n_t=1 vs Transductive Pool Size) ===")
# Pre-train each outer fold's W, mid_s, source RMS, and source AdaptDiffCORAL reference Sr_sq ONCE!
fold_models = {}
for h in UNIQUE_SITES:
    d = OUTER[h]; s_s = d["sites_src"]; uniq_s = sorted(np.unique(s_s).tolist()); K = len(uniq_s)
    sel_l, sel_r, sel_b = msd_sel["sel_comp_auc"][f"S{h:02d}"]
    Zs = d["Z_src"].copy()
    rms_s_list = []
    for s in uniq_s:
        m = (s_s == s); c = Zs[m] - Zs[m].mean(0, keepdims=True)
        rms = np.sqrt(np.mean(c ** 2, axis=(0, 2), keepdims=True)) + 1e-6
        Zs[m] /= rms; rms_s_list.append(rms)
    src_rms_mean = np.mean(rms_s_list, axis=0)
    Sr_sq_list = []
    for v in range(8):
        Xc_all = np.concatenate([Zs[s_s==s, v, :sel_r] - Zs[s_s==s, v, :sel_r].mean(0, keepdims=True) for s in uniq_s], axis=0)
        Sr = (Xc_all.T @ Xc_all) / len(Xc_all)
        er, vr = np.linalg.eigh(0.4*(np.trace(Sr)/sel_r)*np.eye(sel_r) + 0.6*Sr)
        Sr_sq = (vr * np.sqrt(np.maximum(er, 1e-6))) @ vr.T
        Sr_sq_list.append(Sr_sq)
        for s in uniq_s:
            m = (s_s == s); Xb = Zs[m, v, :sel_r]; mu = Xb.mean(0, keepdims=True); Xc = Xb - mu; nb = len(Xc)
            Sk = (Xc.T @ Xc)/max(nb, 1); g = 0.6*(nb/(nb+40.0))
            ek, vk = np.linalg.eigh((1-g)*(np.trace(Sk)/sel_r)*np.eye(sel_r) + g*Sk)
            wt = nb/(nb+40.0)
            Zs[m, v, :sel_r] = ((1-wt)*Xc + wt*(Xc@((vk/np.sqrt(np.maximum(ek,1e-6)))@vk.T)@Sr_sq)) + mu
    Zs_t = torch.tensor(Zs, device=DEVICE); y_s = d["y_src"]
    pos_l = [torch.tensor(np.where((s_s==s)&(y_s==1))[0], dtype=torch.long, device=DEVICE) for s in uniq_s]
    neg_l = [torch.tensor(np.where((s_s==s)&(y_s==0))[0], dtype=torch.long, device=DEVICE) for s in uniq_s]
    ws = np.array([np.sum(s_s==s)**0.5 for s in uniq_s], dtype=np.float32); ws /= ws.sum()
    ws_t = torch.tensor(ws, device=DEVICE)
    mids = torch.stack([0.5*(Zs_t[pos_l[k]].mean(0)+Zs_t[neg_l[k]].mean(0)) for k in range(K)], dim=0)
    sh = mids - torch.einsum("k,kvd->vd", ws_t, mids).unsqueeze(0)
    W = nn.Parameter(torch.zeros(8, D_FULL, device=DEVICE))
    opt = torch.optim.AdamW([W], lr=0.06)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110, eta_min=0.003)
    for _ in range(110):
        opt.zero_grad()
        lg = torch.einsum("nvd,vd->nv", Zs_t, W)
        loss = sum(ws_t[k]*F.softplus(-(lg[pos_l[k]].unsqueeze(1)-lg[neg_l[k]].unsqueeze(0))).mean() for k in range(K))
        pr = torch.einsum("kvd,vd->kv", sh, W)
        (loss + sel_l*(torch.einsum("k,kv->", ws_t, pr.pow(2))/8.0) + 2e-3*W.pow(2).sum()).backward()
        opt.step(); sch.step()
    with torch.no_grad():
        lgs = torch.einsum("nvd,vd->nv", Zs_t, W)
        mid_s = 0.5*(torch.stack([lgs[pos_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True)+torch.stack([lgs[neg_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True))
    fold_models[h] = {
        "W": W.detach().cpu().numpy(), "mid_s": mid_s.cpu().numpy(),
        "src_rms": src_rms_mean, "Sr_sq": Sr_sq_list, "sel_r": sel_r, "sel_b": sel_b
    }

deploy_results = {}
print(f"{'Deployment Mode':32s} | {'Mac ACC':>11s} {'Mac AUC':>11s} {'Mac BA':>11s} | {'Pool ACC':>11s} {'Pool AUC':>11s} {'Pool BA':>11s} | {'S20 AUC':>10s}")
print("-" * 124)

# Mode 0: Online Single-Subject Inductive (n_t = 1, ZERO target scans used!)
p_ind = np.zeros(N, dtype=np.float64)
for h in UNIQUE_SITES:
    fm = fold_models[h]; Zt = OUTER[h]["Z_tgt"] / fm["src_rms"]
    lgt = np.einsum("nvd,vd->nv", Zt, fm["W"]) - fm["mid_s"]
    p_ind[OUTER[h]["tgt_idx"]] = (1.0 / (1.0 + np.exp(-lgt))).mean(1)
ev_ind = eval_all(p_ind)
s20_ind = roc_auc_score(y[sites==20], p_ind[sites==20])*100
deploy_results["Online Inductive (n_t=1)"] = {**ev_ind, "s20_auc": float(s20_ind)}
print(f"{'Online Inductive (n_t = 1)':32s} | {ev_ind['mac_acc']:11.2f} {ev_ind['mac_auc']:11.2f} {ev_ind['mac_ba']:11.2f} | {ev_ind['pool_acc']:11.2f} {ev_ind['pool_auc']:11.2f} {ev_ind['pool_ba']:11.2f} | {s20_ind:10.2f}")

# Transductive batch sizes n_t in {16, 32, 64, full} averaged over 10 formal seeds!
for nt_cap in [16, 32, 64, 9999]:
    lbl = "Full Unlabeled Site (Transd.)" if nt_cap == 9999 else f"Unlabeled Batch n_t <= {nt_cap}"
    n_rep = 1 if nt_cap == 9999 else len(SEEDS)
    ms_list = []
    s20_list = []
    for ri in range(n_rep):
        rng = np.random.default_rng(SEEDS[ri])
        p_cur = np.zeros(N, dtype=np.float64)
        for h in UNIQUE_SITES:
            fm = fold_models[h]; Zt_all = OUTER[h]["Z_tgt"].copy()
            nt_tot = len(Zt_all)
            if nt_cap < nt_tot:
                pool_idx = rng.choice(nt_tot, size=nt_cap, replace=False)
            else:
                pool_idx = np.arange(nt_tot)
            # Fit RMS, AdaptDiffCORAL, and CondMid STRICTLY on the unlabeled adaptation batch pool_idx!
            Zt_pool = Zt_all[pool_idx]
            ct_p = Zt_pool - Zt_pool.mean(0, keepdims=True)
            rms_t = np.sqrt(np.mean(ct_p ** 2, axis=(0, 2), keepdims=True)) + 1e-6
            Zt_all /= rms_t
            Zt_pool = Zt_all[pool_idx]
            r = fm["sel_r"]; nb = len(pool_idx)
            for v in range(8):
                mu_p = Zt_pool[:, v, :r].mean(0, keepdims=True)
                Xc_p = Zt_pool[:, v, :r] - mu_p
                Sk = (Xc_p.T @ Xc_p) / max(nb, 1)
                g = 0.6 * (nb / (nb + 40.0))
                ek, vk = np.linalg.eigh((1.0 - g) * (np.trace(Sk) / r) * np.eye(r) + g * Sk)
                wt = nb / (nb + 40.0)
                M_map = ((vk / np.sqrt(np.maximum(ek, 1e-6))) @ vk.T) @ fm["Sr_sq"][v]
                Xc_all = Zt_all[:, v, :r] - mu_p
                Zt_all[:, v, :r] = ((1.0 - wt) * Xc_all + wt * (Xc_all @ M_map)) + mu_p
            lgt_all = np.einsum("nvd,vd->nv", Zt_all, fm["W"]) - fm["mid_s"]
            lgt_pool = lgt_all[pool_idx]
            q = (1.0 / (1.0 + np.exp(-lgt_pool))).mean(1, keepdims=True)
            w1 = q**1.5; w0 = (1.0-q)**1.5
            mu1 = (w1*lgt_pool).sum(0,keepdims=True)/max(w1.sum(),1e-4); mu0 = (w0*lgt_pool).sum(0,keepdims=True)/max(w0.sum(),1e-4)
            lgt_all = lgt_all - fm["sel_b"] * 0.5 * (mu1 + mu0)
            p_cur[OUTER[h]["tgt_idx"]] = (1.0 / (1.0 + np.exp(-lgt_all))).mean(1)
        ms_list.append(eval_all(p_cur))
        s20_list.append(roc_auc_score(y[sites==20], p_cur[sites==20])*100)
    rec = {}
    for k in ms_list[0].keys():
        vals = [x[k] for x in ms_list]
        rec[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if n_rep > 1 else 0.0)
    rec["s20_auc"] = (float(np.mean(s20_list)), float(np.std(s20_list, ddof=1)) if n_rep > 1 else 0.0)
    deploy_results[lbl] = rec
    def f2(t): return f"{t[0]:5.2f}" if t[1]==0 else f"{t[0]:5.2f}±{t[1]:4.2f}"
    print(f"{lbl:32s} | {f2(rec['mac_acc']):>11s} {f2(rec['mac_auc']):>11s} {f2(rec['mac_ba']):>11s} | {f2(rec['pool_acc']):>11s} {f2(rec['pool_auc']):>11s} {f2(rec['pool_ba']):>11s} | {f2(rec['s20_auc']):>10s}")

with open(os.path.join(OUT_DIR, "supplementary_studies.json"), "w") as f:
    json.dump({"clinical_subgroups": clin_summary, "input_ablation": input_results, "deployment_sensitivity": deploy_results}, f, indent=2)
print(f"\nALL 3 SUPPLEMENTARY STUDIES DONE in {time.time()-t0:.1f}s!")
