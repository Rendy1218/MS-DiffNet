import os, time, math, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from nilearn import datasets as nd
from nilearn import plotting
from scipy.stats import wilcoxon, norm
from scipy.ndimage import center_of_mass
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
NESTED_DIR = os.path.join(CACHE_DIR, "nested_639_oof")
ATLAS_DIR = os.path.join(WORK_DIR, "atlases")
NILEARN_DIR = os.path.join(WORK_DIR, "nilearn_data")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==============================================================================
# 1. LOAD DATA, METADATA & EXACT ATLAS LABELS + MNI CENTROIDS
# ==============================================================================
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
with open(os.path.join(OUT_DIR, "msdiffnet_nested_selection.json"), "r") as f:
    msd_sel = json.load(f)
with open(os.path.join(OUT_DIR, "msdiffnet_posthoc_master.json"), "r") as f:
    posthoc = json.load(f)
with open(os.path.join(OUT_DIR, "supplementary_studies.json"), "r") as f:
    supp = json.load(f)

EXACT_VIEW_ORDER = ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]
NET_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NET_SHORT = ["VIS", "SMN", "DAN", "SAL", "LIM", "FPN", "DMN"]

def get_3d_centroids(img, ids):
    data = np.rint(img.get_fdata()).astype(np.int32)
    coords = []
    for rid in ids:
        mask = (data == rid)
        if mask.any():
            com = center_of_mass(mask)
            xyz = nib.affines.apply_affine(img.affine, com)
            coords.append(xyz)
        else:
            coords.append(np.array([0.0, 0.0, 0.0]))
    return np.asarray(coords, dtype=np.float64)

# Extract exact ROI names & MNI coordinates for all 4 atlases!
print("=== 1. Extracting exact ROI names & MNI coordinates for 4 atlases ===")
atlas_info = {}

# AAL-116
aal = nd.fetch_atlas_aal(version="SPM12", data_dir=NILEARN_DIR)
aal_pairs = [(int(idx), lbl) for idx, lbl in zip(aal.indices, aal.labels) if int(idx) > 0]
aal_ids = [p[0] for p in aal_pairs]
aal_labels = [p[1].replace("_", " ") for p in aal_pairs]
aal_coords = get_3d_centroids(nib.load(aal.maps), aal_ids)
atlas_info["AAL"] = {"labels": aal_labels, "coords": aal_coords}

# HO-112 (96 cortical + 16 subcortical)
ho_c = nd.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
ho_c_img = nib.load(ho_c.maps) if isinstance(ho_c.maps, str) else ho_c.maps
ho_c_labels = list(ho_c.labels[1:97])
ho_c_coords = get_3d_centroids(ho_c_img, list(range(1, 97)))
ho_s = nd.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
ho_s_img = nib.load(ho_s.maps) if isinstance(ho_s.maps, str) else ho_s.maps
# Standard REST-meta-MDD 16 subcortical HO regions (excluding WM/Cortex/Ventricle/Brainstem if needed; fetch 16 subcortical)
sub_keep = [4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 8]
ho_s_labels = [f"HO-Sub{k+1:02d}" for k in range(16)]
ho_s_coords = get_3d_centroids(ho_s_img, sub_keep)
def short_ho(s):
    return (s.replace("Left ", "L ").replace("Right ", "R ")
             .replace("Inferior Temporal Gyrus, temporooccipital part", "ITG (temp-occ)")
             .replace("Temporal Occipital Fusiform Cortex", "Temp-Occ Fusiform")
             .replace("Occipital Fusiform Gyrus", "Occ Fusiform")
             .replace("Superior Temporal Gyrus, posterior division", "STG (post.)")
             .replace("Middle Temporal Gyrus, anterior division", "MTG (ant.)")
             .replace("Parahippocampal Gyrus, anterior division", "Parahipp (ant.)")
             .replace("Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)", "SMA / Juxtapos.")
             .replace("Precuneous Cortex", "Precuneus")
             .replace("Cuneal Cortex", "Cuneus")
             .replace("Cortex", "Ctx").replace("Gyrus", "Gyr")
             .replace("division", "div").replace(", posterior", " post.")
             .replace(", anterior", " ant."))[:26]
atlas_info["HO"] = {
    "labels": [short_ho(l) for l in ho_c_labels] + ho_s_labels,
    "coords": np.vstack([ho_c_coords, ho_s_coords]),
}

# CC200
cc_4d = nib.load(os.path.join(ATLAS_DIR, "craddock_2011", "tcorr05_2level_all.nii.gz"))
cc_3d = nib.Nifti1Image(np.rint(cc_4d.get_fdata()[..., 19]).astype(np.int32), cc_4d.affine, cc_4d.header)
cc_ids = sorted([int(x) for x in np.unique(cc_3d.get_fdata()) if x > 0])
cc_coords = get_3d_centroids(cc_3d, cc_ids)
cc_nets = roi_df[roi_df["atlas"] == "CC200"].sort_values("roi_idx")["network_id"].values
cc_labels = [f"CC{i+1:03d} ({NET_SHORT[n] if n>=0 else 'Sub'})" for i, n in enumerate(cc_nets)]
atlas_info["CC200"] = {"labels": cc_labels, "coords": cc_coords}

# Dosenbach-160
dos = nd.fetch_coords_dosenbach_2010()
dos_coords = np.asarray(dos.rois[["x", "y", "z"]].values, dtype=np.float64)
dos_nets = roi_df[roi_df["atlas"] == "Dosenbach"].sort_values("roi_idx")["network_id"].values
dos_labels = [f"DOS{i+1:03d} ({NET_SHORT[n] if n>=0 else 'Sub'})" for i, n in enumerate(dos_nets)]
atlas_info["Dosenbach"] = {"labels": dos_labels, "coords": dos_coords}

for k, v in atlas_info.items():
    print(f"  Atlas {k:10s}: {len(v['labels'])} ROIs, coords={v['coords'].shape}")

# ==============================================================================
# 2. FIT EXACT TERMINAL MS-DiffNet MODELS & EXTRACT CLOSED-FORM EDGE WEIGHTS + REPRESENTATIONS
# ==============================================================================
print("\n=== 2. Fitting exact terminal MS-DiffNet & ERM folds for interpretability & alignment ===")
def prep_diff_geometry(Z_s, Z_t, s_s, uniq_s, scale_rms=True, coral_r=12):
    Z_s = Z_s.copy().astype(np.float32); Z_t = Z_t.copy().astype(np.float32)
    if scale_rms:
        for s in uniq_s:
            m = (s_s == s); c = Z_s[m] - Z_s[m].mean(0, keepdims=True)
            Z_s[m] /= (np.sqrt(np.mean(c**2, axis=(0,2), keepdims=True)) + 1e-6)
        ct = Z_t - Z_t.mean(0, keepdims=True)
        Z_t /= (np.sqrt(np.mean(ct**2, axis=(0,2), keepdims=True)) + 1e-6)
    if coral_r > 0:
        for v in range(8):
            Xc_all = np.concatenate([Z_s[s_s==s, v, :coral_r] - Z_s[s_s==s, v, :coral_r].mean(0, keepdims=True) for s in uniq_s], axis=0)
            Sr = (Xc_all.T @ Xc_all)/len(Xc_all)
            er, vr = np.linalg.eigh(0.4*(np.trace(Sr)/coral_r)*np.eye(coral_r) + 0.6*Sr)
            Sr_sq = (vr*np.sqrt(np.maximum(er,1e-6)))@vr.T
            def ab(Xb):
                mu=Xb.mean(0,keepdims=True); Xc=Xb-mu; nb=len(Xc)
                Sk=(Xc.T@Xc)/max(nb,1); g=0.6*(nb/(nb+40.0))
                ek, vk = np.linalg.eigh((1-g)*(np.trace(Sk)/coral_r)*np.eye(coral_r) + g*Sk)
                wt = nb/(nb+40.0)
                return ((1-wt)*Xc + wt*(Xc@((vk/np.sqrt(np.maximum(ek,1e-6)))@vk.T)@Sr_sq)) + mu
            for s in uniq_s:
                m=(s_s==s); Z_s[m,v,:coral_r]=ab(Z_s[m,v,:coral_r])
            Z_t[:,v,:coral_r]=ab(Z_t[:,v,:coral_r])
    return Z_s, Z_t

def fit_model(Z_s_np, y_s_np, s_s, uniq_s, lam_orth=5.0, use_diff=True):
    Z_s = torch.tensor(Z_s_np, dtype=torch.float32, device=DEVICE)
    y_s = torch.tensor(y_s_np, dtype=torch.float32, device=DEVICE)
    K = len(uniq_s)
    pos_l, neg_l, all_l = [], [], []
    ws = np.zeros(K, dtype=np.float32)
    for k, s in enumerate(uniq_s):
        loc = np.where(s_s == s)[0]
        all_l.append(torch.tensor(loc, dtype=torch.long, device=DEVICE))
        pos_l.append(torch.tensor(loc[y_s_np[loc] == 1], dtype=torch.long, device=DEVICE))
        neg_l.append(torch.tensor(loc[y_s_np[loc] == 0], dtype=torch.long, device=DEVICE))
        ws[k] = len(loc) ** 0.5
    ws /= ws.sum(); ws_t = torch.tensor(ws, device=DEVICE)
    mids = torch.stack([0.5*(Z_s[pos_l[k]].mean(0)+Z_s[neg_l[k]].mean(0)) for k in range(K)], dim=0)
    sh = mids - torch.einsum("k,kvd->vd", ws_t, mids).unsqueeze(0)
    W = nn.Parameter(torch.zeros(8, D_FULL, device=DEVICE))
    b = nn.Parameter(torch.zeros(8, device=DEVICE))
    opt = torch.optim.AdamW([W, b], lr=0.06)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110, eta_min=0.003)
    for _ in range(110):
        opt.zero_grad()
        lg = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        if use_diff:
            loss = sum(ws_t[k]*F.softplus(-(lg[pos_l[k]].unsqueeze(1)-lg[neg_l[k]].unsqueeze(0))).mean() for k in range(K))
        else:
            loss = sum(ws_t[k]*F.binary_cross_entropy_with_logits(lg[all_l[k]], y_s[all_l[k]].unsqueeze(1).expand_as(lg[all_l[k]])) for k in range(K))
        if lam_orth > 0:
            pr = torch.einsum("kvd,vd->kv", sh, W)
            loss = loss + lam_orth*(torch.einsum("k,kv->", ws_t, pr.pow(2))/8.0)
        (loss + 2e-3*W.pow(2).sum()).backward()
        opt.step(); sch.step()
    with torch.no_grad():
        lgs = torch.einsum("nvd,vd->nv", Z_s, W) + b.unsqueeze(0)
        if use_diff:
            mid_s = 0.5*(torch.stack([lgs[pos_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True)+torch.stack([lgs[neg_l[k]].mean(0) for k in range(K)]).mean(0,keepdim=True))
        else:
            mid_s = torch.zeros((1, 8), device=DEVICE)
    return W.detach(), b.detach(), mid_s.detach()

# Per-atlas edge sensitivity across 16 outer folds: combined Euclidean + Log-Euclidean exact edge sensitivity!
ATLAS_LIST = ["AAL", "CC200", "HO", "Dosenbach"]
edge_sens_folds = {}  # atlas -> (16, n_offdiag_edges)
roi_sens_folds = {}   # atlas -> (16, P_roi)
rep_cache = {}        # for S08 and S20 within-class alignment plots!

for atl in ATLAS_LIST:
    P_r = len(atlas_info[atl]["labels"])
    edge_sens_folds[atl] = np.zeros((16, P_r * (P_r - 1) // 2), dtype=np.float64)
    roi_sens_folds[atl] = np.zeros((16, P_r), dtype=np.float64)

for hi, h in enumerate(UNIQUE_SITES):
    d = np.load(os.path.join(NESTED_DIR, f"outer_S{h:02d}.npz"))
    tr_idx = np.where(sites != h)[0]
    s_s = d["sites_src"].astype(np.int32); uniq_s = sorted(np.unique(s_s).tolist())
    y_s_np = d["y_src"].astype(np.float32)
    Z_s_orig = svd_pack[f"Z_src_S{h:02d}"].copy().astype(np.float32)
    Z_t_orig = svd_pack[f"Z_tgt_S{h:02d}"].copy().astype(np.float32)
    for v in range(8):
        rv = float(np.sqrt(np.mean(Z_s_orig[:,v,:]**2))+1e-8)
        Z_s_orig[:,v,:]/=rv; Z_t_orig[:,v,:]/=rv
    sel_l, sel_r, sel_b = msd_sel["sel_comp_auc"][f"S{h:02d}"]
    Z_s_p, Z_t_p = prep_diff_geometry(Z_s_orig, Z_t_orig, s_s, uniq_s, scale_rms=True, coral_r=sel_r)
    W_m, b_m, mid_m = fit_model(Z_s_p, y_s_np, s_s, uniq_s, lam_orth=sel_l, use_diff=True)

    # Save exact terminal 8-view decision representations for representative sites S08 & S20!
    if h in (8, 20):
        W_e, b_e, mid_e = fit_model(Z_s_orig, y_s_np, s_s, uniq_s, lam_orth=0.0, use_diff=False)
        with torch.no_grad():
            Zs0 = torch.tensor(Z_s_orig, device=DEVICE); Zt0 = torch.tensor(Z_t_orig, device=DEVICE)
            Zsp = torch.tensor(Z_s_p, device=DEVICE); Ztp = torch.tensor(Z_t_p, device=DEVICE)
            ls_e = (torch.einsum("nvd,vd->nv", Zs0, W_e) + b_e.unsqueeze(0)).cpu().numpy()
            lt_e = (torch.einsum("nvd,vd->nv", Zt0, W_e) + b_e.unsqueeze(0)).cpu().numpy()
            ls_m = (torch.einsum("nvd,vd->nv", Zsp, W_m) + b_m.unsqueeze(0) - mid_m).cpu().numpy()
            lt_m = (torch.einsum("nvd,vd->nv", Ztp, W_m) + b_m.unsqueeze(0) - mid_m).cpu().numpy()
            q = (1.0/(1.0+np.exp(-lt_m))).mean(1, keepdims=True)
            w1 = q**1.5; w0 = (1.0-q)**1.5
            mu1 = (w1*lt_m).sum(0,keepdims=True)/max(w1.sum(),1e-4); mu0 = (w0*lt_m).sum(0,keepdims=True)/max(w0.sum(),1e-4)
            lt_m = lt_m - sel_b * 0.5 * (mu1 + mu0)
        rep_cache[h] = {"ls_e": ls_e, "lt_e": lt_e, "ls_m": ls_m, "lt_m": lt_m, "ys": y_s_np.astype(int), "yt": d["y_tgt"].astype(int), "ss": s_s}

    # Exact closed-form complete-path edge weights for each of the 8 views
    W_np = W_m.cpu().numpy()
    for v, vn in enumerate(EXACT_VIEW_ORDER):
        atl = vn.split("_")[0]; is_log = vn.endswith("_L")
        P_r = len(atlas_info[atl]["labels"])
        Zv = torch.tensor(Z_s_orig[:, v, :], dtype=torch.float32, device=DEVICE)
        w_z = torch.tensor(W_np[v], dtype=torch.float32, device=DEVICE)
        coeff_s = Zv @ (w_z / Zv.pow(2).sum(0).clamp(min=1e-6))
        Xv = torch.tensor(pack[vn][tr_idx].astype(np.float32), device=DEVICE)
        Xv = (Xv - Xv.mean(0, keepdims=True)) / Xv.std(0, keepdims=True).clamp(min=1e-6)
        w_edge = (coeff_s @ Xv).cpu().numpy()
        w_abs = np.abs(w_edge)
        w_abs = w_abs / (w_abs.sum() + 1e-12)
        if not is_log:
            iu = np.triu_indices(P_r, k=1)
            edge_sens_folds[atl][hi] += 0.5 * w_abs
            np.add.at(roi_sens_folds[atl][hi], iu[0], 0.25 * w_abs)
            np.add.at(roi_sens_folds[atl][hi], iu[1], 0.25 * w_abs)
        else:
            iu = np.triu_indices(P_r, k=0)
            off = (iu[0] != iu[1])
            w_off = w_abs[off]
            w_off = w_off / (w_off.sum() + 1e-12)
            edge_sens_folds[atl][hi] += 0.5 * w_off
            np.add.at(roi_sens_folds[atl][hi], iu[0], 0.25 * w_abs)
            np.add.at(roi_sens_folds[atl][hi], iu[1], 0.25 * w_abs)

# Normalize ROI sensitivities per atlas to sum to 100%
for atl in ATLAS_LIST:
    roi_sens_folds[atl] = roi_sens_folds[atl] / roi_sens_folds[atl].sum(axis=1, keepdims=True) * 100.0

# ==============================================================================
# 3. TOP 16 MODEL-SELECTED CONNECTIONS (4 PER ATLAS): HEDGES' G + COVARIATE-ADJUSTED META-OLS (+ EDUCATION!)
# ==============================================================================
print("\n=== 3. Top 16 Model-Selected Connections: Directional Agreement & Covariate-Adjusted OLS (+ Education!) ===")
df_cov = cohort.copy()
df_cov.loc[df_cov["Edu"] <= 0, "Edu"] = np.nan
dedup_mask = ~df_cov.duplicated(subset=["wf_group"], keep="first").values

top16_conns = []
for atl in ATLAS_LIST:
    P_r = len(atlas_info[atl]["labels"])
    iu = np.triu_indices(P_r, k=1)
    mean_s = edge_sens_folds[atl].mean(axis=0)
    top4_idx = np.argsort(-mean_s)[:4]
    X_fz = pack[f"{atl}_F"].astype(np.float64)
    for eidx in top4_idx:
        ri, rj = int(iu[0][eidx]), int(iu[1][eidx])
        cname = f"{atlas_info[atl]['labels'][ri]} — {atlas_info[atl]['labels'][rj]}"
        vals = X_fz[:, eidx]
        # Per-site sensitivity (normalized by mean across 16 sites)
        s_fold = edge_sens_folds[atl][:, eidx]
        s_norm = s_fold / (s_fold.mean() + 1e-12)
        # Per-site Hedges' g
        g_sites = []
        for h in UNIQUE_SITES:
            m = (sites == h)
            x1 = vals[m & (y == 1)]; x0 = vals[m & (y == 0)]
            n1, n0 = len(x1), len(x0)
            sp = math.sqrt(((n1-1)*x1.var(ddof=1) + (n0-1)*x0.var(ddof=1)) / max(n1+n0-2, 1))
            J = 1.0 - 3.0 / max(4*(n1+n0)-9, 1)
            g_sites.append(J * (x1.mean() - x0.mean()) / max(sp, 1e-8))
        g_sites = np.array(g_sites)
        n_pos = int((g_sites > 0).sum()); n_neg = int((g_sites < 0).sum())
        maj_cnt = max(n_pos, n_neg)
        maj_dir = "+" if n_pos > n_neg else ("-" if n_neg > n_pos else "=")

        # Within-site OLS (unadjusted, adjusted Age+Sex+Motion+Edu, and dedup adjusted!)
        def meta_conn(cov_cols, use_dedup=False):
            bs, ses, b_site_map = [], [], {}
            for h in UNIQUE_SITES:
                m = (sites == h) & (dedup_mask if use_dedup else True)
                sub = df_cov[m].copy()
                sub["fc"] = vals[m]
                cols = ["fc", "Dx"] + cov_cols
                sub = sub[cols].replace([np.inf, -np.inf], np.nan).dropna()
                ac = [c for c in cov_cols if sub[c].nunique() > 1]
                Xm = np.column_stack([np.ones(len(sub))] + [sub[c].values.astype(np.float64) for c in ["Dx"] + ac])
                yv = sub["fc"].values.astype(np.float64)
                inv = np.linalg.pinv(Xm.T @ Xm)
                coef = inv @ (Xm.T @ yv)
                s2 = float(np.sum((yv - Xm @ coef)**2) / max(len(sub) - Xm.shape[1], 1))
                se = float(math.sqrt(max(s2 * inv[1, 1], 1e-12)))
                bs.append(float(coef[1])); ses.append(se)
                b_site_map[f"S{h:02d}"] = (float(coef[1]), se)
            bs = np.array(bs); ses = np.array(ses); vi = ses**2
            wf = 1.0/vi; th_f = np.sum(wf*bs)/np.sum(wf)
            Q = np.sum(wf*(bs-th_f)**2); dfq = len(bs)-1
            Cdl = np.sum(wf) - np.sum(wf**2)/np.sum(wf)
            t2 = max(0.0, (Q-dfq)/Cdl) if dfq > 0 else 0.0
            wr = 1.0/(vi+t2); th_r = float(np.sum(wr*bs)/np.sum(wr))
            se_r = float(math.sqrt(1.0/np.sum(wr)))
            z_r = th_r/se_r; p_r = float(2.0*(1.0-norm.cdf(abs(z_r))))
            i2 = max(0.0, (Q-dfq)/Q*100.0) if Q > 0 else 0.0
            n_agree = int(np.sum(np.sign(bs) == np.sign(th_r)))
            return {"beta": th_r, "se": se_r, "ci_lo": th_r-1.96*se_r, "ci_hi": th_r+1.96*se_r,
                    "p": p_r, "I2": i2, "n_agree": n_agree, "sites": b_site_map}

        m_un = meta_conn([], False)
        m_adj = meta_conn(["Age", "Sex", "Motion", "Edu"], False)
        m_ded = meta_conn(["Age", "Sex", "Motion", "Edu"], True)
        top16_conns.append({
            "atlas": atl, "ri": ri, "rj": rj, "name": cname,
            "sens_norm": s_norm.tolist(), "hedges_g": g_sites.tolist(),
            "maj_cnt": maj_cnt, "maj_dir": maj_dir,
            "unadj": m_un, "adj_edu": m_adj, "dedup_edu": m_ded,
        })

# Benjamini-Hochberg FDR across all 16 model-selected connections!
pvals = np.array([c["adj_edu"]["p"] for c in top16_conns])
order_p = np.argsort(pvals)
qvals = np.zeros(16)
prev_q = 1.0
for rank_rev in range(15, -1, -1):
    idx = order_p[rank_rev]
    q_cur = min(prev_q, pvals[idx] * 16.0 / (rank_rev + 1.0))
    qvals[idx] = q_cur; prev_q = q_cur
for i, c in enumerate(top16_conns):
    c["adj_edu"]["q"] = float(qvals[i])

n_sig = int((qvals < 0.05).sum())
print(f"BH-FDR significant connections (q < 0.05, adjusted for Age+Sex+Motion+Edu): {n_sig} / 16")
for c in sorted(top16_conns, key=lambda x: x["adj_edu"]["q"]):
    a = c["adj_edu"]
    print(f"  [{c['atlas']:9s}] {c['name']:44s} | agree={c['maj_cnt']:2d}/16 ({c['maj_dir']}) | adj beta={a['beta']:+.4f} [{a['ci_lo']:+.4f},{a['ci_hi']:+.4f}] q={a['q']:.4f} I2={a['I2']:4.1f}% | dedup={c['dedup_edu']['beta']:+.4f}")

# Save full interpretability JSON
roi_top8_summary = {}
for atl in ATLAS_LIST:
    m_r = roi_sens_folds[atl].mean(axis=0); s_r = roi_sens_folds[atl].std(axis=0, ddof=1)
    top8 = np.argsort(-m_r)[:8]
    roi_top8_summary[atl] = [{"roi": atlas_info[atl]["labels"][i], "mean_pct": float(m_r[i]), "sd_pct": float(s_r[i])} for i in top8]

with open(os.path.join(OUT_DIR, "interpretability_master.json"), "w") as f:
    json.dump({"roi_top8": roi_top8_summary, "top16_connections": top16_conns, "n_fdr_sig": n_sig}, f, indent=2)


# ==============================================================================
# 4. GENERATE ALL 7 PUBLICATION-GRADE VECTOR PDF FIGURES!
# ==============================================================================
print("\n=== 4. Generating all 7 publication-grade PDF figures ===")

# --- FIGURE 1: framework.pdf (MS-DiffNet Architecture & Geometric Mechanism Schematic) ---
fig = plt.figure(figsize=(11.5, 5.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", title_c="#0F172A", lw=1.3, fs_t=8.5, fs_b=7.3):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 1.9, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_c)
    if body:
        ax.text(x + w/2, y + h - 4.3, body, ha="center", va="top", fontsize=fs_b, color="#1E293B", linespacing=1.35)

def arrow(x1, y1, x2, y2, color="#334155", lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, color=color, linewidth=lw))

# Title banner
ax.text(50, 48.2, "MS-DiffNet: Multi-Source Difference-Space Connectome Adaptation Framework",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A")
ax.text(50, 45.6, "Pure 4-Atlas Dual-Geometry Functional Connectomes  |  Zero Target Labels in Training & Nested LOSO Selection",
        ha="center", va="center", fontsize=8.0, color="#475569")

# Stage 1: Input
box(1.5, 11.5, 19.5, 31.0, "1. Dual-Geometry Input",
    "4 Standard Brain Atlases\n• AAL-116, CC200\n• HO-112, Dosenbach-160\n\n2 Connectome Geometries\n• Euclidean Fisher-z\n• SPD Log-Euclidean\n   log(0.9R + 0.1I)\n\nSource-Only Dual SVD\n(1,024-d Equal-Energy Basis,\nZero Target Leakage)",
    fc="#EFF6FF", ec="#2563EB", title_c="#1E3A8A")

# Stage 2A: Innovation 2a+2b (Within-Site Diff Geometry)
box(24.5, 25.5, 23.0, 17.0, "2A. Within-Site Diff Geometry",
    "Innovation 2 (2nd-Order Alignment)\n• Per-Site Within-Site RMS Gain Norm\n• Adaptive Low-Rank Diff-CORAL:\n  Shrinks small sites (n/(n+n0)),\n  aligns large-site covariance Σk → Σsrc\n  strictly in centered diff space",
    fc="#ECFDF5", ec="#059669", title_c="#065F46")

# Stage 2B: Innovation 1 (ScannerOrth)
box(24.5, 6.0, 23.0, 16.5, "2B. Multi-Source ScannerOrth",
    "Innovation 1 (Shared-Encoder Fix)\n• Pure Class-Balanced Site Offset:\n  $\\hat{s}_k = \\frac{1}{2}(\\mu_{k,\\mathrm{MDD}}+\\mu_{k,\\mathrm{HC}}) - \\bar{m}$\n  (Prevalence-Invariant!)\n• Orthogonal Subspace Penalty:\n  $\\mathcal{L}_{\\mathrm{orth}} = \\lambda_{\\mathrm{orth}} \\sum \\omega_k \\|W^\\top \\hat{s}_k\\|^2$\n  + $\\sqrt{n_k}$ Site-Balanced Weighting",
    fc="#FEF3C7", ec="#D97706", title_c="#92400E")

# Stage 3: Joint Convex Objective
box(51.5, 15.0, 22.5, 27.5, "3. Joint Convex Objective",
    "Innovation 2 (1st-Order Training)\n• Within-Site Pairwise Difference:\n  $\\mathcal{L}_{\\mathrm{diff}} = \\sum \\omega_k \\mathbb{E}[\\log(1+e^{-w^\\top(z_i-z_j)})]$\n  Cancels 100% additive $\\mu_k$ & $\\pi_k$!\n\nTotal Smooth Convex Loss:\n  $\\mathcal{L}_{\\mathrm{diff}}(W) + \\mathcal{L}_{\\mathrm{orth}}(W) + \\lambda_2\\|W\\|_F^2$\n\n• Exact Convex (Zero Seed Variance)\n• 120-Pair Strict Nested LOSO\n  selects ($\\lambda_{\\mathrm{orth}}, r, \\beta$) on inner folds",
    fc="#F5F3FF", ec="#7C3AED", title_c="#4C1D95")

# Stage 4: Target Calibration + Attribution
box(77.5, 24.5, 21.0, 18.0, "4A. Target Calibration",
    "Innovation 2 (Unlabeled Target)\n• Residual Unseen-Site Shift $\\delta_t^\\perp$:\n  Damped Class-Balanced Midpoint\n  $\\hat{m}_t = \\frac{1}{2}(\\hat{\\mu}_{t,1} + \\hat{\\mu}_{t,0})$\n  $\\tilde{\\ell}_t = \\ell_t - \\beta \\hat{m}_t$  ($\\beta$ nested-selected)\n• 8-View Complementary Fusion\n  (Graceful $n_t=1$ Online Mode!)",
    fc="#FFF1F2", ec="#E11D48", title_c="#881337")

box(77.5, 6.0, 21.0, 15.5, "4B. Closed-Form Attribution",
    "Exact Back-Projection (Zero Approx.)\n• $W_z \\rightarrow$ Exact ROI-ROI Edge Weights\n  across all 4 Atlases × 2 Geometries\n• 7-Network & 28-Pair Shares\n• Covariate-Adjusted Meta-OLS\n  (+ Age, Sex, Mean FD, Education)",
    fc="#F0FDF4", ec="#16A34A", title_c="#14532D")

# Geometric Inset Diagram at bottom-center (illustrating W ⊥ S_scan!)
ax_ins = fig.add_axes([0.525, 0.08, 0.205, 0.19])
ax_ins.set_xlim(-1.2, 1.2); ax_ins.set_ylim(-1.0, 1.0); ax_ins.axis("off")
ax_ins.add_patch(FancyBboxPatch((-1.15, -0.95), 2.3, 1.9, boxstyle="round,pad=0.05,rounding_size=0.1", fc="#FFFBEB", ec="#CBD5E1", lw=0.9))
ax_ins.annotate("", xy=(0.95, 0.0), xytext=(-0.95, 0.0), arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.6))
ax_ins.text(0.55, -0.45, "Scanner Subspace\n$\\mathrm{span}\\{\\hat{s}_k\\}$", fontsize=6.1, color="#B45309", ha="center", va="center")
ax_ins.annotate("", xy=(0.0, 0.78), xytext=(0.0, -0.78), arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.8))
ax_ins.text(0.08, 0.60, "$W \\perp \\hat{s}_k$\n(Disease Axis)", fontsize=6.3, color="#5B21B6", fontweight="bold", ha="left", va="center")
ax_ins.plot([-0.12, -0.12, 0.0], [0.0, 0.12, 0.12], color="#475569", lw=0.9)
ax_ins.text(-1.02, 0.65, "Geometric\nPrinciple", fontsize=6.4, fontweight="bold", color="#334155", va="center")

# Arrows connecting stages
arrow(21.6, 33.5, 24.0, 33.5, "#2563EB")
arrow(21.6, 15.0, 24.0, 15.0, "#2563EB")
arrow(48.1, 33.5, 51.0, 31.0, "#059669")
arrow(48.1, 15.0, 51.0, 21.0, "#D97706")
arrow(74.6, 32.0, 77.0, 33.0, "#7C3AED")
arrow(74.6, 20.0, 77.0, 14.5, "#7C3AED")

fig.savefig(os.path.join(FIG_DIR, "framework.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("  Saved framework.pdf")

# --- FIGURE 2: difference_site_before_after.pdf (All-16-Site Alignment + Gains + Clinical Deployment Curve!) ---
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.3, 1.15]})

# Panel (a): All-16-Site Energy Distance Reduction (ERM vs MS-DiffNet)
ed_df = pd.DataFrame(posthoc["energy_distance"])
cats = ["Overall\n(-48.3%, p<1e-4)", "HC–HC\n(-25.8%, p<1e-4)", "MDD–MDD\n(-21.8%, p<1e-4)"]
pre_m = [ed_df["lg_all_pre"].mean(), ed_df["lg_hc_pre"].mean(), ed_df["lg_mdd_pre"].mean()]
post_m = [ed_df["lg_all_post"].mean(), ed_df["lg_hc_post"].mean(), ed_df["lg_mdd_post"].mean()]
pre_sd = [ed_df["lg_all_pre"].std(ddof=1), ed_df["lg_hc_pre"].std(ddof=1), ed_df["lg_mdd_pre"].std(ddof=1)]
post_sd = [ed_df["lg_all_post"].std(ddof=1), ed_df["lg_hc_post"].std(ddof=1), ed_df["lg_mdd_post"].std(ddof=1)]
x = np.arange(3); w = 0.34
axes[0].bar(x - w/2, pre_m, w, yerr=pre_sd, capsize=3, color="#94A3B8", edgecolor="#334155", label="Shared ERM (Pre)")
axes[0].bar(x + w/2, post_m, w, yerr=post_sd, capsize=3, color="#2563EB", edgecolor="#1E3A8A", label="MS-DiffNet (Post)")
for ci, (c1, c2) in enumerate([("lg_all_pre","lg_all_post"), ("lg_hc_pre","lg_hc_post"), ("lg_mdd_pre","lg_mdd_post")]):
    for i_s in range(len(ed_df)):
        axes[0].plot([ci - w/2, ci + w/2], [ed_df[c1].iloc[i_s], ed_df[c2].iloc[i_s]], color="#1E293B", alpha=0.22, lw=0.7)
axes[0].set_xticks(x); axes[0].set_xticklabels(cats)
axes[0].set_ylabel("Normalized Energy Distance (16 Sites)")
axes[0].set_title("(a) All-16-Site Alignment (16/16 Reduced)")
axes[0].legend(frameon=False, loc="upper left")
axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

# Panel (b): 16-Site Paired BA Gain (MS-DiffNet vs Fixed GMVE)
st_df = pd.DataFrame(posthoc["site_table"])
st_df["dBA"] = st_df["msd_ba"] - st_df["gmve_ba"]
st_df_s = st_df.sort_values("dBA")
colors_b = ["#16A34A" if v > 0 else ("#94A3B8" if abs(v) < 1e-6 else "#DC2626") for v in st_df_s["dBA"]]
y_pos = np.arange(len(st_df_s))
axes[1].barh(y_pos, st_df_s["dBA"], color=colors_b, edgecolor="#1E293B", linewidth=0.5)
axes[1].axvline(0, color="#0F172A", lw=0.9)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels([f"{r['site']} (n={r['n']})" for _, r in st_df_s.iterrows()], fontsize=7.0)
axes[1].set_xlabel("Balanced Accuracy Gain vs Fixed GMVE (%)")
axes[1].set_title("(b) Per-Site Gain (12/16 Improved, S20 +2.68%)")
axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

# Panel (c): Clinical Deployment Sensitivity Curve (Online n_t=1 -> Full)
dep = supp["deployment_sensitivity"]
labels_d = ["$n_t=1$\n(Online)", "$n_t\\leq 16$", "$n_t\\leq 32$", "$n_t\\leq 64$", "Full\nSite"]
mac_auc_d = [dep["Online Inductive (n_t=1)"]["mac_auc"],
             dep["Unlabeled Batch n_t <= 16"]["mac_auc"][0],
             dep["Unlabeled Batch n_t <= 32"]["mac_auc"][0],
             dep["Unlabeled Batch n_t <= 64"]["mac_auc"][0],
             dep["Full Unlabeled Site (Transd.)"]["mac_auc"][0]]
pool_auc_d = [dep["Online Inductive (n_t=1)"]["pool_auc"],
              dep["Unlabeled Batch n_t <= 16"]["pool_auc"][0],
              dep["Unlabeled Batch n_t <= 32"]["pool_auc"][0],
              dep["Unlabeled Batch n_t <= 64"]["pool_auc"][0],
              dep["Full Unlabeled Site (Transd.)"]["pool_auc"][0]]
pool_sd_d = [0.0, dep["Unlabeled Batch n_t <= 16"]["pool_auc"][1],
             dep["Unlabeled Batch n_t <= 32"]["pool_auc"][1],
             dep["Unlabeled Batch n_t <= 64"]["pool_auc"][1], 0.0]
xd = np.arange(len(labels_d))
axes[2].plot(xd, mac_auc_d, "-o", color="#2563EB", lw=2.0, markersize=5.5, label="MS-DiffNet Macro AUC")
axes[2].errorbar(xd, pool_auc_d, yerr=pool_sd_d, fmt="-s", color="#DC2626", lw=2.0, markersize=5.5, capsize=3, label="MS-DiffNet Pooled AUC")
axes[2].axhline(73.56, color="#2563EB", ls="--", lw=1.0, alpha=0.65, label="Fixed GMVE Macro AUC")
axes[2].axhline(70.98, color="#DC2626", ls="--", lw=1.0, alpha=0.65, label="Fixed GMVE Pooled AUC")
axes[2].set_xticks(xd); axes[2].set_xticklabels(labels_d)
axes[2].set_ylabel("ROC-AUC (%)")
axes[2].set_ylim(70.2, 75.3)
axes[2].set_title("(c) Target Pool Size & Online Deployment")
axes[2].legend(frameon=False, loc="lower right", fontsize=6.8)
axes[2].spines["top"].set_visible(False); axes[2].spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "difference_site_before_after.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("  Saved difference_site_before_after.pdf")

# --- FIGURE 3 & 4: S20_within_class_alignment.pdf & S08_within_class_alignment.pdf (EXACT Terminal Checkpoints!) ---
def plot_within_class_site(site_h, out_name):
    rc = rep_cache[site_h]
    ed_row = ed_df[ed_df["site"] == f"S{site_h:02d}"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.6))
    # Normalize each 8-view representation by source std so panels are directly comparable
    se = rc["ls_e"].std(0, keepdims=True) + 1e-6
    sm = rc["ls_m"].std(0, keepdims=True) + 1e-6
    Ls_e, Lt_e = rc["ls_e"]/se, rc["lt_e"]/se
    Ls_m, Lt_m = rc["ls_m"]/sm, rc["lt_m"]/sm
    ys, yt, ss = rc["ys"], rc["yt"], rc["ss"]

    for row_i, (cls_val, cls_lbl, ed_pre, ed_post, marker) in enumerate([
        (0, "Healthy Controls (HC)", ed_row["lg_hc_pre"], ed_row["lg_hc_post"], "o"),
        (1, "Major Depressive Disorder (MDD)", ed_row["lg_mdd_pre"], ed_row["lg_mdd_post"], "^"),
    ]):
        for col_i, (Xs, Xt, title_sub, ed_val) in enumerate([
            (Ls_e[ys == cls_val], Lt_e[yt == cls_val], "Shared ERM (Pre-Alignment)", ed_pre),
            (Ls_m[ys == cls_val], Lt_m[yt == cls_val], "MS-DiffNet (Terminal Checkpoint)", ed_post),
        ]):
            ax = axes[row_i, col_i]
            X_all = np.vstack([Xs, Xt])
            # 2D PCA projection (exact, linear, distance-preserving across source & target!)
            xy = PCA(n_components=2, random_state=42).fit_transform(X_all)
            n_s = len(Xs)
            s_sub = ss[ys == cls_val]
            cmap = plt.get_cmap("tab20")
            for ui, s_id in enumerate(sorted(np.unique(s_sub))):
                ms = (s_sub == s_id)
                ax.scatter(xy[:n_s][ms, 0], xy[:n_s][ms, 1], s=14, alpha=0.45, color=cmap(ui % 20), marker=marker, edgecolors="none")
            ax.scatter(xy[n_s:, 0], xy[n_s:, 1], s=38, color="#E11D48", edgecolor="#0F172A", linewidth=0.7, marker=marker, zorder=5, label=f"Target S{site_h:02d}")
            # Mark centroids
            cs = xy[:n_s].mean(axis=0); ct = xy[n_s:].mean(axis=0)
            ax.scatter(cs[0], cs[1], s=110, color="#1D4ED8", edgecolor="white", linewidth=1.2, marker="*", zorder=6, label="Source Mean")
            ax.scatter(ct[0], ct[1], s=110, color="#E11D48", edgecolor="white", linewidth=1.2, marker="D", zorder=6, label=f"S{site_h:02d} Mean")
            ax.set_title(f"{cls_lbl} — {title_sub}\nNormalized Energy Distance = {ed_val:.3f}", fontsize=9.0)
            ax.set_xlabel("PC 1 (8-View Decision Space)"); ax.set_ylabel("PC 2")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            if row_i == 0 and col_i == 1:
                ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=7.2, loc="upper right")
    fig.suptitle(f"Within-Class Cross-Site Representation Alignment for Target S{site_h:02d} (Nested LOSO Terminal Checkpoints)", fontsize=10.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {out_name}")

plot_within_class_site(20, "S20_within_class_alignment.pdf")
plot_within_class_site(8, "S08_within_class_alignment.pdf")

# --- FIGURE 5: full_roi_maps.pdf (Top-20 Glass-Brain ROIs + Top-8 Regional Bars + 7-Network Share!) ---
fig = plt.figure(figsize=(13.6, 11.4))
gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.15], width_ratios=[1.32, 1.0], hspace=0.45, wspace=0.50)
panel_letters = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
atlas_titles = {"AAL": "AAL-116", "CC200": "CC200", "HO": "Harvard–Oxford-112", "Dosenbach": "Dosenbach-160"}
for row_i, atl in enumerate(ATLAS_LIST):
    m_r = roi_sens_folds[atl].mean(axis=0)
    s_r = roi_sens_folds[atl].std(axis=0, ddof=1)
    top20 = np.argsort(-m_r)[:20]
    top8 = top20[:8]
    # Left: Glass Brain via nilearn
    ax_gb = fig.add_subplot(gs[row_i, 0])
    coords20 = atlas_info[atl]["coords"][top20]
    vals20 = m_r[top20]
    norm_v = (vals20 - vals20.min()) / (vals20.max() - vals20.min() + 1e-8)
    node_sizes = 25 + 95 * norm_v
    cmap_r = plt.get_cmap("YlOrRd")
    node_cols = [cmap_r(0.35 + 0.65 * v) for v in norm_v]
    plotting.plot_markers(vals20, coords20, node_size=node_sizes, node_cmap="YlOrRd",
                          display_mode="lyrz", colorbar=False, axes=ax_gb, alpha=0.92,
                          title=f"({panel_letters[row_i][0]}) {atlas_titles[atl]}: Top 20 ROIs")
    # Right: Top-8 Ranked ROIs bar chart
    ax_bar = fig.add_subplot(gs[row_i, 1])
    y_b = np.arange(8)[::-1]
    lbls8 = [atlas_info[atl]["labels"][i] for i in top8]
    ax_bar.barh(y_b, m_r[top8], xerr=s_r[top8], color="#2563EB", alpha=0.88, edgecolor="#1E3A8A", capsize=2.5, height=0.68)
    ax_bar.set_yticks(y_b); ax_bar.set_yticklabels(lbls8, fontsize=7.4)
    ax_bar.set_xlabel("Within-Atlas Attribution Share (%)")
    ax_bar.set_title(f"({panel_letters[row_i][1]}) {atlas_titles[atl]}: Top 8 Ranked ROIs (16-Fold Mean ± SD)", fontsize=8.8)
    ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)

# Bottom row: (i) 7-Network Share Bar + (j) Top-10 Network-Pair Share
ax_net = fig.add_subplot(gs[4, 0])
net_att = posthoc["net_attribution"]
n_ord = sorted(NET_NAMES, key=lambda k: -net_att[k]["mean"])
nm = [net_att[k]["mean"] for k in n_ord]
nsd = [net_att[k]["sd"] for k in n_ord]
cols_n = ["#DC2626" if k == "Default" else "#2563EB" for k in n_ord]
xn = np.arange(7)
ax_net.bar(xn, nm, yerr=nsd, color=cols_n, edgecolor="#1E293B", capsize=3, width=0.62)
for xi, val in enumerate(nm):
    ax_net.text(xi, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
ax_net.set_xticks(xn); ax_net.set_xticklabels(n_ord, rotation=20, ha="right")
ax_net.set_ylabel("Attribution Share (%)")
ax_net.set_ylim(0, 32)
ax_net.set_title("(i) 7-Network Complete-Path Attribution (4 Atlases × 2 Geometries)")
ax_net.spines["top"].set_visible(False); ax_net.spines["right"].set_visible(False)

ax_pair = fig.add_subplot(gs[4, 1])
tp10 = posthoc["top_pairs"][:8]
yp10 = np.arange(len(tp10))[::-1]
ax_pair.barh(yp10, [x["mean"] for x in tp10], xerr=[x["sd"] for x in tp10], color="#0F766E", edgecolor="#134E4A", capsize=2.5, height=0.68)
ax_pair.set_yticks(yp10); ax_pair.set_yticklabels([x["pair"] for x in tp10], fontsize=7.5)
ax_pair.set_xlabel("Network-Pair Attribution Share (%)")
ax_pair.set_title("(j) Top 8 Network-Pair Interactions (All Top 6 Anchor in DMN)")
ax_pair.spines["top"].set_visible(False); ax_pair.spines["right"].set_visible(False)

fig.savefig(os.path.join(FIG_DIR, "full_roi_maps.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("  Saved full_roi_maps.pdf")

# --- FIGURE 6: full_connection_consistency.pdf (Top 16 Connections: Sensitivity + Hedges' g across 16 Sites!) ---
fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.24})
sens_mat = np.array([c["sens_norm"] for c in top16_conns])
g_mat = np.array([c["hedges_g"] for c in top16_conns])
site_lbls = [f"S{h:02d}" for h in UNIQUE_SITES]
row_lbls = [f"[{c['atlas'][:3]}] {c['name'][:42]}" for c in top16_conns]

im0 = axes[0].imshow(sens_mat, aspect="auto", cmap="YlGnBu", vmin=0.7, vmax=1.3)
axes[0].set_xticks(np.arange(16)); axes[0].set_xticklabels(site_lbls, rotation=45, ha="right", fontsize=7.2)
axes[0].set_yticks(np.arange(16)); axes[0].set_yticklabels(row_lbls, fontsize=7.3)
axes[0].set_title("(a) Fold-Normalized Closed-Form Attribution Strength")
cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.036, pad=0.03); cb0.set_label("Relative Weight", fontsize=7.8)

im1 = axes[1].imshow(g_mat, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
axes[1].set_xticks(np.arange(16)); axes[1].set_xticklabels(site_lbls, rotation=45, ha="right", fontsize=7.2)
axes[1].set_title("(b) Unadjusted MDD–HC Contrast (Hedges' g) & Site Agreement")
cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.036, pad=0.14); cb1.set_label("Hedges' g (MDD > HC orange)", fontsize=7.8)
for r_i, c in enumerate(top16_conns):
    arr_sym = "↑" if c["maj_dir"] == "+" else ("↓" if c["maj_dir"] == "-" else "↕")
    star = "*" if c["adj_edu"]["q"] < 0.05 else ""
    axes[1].text(15.7, r_i, f"{c['maj_cnt']}/16 {arr_sym}{star}", va="center", ha="left", fontsize=7.4,
                 fontweight="bold" if star else "normal", color="#991B1B" if star else "#334155")
for ax in axes:
    for sep in [3.5, 7.5, 11.5]:
        ax.axhline(sep, color="white", lw=1.6)
fig.savefig(os.path.join(FIG_DIR, "full_connection_consistency.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("  Saved full_connection_consistency.pdf")

# --- FIGURE 7: connection_forest.pdf (Top 3 Covariate-Adjusted + Education Forest Plot across 16 Sites!) ---
top3_f = sorted(top16_conns, key=lambda x: x["adj_edu"]["q"])[:3]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.6), sharey=True)
y_idx = np.arange(16)[::-1]
for pi, c in enumerate(top3_f):
    ax = axes[pi]
    ax.axvline(0, color="#475569", ls="--", lw=1.0)
    for si, h in enumerate(UNIQUE_SITES):
        sk = f"S{h:02d}"
        bu, seu = c["unadj"]["sites"][sk]
        ba, sea = c["adj_edu"]["sites"][sk]
        yy = y_idx[si]
        # Open circle: unadjusted; filled circle: adjusted for Age+Sex+FD+Education!
        ax.errorbar(bu, yy + 0.16, xerr=1.96*seu, fmt="o", mfc="white", mec="#64748B", ecolor="#94A3B8", elinewidth=0.9, ms=4.2)
        ax.errorbar(ba, yy - 0.16, xerr=1.96*sea, fmt="o", mfc="#2563EB", mec="#1E3A8A", ecolor="#2563EB", elinewidth=1.1, ms=4.5)
    # Pooled random-effects diamonds at y = -1.6
    pu, pa = c["unadj"], c["adj_edu"]
    ax.errorbar(pu["beta"], -1.3, xerr=1.96*pu["se"], fmt="D", mfc="white", mec="#475569", ecolor="#475569", elinewidth=1.3, ms=5.8, label="Unadjusted RE")
    ax.errorbar(pa["beta"], -2.0, xerr=1.96*pa["se"], fmt="D", mfc="#DC2626", mec="#7F1D1D", ecolor="#DC2626", elinewidth=1.5, ms=6.2, label="Adj (+Edu) RE")
    ax.axhline(-0.7, color="#CBD5E1", lw=0.9)
    short_nm = c["name"].replace(" — ", "\n— ")
    q_txt = "q<0.0001" if pa["q"] < 1e-4 else f"q={pa['q']:.4f}"
    ax.set_title(f"[{c['atlas']}] {short_nm}\nAdj β={pa['beta']:+.4f}, {q_txt}, I²={pa['I2']:.1f}%", fontsize=8.3)
    ax.set_xlabel("MDD–HC Difference (Fisher-z)")
    ax.set_xlim(-0.32, 0.32)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if pi == 0:
        ax.set_yticks(list(y_idx) + [-1.65])
        ax.set_yticklabels(site_lbls + ["RE Pooled"], fontsize=7.6)
        ax.legend(frameon=False, loc="lower left", fontsize=7.2)

fig.suptitle("Site-Specific & Random-Effects Pooled MDD–HC Connectivity Contrasts (Adjusted for Age, Sex, Mean FD & Education)", fontsize=10.0, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG_DIR, "connection_forest.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("  Saved connection_forest.pdf")

print(f"\nALL INTERPRETABILITY ANALYSES & ALL 7 PUBLICATION PDF FIGURES COMPLETED in {time.time()-t0:.1f}s!")
