import os, time, math, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from nilearn import datasets as nd
from nilearn import plotting
from scipy.ndimage import center_of_mass
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
NESTED_DIR = os.path.join(CACHE_DIR, "nested_639_oof")
ATLAS_DIR = os.path.join(WORK_DIR, "atlases")
NILEARN_DIR = os.path.join(WORK_DIR, "nilearn_data")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
FIG_DIR = os.path.join(OUT_DIR, "figures_v2")
os.makedirs(FIG_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# EDITORIAL VISUAL DESIGN SYSTEM (Matching & Surpassing Nature / Biology / Lancet)
# ==============================================================================
TEAL_DARK   = "#0F5C66"
TEAL_MAIN   = "#0F766E"
TEAL_SLATE  = "#2B7382"
TEAL_MID    = "#4F95A1"
TEAL_SOFT   = "#A4CDD4"
TEAL_PALE   = "#E6F4F3"
ICE_ZEBRA   = "#F4F8F9"
STEEL_BLUE  = "#4A7A9C"
SLATE_DARK  = "#1E293B"
SLATE_MID   = "#475569"
SLATE_LIGHT = "#94A3B8"
GRID_LIGHT  = "#E2E8F0"
SIENNA_DARK = "#8C4A22"
SIENNA_MAIN = "#B86B35"
CRIMSON_TGT = "#C94A4A"
SAND_PALE   = "#FBF2EA"

# Curated muted 16-site editorial palette (zero neon tab20 colors!)
SITE_PALETTE = [
    "#3B6E8C", "#6A9AB0", "#2F5E5B", "#52857C",
    "#6B9E78", "#8AB27E", "#998842", "#C4A35A",
    "#B37742", "#CC9466", "#8B5E4B", "#AD8575",
    "#5A6B7C", "#8392A0", "#766A8B", "#9A8FAD",
]

# Custom Colormaps matching original submission luxury aesthetic
CMAP_TEAL = LinearSegmentedColormap.from_list(
    "editorial_teal",
    ["#F4F9FA", "#CBE4E8", "#74B4BE", "#2B7A88", "#0F4C5C"],
    N=256,
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "editorial_div",
    ["#3D6B8E", "#7FA4BE", "#C9DBE8", "#F7F7F5", "#E8C7AC", "#C88552", "#9A5024"],
    N=256,
)
CMAP_BRAIN = LinearSegmentedColormap.from_list(
    "editorial_brain",
    ["#B8DCE0", "#5DA3AE", "#25707E", "#0B4350"],
    N=256,
)

def set_serif_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.2,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": SLATE_DARK,
        "axes.labelcolor": SLATE_DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def set_sans_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.4,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": SLATE_DARK,
        "axes.labelcolor": SLATE_DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

# ==============================================================================
# 1. LOAD OR COMPUTE CACHED DATA FOR FAST ITERATIVE RENDERING (<8s ON RERUN!)
# ==============================================================================
pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
cohort = pd.read_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"))
roi_df = pd.read_csv(os.path.join(WORK_DIR, "roi_to_network.csv"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
D_FULL = 1024
EXACT_VIEW_ORDER = ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]
ATLAS_LIST = ["AAL", "CC200", "HO", "Dosenbach"]
NET_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NET_DISPLAY = ["Visual", "Somatomotor", "Dorsal Attn", "Salience / VA", "Limbic", "Frontoparietal", "Default Mode"]
NET_SHORT = ["VIS", "SMN", "DAN", "SAL", "LIM", "FPN", "DMN"]

with open(os.path.join(OUT_DIR, "msdiffnet_nested_selection.json"), "r") as f:
    msd_sel = json.load(f)
with open(os.path.join(OUT_DIR, "msdiffnet_posthoc_master.json"), "r") as f:
    posthoc = json.load(f)
with open(os.path.join(OUT_DIR, "supplementary_studies.json"), "r") as f:
    supp = json.load(f)
with open(os.path.join(OUT_DIR, "interpretability_master.json"), "r") as f:
    interp = json.load(f)

RENDER_CACHE = os.path.join(OUT_DIR, "figure_render_cache.npz")
ATLAS_META_JSON = os.path.join(OUT_DIR, "atlas_meta_cache.json")

def get_3d_centroids(img, ids):
    data = np.rint(img.get_fdata()).astype(np.int32)
    coords = []
    for rid in ids:
        mask = (data == rid)
        if mask.any():
            com = center_of_mass(mask)
            coords.append(nib.affines.apply_affine(img.affine, com))
        else:
            coords.append(np.array([0.0, 0.0, 0.0]))
    return np.asarray(coords, dtype=np.float64)

if not (os.path.exists(RENDER_CACHE) and os.path.exists(ATLAS_META_JSON)):
    print("=== Computing & caching exact interpretability & representation arrays (one-time) ===")
    atlas_info = {}
    aal = nd.fetch_atlas_aal(version="SPM12", data_dir=NILEARN_DIR)
    aal_pairs = [(int(idx), lbl) for idx, lbl in zip(aal.indices, aal.labels) if int(idx) > 0]
    def pretty_aal(s):
        return (s.replace("_", " ")
                 .replace("Frontal Mid Orb", "Mid. OFC")
                 .replace("Frontal Inf Orb", "Inf. OFC")
                 .replace("Frontal Inf Tri", "IFG (tri.)")
                 .replace("Frontal Inf Oper", "IFG (oper.)")
                 .replace("Frontal Sup Medial", "Med. SFG")
                 .replace("Frontal Sup Orb", "Sup. OFC")
                 .replace("Temporal Inf", "Inf. Temporal")
                 .replace("Temporal Mid", "Mid. Temporal")
                 .replace("Temporal Sup", "Sup. Temporal")
                 .replace("Temporal Pole Sup", "Sup. Temp. Pole")
                 .replace("Temporal Pole Mid", "Mid. Temp. Pole")
                 .replace("Cerebelum", "Cerebellum")
                 .replace("Supp Motor Area", "SMA")
                 .replace("ParaHippocampal", "Parahippocampal")
                 .replace("Occipital Mid", "Mid. Occipital")
                 .replace("Occipital Inf", "Inf. Occipital")
                 .replace("Occipital Sup", "Sup. Occipital")
                 .replace("Parietal Sup", "Sup. Parietal")
                 .replace("Parietal Inf", "Inf. Parietal")
                 .replace(" L", " (L)").replace(" R", " (R)"))
    atlas_info["AAL"] = {
        "labels": [pretty_aal(p[1]) for p in aal_pairs],
        "coords": get_3d_centroids(nib.load(aal.maps), [p[0] for p in aal_pairs]).tolist(),
    }

    ho_c = nd.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
    ho_c_img = nib.load(ho_c.maps) if isinstance(ho_c.maps, str) else ho_c.maps
    ho_s = nd.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
    ho_s_img = nib.load(ho_s.maps) if isinstance(ho_s.maps, str) else ho_s.maps
    sub_keep = [4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 8]
    def short_ho(s):
        s = (s.replace("Left ", "L ").replace("Right ", "R ")
              .replace("Inferior Temporal Gyrus, temporooccipital part", "ITG (temp-occ.)")
              .replace("Temporal Occipital Fusiform Cortex", "Temp-Occ Fusiform")
              .replace("Occipital Fusiform Gyrus", "Occ. Fusiform")
              .replace("Superior Temporal Gyrus, posterior division", "STG (post.)")
              .replace("Middle Temporal Gyrus, anterior division", "MTG (ant.)")
              .replace("Middle Temporal Gyrus, posterior division", "MTG (post.)")
              .replace("Parahippocampal Gyrus, anterior division", "Parahipp. (ant.)")
              .replace("Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)", "SMA / Juxtapos.")
              .replace("Precuneous Cortex", "Precuneus")
              .replace("Cuneal Cortex", "Cuneus")
              .replace("Cingulate Gyrus, posterior division", "Post. Cingulate")
              .replace("Cingulate Gyrus, anterior division", "Ant. Cingulate")
              .replace("Frontal Orbital Cortex", "Orbitofrontal Ctx")
              .replace("Cortex", "Ctx").replace("Gyrus", "Gyr")
              .replace("division", "div.").replace(", posterior", " (post.)")
              .replace(", anterior", " (ant.)"))
        return s[:28]
    atlas_info["HO"] = {
        "labels": [short_ho(l) for l in list(ho_c.labels[1:97])] + [f"HO-Sub{k+1:02d}" for k in range(16)],
        "coords": np.vstack([get_3d_centroids(ho_c_img, list(range(1, 97))), get_3d_centroids(ho_s_img, sub_keep)]).tolist(),
    }

    cc_4d = nib.load(os.path.join(ATLAS_DIR, "craddock_2011", "tcorr05_2level_all.nii.gz"))
    cc_3d = nib.Nifti1Image(np.rint(cc_4d.get_fdata()[..., 19]).astype(np.int32), cc_4d.affine, cc_4d.header)
    cc_ids = sorted([int(x) for x in np.unique(cc_3d.get_fdata()) if x > 0])
    cc_nets = roi_df[roi_df["atlas"] == "CC200"].sort_values("roi_idx")["network_id"].values
    atlas_info["CC200"] = {
        "labels": [f"CC{i+1:03d} ({NET_SHORT[n] if n>=0 else 'Sub'})" for i, n in enumerate(cc_nets)],
        "coords": get_3d_centroids(cc_3d, cc_ids).tolist(),
    }

    dos = nd.fetch_coords_dosenbach_2010()
    dos_nets = roi_df[roi_df["atlas"] == "Dosenbach"].sort_values("roi_idx")["network_id"].values
    atlas_info["Dosenbach"] = {
        "labels": [f"DOS{i+1:03d} ({NET_SHORT[n] if n>=0 else 'Sub'})" for i, n in enumerate(dos_nets)],
        "coords": np.asarray(dos.rois[["x", "y", "z"]].values, dtype=np.float64).tolist(),
    }
    with open(ATLAS_META_JSON, "w") as f:
        json.dump(atlas_info, f)

    svd_pack = np.load(os.path.join(CACHE_DIR, f"outer16_exact_svd{D_FULL}.npz"))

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

    roi_sens_folds = {atl: np.zeros((16, len(atlas_info[atl]["labels"])), dtype=np.float64) for atl in ATLAS_LIST}
    net_pair_folds = np.zeros((16, 7, 7), dtype=np.float64)
    atlas_roi_nets = {
        atl: roi_df[roi_df["atlas"] == atl].sort_values("roi_idx")["network_id"].values.astype(int)
        for atl in ATLAS_LIST
    }
    save_dict = {}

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

        if h in (8, 20):
            W_e, b_e, _ = fit_model(Z_s_orig, y_s_np, s_s, uniq_s, lam_orth=0.0, use_diff=False)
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
            save_dict[f"S{h:02d}_ls_e"] = ls_e; save_dict[f"S{h:02d}_lt_e"] = lt_e
            save_dict[f"S{h:02d}_ls_m"] = ls_m; save_dict[f"S{h:02d}_lt_m"] = lt_m
            save_dict[f"S{h:02d}_ys"] = y_s_np.astype(int); save_dict[f"S{h:02d}_yt"] = d["y_tgt"].astype(int)
            save_dict[f"S{h:02d}_ss"] = s_s

        W_np = W_m.cpu().numpy()
        fold_pair = np.zeros((7, 7), dtype=np.float64)
        for v, vn in enumerate(EXACT_VIEW_ORDER):
            atl = vn.split("_")[0]; is_log = vn.endswith("_L")
            P_r = len(atlas_info[atl]["labels"])
            nets = atlas_roi_nets[atl]
            Zv = torch.tensor(Z_s_orig[:, v, :], dtype=torch.float32, device=DEVICE)
            w_z = torch.tensor(W_np[v], dtype=torch.float32, device=DEVICE)
            coeff_s = Zv @ (w_z / Zv.pow(2).sum(0).clamp(min=1e-6))
            Xv = torch.tensor(pack[vn][tr_idx].astype(np.float32), device=DEVICE)
            Xv = (Xv - Xv.mean(0, keepdims=True)) / Xv.std(0, keepdims=True).clamp(min=1e-6)
            w_abs = np.abs((coeff_s @ Xv).cpu().numpy())
            w_abs = w_abs / (w_abs.sum() + 1e-12)
            iu = np.triu_indices(P_r, k=0 if is_log else 1)
            np.add.at(roi_sens_folds[atl][hi], iu[0], 0.25 * w_abs)
            np.add.at(roi_sens_folds[atl][hi], iu[1], 0.25 * w_abs)
            ni = nets[iu[0]]; nj = nets[iu[1]]
            valid = (ni >= 0) & (nj >= 0)
            a_idx = np.minimum(ni[valid], nj[valid])
            b_idx = np.maximum(ni[valid], nj[valid])
            wv = w_abs[valid]
            wv = wv / (wv.sum() + 1e-12)
            np.add.at(fold_pair, (a_idx, b_idx), wv / 8.0)
        net_pair_folds[hi] = fold_pair / (fold_pair.sum() + 1e-12) * 100.0

    for atl in ATLAS_LIST:
        roi_sens_folds[atl] = roi_sens_folds[atl] / roi_sens_folds[atl].sum(axis=1, keepdims=True) * 100.0
        save_dict[f"roi_{atl}"] = roi_sens_folds[atl]
    save_dict["net_pair_folds"] = net_pair_folds
    np.savez_compressed(RENDER_CACHE, **save_dict)
    print(f"Cached render arrays to {RENDER_CACHE} ({time.time()-t0:.1f}s)")

# Load from cache
with open(ATLAS_META_JSON, "r") as f:
    atlas_info = json.load(f)
for atl in ATLAS_LIST:
    atlas_info[atl]["coords"] = np.asarray(atlas_info[atl]["coords"], dtype=np.float64)
rcache = np.load(RENDER_CACHE)
roi_sens_folds = {atl: rcache[f"roi_{atl}"] for atl in ATLAS_LIST}
net_pair_folds = rcache["net_pair_folds"]
site_lbls = [f"S{h:02d}" for h in UNIQUE_SITES]
ed_df = pd.DataFrame(posthoc["energy_distance"])
st_df = pd.DataFrame(posthoc["site_table"])

# ==============================================================================
# FIGURE 2: difference_site_before_after.pdf
# Editorial 3-Panel: (a) 16-Site Slopegraph, (b) Diverging Site Gain Lollipop/Bars,
#                    (c) Clinical Deployment Curve (n_t=1 Online -> Full)
# ==============================================================================
set_serif_style()
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35), gridspec_kw={"width_ratios": [1.12, 1.28, 1.18], "wspace": 0.30})

# --- (a) Paired 16-Site Slopegraph + Mean ± SD Summary ---
ax = axes[0]
groups = [
    ("Overall\n(−48.3%)", "lg_all_pre", "lg_all_post"),
    ("HC–HC\n(−25.8%)", "lg_hc_pre", "lg_hc_post"),
    ("MDD–MDD\n(−21.8%)", "lg_mdd_pre", "lg_mdd_post"),
]
dx = 0.24
for gi, (lbl, c_pre, c_post) in enumerate(groups):
    x1, x2 = gi - dx, gi + dx
    v1 = ed_df[c_pre].values
    v2 = ed_df[c_post].values
    # Individual site slopes
    for i_s in range(len(ed_df)):
        is_s20 = (ed_df["site"].iloc[i_s] == "S20")
        ax.plot([x1, x2], [v1[i_s], v2[i_s]],
                color=CRIMSON_TGT if is_s20 else TEAL_MID,
                alpha=0.85 if is_s20 else 0.34,
                lw=1.35 if is_s20 else 0.85, zorder=2)
    ax.scatter(np.full_like(v1, x1), v1, s=16, color="#94A3B8", edgecolor="white", lw=0.4, zorder=3, alpha=0.85)
    ax.scatter(np.full_like(v2, x2), v2, s=18, color=TEAL_SLATE, edgecolor="white", lw=0.4, zorder=3, alpha=0.90)
    # Mean ± SD bars slightly offset outward
    m1, s1 = v1.mean(), v1.std(ddof=1)
    m2, s2 = v2.mean(), v2.std(ddof=1)
    ax.errorbar(x1 - 0.09, m1, yerr=s1, fmt="o", color=SLATE_MID, mfc="white", mec=SLATE_MID,
                ms=5.2, mew=1.2, elinewidth=1.2, capsize=2.5, zorder=5,
                label="Shared ERM (mean ± SD)" if gi == 0 else None)
    ax.errorbar(x2 + 0.09, m2, yerr=s2, fmt="o", color=TEAL_DARK, mfc=TEAL_MAIN, mec=TEAL_DARK,
                ms=5.4, mew=1.1, elinewidth=1.3, capsize=2.5, zorder=5,
                label="MS-DiffNet (mean ± SD)" if gi == 0 else None)
    # Clean annotation above each pair without touching legend
    y_ann = max(v1.max(), v2.max()) + 0.14 if gi != 1 else v2.max() + 0.18
    x_ann = gi if gi != 1 else gi + 0.30
    ax.text(x_ann, y_ann, "16/16 ↓\np < 10⁻⁴", ha="center", va="bottom",
            fontsize=7.3, color=TEAL_DARK, style="italic")

ax.set_xticks([0, 1, 2])
ax.set_xticklabels([g[0] for g in groups], fontsize=8.4)
ax.set_xlim(-0.55, 2.60)
ax.set_ylim(0, 3.65)
ax.set_ylabel("Normalized Energy Distance (16 Sites)")
ax.set_title("(a) Cross-site alignment (all 16 sites)", loc="left", fontweight="bold", pad=8)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
leg_handles_a = [
    Line2D([0], [0], color=SLATE_MID, lw=1.2, marker="o", mfc="white", mec=SLATE_MID, ms=5.0, label="Shared ERM (mean ± SD)"),
    Line2D([0], [0], color=TEAL_DARK, lw=1.2, marker="o", mfc=TEAL_MAIN, mec=TEAL_DARK, ms=5.2, label="MS-DiffNet (mean ± SD)"),
    Line2D([0], [0], color=CRIMSON_TGT, lw=1.4, label="S20 (largest site, n=470)"),
]
ax.legend(handles=leg_handles_a, frameon=False, loc="upper right", fontsize=7.3, handletextpad=0.4)

# --- (b) Per-Site Balanced Accuracy Gain (Sleek Diverging Bars + Direct Value Labels) ---
ax = axes[1]
st_df["dBA"] = st_df["msd_ba"] - st_df["gmve_ba"]
st_s = st_df.sort_values("dBA").reset_index(drop=True)
yp = np.arange(len(st_s))
for idx, r in st_s.iterrows():
    val = r["dBA"]
    is_s20 = (r["site"] == "S20")
    col = TEAL_DARK if is_s20 else (TEAL_SLATE if val > 0.01 else (SLATE_LIGHT if abs(val) <= 0.01 else SIENNA_MAIN))
    ax.barh(idx, val, height=0.64, color=col, alpha=0.92 if is_s20 else 0.84, edgecolor="none", zorder=3)
    if val >= 0:
        ax.text(val + 0.22, idx, f"+{val:.1f}%", va="center", ha="left",
                fontsize=7.1, fontweight="bold" if is_s20 else "normal",
                color=TEAL_DARK if is_s20 else SLATE_DARK)
    else:
        ax.text(val - 0.22, idx, f"{val:.1f}%", va="center", ha="right",
                fontsize=7.1, color=SIENNA_DARK)

ax.axvline(0, color=SLATE_MID, lw=0.85, zorder=4)
ax.set_yticks(yp)
yt_lbls = [f"{r['site']} (n={r['n']})" for _, r in st_s.iterrows()]
ax.set_yticklabels(yt_lbls, fontsize=7.5)
for tick_lbl, (_, r) in zip(ax.get_yticklabels(), st_s.iterrows()):
    if r["site"] == "S20":
        tick_lbl.set_fontweight("bold")
        tick_lbl.set_color(TEAL_DARK)
ax.set_xlim(-6.8, 10.8)
ax.set_xlabel("Balanced accuracy gain vs. Fixed GMVE (%)")
ax.set_title("(b) Per-site gain (12/16 improved; S20 +2.7%)", loc="left", fontweight="bold", pad=8)
ax.xaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# --- (c) Clinical Deployment Sensitivity Curve (Online n_t=1 -> Full Site) ---
ax = axes[2]
dep = supp["deployment_sensitivity"]
labels_d = ["n = 1\n(Online)", "n ≤ 16", "n ≤ 32", "n ≤ 64", "Full\nsite"]
mac_m = np.array([
    dep["Online Inductive (n_t=1)"]["mac_auc"],
    dep["Unlabeled Batch n_t <= 16"]["mac_auc"][0],
    dep["Unlabeled Batch n_t <= 32"]["mac_auc"][0],
    dep["Unlabeled Batch n_t <= 64"]["mac_auc"][0],
    dep["Full Unlabeled Site (Transd.)"]["mac_auc"][0],
])
mac_sd = np.array([
    0.0,
    dep["Unlabeled Batch n_t <= 16"]["mac_auc"][1],
    dep["Unlabeled Batch n_t <= 32"]["mac_auc"][1],
    dep["Unlabeled Batch n_t <= 64"]["mac_auc"][1],
    0.0,
])
pool_m = np.array([
    dep["Online Inductive (n_t=1)"]["pool_auc"],
    dep["Unlabeled Batch n_t <= 16"]["pool_auc"][0],
    dep["Unlabeled Batch n_t <= 32"]["pool_auc"][0],
    dep["Unlabeled Batch n_t <= 64"]["pool_auc"][0],
    dep["Full Unlabeled Site (Transd.)"]["pool_auc"][0],
])
pool_sd = np.array([
    0.0,
    dep["Unlabeled Batch n_t <= 16"]["pool_auc"][1],
    dep["Unlabeled Batch n_t <= 32"]["pool_auc"][1],
    dep["Unlabeled Batch n_t <= 64"]["pool_auc"][1],
    0.0,
])
xd = np.arange(5)

# GMVE baseline reference lines
ax.axhline(73.56, color=TEAL_SLATE, ls=":", lw=1.15, alpha=0.80, zorder=1)
ax.text(4.02, 73.48, "Fixed GMVE (73.56%)", va="top", ha="right", fontsize=7.2, color=TEAL_SLATE, style="italic")
ax.axhline(70.98, color=SIENNA_MAIN, ls=":", lw=1.15, alpha=0.80, zorder=1)
ax.text(4.02, 71.06, "Fixed GMVE (70.98%)", va="bottom", ha="right", fontsize=7.2, color=SIENNA_MAIN, style="italic")

# Shaded ±SD ribbons + crisp markers
ax.fill_between(xd, mac_m - mac_sd, mac_m + mac_sd, color=TEAL_SOFT, alpha=0.35, zorder=2)
ax.plot(xd, mac_m, "-o", color=TEAL_MAIN, mfc="white", mec=TEAL_DARK, mew=1.4, lw=1.9, ms=5.4, zorder=4, label="MS-DiffNet Macro AUC")
ax.fill_between(xd, pool_m - pool_sd, pool_m + pool_sd, color="#E8C7AC", alpha=0.35, zorder=2)
ax.plot(xd, pool_m, "-s", color=SIENNA_MAIN, mfc="white", mec=SIENNA_DARK, mew=1.4, lw=1.9, ms=5.0, zorder=4, label="MS-DiffNet Pooled AUC")

for xi in (0, 1, 4):
    ax.text(xi, mac_m[xi] + 0.19, f"{mac_m[xi]:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL_DARK)
    ax.text(xi, pool_m[xi] + 0.19, f"{pool_m[xi]:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=SIENNA_DARK)

ax.set_xticks(xd); ax.set_xticklabels(labels_d, fontsize=8.0)
ax.set_xlim(-0.42, 4.42)
ax.set_ylim(70.55, 75.35)
ax.set_ylabel("ROC-AUC (%)")
ax.set_title("(c) Target pool size & online mode", loc="left", fontweight="bold", pad=8)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.7)

fig.savefig(os.path.join(FIG_DIR, "difference_site_before_after.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved difference_site_before_after.pdf")

# ==============================================================================
# FIGURES 3 & 4: S20_within_class_alignment.pdf & S08_within_class_alignment.pdf
# Editorial 2x2 PCA + 2D KDE Density Contours + Centroid Shift Arrow + Shared Limits
# ==============================================================================
def plot_within_class_editorial(site_h, out_name):
    set_serif_style()
    ls_e = rcache[f"S{site_h:02d}_ls_e"]; lt_e = rcache[f"S{site_h:02d}_lt_e"]
    ls_m = rcache[f"S{site_h:02d}_ls_m"]; lt_m = rcache[f"S{site_h:02d}_lt_m"]
    ys = rcache[f"S{site_h:02d}_ys"]; yt = rcache[f"S{site_h:02d}_yt"]; ss = rcache[f"S{site_h:02d}_ss"]
    ed_row = ed_df[ed_df["site"] == f"S{site_h:02d}"].iloc[0]

    # Standardize each 8-view representation by pooled within-site within-class RMS (invariant to cross-site shift!)
    def norm_bio(Ls, Lt):
        # Compute mean within-site-and-class variance across source sites so source biological scale is identical pre vs post
        diffs = []
        for s_id in np.unique(ss):
            for cv in (0, 1):
                m = (ss == s_id) & (ys == cv)
                if m.sum() >= 3:
                    diffs.append(Ls[m] - Ls[m].mean(0, keepdims=True))
        d_all = np.vstack(diffs)
        scale = float(np.sqrt(np.mean(d_all**2))) + 1e-6
        mu_ref = 0.5 * (Ls[ys == 0].mean(0, keepdims=True) + Ls[ys == 1].mean(0, keepdims=True))
        return (Ls - mu_ref) / scale, (Lt - mu_ref) / scale
    Ls_e, Lt_e = norm_bio(ls_e, lt_e)
    Ls_m, Lt_m = norm_bio(ls_m, lt_m)

    # Map every site to a consistent muted color
    site_color_map = {s: SITE_PALETTE[i % len(SITE_PALETTE)] for i, s in enumerate(UNIQUE_SITES)}
    src_sites_sorted = sorted(np.unique(ss).tolist())

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.9), gridspec_kw={"hspace": 0.30, "wspace": 0.22})
    panel_tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    for row_i, (cls_val, cls_lbl, ed_pre, ed_post, marker) in enumerate([
        (0, "HC", ed_row["lg_hc_pre"], ed_row["lg_hc_post"], "o"),
        (1, "MDD", ed_row["lg_mdd_pre"], ed_row["lg_mdd_post"], "^"),
    ]):
        # Precompute both PCAs in this row so we can enforce identical axis limits across Pre vs Post!
        proj_pair = []
        for Xs, Xt in [(Ls_e[ys == cls_val], Lt_e[yt == cls_val]), (Ls_m[ys == cls_val], Lt_m[yt == cls_val])]:
            # Fit PCA on source+target combined, orient PC1 consistently so Target mean has positive x (or same direction)
            X_all = np.vstack([Xs, Xt])
            xy = PCA(n_components=2, random_state=42).fit_transform(X_all)
            xy_s0, xy_t0 = xy[:len(Xs)], xy[len(Xs):]
            if (xy_t0[:, 0].mean() - xy_s0[:, 0].mean()) < 0:
                xy_s0[:, 0] = -xy_s0[:, 0]; xy_t0[:, 0] = -xy_t0[:, 0]
            if (xy_t0[:, 1].mean() - xy_s0[:, 1].mean()) < 0:
                xy_s0[:, 1] = -xy_s0[:, 1]; xy_t0[:, 1] = -xy_t0[:, 1]
            proj_pair.append((xy_s0, xy_t0))

        all_x = np.concatenate([p[0][:, 0] for p in proj_pair] + [p[1][:, 0] for p in proj_pair])
        all_y = np.concatenate([p[0][:, 1] for p in proj_pair] + [p[1][:, 1] for p in proj_pair])
        qx_lo, qx_hi = np.percentile(all_x, [0.5, 99.5])
        qy_lo, qy_hi = np.percentile(all_y, [0.5, 99.5])
        pad_x = 0.16 * (qx_hi - qx_lo); pad_y = 0.16 * (qy_hi - qy_lo)
        xlim = (qx_lo - pad_x, qx_hi + pad_x)
        ylim = (qy_lo - pad_y, qy_hi + pad_y)

        s_sub = ss[ys == cls_val]
        for col_i, ((xy_s, xy_t), method_lbl, ed_val) in enumerate([
            (proj_pair[0], "Shared ERM (pre-alignment)", ed_pre),
            (proj_pair[1], "MS-DiffNet (terminal checkpoint)", ed_post),
        ]):
            ax = axes[row_i, col_i]
            # Subtle 2D KDE contour rings for pooled source vs target (50% & 80% mass)
            gx, gy = np.mgrid[xlim[0]:xlim[1]:70j, ylim[0]:ylim[1]:70j]
            grid_pts = np.vstack([gx.ravel(), gy.ravel()])
            for pts, col_c, ls_c, lw_c in [(xy_s, TEAL_SLATE, "-", 0.95), (xy_t, CRIMSON_TGT, "--", 1.15)]:
                if len(pts) >= 12:
                    try:
                        kde = gaussian_kde(pts.T)
                        zz = kde(grid_pts).reshape(gx.shape)
                        z_pts = np.sort(kde(pts.T))
                        lvls = [z_pts[int(0.20 * len(z_pts))], z_pts[int(0.50 * len(z_pts))]]
                        if lvls[0] < lvls[1]:
                            ax.contour(gx, gy, zz, levels=lvls, colors=[col_c], linewidths=lw_c,
                                       linestyles=ls_c, alpha=0.58, zorder=2)
                    except Exception:
                        pass

            # Muted source site scatter
            for s_id in src_sites_sorted:
                ms = (s_sub == s_id)
                ax.scatter(xy_s[ms, 0], xy_s[ms, 1], s=13, alpha=0.42,
                           color=site_color_map[s_id], marker=marker, edgecolors="none", zorder=3)
            # Crisp target site scatter
            ax.scatter(xy_t[:, 0], xy_t[:, 1], s=32 if site_h == 8 else 20,
                       color=CRIMSON_TGT, edgecolor="#2B1414", linewidth=0.55,
                       marker=marker, alpha=0.88, zorder=4)

            # Centroid shift arrow (source mean -> target mean)
            cs = xy_s.mean(axis=0); ct = xy_t.mean(axis=0)
            ax.annotate("", xy=(ct[0], ct[1]), xytext=(cs[0], cs[1]),
                        arrowprops=dict(arrowstyle="-|>", color=SLATE_DARK, lw=1.3, shrinkA=3, shrinkB=4),
                        zorder=6)
            ax.scatter(cs[0], cs[1], s=68, color=TEAL_DARK, edgecolor="white", lw=1.0, marker="s", zorder=7)
            ax.scatter(ct[0], ct[1], s=74, color=CRIMSON_TGT, edgecolor="white", lw=1.0, marker="D", zorder=7)

            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_title(f"{panel_tags[row_i][col_i]} {cls_lbl} | {method_lbl}", loc="left", fontsize=9.8, fontweight="bold", pad=6)
            ax.set_xlabel("Decision-space PC 1"); ax.set_ylabel("Decision-space PC 2")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(True, color="#EEF2F5", lw=0.55, zorder=0); ax.set_axisbelow(True)

            # Minimalist metric caption in lower-left corner (matching original submission!)
            if col_i == 1:
                pct = (ed_post - ed_pre) / ed_pre * 100.0
                txt = f"{cls_lbl} energy distance: {ed_val:.3f} ({pct:+.1f}%)"
                fc_box = TEAL_PALE; ec_box = "#9FC5CC"
            else:
                txt = f"{cls_lbl} energy distance: {ed_val:.3f}"
                fc_box = "#F8FAFC"; ec_box = "#CBD5E1"
            ax.text(0.03, 0.05, txt, transform=ax.transAxes, fontsize=8.1,
                    color=SLATE_DARK, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=fc_box, edgecolor=ec_box, lw=0.75, alpha=0.94),
                    zorder=8)

    fig.suptitle(f"Within-class cross-site representation alignment | target S{site_h:02d}",
                 fontsize=11.4, fontweight="bold", y=0.975)

    # Clean bottom legend (source sites + Target + Centroids + Class markers)
    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=site_color_map[s], markersize=5.5, label=f"S{s:02d}")
               for s in src_sites_sorted]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON_TGT, markeredgecolor="#2B1414", markeredgewidth=0.6, markersize=6.2, label=f"Target S{site_h:02d}"))
    handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL_DARK, markeredgecolor="white", markersize=6.5, label="Source mean"))
    handles.append(Line2D([0], [0], marker="D", color="w", markerfacecolor=CRIMSON_TGT, markeredgecolor="white", markersize=6.5, label="Target mean"))
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE_MID, markersize=5.5, label="HC"))
    handles.append(Line2D([0], [0], marker="^", color="w", markerfacecolor=SLATE_MID, markersize=5.8, label="MDD"))

    fig.legend(handles=handles, loc="lower center", ncol=10, frameon=False,
               bbox_to_anchor=(0.5, -0.015), fontsize=7.6, columnspacing=0.9, handletextpad=0.35)
    plt.subplots_adjust(bottom=0.10, top=0.92)
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_name}")

plot_within_class_editorial(20, "S20_within_class_alignment.pdf")
plot_within_class_editorial(8, "S08_within_class_alignment.pdf")

# ==============================================================================
# FIGURE 5: full_roi_maps.pdf
# Surpasses Original: Clean borderless lzr Glass Brains (NO black banners!),
# Deep-Teal Editorial Palette, Top-8 Bars, 7-Network Share + 7x7 Lower-Tri Matrix!
# ==============================================================================
set_serif_style()
fig = plt.figure(figsize=(13.2, 12.6))
gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.32], width_ratios=[1.28, 1.0], hspace=0.42, wspace=0.42)
panel_letters = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
atlas_titles = {"AAL": "AAL-116", "CC200": "CC200", "HO": "Harvard–Oxford-112", "Dosenbach": "Dosenbach-160"}

for row_i, atl in enumerate(ATLAS_LIST):
    m_r = roi_sens_folds[atl].mean(axis=0)
    s_r = roi_sens_folds[atl].std(axis=0, ddof=1)
    top20 = np.argsort(-m_r)[:20]
    top8 = top20[:8]

    # Left: Clean Glass Brain (display_mode='lzr', title=None -> ZERO black banner!)
    ax_gb = fig.add_subplot(gs[row_i, 0])
    coords20 = atlas_info[atl]["coords"][top20]
    vals20 = m_r[top20]
    norm_v = (vals20 - vals20.min()) / (vals20.max() - vals20.min() + 1e-8)
    node_sizes = 24 + 80 * norm_v
    plotting.plot_markers(
        vals20, coords20,
        node_size=node_sizes,
        node_cmap=CMAP_BRAIN,
        node_vmin=vals20.min() - 0.15 * (vals20.max() - vals20.min() + 1e-6),
        node_vmax=vals20.max(),
        display_mode="lzr",
        colorbar=False,
        axes=ax_gb,
        alpha=0.92,
        title=None,
        node_kwargs={"edgecolors": "#0F343D", "linewidths": 0.45},
    )
    ax_gb.set_title(f"({panel_letters[row_i][0]}) {atlas_titles[atl]}: top 20 ROIs",
                    loc="left", fontsize=9.8, fontweight="bold", pad=4, color=SLATE_DARK)

    # Right: Sleek borderless slate-teal Top-8 horizontal bars (matching original!)
    ax_bar = fig.add_subplot(gs[row_i, 1])
    y_b = np.arange(8)[::-1]
    lbls8 = [atlas_info[atl]["labels"][i] for i in top8]
    bar_cols = [TEAL_DARK if k == 0 else TEAL_SLATE for k in range(8)]
    ax_bar.barh(y_b, m_r[top8], xerr=s_r[top8], height=0.62, color=bar_cols, alpha=0.88,
                edgecolor="none", error_kw=dict(ecolor=SLATE_MID, lw=0.85, capsize=2.0, capthick=0.8), zorder=3)
    ax_bar.set_yticks(y_b)
    ax_bar.set_yticklabels(lbls8, fontsize=8.0)
    ax_bar.set_xlabel("Within-atlas attribution share (%)", fontsize=8.5)
    ax_bar.set_title(f"({panel_letters[row_i][1]}) {atlas_titles[atl]}: top 8 ranked ROIs",
                     loc="left", fontsize=9.8, fontweight="bold", pad=4, color=SLATE_DARK)
    ax_bar.xaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)

# Bottom Left: (i) 7-Network Attribution Share
ax_net = fig.add_subplot(gs[4, 0])
net_att = posthoc["net_attribution"]
order_idx = sorted(range(7), key=lambda i: -net_att[NET_NAMES[i]]["mean"])
nm = [net_att[NET_NAMES[i]]["mean"] for i in order_idx]
nsd = [net_att[NET_NAMES[i]]["sd"] for i in order_idx]
ndisp = [NET_DISPLAY[i] for i in order_idx]
cols_n = [TEAL_DARK if NET_NAMES[i] == "Default" else TEAL_MID for i in order_idx]
xn = np.arange(7)
ax_net.bar(xn, nm, yerr=nsd, width=0.58, color=cols_n, alpha=0.92, edgecolor="none",
           error_kw=dict(ecolor=SLATE_DARK, lw=0.9, capsize=2.5), zorder=3)
for xi, val in enumerate(nm):
    ax_net.text(xi, val + nsd[xi] + 0.55, f"{val:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold" if xi == 0 else "normal",
                color=TEAL_DARK if xi == 0 else SLATE_DARK)
ax_net.set_xticks(xn)
ax_net.set_xticklabels(ndisp, rotation=22, ha="right", fontsize=8.2)
ax_net.set_ylabel("Attribution share (%)")
ax_net.set_ylim(0, 32.5)
ax_net.set_title("(i) Seven-network attribution share (4 atlases × 2 geometries)",
                 loc="left", fontsize=9.8, fontweight="bold", pad=6)
ax_net.yaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0)
ax_net.set_axisbelow(True)
ax_net.spines["top"].set_visible(False); ax_net.spines["right"].set_visible(False)

# Bottom Right: (j) 7x7 Lower-Triangular Network-Pair Attribution Matrix (28 pairs!)
ax_mat = fig.add_subplot(gs[4, 1])
pair_mean = net_pair_folds.mean(axis=0)
# Reorder networks by total attribution share (DMN first!) for clean visual hierarchy!
ord_m = order_idx
M = np.full((7, 7), np.nan)
for r_i in range(7):
    for c_i in range(r_i + 1):
        a, b = min(ord_m[r_i], ord_m[c_i]), max(ord_m[r_i], ord_m[c_i])
        M[r_i, c_i] = pair_mean[a, b]
short_ord = [NET_SHORT[i] for i in ord_m]
cmap_tri = CMAP_TEAL.copy(); cmap_tri.set_bad(color="white")
im_m = ax_mat.imshow(M, cmap=cmap_tri, vmin=0.0, vmax=10.5, aspect="auto")
for r_i in range(7):
    for c_i in range(r_i + 1):
        v = M[r_i, c_i]
        ax_mat.text(c_i, r_i, f"{v:.1f}", ha="center", va="center",
                    fontsize=7.5, fontweight="bold" if v >= 5.3 else "normal",
                    color="white" if v >= 6.0 else SLATE_DARK)
ax_mat.set_xticks(np.arange(7)); ax_mat.set_xticklabels(short_ord, fontsize=8.0)
ax_mat.set_yticks(np.arange(7)); ax_mat.set_yticklabels(short_ord, fontsize=8.0)
for spine in ["top", "right"]:
    ax_mat.spines[spine].set_visible(False)
cb_m = fig.colorbar(im_m, ax=ax_mat, fraction=0.042, pad=0.03)
cb_m.set_label("Pair share (%)", fontsize=8.0)
cb_m.outline.set_linewidth(0.6)
ax_mat.set_title("(j) Network-pair attribution matrix (%, top 6 anchor in DMN)",
                 loc="left", fontsize=9.8, fontweight="bold", pad=6)

fig.savefig(os.path.join(FIG_DIR, "full_roi_maps.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved full_roi_maps.pdf")

# ==============================================================================
# FIGURE 6: full_connection_consistency.pdf
# Matches Original Submission Luxury Aesthetic: Custom Teal + Steel/Sienna Colormaps,
# Horizontal Colorbars Underneath, Clean Atlas Separators & Right-Hand BH-FDR Stars!
# ==============================================================================
set_serif_style()
top16 = interp["top16_connections"]
# Reorder atlases cleanly: CC200, AAL, HO, Dosenbach (matching original aesthetic, starting with strongest #1!)
atl_order = {"CC200": 0, "AAL": 1, "HO": 2, "Dosenbach": 3}
top16_ord = sorted(top16, key=lambda c: atl_order[c["atlas"]])

sens_mat = np.array([c["sens_norm"] for c in top16_ord])
g_mat = np.array([c["hedges_g"] for c in top16_ord])
short_sites = [f"{h:02d}" for h in UNIQUE_SITES]
def pretty_conn_label(c):
    atl_tag = {"AAL": "AAL", "CC200": "CC200", "HO": "HO", "Dosenbach": "Dosenbach"}[c["atlas"]]
    nm = (c["name"]
          .replace("Frontal Mid Orb L", "Mid. OFC (L)").replace("Frontal Inf Orb L", "Inf. OFC (L)")
          .replace("Frontal Inf Orb R", "Inf. OFC (R)").replace("Temporal Inf L", "ITG (L)")
          .replace("Precuneus R", "Precuneus (R)").replace("Cerebelum Crus2 L", "Cereb. Crus2 (L)"))
    return f"{atl_tag}: {nm}"
row_lbls = [pretty_conn_label(c) for c in top16_ord]

fig = plt.figure(figsize=(13.6, 6.9))
gs = fig.add_gridspec(2, 2, height_ratios=[18, 1.05], width_ratios=[1.0, 1.0], hspace=0.22, wspace=0.14)
ax0 = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
cax0 = fig.add_subplot(gs[1, 0])
cax1 = fig.add_subplot(gs[1, 1])

im0 = ax0.imshow(sens_mat, aspect="auto", cmap=CMAP_TEAL, vmin=0.65, vmax=1.35)
ax0.set_xticks(np.arange(16)); ax0.set_xticklabels(short_sites, fontsize=8.0)
ax0.set_yticks(np.arange(16)); ax0.set_yticklabels(row_lbls, fontsize=8.3)
ax0.set_xlabel("Held-out site", fontsize=9.0, labelpad=4)
ax0.set_title("(a) Fold-normalized model attribution", loc="left", fontsize=10.2, fontweight="bold", pad=8)

im1 = ax1.imshow(g_mat, aspect="auto", cmap=CMAP_DIV, vmin=-0.95, vmax=0.95)
ax1.set_xticks(np.arange(16)); ax1.set_xticklabels(short_sites, fontsize=8.0)
plt.setp(ax1.get_yticklabels(), visible=False)
ax1.tick_params(axis="y", length=0)
ax1.set_xlabel("Held-out site", fontsize=9.0, labelpad=4)
ax1.set_title("(b) MDD − HC connectivity & cross-site agreement", loc="left", fontsize=10.2, fontweight="bold", pad=8)

for ax in (ax0, ax1):
    for sep in [3.5, 7.5, 11.5]:
        ax.axhline(sep, color="white", lw=1.9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)

# Clean right-hand directional agreement + BH-FDR significance stars
for r_i, c in enumerate(top16_ord):
    arr_sym = "↑" if c["maj_dir"] == "+" else ("↓" if c["maj_dir"] == "-" else "↕")
    qv = c["adj_edu"]["q"]
    stars = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else ""))
    col_t = TEAL_DARK if (c["maj_dir"] == "-" and stars) else (SIENNA_DARK if (c["maj_dir"] == "+" and stars) else SLATE_MID)
    ax1.text(15.72, r_i, f"{c['maj_cnt']}/16 {arr_sym}", va="center", ha="left",
             fontsize=8.1, fontweight="bold" if stars else "normal", color=col_t)
    if stars:
        ax1.text(18.05, r_i, stars, va="center", ha="left", fontsize=8.3, fontweight="bold", color=col_t)

cb0 = fig.colorbar(im0, cax=cax0, orientation="horizontal")
cb0.set_label("Attribution / edge mean (16-fold)", fontsize=8.5)
cb0.outline.set_linewidth(0.6)
cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
cb1.set_label("Hedges' g (Fisher-z FC; MDD > HC in warm sienna)", fontsize=8.5)
cb1.outline.set_linewidth(0.6)

fig.suptitle("Complete-path connection evidence across sites", fontsize=12.0, fontweight="bold", y=0.98)
fig.text(0.5, 0.935, "Top four model-selected connections per atlas · 16 sites · BH-FDR adjusted for Age, Sex, Mean FD & Education (* q < 0.05, ** q < 0.01, *** q < 0.001; 14/16 significant)",
         ha="center", va="center", fontsize=8.3, color=SLATE_MID)

fig.savefig(os.path.join(FIG_DIR, "full_connection_consistency.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved full_connection_consistency.pdf")

# ==============================================================================
# FIGURE 7: connection_forest.pdf
# Lancet/NEJM-Grade 3-Panel Forest Plot (Matches Original Submission 1:1!)
# Arial Sans-Serif, Pale Ice Zebra Bands, Pale Mint Pooled Row, True Polygon Diamonds!
# ==============================================================================
set_sans_style()
# Pick Top 3 strongest BH-FDR connections with distinct anatomical readability:
#   #1 CC144 (DMN) — CC168 (FPN) (16/16 sites, q<0.0001)
#   #2 L ITG (temp-occ) — R Precuneus (q=0.0001, I^2=1.6%)
#   #3 Mid. OFC (L) — Inf. Temporal (L) (14/16 sites, q=0.0003)
top3_keys = [
    ("CC200", "CC144 (DMN) — CC168 (FPN)", "CC144 (Default Mode)\nCC168 (Frontoparietal)"),
    ("HO", "L ITG (temp-occ) — R Precuneus", "Left inferior temporal (temp-occ.)\nRight precuneus cortex"),
    ("AAL", "Frontal Mid Orb L — Temporal Inf L", "Left middle orbitofrontal gyrus\nLeft inferior temporal gyrus"),
]
top3_f = []
for atl_k, nm_k, nice_title in top3_keys:
    m = [c for c in top16 if c["atlas"] == atl_k and c["name"] == nm_k][0]
    top3_f.append((m, nice_title))

fig, axes = plt.subplots(1, 3, figsize=(12.6, 7.2), sharey=True, gridspec_kw={"wspace": 0.08})
y_sites = np.arange(16, 0, -1, dtype=float)  # S01 at 16, ..., S23 at 1
y_pool = -0.65

def draw_diamond(ax, est, lo, hi, yc, hh, fc, ec, lw=1.15, zorder=6):
    pts = np.array([[lo, yc], [est, yc + hh], [hi, yc], [est, yc - hh]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

for pi, (c, nice_title) in enumerate(top3_f):
    ax = axes[pi]
    # Alternating pale zebra bands across 16 sites
    for si, yy in enumerate(y_sites):
        if si % 2 == 0:
            ax.axhspan(yy - 0.5, yy + 0.5, facecolor=ICE_ZEBRA, edgecolor="none", zorder=0)
    # Pale mint Pooled highlight band
    ax.axhspan(y_pool - 0.72, y_pool + 0.72, facecolor=TEAL_PALE, edgecolor="none", zorder=0)
    # Faint vertical gridlines + crisp zero line
    for xv in [-0.4, -0.2, 0.2, 0.4]:
        ax.axvline(xv, color="#E8EEF1", lw=0.65, zorder=1)
    ax.axvline(0.0, color="#94A3B8", lw=0.95, zorder=2)

    # Site-specific error bars (Unadjusted stacked slightly above Adjusted)
    for si, h in enumerate(UNIQUE_SITES):
        sk = f"S{h:02d}"
        bu, seu = c["unadj"]["sites"][sk]
        ba, sea = c["adj_edu"]["sites"][sk]
        yy = y_sites[si]
        ax.errorbar(bu, yy + 0.17, xerr=1.96 * seu, fmt="o",
                    mfc="white", mec="#64748B", mew=1.05, ecolor="#64748B", elinewidth=1.05, ms=4.3, zorder=4)
        ax.errorbar(ba, yy - 0.17, xerr=1.96 * sea, fmt="o",
                    mfc=TEAL_MAIN, mec=TEAL_MAIN, mew=0.9, ecolor=TEAL_MAIN, elinewidth=1.25, ms=4.5, zorder=5)

    # Pooled Random-Effects true polygon diamonds (span exact 95% CI!)
    pu, pa = c["unadj"], c["adj_edu"]
    draw_diamond(ax, pu["beta"], pu["ci_lo"], pu["ci_hi"], y_pool + 0.23, 0.19, "white", "#526273", lw=1.15)
    draw_diamond(ax, pa["beta"], pa["ci_lo"], pa["ci_hi"], y_pool - 0.23, 0.20, TEAL_MAIN, TEAL_DARK, lw=1.15)

    q_txt = "q < 0.0001" if pa["q"] < 1e-4 else f"q = {pa['q']:.4f}"
    ax.set_title(f"{nice_title}\n", fontsize=9.8, fontweight="bold", color=SLATE_DARK, pad=10, linespacing=1.35)
    ax.text(0.5, 1.012, f"Adj. β = {pa['beta']:+.3f} [{pa['ci_lo']:+.3f}, {pa['ci_hi']:+.3f}] · {q_txt} · I² = {pa['I2']:.1f}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8, color=TEAL_DARK)

    ax.set_xlim(-0.42, 0.42)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2", "0.4"], fontsize=8.4)
    ax.set_ylim(y_pool - 0.95, 16.75)
    for sp in ["top", "right", "left", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", length=0)

    if pi == 0:
        ax.set_yticks(list(y_sites) + [y_pool])
        ax.set_yticklabels(site_lbls + ["Pooled"], fontsize=8.8)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.text(-0.49, 17.15, "Site", fontsize=9.5, fontweight="bold", color=SLATE_DARK, ha="left", va="bottom")

fig.text(0.51, 0.055, "MDD minus healthy controls (Fisher-z connectivity)", ha="center", va="center",
         fontsize=10.0, fontweight="bold", color=SLATE_DARK)

# Centered clean bottom legend (exact original Lancet aesthetic!)
leg_handles = [
    Line2D([0], [0], color="#64748B", lw=1.2, marker="o", mfc="white", mec="#64748B", mew=1.1, ms=5.5, label="Unadjusted"),
    Line2D([0], [0], color=TEAL_MAIN, lw=1.35, marker="o", mfc=TEAL_MAIN, mec=TEAL_MAIN, ms=5.5, label="Age-, sex-, motion- and education-adjusted"),
]
fig.legend(handles=leg_handles, loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(0.51, -0.005), fontsize=9.2, columnspacing=2.6, handlelength=2.2)

plt.subplots_adjust(bottom=0.11, top=0.87)
fig.savefig(os.path.join(FIG_DIR, "connection_forest.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved connection_forest.pdf")

print(f"\nALL 6 EDITORIAL DATA FIGURES COMPLETED in {time.time()-t0:.1f}s!")
