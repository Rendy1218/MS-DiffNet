import os, time, json
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from scipy.signal.windows import dpss
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score
import nibabel as nib
from nilearn import datasets as nd
from nilearn.image import resample_to_img

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("REST_META_MDD_DATA_DIR", "./data/REST_meta_MDD")
ATLAS_DIR = os.path.join(WORK_DIR, "atlases")
NILEARN_DIR = os.path.join(WORK_DIR, "nilearn_data")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# 1. Fix exact ROI-to-network CSV (AAL=116, HO=112, CC200=200, Dosenbach=160)
schaefer_nii = nib.load(os.path.join(ATLAS_DIR, "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"))
schaefer_txt = os.path.join(ATLAS_DIR, "Schaefer2018_100Parcels_7Networks_order.txt")
net_names = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
parcel_to_net = {}
with open(schaefer_txt, "r") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            pid = int(parts[0])
            pname = parts[1]
            found = next((ni for ni, nname in enumerate(net_names) if f"_{nname}_" in pname), -1)
            parcel_to_net[pid] = found
s_data = np.rint(schaefer_nii.get_fdata()).astype(np.int32)
s_net_data = np.zeros_like(s_data, dtype=np.int32)
for pid, ni in parcel_to_net.items():
    if ni >= 0:
        s_net_data[s_data == pid] = ni + 1
s_net_img = nib.Nifti1Image(s_net_data, schaefer_nii.affine, schaefer_nii.header)

def assign_3d(atlas_img, roi_ids, atlas_name):
    resamp = resample_to_img(s_net_img, atlas_img, interpolation="nearest", force_resample=True, copy_header=True)
    net_vol = np.rint(resamp.get_fdata()).astype(np.int32)
    atl_vol = np.rint(atlas_img.get_fdata()).astype(np.int32)
    rows = []
    for idx, rid in enumerate(roi_ids):
        mask = (atl_vol == rid)
        n_vox = int(mask.sum())
        if n_vox == 0:
            rows.append((atlas_name, idx, int(rid), -1))
            continue
        vals = net_vol[mask]
        labeled = vals[vals > 0]
        if len(labeled) / float(n_vox) < 0.30 or len(labeled) == 0:
            rows.append((atlas_name, idx, int(rid), -1))
            continue
        uniq, cnts = np.unique(labeled, return_counts=True)
        bi = int(np.argmax(cnts))
        nid = int(uniq[bi] - 1) if cnts[bi] / float(len(labeled)) >= 0.50 else -1
        rows.append((atlas_name, idx, int(rid), nid))
    return rows

roi_rows = []
# AAL116: exclude 0
aal = nd.fetch_atlas_aal(version="SPM12", data_dir=NILEARN_DIR)
aal_ids = [int(x) for x in aal.indices if int(x) > 0]
assert len(aal_ids) == 116, f"Expected 116 AAL ROIs, got {len(aal_ids)}"
roi_rows.extend(assign_3d(nib.load(aal.maps), aal_ids, "AAL"))

# HO112: 96 cortical + 16 subcortical (all 16 subcortical unassigned in cortical Schaefer-100)
ho_cort = nd.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
ho_c_img = nib.load(ho_cort.maps) if isinstance(ho_cort.maps, str) else ho_cort.maps
roi_rows.extend(assign_3d(ho_c_img, list(range(1, 97)), "HO"))
for k in range(16):
    roi_rows.append(("HO", 96 + k, 97 + k, -1))

# CC200
cc_file = os.path.join(ATLAS_DIR, "craddock_2011", "tcorr05_2level_all.nii.gz")
cc_4d = nib.load(cc_file)
cc_3d = nib.Nifti1Image(np.rint(cc_4d.get_fdata()[..., 19]).astype(np.int32), cc_4d.affine, cc_4d.header)
cc_ids = sorted([int(x) for x in np.unique(cc_3d.get_fdata()) if x > 0])
assert len(cc_ids) == 200
roi_rows.extend(assign_3d(cc_3d, cc_ids, "CC200"))

# Dosenbach160
dos = nd.fetch_coords_dosenbach_2010()
coords = np.asarray(dos.rois[["x", "y", "z"]].values, dtype=np.float64)
ijk = np.indices(s_net_data.shape).reshape(3, -1).T
xyz = nib.affines.apply_affine(schaefer_nii.affine, ijk)
s_flat = s_net_data.reshape(-1)
for idx, c in enumerate(coords):
    mask = np.sum((xyz - c) ** 2, axis=1) <= 25.0
    n_vox = int(mask.sum())
    vals = s_flat[mask]
    labeled = vals[vals > 0]
    if n_vox == 0 or len(labeled) / float(n_vox) < 0.30 or len(labeled) == 0:
        nid = -1
    else:
        uniq, cnts = np.unique(labeled, return_counts=True)
        bi = int(np.argmax(cnts))
        nid = int(uniq[bi] - 1) if cnts[bi] / float(len(labeled)) >= 0.50 else -1
    roi_rows.append(("Dosenbach", idx, idx + 1, nid))

roi_df = pd.DataFrame(roi_rows, columns=["atlas", "roi_idx", "orig_id", "network_id"])
roi_df.to_csv(os.path.join(WORK_DIR, "roi_to_network.csv"), index=False)
for a in ["CC200", "AAL", "Dosenbach", "HO"]:
    print(f"ROI map {a}: n={len(roi_df[roi_df.atlas==a])}, assigned={(roi_df[roi_df.atlas==a]['network_id']>=0).sum()}")

# 2. Load cohort (strictly exclude S04)
df = pd.read_csv(os.path.join(DATA_DIR, "848MDDvs794NC.csv"))
atlas_files = {
    "AAL": "848MDDvs794NC_AAL.npy",
    "CC200": "848MDDvs794NC_CC200.npy",
    "HO": "848MDDvs794NC_HO.npy",
    "Dosenbach": "848MDDvs794NC_Dosenbach.npy",
}
raw_atlases = {k: np.load(os.path.join(DATA_DIR, v), allow_pickle=True).item() for k, v in atlas_files.items()}
cc_ts_obj = np.load(os.path.join(DATA_DIR, "848MDDvs794NC_CC200_with_timeseries.npy"), allow_pickle=True).item()

common_idx = set(df["Index"].values)
for obj in list(raw_atlases.values()) + [cc_ts_obj]:
    common_idx &= set(obj["index"])

cohort = df[df["Index"].isin(common_idx)].copy()
cohort = cohort[cohort["Site"] != 4].sort_values("Index").reset_index(drop=True)
N = len(cohort)
assert N == 1563, f"Expected 1563, got {N}"
sites = cohort["Site"].values.astype(np.int32)
unique_sites = sorted(np.unique(sites).tolist())
assert len(unique_sites) == 16
y = cohort["Dx"].values.astype(np.int32)
indices = cohort["Index"].values.astype(np.int64)

# Waveform groups
ts_map = {int(idx): i for i, idx in enumerate(cc_ts_obj["index"])}
cc_ts = np.stack([cc_ts_obj["timeseries"][ts_map[int(idx)]] for idx in indices], axis=0).astype(np.float64)
ts_c = cc_ts - cc_ts.mean(axis=1, keepdims=True)
ts_n = ts_c / np.maximum(np.linalg.norm(ts_c, axis=1, keepdims=True), 1e-12)
sim = (ts_n.reshape(N, -1) @ ts_n.reshape(N, -1).T) / 200.0
np.fill_diagonal(sim, 0.0)
_, wf_groups = connected_components(sim > 0.90, directed=False)
cohort["wf_group"] = wf_groups
cohort.to_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"), index=False)

# 3. Compute 8 views (Fisher-z and Log-Euclidean on GPU), 111 network FC summaries, and 28 kernel matrices
views = {}
net_summaries_list = []
kernel_28 = np.zeros((28, N, N), dtype=np.float32)
combo_pairs = [(i, j) for i in range(7) for j in range(i, 7)]  # 28 combinations

for atlas_name in ["CC200", "AAL", "Dosenbach", "HO"]:
    obj = raw_atlases[atlas_name]
    idx_map = {int(idx): i for i, idx in enumerate(obj["index"])}
    corr = np.stack([obj["corr"][idx_map[int(idx)]] for idx in indices], axis=0).astype(np.float64)
    P = corr.shape[1]
    # Symmetrize & unit diagonal
    corr = 0.5 * (corr + np.swapaxes(corr, 1, 2))
    eye = np.eye(P)[None, :, :]
    corr = np.where(eye > 0, 1.0, np.clip(corr, -0.999999, 0.999999))
    iu_off = np.triu_indices(P, k=1)
    iu_up = np.triu_indices(P, k=0)

    # Fisher-z view
    fz_mat = np.arctanh(np.clip(corr, -0.999999, 0.999999))
    fz_vec = fz_mat[:, iu_off[0], iu_off[1]].astype(np.float32)
    views[f"{atlas_name}_F"] = fz_vec

    # Log-Euclidean view on GPU: log(0.9*R + 0.1*I)
    reg = 0.9 * corr + 0.1 * eye
    reg_t = torch.tensor(reg, dtype=torch.float64, device=DEVICE)
    evals, evecs = torch.linalg.eigh(reg_t)
    evals = torch.clamp(evals, min=1e-7)
    log_mat = (evecs * torch.log(evals).unsqueeze(1)) @ evecs.transpose(1, 2)
    log_np = log_mat.cpu().numpy()
    log_vec = log_np[:, iu_up[0], iu_up[1]].astype(np.float32)
    views[f"{atlas_name}_L"] = log_vec

    # Network summaries & 28 kernels
    net_ids = roi_df[roi_df["atlas"] == atlas_name].sort_values("roi_idx")["network_id"].values
    assert len(net_ids) == P
    for b_idx, (ni, nj) in enumerate(combo_pairs):
        if ni == nj:
            nodes = np.where(net_ids == ni)[0]
            if len(nodes) < 2:
                continue
            ii, jj = np.triu_indices(len(nodes), k=1)
            edge_vals = fz_mat[:, nodes[ii], nodes[jj]]  # (N, E)
        else:
            nodes_i = np.where(net_ids == ni)[0]
            nodes_j = np.where(net_ids == nj)[0]
            if len(nodes_i) == 0 or len(nodes_j) == 0:
                continue
            edge_vals = fz_mat[:, nodes_i][:, :, nodes_j].reshape(N, -1)
        net_summaries_list.append(edge_vals.mean(axis=1).astype(np.float32))
        if edge_vals.shape[1] >= 3:
            ec = edge_vals - edge_vals.mean(axis=1, keepdims=True)
            en = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-7)
            en_t = torch.tensor(en, dtype=torch.float32, device=DEVICE)
            kernel_28[b_idx] += 0.25 * (en_t @ en_t.T).cpu().numpy()

net_summaries = np.stack(net_summaries_list, axis=1)  # (N, 111)
print(f"Network summaries shape: {net_summaries.shape} (expected (1563, 111))")
assert net_summaries.shape == (N, 111)

# 4. Compute 800 CC200 multitaper spectral features (methods.tex L45)
tapers = dpss(140, NW=2.0, Kmax=3)  # (3, 140)
nfft = 512
spec_feats = np.zeros((N, 800), dtype=np.float32)
for i in range(N):
    tr = 2.5 if sites[i] in (13, 14) else 2.0
    fs = 1.0 / tr
    freqs = np.fft.rfftfreq(nfft, d=tr)
    x_ts = cc_ts[i] - cc_ts[i].mean(axis=0, keepdims=True)  # (140, 200)
    # Multitaper PSD: average across 3 tapers
    psd = np.zeros((len(freqs), 200), dtype=np.float64)
    for k in range(3):
        xw = x_ts * tapers[k][:, None]
        fft_k = np.fft.rfft(xw, n=nfft, axis=0)
        psd += (np.abs(fft_k) ** 2) / 3.0
    # 8 equal-width bands spanning 0.015-0.08 Hz
    edges = np.linspace(0.015, 0.08, 9)
    band_pow = np.zeros((8, 200), dtype=np.float64)
    for b in range(8):
        if b < 7:
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        else:
            m = (freqs >= edges[b]) & (freqs <= edges[b + 1])
        band_pow[b] = np.maximum(psd[m].mean(axis=0), 1e-12)
    log_bp = np.log(band_pow)
    log_bp_c = log_bp - log_bp.mean(axis=0, keepdims=True)
    # First 3 non-DC DCT coefficients (indices 1, 2, 3)
    dct_c = dct(log_bp_c, type=2, axis=0, norm="ortho")[1:4, :]  # (3, 200)
    # Relative log SD of each ROI
    roi_sd = np.maximum(x_ts.std(axis=0), 1e-12)
    rel_log_sd = np.log(roi_sd) - np.log(roi_sd).mean()  # (200,)
    feat_i = np.vstack([dct_c, rel_log_sd[None, :]]).T.reshape(-1)  # (800,)
    spec_feats[i] = feat_i.astype(np.float32)

print(f"Spectral features shape: {spec_feats.shape}, finite={np.isfinite(spec_feats).all()}")

# Save raw precomputed pack
np.savez(
    os.path.join(CACHE_DIR, "raw_views_pack.npz"),
    sites=sites, y=y, indices=indices, wf_groups=wf_groups,
    net_summaries=net_summaries, kernel_28=kernel_28, spec_feats=spec_feats,
    **views,
)
print(f"Saved raw_views_pack.npz in {time.time()-t0:.1f}s")

# 5. Fast exact SVD-accelerated GMVE verification vs sklearn raw LogisticRegression
view_names = ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]

def fit_predict_lr_exact_gpu(X_tr, y_tr, X_te, C):
    # Standardize strictly on X_tr
    X_tr_t = torch.tensor(X_tr, dtype=torch.float64, device=DEVICE)
    X_te_t = torch.tensor(X_te, dtype=torch.float64, device=DEVICE)
    mean = X_tr_t.mean(dim=0, keepdim=True)
    std = X_tr_t.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std == 0, torch.ones_like(std), std)
    X_tr_s = (X_tr_t - mean) / std
    X_te_s = (X_te_t - mean) / std
    # Exact Representer Theorem via Gram matrix eigendecomposition
    G = X_tr_s @ X_tr_s.T
    evals, U = torch.linalg.eigh(G)
    keep = evals > 1e-9
    evals = evals[keep]
    U = U[:, keep]
    s = torch.sqrt(evals)
    Z_tr = (U * s.unsqueeze(0)).cpu().numpy()
    # Z_te = X_te_s @ V = (X_te_s @ X_tr_s.T) @ U / s
    Z_te = (((X_te_s @ X_tr_s.T) @ U) / s.unsqueeze(0)).cpu().numpy()
    clf = LogisticRegression(C=C, max_iter=1500, tol=1e-4, solver="lbfgs")
    clf.fit(Z_tr, y_tr)
    logits = clf.decision_function(Z_te)
    probs = clf.predict_proba(Z_te)[:, 1]
    return logits, probs

# Verify numerical equivalence on 1 view of fold S01 against raw sklearn!
tr_m = (sites != 1)
te_m = (sites == 1)
log_fast, prob_fast = fit_predict_lr_exact_gpu(views["AAL_F"][tr_m], y[tr_m], views["AAL_F"][te_m], C=0.03)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(views["AAL_F"][tr_m].astype(np.float64))
clf_raw = LogisticRegression(C=0.03, max_iter=1500, tol=1e-4, solver="lbfgs").fit(sc.transform(views["AAL_F"][tr_m].astype(np.float64)), y[tr_m])
prob_raw = clf_raw.predict_proba(sc.transform(views["AAL_F"][te_m].astype(np.float64)))[:, 1]
print(f"GPU-SVD vs raw sklearn max |prob diff| = {np.max(np.abs(prob_fast - prob_raw)):.2e}")

# Now verify GMVE across all 16 outer folds for C=0.03 and nested-selected C!
for label, c_map in [
    ("GMVE_C0.03", {s: 0.03 for s in unique_sites}),
    ("GMVE_nestedC", {s: (0.01 if s in (2, 9, 13) else 0.001) for s in unique_sites}),
]:
    all_probs = np.zeros(N, dtype=np.float64)
    site_metrics = []
    for s in unique_sites:
        tr_m = (sites != s)
        te_m = (sites == s)
        ps = []
        for vn in view_names:
            _, p = fit_predict_lr_exact_gpu(views[vn][tr_m], y[tr_m], views[vn][te_m], C=c_map[s])
            ps.append(p)
        p_ens = np.mean(ps, axis=0)
        all_probs[te_m] = p_ens
        yt = y[te_m]
        yp = (p_ens >= 0.5).astype(int)
        site_metrics.append((
            accuracy_score(yt, yp),
            roc_auc_score(yt, p_ens),
            balanced_accuracy_score(yt, yp),
            recall_score(yt, yp, pos_label=1),
            recall_score(yt, yp, pos_label=0),
        ))
    sm = np.array(site_metrics) * 100.0
    yp_all = (all_probs >= 0.5).astype(int)
    print(f"{label} Macro : ACC={sm[:,0].mean():.2f}% AUC={sm[:,1].mean():.2f}% BA={sm[:,2].mean():.2f}% SEN={sm[:,3].mean():.2f}% SPE={sm[:,4].mean():.2f}%")
    print(f"{label} Pooled: ACC={accuracy_score(y,yp_all)*100:.2f}% AUC={roc_auc_score(y,all_probs)*100:.2f}% BA={balanced_accuracy_score(y,yp_all)*100:.2f}% SEN={recall_score(y,yp_all,pos_label=1)*100:.2f}% SPE={recall_score(y,yp_all,pos_label=0)*100:.2f}%")
print(f"Total elapsed: {time.time()-t0:.1f}s")
