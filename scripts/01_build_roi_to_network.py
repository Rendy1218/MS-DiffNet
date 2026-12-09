import os, tarfile
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import datasets as nd
from nilearn.image import resample_to_img

work_dir = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
atlas_dir = os.path.join(work_dir, "atlases")
nilearn_dir = os.path.join(work_dir, "nilearn_data")
os.makedirs(atlas_dir, exist_ok=True)

# 1. Load Schaefer-100 7-network template
schaefer_nii = nib.load(os.path.join(atlas_dir, "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"))
schaefer_txt = os.path.join(atlas_dir, "Schaefer2018_100Parcels_7Networks_order.txt")
net_names = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
parcel_to_net = {}
with open(schaefer_txt, "r") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            pid = int(parts[0])
            pname = parts[1]
            found = -1
            for ni, nname in enumerate(net_names):
                if f"_{nname}_" in pname:
                    found = ni
                    break
            parcel_to_net[pid] = found

# Build 7-network label image (values 1..7, 0=unassigned) in Schaefer space
s_data = np.rint(schaefer_nii.get_fdata()).astype(np.int32)
s_net_data = np.zeros_like(s_data, dtype=np.int32)
for pid, ni in parcel_to_net.items():
    if ni >= 0:
        s_net_data[s_data == pid] = ni + 1
s_net_img = nib.Nifti1Image(s_net_data, schaefer_nii.affine, schaefer_nii.header)
print("Schaefer-100 unique net labels:", np.unique(s_net_data))

def assign_from_3d_label_img(atlas_img, roi_ids, atlas_name):
    resamp = resample_to_img(s_net_img, atlas_img, interpolation="nearest", force_resample=True, copy_header=True)
    net_vol = np.rint(resamp.get_fdata()).astype(np.int32)
    atl_vol = np.rint(atlas_img.get_fdata()).astype(np.int32)
    rows = []
    for idx, rid in enumerate(roi_ids):
        mask = (atl_vol == rid)
        n_vox = int(mask.sum())
        if n_vox == 0:
            rows.append((atlas_name, idx, int(rid), -1, 0.0, 0.0))
            continue
        vals = net_vol[mask]
        labeled = vals[vals > 0]
        cov = len(labeled) / float(n_vox)
        if cov < 0.30 or len(labeled) == 0:
            rows.append((atlas_name, idx, int(rid), -1, cov, 0.0))
            continue
        uniq, cnts = np.unique(labeled, return_counts=True)
        best_i = int(np.argmax(cnts))
        dom = cnts[best_i] / float(len(labeled))
        net_id = int(uniq[best_i] - 1) if dom >= 0.50 else -1
        rows.append((atlas_name, idx, int(rid), net_id, cov, dom))
    return rows

all_rows = []

# 2. AAL116 (SPM12)
aal = nd.fetch_atlas_aal(version="SPM12", data_dir=nilearn_dir)
aal_img = nib.load(aal.maps)
aal_ids = [int(x) for x in aal.indices]
print("AAL116 count:", len(aal_ids))
all_rows.extend(assign_from_3d_label_img(aal_img, aal_ids, "AAL"))

# 3. Harvard-Oxford 112 (96 cortical split L/R + 16 subcortical)
# Check standard DPARSF HO112 ordering (cort-maxprob-thr25-2mm split L/R -> 96 + subcortical 16 excl WM/ventricles/brainstem)
ho_cort = nd.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-2mm", data_dir=nilearn_dir)
ho_sub = nd.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=nilearn_dir)
ho_c_img = nib.load(ho_cort.maps) if isinstance(ho_cort.maps, str) else ho_cort.maps
ho_s_img = nib.load(ho_sub.maps) if isinstance(ho_sub.maps, str) else ho_sub.maps
print("HO cortl labels:", len(ho_cort.labels) - 1, "HO sub labels:", len(ho_sub.labels) - 1)
# Cortical: 1..96
ho_rows_c = assign_from_3d_label_img(ho_c_img, list(range(1, 97)), "HO")
# Subcortical: 21 labels in FSL sub-maxprob; exclude Left/Right Cerebral White Matter, Cortex, Lateral Ventricle?
# Let's print ho_sub.labels to inspect exact 16 subcortical ROIs (DPARSF excludes WM, Cortex, Lateral Ventricles -> 21-6=15 + Brain-Stem = 16!)
print("HO sub label names:", list(enumerate(ho_sub.labels)))
sub_keep = [i for i, name in enumerate(ho_sub.labels) if i > 0 and not any(k in name for k in ["White Matter", "Cerebral Cortex", "Lateral Ventricle"])]
print("HO sub kept count:", len(sub_keep), [(i, ho_sub.labels[i]) for i in sub_keep])
ho_rows_s = assign_from_3d_label_img(ho_s_img, sub_keep, "HO")
# Reindex HO subcortical to 96..111
ho_rows_s = [(a, 96 + k, rid, nid, cov, dom) for k, (a, _, rid, nid, cov, dom) in enumerate(ho_rows_s)]
all_rows.extend(ho_rows_c)
all_rows.extend(ho_rows_s)

# 4. Craddock CC200
crad_tar = os.path.join(atlas_dir, "craddock_2011_parcellations.tar.gz")
crad_dir = os.path.join(atlas_dir, "craddock_2011")
os.makedirs(crad_dir, exist_ok=True)
with tarfile.open(crad_tar, "r:gz") as tf:
    tf.extractall(crad_dir)
# Find tcorr05_2level_all.nii.gz
cc_file = None
for root, _, files in os.walk(crad_dir):
    for fn in files:
        if "tcorr05_2level_all" in fn and fn.endswith(".nii.gz"):
            cc_file = os.path.join(root, fn)
print("Craddock file:", cc_file)
cc_4d = nib.load(cc_file)
# Find the volume with ~200 ROIs (DPARSF CC200 is volume index 19, 200 parcels)
cc_data_4d = cc_4d.get_fdata()
best_vol = None
for v in range(cc_data_4d.shape[-1]):
    u = np.unique(np.rint(cc_data_4d[..., v]).astype(np.int32))
    u = u[u > 0]
    if len(u) == 200:
        best_vol = v
        print(f"Craddock volume {v} has exact 200 ROIs!")
        break
if best_vol is None:
    for v in range(cc_data_4d.shape[-1]):
        u = np.unique(np.rint(cc_data_4d[..., v]).astype(np.int32))
        u = u[u > 0]
        if abs(len(u) - 200) <= 5:
            best_vol = v
            print(f"Craddock volume {v} has {len(u)} ROIs")
cc_3d = nib.Nifti1Image(np.rint(cc_data_4d[..., best_vol]).astype(np.int32), cc_4d.affine, cc_4d.header)
cc_ids = sorted([int(x) for x in np.unique(cc_3d.get_fdata()) if x > 0])
all_rows.extend(assign_from_3d_label_img(cc_3d, cc_ids, "CC200"))

# 5. Dosenbach 160 (5mm spheres around MNI coordinates in Schaefer 2mm space)
dos = nd.fetch_coords_dosenbach_2010()
coords = np.asarray(dos.rois[["x", "y", "z"]].values, dtype=np.float64)
print("Dosenbach coords:", coords.shape)
# Build voxel grid in Schaefer space
shape = s_net_data.shape
ijk = np.indices(shape).reshape(3, -1).T  # (V, 3)
xyz = nib.affines.apply_affine(schaefer_nii.affine, ijk)  # (V, 3)
s_flat = s_net_data.reshape(-1)
dos_rows = []
for idx, c in enumerate(coords):
    d2 = np.sum((xyz - c) ** 2, axis=1)
    mask = d2 <= (5.0 ** 2)  # 5mm radius sphere (standard Dosenbach 160 in DPARSF)
    n_vox = int(mask.sum())
    vals = s_flat[mask]
    labeled = vals[vals > 0]
    cov = len(labeled) / float(max(n_vox, 1))
    if cov < 0.30 or len(labeled) == 0:
        dos_rows.append(("Dosenbach", idx, idx + 1, -1, cov, 0.0))
    else:
        uniq, cnts = np.unique(labeled, return_counts=True)
        bi = int(np.argmax(cnts))
        dom = cnts[bi] / float(len(labeled))
        nid = int(uniq[bi] - 1) if dom >= 0.50 else -1
        dos_rows.append(("Dosenbach", idx, idx + 1, nid, cov, dom))
all_rows.extend(dos_rows)

res_df = pd.DataFrame(all_rows, columns=["atlas", "roi_idx", "orig_id", "network_id", "coverage", "dominance"])
out_csv = os.path.join(work_dir, "roi_to_network.csv")
res_df.to_csv(out_csv, index=False)

# Verify number of network combinations per atlas!
total_combos = 0
for atlas in ["CC200", "AAL", "Dosenbach", "HO"]:
    sub = res_df[res_df["atlas"] == atlas]
    net_counts = {n: int((sub["network_id"] == n).sum()) for n in range(7)}
    combos = 0
    for i in range(7):
        for j in range(i, 7):
            if i == j:
                n_edges = net_counts[i] * (net_counts[i] - 1) // 2
            else:
                n_edges = net_counts[i] * net_counts[j]
            if n_edges > 0:
                combos += 1
    total_combos += combos
    print(f"{atlas}: assigned={(sub['network_id']>=0).sum()}/{len(sub)}, per_net={net_counts}, nonempty_combos={combos}")
print(f"TOTAL nonempty network summaries: {total_combos} (paper = 111)")
