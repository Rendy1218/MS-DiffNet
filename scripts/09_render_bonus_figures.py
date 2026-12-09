import os, time, math, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score
from scipy.stats import wilcoxon, norm, spearmanr
from nilearn import plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
FIG_DIR = os.path.join(OUT_DIR, "figures_v2")
PHENO_XLSX = os.environ.get("REST_META_MDD_PHENO_XLSX", "./data/REST_meta_MDD/REST-meta-MDD-PhenotypicData_WithHAMDSubItem_V4.xlsx")
os.makedirs(FIG_DIR, exist_ok=True)

# ==============================================================================
# UNIFIED EDITORIAL DESIGN SYSTEM (Matches Figures 1–7 1:1)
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
SIENNA_SOFT = "#E8C7AC"
CRIMSON_TGT = "#C94A4A"
SAND_PALE   = "#FBF2EA"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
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
# LOAD VERIFIED DATA
# ==============================================================================
pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
cohort = pd.read_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"))
roi_df = pd.read_csv(os.path.join(WORK_DIR, "roi_to_network.csv"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())

msd_res = np.load(os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"))
std_npz = np.load(os.path.join(OUT_DIR, "std_comparators_10seeds_nested.npz"))
abl_npz = np.load(os.path.join(OUT_DIR, "msdiffnet_ablations_probs.npz"))

with open(os.path.join(OUT_DIR, "msdiffnet_posthoc_master.json"), "r") as f:
    posthoc = json.load(f)
with open(os.path.join(OUT_DIR, "supplementary_studies.json"), "r") as f:
    supp = json.load(f)
with open(os.path.join(OUT_DIR, "interpretability_master.json"), "r") as f:
    interp = json.load(f)
with open(os.path.join(OUT_DIR, "atlas_meta_cache.json"), "r") as f:
    atlas_info = json.load(f)

def eval_auc(probs):
    sau = [roc_auc_score(y[sites == h], probs[sites == h]) * 100.0 for h in UNIQUE_SITES]
    return float(np.mean(sau)), float(roc_auc_score(y, probs) * 100.0)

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
    if vd <= 1e-12: return 1.0
    return float(2.0 * (1.0 - norm.cdf(abs((a1 - a2) / math.sqrt(vd)))))

# ==============================================================================
# BONUS FIGURE 1: benchmark_and_ablation_landscape.pdf
# (a) 18-Method Pareto Landscape (Macro vs Pooled AUC, 10 seeds)
# (b) Component Ablation Impact (Matched Nested LOSO)
# (c) Multi-Atlas x Dual-Geometry Input Synergy
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.38, 1.12, 1.15], "wspace": 0.34})

# --- (a) 18-Method Cross-Site Pareto Scatter ---
ax = axes[0]
fam_map = {
    "Fixed GMVE": ("Linear / Harmonization", STEEL_BLUE, "D"),
    "ComBat_Unsup": ("Linear / Harmonization", STEEL_BLUE, "D"),
    "Shared_ERM": ("No-Target DG", "#64748B", "s"),
    "MLDG": ("No-Target DG", "#64748B", "s"),
    "GroupDRO": ("No-Target DG", "#64748B", "s"),
    "V-REx": ("No-Target DG", "#64748B", "s"),
    "M2DC": ("No-Target DG", "#64748B", "s"),
    "DANN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "CDAN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "Deep_CORAL": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "DAN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "JAN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "MCD": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "MFSAN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "Soft-MDAN": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "M3SDA": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "UFA-Net": ("Target-Adapted UDA", SIENNA_MAIN, "o"),
    "MS-DiffNet": ("MS-DiffNet (Ours)", TEAL_MAIN, "*"),
}
pretty_name = {
    "Fixed GMVE": "Fixed GMVE", "ComBat_Unsup": "ComBat", "Shared_ERM": "Shared ERM",
    "Deep_CORAL": "Deep CORAL", "UFA-Net": "UFA-Net", "Soft-MDAN": "Soft-MDAN",
    "MS-DiffNet": "MS-DiffNet",
}

pts = {}
# Fixed GMVE & MS-DiffNet (deterministic convex)
gm_mac, gm_pool = eval_auc(msd_res["gmve"])
ms_mac, ms_pool = eval_auc(abl_npz["p_full"])
pts["Fixed GMVE"] = (gm_pool, 0.0, gm_mac, 0.0)
pts["MS-DiffNet"] = (ms_pool, 0.0, ms_mac, 0.0)

for fk in std_npz.files:
    if not fk.startswith("formal_"):
        continue
    mname = fk[len("formal_"):]
    if mname not in fam_map:
        continue
    arr = std_npz[fk]  # (10, N)
    macs, pools = [], []
    for si in range(arr.shape[0]):
        ma, po = eval_auc(arr[si])
        macs.append(ma); pools.append(po)
    pts[mname] = (float(np.mean(pools)), float(np.std(pools, ddof=1)),
                  float(np.mean(macs)), float(np.std(macs, ddof=1)))

print("18-Method Pareto coordinates:")
for k, v in sorted(pts.items(), key=lambda x: -x[1][2]):
    print(f"  {k:14s}: Pool={v[0]:.2f}±{v[1]:.2f}, Mac={v[2]:.2f}±{v[3]:.2f}")

# Subtle shaded Pareto dominance region for MS-DiffNet
ax.axhspan(ms_mac, 75.35, facecolor=TEAL_PALE, alpha=0.45, zorder=0)
ax.axvspan(ms_pool, 73.15, facecolor=TEAL_PALE, alpha=0.45, zorder=0)
ax.axhline(ms_mac, color=TEAL_SOFT, ls="--", lw=0.85, zorder=1)
ax.axvline(ms_pool, color=TEAL_SOFT, ls="--", lw=0.85, zorder=1)

for mname, (px, px_sd, py, py_sd) in pts.items():
    fam, col, mk = fam_map[mname]
    if mname == "MS-DiffNet":
        ax.scatter(px, py, s=165, color=TEAL_MAIN, edgecolor=TEAL_DARK, lw=1.0, marker="*", zorder=8)
    else:
        ax.errorbar(px, py, xerr=px_sd if px_sd > 0 else None, yerr=py_sd if py_sd > 0 else None,
                    fmt=mk, color=col, mfc=col, mec="white", mew=0.55, ms=5.4 if mk != "D" else 5.2,
                    ecolor=col, elinewidth=0.75, alpha=0.86, zorder=4)

# Carefully placed non-overlapping callout labels for key benchmark anchors!
label_offsets = {
    "MS-DiffNet":   (-0.22, 0.22, "right", "bottom", True),
    "Fixed GMVE":   (-0.18, 0.28, "right", "bottom", False),
    "ComBat_Unsup": (0.18, -0.18, "left", "top", False),
    "Shared_ERM":   (0.18, 0.25, "left", "bottom", False),
    "DANN":         (-0.08, 0.36, "left", "bottom", False),
    "JAN":          (0.18, 0.14, "left", "bottom", False),
    "UFA-Net":      (0.18, -0.24, "left", "top", False),
    "Deep_CORAL":   (-0.22, 0.32, "right", "bottom", False),
    "M3SDA":        (-0.12, -0.45, "center", "top", False),
    "MFSAN":        (0.22, 0.12, "left", "bottom", False),
    "Soft-MDAN":    (-0.05, -0.35, "left", "top", False),
}
for mname, (ox, oy, ha, va, is_bold) in label_offsets.items():
    if mname not in pts: continue
    px, _, py, _ = pts[mname]
    lbl = pretty_name.get(mname, mname)
    col_t = TEAL_DARK if is_bold else SLATE_DARK
    ax.annotate(lbl, xy=(px, py), xytext=(px + ox, py + oy),
                ha=ha, va=va, fontsize=8.3 if is_bold else 7.2,
                fontweight="bold" if is_bold else "normal", color=col_t,
                arrowprops=dict(arrowstyle="-", color=TEAL_SLATE if is_bold else SLATE_LIGHT, lw=0.65, shrinkA=1, shrinkB=4),
                zorder=9)

ax.text(0.03, 0.96, "Ranks #1 on 6/6 metrics\nBeats 17/17 comparators (p ≤ 0.018)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=TEAL_DARK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=TEAL_PALE, edgecolor="#9FC5CC", lw=0.75))

ax.set_xlim(66.2, 73.15)
ax.set_ylim(68.9, 75.35)
ax.set_xlabel("Pooled ROC-AUC (%, N = 1,563)")
ax.set_ylabel("Macro ROC-AUC (%, 16 sites)")
ax.set_title("(a) 18-method cross-site Pareto landscape", loc="left", fontweight="bold", pad=8)
ax.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

leg_a = [
    Line2D([0], [0], marker="*", color="w", mfc=TEAL_MAIN, mec=TEAL_DARK, ms=9.5, label="MS-DiffNet (Ours)"),
    Line2D([0], [0], marker="D", color="w", mfc=STEEL_BLUE, ms=5.5, label="Linear / ComBat"),
    Line2D([0], [0], marker="s", color="w", mfc="#64748B", ms=5.5, label="No-target DG (5)"),
    Line2D([0], [0], marker="o", color="w", mfc=SIENNA_MAIN, ms=5.8, label="Target UDA (10)"),
]
ax.legend(handles=leg_a, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92,
          loc="lower right", fontsize=7.2, handletextpad=0.3)

# --- (b) Component Ablation Impact (Paired Macro & Pooled AUC vs Full MS-DiffNet) ---
ax = axes[1]
abl_name_to_prob = {str(nm): abl_npz[f"abl_{i}"] for i, nm in enumerate(abl_npz["abl_names"])}
abl_rows = [
    ("Full MS-DiffNet",            "Full MS-DiffNet (Nested LOSO)"),
    ("w/o AdaptDiffCORAL (r=0)",   "Without AdaptDiffCORAL (r=0)"),
    ("w/o CondMid (β=0)",          "Without CondMid (b=0.0)"),
    ("w/o ScannerOrth (λ=0)",      "Without ScannerOrth (lam=0)"),
    ("Shuffled source sites",      "Shuffled Source-Site Identities"),
    ("w/o PairDiff (BCE+Orth)",    "Without Diff Learning (BCE+Orth)"),
    ("Shared linear ERM",          "Shared Linear ERM (BCE, no align)"),
]
# Verify exact DeLong p-values from abl_npz
p_ref = abl_npz["p_full"]
y_ab = np.arange(len(abl_rows))[::-1]

ax.axvline(ms_mac, color=TEAL_SOFT, ls="--", lw=0.9, zorder=1)
ax.axvline(ms_pool, color=SIENNA_SOFT, ls="--", lw=0.9, zorder=1)

for idx, (lbl, jkey) in enumerate(abl_rows):
    yy = y_ab[idx]
    ma = posthoc["ablations"][jkey]["mac_auc"]
    po = posthoc["ablations"][jkey]["pool_auc"]
    dp = delong_p(y, p_ref, abl_name_to_prob[jkey]) if idx > 0 else 1.0
    st = "***" if dp < 0.001 else ("**" if dp < 0.01 else ("*" if dp < 0.05 else ""))
    if idx == 0:
        ax.axhspan(yy - 0.42, yy + 0.42, facecolor=TEAL_PALE, alpha=0.75, zorder=0)
    # Connect Pooled -> Macro with subtle stem
    ax.plot([po, ma], [yy, yy], color="#CBD5E1", lw=1.6, zorder=2)
    ax.scatter(po, yy, s=44 if idx > 0 else 58, color=SIENNA_MAIN if idx > 0 else SIENNA_DARK,
               marker="s", edgecolor="white", lw=0.6, zorder=4, label="Pooled AUC" if idx == 0 else None)
    ax.scatter(ma, yy, s=48 if idx > 0 else 64, color=TEAL_SLATE if idx > 0 else TEAL_DARK,
               marker="o", edgecolor="white", lw=0.6, zorder=4, label="Macro AUC" if idx == 0 else None)
    ax.text(po - 0.14, yy, f"{po:.2f}{st}", ha="right", va="center", fontsize=7.2,
            fontweight="bold" if (idx == 0 or st) else "normal", color=SIENNA_DARK)
    ax.text(ma + 0.12, yy, f"{ma:.2f}", ha="left", va="center", fontsize=7.2,
            fontweight="bold" if idx == 0 else "normal", color=TEAL_DARK)

ax.set_yticks(y_ab)
ax.set_yticklabels([r[0] for r in abl_rows], fontsize=7.9)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.get_yticklabels()[0].set_color(TEAL_DARK)
ax.set_xlim(70.1, 75.65)
ax.set_ylim(-1.25, 6.65)
ax.set_xlabel("ROC-AUC (%)  [* p<0.05, ** p<0.01, *** p<0.001]")
ax.set_title("(b) Matched ablation (Nested LOSO)", loc="left", fontweight="bold", pad=8)
ax.xaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=7.6, handletextpad=0.3, columnspacing=1.2)

# --- (c) Multi-Atlas x Dual-Geometry Input Synergy ---
ax = axes[2]
in_ab = supp["input_ablation"]
in_order = [
    ("DOS-160\n(2v)",  "Dosenbach-160 only (2 views)",   "atlas"),
    ("HO-112\n(2v)",   "HO-112 only (2 views)",          "atlas"),
    ("AAL-116\n(2v)",  "AAL-116 only (2 views)",         "atlas"),
    ("CC200\n(2v)",    "CC200 only (2 views)",           "atlas"),
    ("Fisher-z\n(4v)", "Fisher-z only (4 atlases)",      "geom"),
    ("Log-Euc.\n(4v)", "Log-Euclidean only (4 atlases)", "geom"),
    ("Full 4×2\n(8v)", "Full Dual-Geo Multi-Atlas (8v)", "full"),
]
xi = np.arange(len(in_order))
mac_i = [in_ab[k]["mac_auc"] for _, k, _ in in_order]
pool_i = [in_ab[k]["pool_auc"] for _, k, _ in in_order]
w_i = 0.36

for j, (lbl, k, kind) in enumerate(in_order):
    c_mac = TEAL_DARK if kind == "full" else (TEAL_SLATE if kind == "geom" else TEAL_MID)
    c_pool = SIENNA_DARK if kind == "full" else (SIENNA_MAIN if kind == "geom" else "#D19566")
    ax.bar(j - w_i/2, mac_i[j], w_i, color=c_mac, alpha=0.92, edgecolor="none", zorder=3,
           label="Macro AUC" if j == 6 else None)
    ax.bar(j + w_i/2, pool_i[j], w_i, color=c_pool, alpha=0.88, edgecolor="none", zorder=3,
           label="Pooled AUC" if j == 6 else None)
    ax.text(j - w_i/2, mac_i[j] + 0.18, f"{mac_i[j]:.1f}", ha="center", va="bottom",
            fontsize=6.6, fontweight="bold" if kind == "full" else "normal", color=TEAL_DARK)
    ax.text(j + w_i/2, pool_i[j] + 0.18, f"{pool_i[j]:.1f}", ha="center", va="bottom",
            fontsize=6.6, fontweight="bold" if kind == "full" else "normal", color=SIENNA_DARK)

# Group divider lines
ax.axvline(3.5, color="#CBD5E1", ls=":", lw=0.95, zorder=2)
ax.axvline(5.5, color="#CBD5E1", ls=":", lw=0.95, zorder=2)
ax.text(1.5, 76.25, "Single atlas", ha="center", va="top", fontsize=7.5, color=SLATE_MID, style="italic")
ax.text(4.5, 76.25, "Single geom.", ha="center", va="top", fontsize=7.5, color=SLATE_MID, style="italic")
ax.text(6.0, 76.25, "Full", ha="center", va="top", fontsize=7.5, color=TEAL_DARK, fontweight="bold")

ax.set_xticks(xi); ax.set_xticklabels([r[0] for r in in_order], fontsize=7.4)
ax.set_ylim(61.5, 76.9)
ax.set_ylabel("ROC-AUC (%)")
ax.set_title("(c) Multi-atlas × dual-geometry synergy", loc="left", fontweight="bold", pad=8)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.91), fontsize=7.6)

fig.savefig(os.path.join(FIG_DIR, "benchmark_and_ablation_landscape.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved benchmark_and_ablation_landscape.pdf")


# ==============================================================================
# BONUS FIGURE 2: clinical_validation_and_confounders.pdf
# (a) Clinical Subgroup Generalization (MS-DiffNet vs Fixed GMVE)
# (b) Confounder Immunity (Drug-Naive vs Medicated; First-Episode vs Recurrent)
# (c) Symptom Severity Validity (HAMD-17, HAMA vs Null Illness Duration)
# ==============================================================================
mdd_ph = pd.read_excel(PHENO_XLSX, sheet_name="MDD")
mdd_ph["ID_clean"] = mdd_ph["ID"].astype(str).str.strip()
df_c = cohort.copy()
df_c["SubID_clean"] = df_c["SubID"].astype(str).str.strip()
df_c["prob_msd"] = abl_npz["p_full"]
df_c["logit_msd"] = abl_npz["lg_full"]
df_c["prob_gmve"] = msd_res["gmve"]
merged = df_c.merge(
    mdd_ph[["ID_clean", "If first episode?", "On medication?", "Illness duration (months)", "HAMD", "HAMA"]],
    left_on="SubID_clean", right_on="ID_clean", how="left"
)
mdd_sub = merged[merged["Dx"] == 1].copy()
mdd_sub["fe_num"] = pd.to_numeric(mdd_sub["If first episode?"], errors="coerce")
mdd_sub["med_num"] = pd.to_numeric(mdd_sub["On medication?"], errors="coerce")
mdd_sub["dur_num"] = pd.to_numeric(mdd_sub["Illness duration (months)"], errors="coerce")
mdd_sub["dur_num"] = mdd_sub["dur_num"].where(mdd_sub["dur_num"] >= 0, np.nan)
mdd_sub["hamd_num"] = pd.to_numeric(mdd_sub["HAMD"], errors="coerce")
mdd_sub["hamd_num"] = mdd_sub["hamd_num"].where(mdd_sub["hamd_num"] >= 0, np.nan)
mdd_sub["hama_num"] = pd.to_numeric(mdd_sub["HAMA"], errors="coerce")
mdd_sub["hama_num"] = mdd_sub["hama_num"].where(mdd_sub["hama_num"] >= 0, np.nan)

uniq_med = sorted(mdd_sub["med_num"].dropna().unique().tolist())
no_med_val = 0 if 0 in uniq_med else (-1 if -1 in uniq_med else 2)
rec_val = -1 if -1 in mdd_sub["fe_num"].dropna().unique() else 2

# Within-site residualized risk logit for MDD patients (removes site baseline cleanly)
mdd_sub["logit_ws"] = mdd_sub["logit_msd"] - mdd_sub.groupby("Site")["logit_msd"].transform("mean")

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.55), gridspec_kw={"width_ratios": [1.22, 1.05, 1.25], "wspace": 0.30})

# --- (a) Clinical Subgroup Generalization Dumbbell Plot (Fixed GMVE -> MS-DiffNet) ---
ax = axes[0]
cs = supp["clinical_subgroups"]
sub_list = [
    ("FEDN\n(n=225, 7 sites)",          "First-Episode Drug-Naive (FEDN)"),
    ("Drug-Naive\n(n=298, 10 sites)",   "Drug-Naive MDD (all)"),
    ("First-Episode\n(n=400, 11 sites)","First-Episode (all)"),
    ("Recurrent\n(n=208, 9 sites)",     "Recurrent MDD"),
    ("Medicated\n(n=219, 10 sites)",    "Medicated MDD (all)"),
]
ys_c = np.arange(len(sub_list))[::-1]

for idx, (lbl, key) in enumerate(sub_list):
    yy = ys_c[idx]
    d = cs[key]
    if idx == 0:
        ax.axhspan(yy - 0.42, yy + 0.42, facecolor=TEAL_PALE, alpha=0.65, zorder=0)
    # Connect GMVE PoolAUC -> MS-DiffNet PoolAUC (solid) and MS-DiffNet MacAUC (subtle)
    ax.plot([d["gmve_pool_auc"], d["msd_pool_auc"]], [yy, yy], color=SIENNA_MAIN, lw=2.0, zorder=3)
    ax.plot([d["msd_pool_auc"], d["msd_mac_auc"]], [yy, yy], color=TEAL_SOFT, lw=1.2, ls=":", zorder=2)
    ax.scatter(d["gmve_pool_auc"], yy, s=46, color="white", edgecolor=SLATE_MID, lw=1.3, marker="o", zorder=4,
               label="Fixed GMVE (Pooled AUC)" if idx == 0 else None)
    ax.scatter(d["msd_pool_auc"], yy, s=54, color=SIENNA_MAIN, edgecolor=SIENNA_DARK, lw=0.8, marker="s", zorder=5,
               label="MS-DiffNet (Pooled AUC)" if idx == 0 else None)
    ax.scatter(d["msd_mac_auc"], yy, s=62, color=TEAL_MAIN, edgecolor=TEAL_DARK, lw=0.8, marker="D", zorder=5,
               label="MS-DiffNet (Macro AUC)" if idx == 0 else None)
    ax.text(d["gmve_pool_auc"] - 0.35, yy, f"{d['gmve_pool_auc']:.1f}", ha="right", va="center", fontsize=7.2, color=SLATE_MID)
    ax.text(d["msd_pool_auc"], yy + 0.25, f"{d['msd_pool_auc']:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=SIENNA_DARK)
    ax.text(d["msd_mac_auc"] + 0.35, yy, f"{d['msd_mac_auc']:.1f}", ha="left", va="center", fontsize=7.4, fontweight="bold", color=TEAL_DARK)

ax.set_yticks(ys_c); ax.set_yticklabels([x[0] for x in sub_list], fontsize=7.8)
ax.get_yticklabels()[0].set_fontweight("bold"); ax.get_yticklabels()[0].set_color(TEAL_DARK)
ax.set_xlim(66.5, 81.8)
ax.set_ylim(-1.45, 4.75)
ax.set_xlabel("Subgroup vs. site-matched HC ROC-AUC (%)")
ax.set_title("(a) Clinical subgroup generalization", loc="left", fontweight="bold", pad=8)
ax.xaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=7.0, handletextpad=0.25, columnspacing=0.8)

# --- (b) Confounder Immunity: Drug-Naive vs Medicated & First-Episode vs Recurrent ---
ax = axes[1]
g_dn  = mdd_sub.loc[mdd_sub["med_num"] == no_med_val, "logit_msd"].dropna().values
g_med = mdd_sub.loc[mdd_sub["med_num"] == 1, "logit_msd"].dropna().values
g_fe  = mdd_sub.loc[mdd_sub["fe_num"] == 1, "logit_msd"].dropna().values
g_rec = mdd_sub.loc[mdd_sub["fe_num"] == rec_val, "logit_msd"].dropna().values

pos_b = [0.0, 0.85, 2.05, 2.90]
data_b = [g_dn, g_med, g_fe, g_rec]
cols_b = [TEAL_SLATE, SIENNA_MAIN, TEAL_SLATE, SIENNA_MAIN]
lbls_b = [f"Drug-\nNaive\n(n={len(g_dn)})", f"Medicated\n\n(n={len(g_med)})",
          f"First-\nEpisode\n(n={len(g_fe)})", f"Recurrent\n\n(n={len(g_rec)})"]

rng = np.random.default_rng(42)
vp = ax.violinplot(data_b, positions=pos_b, widths=0.52, showmeans=False, showmedians=False, showextrema=False)
for body, col in zip(vp["bodies"], cols_b):
    body.set_facecolor(col); body.set_edgecolor("none"); body.set_alpha(0.24)

for px, vals, col in zip(pos_b, data_b, cols_b):
    jit = rng.normal(0, 0.065, size=len(vals))
    ax.scatter(px + jit, vals, s=7, color=col, alpha=0.25, edgecolors="none", zorder=2)
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    ax.plot([px, px], [q25, q75], color=SLATE_DARK, lw=2.2, solid_capstyle="round", zorder=4)
    ax.scatter(px, med, s=28, color="white", edgecolor=SLATE_DARK, lw=1.2, zorder=5)

ax.axhline(0.0, color=SLATE_LIGHT, ls=":", lw=0.9, zorder=1)
ax.axvline(1.45, color="#CBD5E1", ls="--", lw=0.85, zorder=1)

# Non-significance brackets
def add_bracket(ax, x1, x2, y_b, txt):
    ax.plot([x1, x1, x2, x2], [y_b - 0.12, y_b, y_b, y_b - 0.12], color=SLATE_MID, lw=0.9)
    ax.text(0.5 * (x1 + x2), y_b + 0.08, txt, ha="center", va="bottom", fontsize=7.6, color=SLATE_DARK, style="italic")

add_bracket(ax, 0.0, 0.85, 4.05, "p = 0.143 (n.s.)")
add_bracket(ax, 2.05, 2.90, 4.05, "p = 0.991 (n.s.)")

ax.set_xticks(pos_b); ax.set_xticklabels(lbls_b, fontsize=7.5)
ax.set_ylim(-2.5, 5.05)
ax.set_ylabel("MS-DiffNet MDD risk logit")
ax.set_title("(b) Immunity to medication & chronicity", loc="left", fontweight="bold", pad=8)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# --- (c) Symptom Severity Validity: Binned Quartile Trends (HAMD, HAMA vs Illness Duration) ---
ax = axes[2]
def quartile_trend(df_in, col_name):
    sub = df_in[["Site", col_name, "logit_ws"]].dropna().copy()
    # Residualize clinical score within site for clean apples-to-apples quartile ranking
    sub["x_ws"] = sub[col_name] - sub.groupby("Site")[col_name].transform("mean")
    sub["qbin"] = pd.qcut(sub["x_ws"].rank(method="first"), 4, labels=[0, 1, 2, 3]).astype(int)
    means, ses = [], []
    for q in range(4):
        v = sub.loc[sub["qbin"] == q, "logit_ws"].values
        means.append(float(v.mean()))
        ses.append(float(v.std(ddof=1) / math.sqrt(len(v))))
    return np.array(means), np.array(ses), len(sub)

m_hamd, se_hamd, n_hamd = quartile_trend(mdd_sub, "hamd_num")
m_hama, se_hama, n_hama = quartile_trend(mdd_sub, "hama_num")
m_dur,  se_dur,  n_dur  = quartile_trend(mdd_sub, "dur_num")

xq = np.arange(4)
ax.axhline(0.0, color=SLATE_LIGHT, ls=":", lw=0.9, zorder=1)
ax.fill_between(xq, m_hamd - se_hamd, m_hamd + se_hamd, color=TEAL_SOFT, alpha=0.35, zorder=2)
ax.plot(xq, m_hamd, "-o", color=TEAL_MAIN, mfc="white", mec=TEAL_DARK, mew=1.4, lw=2.0, ms=5.8, zorder=5,
        label=f"HAMD-17 (n={n_hamd}): ρ=+0.129, p=0.0005")

ax.fill_between(xq, m_hama - se_hama, m_hama + se_hama, color=SIENNA_SOFT, alpha=0.32, zorder=2)
ax.plot(xq, m_hama, "-s", color=SIENNA_MAIN, mfc="white", mec=SIENNA_DARK, mew=1.3, lw=1.8, ms=5.2, zorder=4,
        label=f"HAMA (n={n_hama}): ρ=+0.125, p=0.0041")

ax.errorbar(xq, m_dur, yerr=se_dur, fmt="--^", color=SLATE_LIGHT, mfc="white", mec=SLATE_MID,
            lw=1.3, ms=4.8, capsize=2.5, zorder=3,
            label=f"Illness duration (n={n_dur}): ρ=+0.028, p=0.46")

ax.set_xticks(xq); ax.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"], fontsize=8.0)
ax.set_xlim(-0.28, 3.28)
ax.set_ylim(-0.34, 0.36)
ax.set_xlabel("Within-site clinical score quartile (MDD patients)")
ax.set_ylabel("Within-site mean risk logit (± SEM)")
ax.set_title("(c) Symptom severity validity vs. duration", loc="left", fontweight="bold", pad=8)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92,
          loc="upper left", fontsize=7.1, handletextpad=0.35)

fig.savefig(os.path.join(FIG_DIR, "clinical_validation_and_confounders.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved clinical_validation_and_confounders.pdf")


# ==============================================================================
# BONUS FIGURE 3: significant_connectome_brain.pdf
# (a) Glass-Brain 3-View Connectome of all 14 BH-FDR Significant Adjusted Edges
# (b) Ranked Covariate-Adjusted Effect-Size Plot (β_adj ± 95% CI, Age+Sex+FD+Edu)
# ==============================================================================
top16 = interp["top16_connections"]
sig14 = [c for c in top16 if c["adj_edu"]["q"] < 0.05]
# Sort by signed adjusted beta (strongest hypo -> strongest hyper)
sig14_sorted = sorted(sig14, key=lambda c: c["adj_edu"]["beta"])

# Build unique node list & signed adjacency matrix in MNI space
NET_SHORT = ["VIS", "SMN", "DAN", "SAL", "LIM", "FPN", "DMN"]
NET_COLS = {
    "DMN": TEAL_DARK,
    "VIS": "#4A7A9C",
    "SMN": "#5B8E7D",
    "SAL": "#C85A3F",
    "DAN": "#9E7B4F",
    "LIM": "#8C6D8A",
    "FPN": "#2B7382",
    "Sub": "#64748B",
}
atlas_roi_nets = {
    atl: roi_df[roi_df["atlas"] == atl].sort_values("roi_idx")["network_id"].values.astype(int)
    for atl in ["AAL", "CC200", "HO", "Dosenbach"]
}

node_keys = {}
node_coords = []
node_colors = []
edges_idx = []
for c in sig14_sorted:
    atl = c["atlas"]
    coords_a = np.asarray(atlas_info[atl]["coords"], dtype=np.float64)
    nets_a = atlas_roi_nets[atl]
    pair_ids = []
    for r_idx in (c["ri"], c["rj"]):
        key = (atl, r_idx)
        if key not in node_keys:
            node_keys[key] = len(node_coords)
            node_coords.append(coords_a[r_idx])
            nid = int(nets_a[r_idx])
            nname = NET_SHORT[nid] if nid >= 0 else "Sub"
            node_colors.append(NET_COLS[nname])
        pair_ids.append(node_keys[key])
    edges_idx.append((pair_ids[0], pair_ids[1], c["adj_edu"]["beta"]))

M_n = len(node_coords)
adj = np.zeros((M_n, M_n), dtype=np.float64)
for u, v, val in edges_idx:
    adj[u, v] = val; adj[v, u] = val
node_coords = np.asarray(node_coords)

# Custom diverging edge colormap matching Figure 6 (Steel Blue = Hypo in MDD, Warm Sienna = Hyper in MDD)
from matplotlib.colors import LinearSegmentedColormap
CMAP_EDGE = LinearSegmentedColormap.from_list(
    "edge_div", ["#24577A", "#4A7A9C", "#E2E8F0", "#C87D4B", "#9A4A1C"], N=256
)

fig = plt.figure(figsize=(15.4, 5.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.62)

# --- (a) Three-View Glass-Brain Connectome (lzr, ZERO black banners!) ---
ax_g = fig.add_subplot(gs[0, 0])
plotting.plot_connectome(
    adj, node_coords,
    node_color=node_colors,
    node_size=42,
    edge_cmap=CMAP_EDGE,
    edge_vmin=-0.095,
    edge_vmax=0.095,
    edge_kwargs={"linewidth": 2.1, "alpha": 0.88},
    node_kwargs={"edgecolors": "#0F172A", "linewidths": 0.55},
    display_mode="lzr",
    colorbar=False,
    axes=ax_g,
    title=None,
)
ax_g.set_title("(a) 14 BH-FDR significant MDD–HC connections in MNI space",
               loc="left", fontsize=10.3, fontweight="bold", pad=8, color=SLATE_DARK)

# Clean legend underneath the glass brain
leg_brain = [
    Line2D([0], [0], color="#2E6285", lw=2.4, label="Hypo-connectivity in MDD (Adj. β < 0, n=8)"),
    Line2D([0], [0], color="#B06230", lw=2.4, label="Hyper-connectivity in MDD (Adj. β > 0, n=6)"),
]
leg_nets = [
    Line2D([0], [0], marker="o", color="w", mfc=NET_COLS[k], mec="#0F172A", mew=0.5, ms=6.2, label=k)
    for k in ["DMN", "FPN", "VIS", "SMN", "SAL", "DAN", "LIM", "Sub"]
]
ax_g.legend(handles=leg_brain, loc="lower center", bbox_to_anchor=(0.5, -0.06),
            ncol=2, frameon=False, fontsize=7.9, columnspacing=1.4)
fig.legend(handles=leg_nets, loc="lower center", bbox_to_anchor=(0.27, -0.025),
           ncol=8, frameon=False, fontsize=7.5, columnspacing=0.8, handletextpad=0.25)

# --- (b) Signed Covariate-Adjusted Effect-Size Forest/Lollipop Panel ---
ax_r = fig.add_subplot(gs[0, 1])
y_e = np.arange(len(sig14_sorted))[::-1]
ax_r.axvline(0.0, color=SLATE_MID, lw=0.9, ls="--", zorder=2)

def short_edge_lbl(c):
    atl_tag = {"AAL": "AAL", "CC200": "CC200", "HO": "HO", "Dosenbach": "DOS"}[c["atlas"]]
    nm = (c["name"]
          .replace("Frontal Mid Orb L", "Mid. OFC (L)")
          .replace("Frontal Inf Orb R", "Inf. OFC (R)")
          .replace("Temporal Inf L", "ITG (L)")
          .replace("Cerebelum Crus2 L", "Cereb. Crus2 (L)"))
    return f"[{atl_tag}] {nm}"

for i_e, c in enumerate(sig14_sorted):
    yy = y_e[i_e]
    a = c["adj_edu"]
    b_val, lo, hi, qv = a["beta"], a["ci_lo"], a["ci_hi"], a["q"]
    col = STEEL_BLUE if b_val < 0 else SIENNA_MAIN
    if i_e % 2 == 0:
        ax_r.axhspan(yy - 0.5, yy + 0.5, facecolor=ICE_ZEBRA, edgecolor="none", zorder=0)
    ax_r.plot([lo, hi], [yy, yy], color=col, lw=1.45, zorder=3)
    ax_r.scatter(b_val, yy, s=38, color=col, edgecolor="white", lw=0.6, zorder=4)
    stars = "***" if qv < 0.001 else ("**" if qv < 0.01 else "*")
    arr = "↓" if c["maj_dir"] == "-" else "↑"
    # Place agreement badge cleanly on outer right margin
    ax_r.text(0.112, yy, f"{c['maj_cnt']}/16 {arr} {stars}", va="center", ha="left",
              fontsize=7.3, fontweight="bold" if qv < 0.001 else "normal",
              color="#24577A" if b_val < 0 else SIENNA_DARK)

ax_r.set_yticks(y_e)
ax_r.set_yticklabels([short_edge_lbl(c) for c in sig14_sorted], fontsize=7.5)
ax_r.set_xlim(-0.145, 0.165)
ax_r.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10])
ax_r.set_xticklabels(["−0.10", "−0.05", "0", "+0.05", "+0.10"], fontsize=8.0)
ax_r.set_ylim(-0.7, 13.7)
ax_r.set_xlabel("Adjusted MDD − HC effect β (95% CI, Fisher-z)")
ax_r.set_title("(b) Adjusted effects (+ Age, Sex, Mean FD & Education)",
               loc="left", fontsize=10.0, fontweight="bold", pad=8, color=SLATE_DARK)
ax_r.xaxis.grid(True, color=GRID_LIGHT, lw=0.55, zorder=0); ax_r.set_axisbelow(True)
ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

fig.savefig(os.path.join(FIG_DIR, "significant_connectome_brain.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved significant_connectome_brain.pdf")

print(f"\nALL 3 BONUS EDITORIAL FIGURES COMPLETED in {time.time()-t0:.1f}s!")
