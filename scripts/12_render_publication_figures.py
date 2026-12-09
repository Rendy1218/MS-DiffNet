"""
42_upgrade_topjournal_figures_local.py
--------------------------------------
Top-journal (Nature Medicine / Nature Methods / Lancet) redesign & typography
upgrade for all 5 figures backed by verified local JSONs & local brain atlases:
  1. benchmark_and_ablation_landscape.pdf  (Fig. 2)
  2. difference_site_before_after.pdf      (Fig. 3)
  3. full_connection_consistency.pdf       (Fig. 7)
  4. significant_connectome_brain.pdf      (Fig. 8)
  5. connection_forest.pdf                 (Fig. 9)

Design Golden Rule for MDPI Biology (text column width = 5.43 in, body = 10 pt):
  - All figure widths strictly 9.0–9.6 in (print scale factor ~0.57–0.60x)
  - Axis labels = 13.0–13.5 pt -> ~7.8–8.2 pt printed (matches 9–10 pt body/caption!)
  - Tick labels = 11.5–12.2 pt -> ~6.8–7.3 pt printed (crisp without zooming!)
  - Panel titles = 13.5–14.0 pt bold
"""
import os, json, math, tarfile, time
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.ndimage import center_of_mass
import nibabel as nib
from nilearn import datasets as nd
from nilearn import plotting
from nilearn.image import resample_to_img
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, FancyBboxPatch
from matplotlib.lines import Line2D

t0 = time.time()
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.path.join(REPO_ROOT, "work_cache")
JSON_DIR = os.path.join(REPO_ROOT, "results")
ATLAS_DIR = os.path.join(REPO_ROOT, "atlases")
NILEARN_DIR = os.path.join(SCRATCH, "nilearn_data")
OUT_DIR = os.path.join(REPO_ROOT, "figures_publication")
os.makedirs(NILEARN_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# UNIFIED TOP-JOURNAL EDITORIAL COLOR PALETTE
# ==============================================================================
TEAL_DARK   = "#0B4F5A"
TEAL_MAIN   = "#0F766E"
TEAL_SLATE  = "#2B7382"
TEAL_MID    = "#4F95A1"
TEAL_SOFT   = "#A4CDD4"
TEAL_PALE   = "#E6F4F3"
ICE_ZEBRA   = "#F3F8F9"
STEEL_BLUE  = "#3D6E91"
STEEL_DARK  = "#244D6B"
SLATE_DARK  = "#1E293B"
SLATE_MID   = "#475569"
SLATE_LIGHT = "#94A3B8"
GRID_LIGHT  = "#E2E8F0"
SIENNA_DARK = "#8C4A22"
SIENNA_MAIN = "#B86B35"
SIENNA_SOFT = "#E8C7AC"
CRIMSON_TGT = "#C94A4A"
SAND_PALE   = "#FBF2EA"

CMAP_TEAL = LinearSegmentedColormap.from_list(
    "editorial_teal",
    ["#F4F9FA", "#CBE4E8", "#74B4BE", "#2B7A88", "#0B4652"],
    N=256,
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "editorial_div",
    ["#2B5B7D", "#6C97B5", "#C7DAE7", "#F8F8F6", "#E8C5A8", "#C87E49", "#91451B"],
    N=256,
)
CMAP_EDGE = LinearSegmentedColormap.from_list(
    "edge_div",
    ["#1F5173", "#4A7A9C", "#E2E8F0", "#C87D4B", "#944218"],
    N=256,
)

def set_editorial_serif():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.8,
        "axes.titlesize": 13.4,
        "axes.labelsize": 13.0,
        "xtick.labelsize": 11.6,
        "ytick.labelsize": 11.6,
        "legend.fontsize": 10.8,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "text.color": SLATE_DARK,
        "axes.labelcolor": SLATE_DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def set_editorial_sans():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 11.8,
        "axes.titlesize": 13.0,
        "axes.labelsize": 13.0,
        "xtick.labelsize": 11.6,
        "ytick.labelsize": 11.6,
        "legend.fontsize": 11.4,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": SLATE_DARK,
        "axes.labelcolor": SLATE_DARK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

# ==============================================================================
# LOAD VERIFIED MASTER JSONS
# ==============================================================================
with open(os.path.join(JSON_DIR, "msdiffnet_posthoc_master.json"), "r") as f:
    posthoc = json.load(f)
with open(os.path.join(JSON_DIR, "supplementary_studies.json"), "r") as f:
    supp = json.load(f)
with open(os.path.join(JSON_DIR, "interpretability_master.json"), "r") as f:
    interp = json.load(f)

UNIQUE_SITES = [1, 2, 7, 8, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23]
SITE_LBLS = [f"S{h:02d}" for h in UNIQUE_SITES]

# Exact verified 18-method benchmark coordinates (from formal 10-seed nested LOSO Table 2)
# Format: (Pool_mean, Pool_sd, Mac_mean, Mac_sd, Family, Color, Marker)
BENCH_18 = {
    "MS-DiffNet":   (72.40, 0.00, 74.60, 0.00, "MS-DiffNet (Ours)",      TEAL_MAIN,   "*"),
    "Fixed GMVE":   (70.98, 0.00, 73.56, 0.00, "Linear / ComBat",        STEEL_BLUE,  "D"),
    "ComBat":       (71.18, 0.31, 73.12, 0.40, "Linear / ComBat",        STEEL_BLUE,  "D"),
    "Shared ERM":   (69.48, 0.21, 73.12, 0.47, "No-target DG (5)",       "#64748B",   "s"),
    "MLDG":         (68.98, 0.31, 72.92, 0.53, "No-target DG (5)",       "#64748B",   "s"),
    "GroupDRO":     (68.37, 0.34, 72.33, 0.18, "No-target DG (5)",       "#64748B",   "s"),
    "V-REx":        (68.03, 0.31, 72.61, 0.27, "No-target DG (5)",       "#64748B",   "s"),
    "M2DC":         (69.41, 0.24, 73.17, 0.45, "No-target DG (5)",       "#64748B",   "s"),
    "DANN":         (67.12, 0.64, 73.16, 0.60, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "CDAN":         (68.78, 0.47, 72.92, 0.74, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "Deep CORAL":   (68.53, 0.17, 73.04, 0.40, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "DAN":          (68.74, 0.38, 72.74, 0.66, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "JAN":          (70.11, 0.43, 72.80, 0.85, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "MCD":          (67.73, 0.41, 72.67, 0.67, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "MFSAN":        (68.02, 1.27, 69.68, 2.09, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "Soft-MDAN":    (67.21, 0.46, 72.57, 0.47, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "M3SDA":        (68.37, 0.31, 72.55, 0.63, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
    "UFA-Net":      (70.17, 0.36, 72.45, 0.59, "Target-adapted UDA (10)", SIENNA_MAIN, "o"),
}

# ==============================================================================
# FIGURE 2: benchmark_and_ablation_landscape.pdf  (Nature Methods 2-Row Layout)
# ==============================================================================
set_editorial_serif()
fig = plt.figure(figsize=(9.4, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.05, 1.0],
                      hspace=0.36, wspace=0.34)

# --- (a) Full-Width Top: 18-Method Cross-Site Pareto Landscape ---
ax = fig.add_subplot(gs[0, :])
ms_pool, _, ms_mac, _, _, _, _ = BENCH_18["MS-DiffNet"]

# Subtle shaded dominance quadrant
ax.fill_between([ms_pool, 73.2], ms_mac, 75.55, color=TEAL_PALE, alpha=0.65, zorder=0)
ax.axhline(ms_mac, color=TEAL_SOFT, ls="--", lw=1.05, zorder=1)
ax.axvline(ms_pool, color=TEAL_SOFT, ls="--", lw=1.05, zorder=1)

# Subtle outer halo behind MS-DiffNet star
ax.scatter(ms_pool, ms_mac, s=460, color=TEAL_SOFT, alpha=0.38, edgecolors="none", zorder=7)
ax.scatter(ms_pool, ms_mac, s=260, color=TEAL_MAIN, edgecolor=TEAL_DARK, lw=1.2, marker="*", zorder=8)

for mname, (px, px_sd, py, py_sd, fam, col, mk) in BENCH_18.items():
    if mname == "MS-DiffNet":
        continue
    ax.errorbar(px, py, xerr=px_sd if px_sd > 0 else None, yerr=py_sd if py_sd > 0 else None,
                fmt=mk, color=col, mfc=col, mec="white", mew=0.8,
                ms=7.6 if mk != "D" else 7.2, ecolor=col, elinewidth=1.0, alpha=0.88, zorder=4)

# Spacious hand-tuned non-overlapping callouts
callouts = {
    "MS-DiffNet": (-0.30,  0.22, "right",  "bottom", True,  "MS-DiffNet (72.40, 74.60)"),
    "Fixed GMVE": (-0.25,  0.34, "right",  "bottom", False, "Fixed GMVE"),
    "ComBat":     ( 0.24, -0.32, "left",   "top",    False, "ComBat"),
    "M2DC":       (-0.24,  0.50, "center", "bottom", False, r"M$_2$DC"),
    "Shared ERM": ( 0.28,  0.46, "left",   "bottom", False, "Shared ERM"),
    "JAN":        ( 0.36, -0.02, "left",   "center", False, "JAN"),
    "UFA-Net":    ( 0.26, -0.38, "left",   "top",    False, "UFA-Net"),
    "DANN":       (-0.22,  0.48, "center", "bottom", False, "DANN"),
    "Deep CORAL": (-0.24,  0.44, "right",  "bottom", False, "Deep CORAL"),
    "CDAN":       ( 0.14, -0.78, "left",   "top",    False, "CDAN"),
    "MCD":        (-0.22, -0.62, "right",  "top",    False, "MCD"),
    "Soft-MDAN":  (-0.25, -0.18, "right",  "top",    False, "Soft-MDAN"),
    "M3SDA":      ( 0.06, -0.68, "center", "top",    False, r"M$^3$SDA"),
    "MFSAN":      ( 0.30,  0.14, "left",   "center", False, "MFSAN"),
}
for mname, (ox, oy, ha, va, is_bold, disp) in callouts.items():
    px, _, py, _, _, _, _ = BENCH_18[mname]
    ax.annotate(disp, xy=(px, py), xytext=(px + ox, py + oy),
                ha=ha, va=va, fontsize=11.2 if is_bold else 10.3,
                fontweight="bold" if is_bold else "normal",
                color=TEAL_DARK if is_bold else SLATE_DARK,
                arrowprops=dict(arrowstyle="-", color=TEAL_SLATE if is_bold else "#94A3B8",
                                lw=0.9 if is_bold else 0.75, shrinkA=1, shrinkB=5),
                zorder=9)

ax.text(0.02, 0.96,
        "Ranks #1 on 6/6 metrics\nBeats 17/17 comparators (p ≤ 0.018)",
        transform=ax.transAxes, ha="left", va="top", fontsize=10.8,
        color=TEAL_DARK, fontweight="bold", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_PALE, edgecolor="#8FBEC6", lw=0.9))

ax.set_xlim(66.1, 73.15)
ax.set_ylim(68.8, 75.55)
ax.set_xlabel("Pooled ROC-AUC (%, N = 1,563)", labelpad=5)
ax.set_ylabel("Macro ROC-AUC (%, 16 sites)", labelpad=5)
ax.set_title("(a) 18-method cross-site Pareto landscape (strict nested LOSO)", loc="left", fontweight="bold", pad=9)
ax.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

leg_a = [
    Line2D([0], [0], marker="*", color="w", mfc=TEAL_MAIN, mec=TEAL_DARK, ms=12.5, label="MS-DiffNet (Ours)"),
    Line2D([0], [0], marker="D", color="w", mfc=STEEL_BLUE, ms=7.2, label="Linear / ComBat (2)"),
    Line2D([0], [0], marker="s", color="w", mfc="#64748B", ms=7.2, label="No-target DG (5)"),
    Line2D([0], [0], marker="o", color="w", mfc=SIENNA_MAIN, ms=7.5, label="Target UDA (10)"),
]
ax.legend(handles=leg_a, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
          loc="lower right", ncol=2, fontsize=10.4, handletextpad=0.35, columnspacing=1.1)

# --- (b) Bottom-Left: Capacity-Matched Component Ablations ---
ax = fig.add_subplot(gs[1, 0])
# Exact DeLong p-values verified in Table 3 (table_ablation.tex)
abl_rows = [
    ("Full MS-DiffNet",      "Full MS-DiffNet (Nested LOSO)",    ""),
    ("w/o AdaptDiffCORAL",   "Without AdaptDiffCORAL (r=0)",     "*"),
    ("w/o CondMid",          "Without CondMid (b=0.0)",          "**"),
    ("w/o ScannerOrth",      "Without ScannerOrth (lam=0)",      ""),
    ("Shuffled sites",       "Shuffled Source-Site Identities",  ""),
    ("w/o PairDiff",         "Without Diff Learning (BCE+Orth)", "***"),
    ("Shared linear ERM",    "Shared Linear ERM (BCE, no align)","***"),
]
y_ab = np.arange(len(abl_rows))[::-1]
ax.axvline(ms_mac, color=TEAL_SOFT, ls="--", lw=1.0, zorder=1)
ax.axvline(ms_pool, color=SIENNA_SOFT, ls="--", lw=1.0, zorder=1)

for idx, (lbl, jkey, st) in enumerate(abl_rows):
    yy = y_ab[idx]
    ma = posthoc["ablations"][jkey]["mac_auc"]
    po = posthoc["ablations"][jkey]["pool_auc"]
    if idx == 0:
        ax.axhspan(yy - 0.44, yy + 0.44, facecolor=TEAL_PALE, alpha=0.80, zorder=0)
    elif idx % 2 == 0:
        ax.axhspan(yy - 0.44, yy + 0.44, facecolor=ICE_ZEBRA, alpha=0.85, zorder=0)
    ax.plot([po, ma], [yy, yy], color="#94A3B8", lw=2.1, zorder=2)
    ax.scatter(po, yy, s=66 if idx > 0 else 86, color=SIENNA_MAIN if idx > 0 else SIENNA_DARK,
               marker="s", edgecolor="white", lw=0.85, zorder=4, label="Pooled AUC" if idx == 0 else None)
    ax.scatter(ma, yy, s=74 if idx > 0 else 96, color=TEAL_SLATE if idx > 0 else TEAL_DARK,
               marker="o", edgecolor="white", lw=0.85, zorder=4, label="Macro AUC" if idx == 0 else None)
    ax.text(po - 0.14, yy, f"{po:.2f}{st}", ha="right", va="center", fontsize=10.2,
            fontweight="bold" if (idx == 0 or st) else "normal", color=SIENNA_DARK)
    ax.text(ma + 0.14, yy, f"{ma:.2f}", ha="left", va="center", fontsize=10.2,
            fontweight="bold" if idx == 0 else "normal", color=TEAL_DARK)

ax.set_yticks(y_ab)
ax.set_yticklabels([r[0] for r in abl_rows], fontsize=11.0)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.get_yticklabels()[0].set_color(TEAL_DARK)
ax.set_xlim(69.85, 75.85)
ax.set_ylim(-1.35, 6.7)
ax.set_xlabel("ROC-AUC (%)  [* p<0.05, ** p<0.01, *** p<0.001]", labelpad=5, fontsize=11.8)
ax.set_title("(b) Matched ablation (Nested LOSO)", loc="left", fontweight="bold", pad=9)
ax.xaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=10.6, handletextpad=0.3, columnspacing=1.2)

# --- (c) Bottom-Right: Multi-Atlas x Dual-Geometry Input Synergy ---
ax = fig.add_subplot(gs[1, 1])
in_ab = supp["input_ablation"]
in_order = [
    ("DOS\n(2v)",      "Dosenbach-160 only (2 views)",   "atlas"),
    ("HO\n(2v)",       "HO-112 only (2 views)",          "atlas"),
    ("AAL\n(2v)",      "AAL-116 only (2 views)",         "atlas"),
    ("CC200\n(2v)",    "CC200 only (2 views)",           "atlas"),
    ("Fish-z\n(4v)",   "Fisher-z only (4 atlases)",      "geom"),
    ("Log-E\n(4v)",    "Log-Euclidean only (4 atlases)", "geom"),
    ("Full\n(8v)",     "Full Dual-Geo Multi-Atlas (8v)", "full"),
]
xi = np.arange(len(in_order))
mac_i = [in_ab[k]["mac_auc"] for _, k, _ in in_order]
pool_i = [in_ab[k]["pool_auc"] for _, k, _ in in_order]
w_i = 0.36

# Highlight Full 8-view column cleanly
ax.axvspan(5.55, 6.48, facecolor=TEAL_PALE, alpha=0.65, zorder=0)

for j, (lbl, k, kind) in enumerate(in_order):
    c_mac = TEAL_DARK if kind == "full" else (TEAL_SLATE if kind == "geom" else TEAL_MID)
    c_pool = SIENNA_DARK if kind == "full" else (SIENNA_MAIN if kind == "geom" else "#D19566")
    ax.bar(j - w_i/2, mac_i[j], w_i, color=c_mac, alpha=0.93, edgecolor="none", zorder=3,
           label="Macro AUC" if j == 6 else None)
    ax.bar(j + w_i/2, pool_i[j], w_i, color=c_pool, alpha=0.90, edgecolor="none", zorder=3,
           label="Pooled AUC" if j == 6 else None)
    ax.text(j - w_i/2 - 0.02, mac_i[j] + 0.22, f"{mac_i[j]:.1f}", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold" if kind == "full" else "normal", color=TEAL_DARK)
    ax.text(j + w_i/2 + 0.02, pool_i[j] + 0.22, f"{pool_i[j]:.1f}", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold" if kind == "full" else "normal", color=SIENNA_DARK)

ax.axvline(3.5, color="#CBD5E1", ls=":", lw=1.1, zorder=2)
ax.axvline(5.5, color="#CBD5E1", ls=":", lw=1.1, zorder=2)
ax.text(1.5, 76.7, "Single atlas", ha="center", va="top", fontsize=10.4, color=SLATE_MID, style="italic")
ax.text(4.5, 76.7, "1 geom.", ha="center", va="top", fontsize=10.4, color=SLATE_MID, style="italic")
ax.text(6.0, 76.7, "Full", ha="center", va="top", fontsize=10.6, color=TEAL_DARK, fontweight="bold")

ax.set_xticks(xi); ax.set_xticklabels([r[0] for r in in_order], fontsize=10.5)
ax.get_xticklabels()[-1].set_fontweight("bold")
ax.get_xticklabels()[-1].set_color(TEAL_DARK)
ax.set_ylim(61.5, 77.6)
ax.set_ylabel("ROC-AUC (%)", labelpad=5)
ax.set_title("(c) Multi-atlas × dual-geometry synergy", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=10.4)

fig.savefig(os.path.join(OUT_DIR, "benchmark_and_ablation_landscape.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded benchmark_and_ablation_landscape.pdf")


# ==============================================================================
# FIGURE 3: difference_site_before_after.pdf  (Nature Medicine 2-Row Layout)
#   Top-Left (a): Half-Violin + Paired 16-Site Slopegraph (Energy Distance)
#   Top-Right (b): Clinical Deployment Curve (Online n_t=1 -> Full Site)
#   Bottom Full (c): 16-Site Vertical Diverging Lollipop-Bars (BA Gain vs GMVE)
# ==============================================================================
set_editorial_serif()
ed_df = pd.DataFrame(posthoc["energy_distance"])
st_df = pd.DataFrame(posthoc["site_table"])

fig = plt.figure(figsize=(9.4, 8.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.95], width_ratios=[1.06, 1.0],
                      hspace=0.38, wspace=0.28)

# --- (a) Top-Left: Raincloud Half-Violin + Paired 16-Site Slopegraph ---
ax = fig.add_subplot(gs[0, 0])
groups = [
    ("Overall\n(−48.3%)", "lg_all_pre", "lg_all_post"),
    ("HC–HC\n(−25.8%)", "lg_hc_pre", "lg_hc_post"),
    ("MDD–MDD\n(−21.8%)", "lg_mdd_pre", "lg_mdd_post"),
]
dx = 0.22
for gi, (lbl, c_pre, c_post) in enumerate(groups):
    x1, x2 = gi - dx, gi + dx
    v1 = ed_df[c_pre].values
    v2 = ed_df[c_post].values

    # Smooth translucent half-violins flanking outward
    for vals, x_anchor, side, fc in [(v1, x1 - 0.04, -1, "#94A3B8"), (v2, x2 + 0.04, +1, TEAL_MID)]:
        yg = np.linspace(max(0.02, vals.min() - 0.22), vals.max() + 0.22, 120)
        dens = gaussian_kde(vals, bw_method=0.45)(yg)
        dens = dens / (dens.max() + 1e-12) * 0.18
        ax.fill_betweenx(yg, x_anchor, x_anchor + side * dens, facecolor=fc, alpha=0.30, edgecolor="none", zorder=1)
        ax.plot(x_anchor + side * dens, yg, color=fc, lw=0.9, alpha=0.65, zorder=1)

    # Individual 16-site slopes
    for i_s in range(len(ed_df)):
        is_s20 = (ed_df["site"].iloc[i_s] == "S20")
        ax.plot([x1, x2], [v1[i_s], v2[i_s]],
                color=CRIMSON_TGT if is_s20 else TEAL_MID,
                alpha=0.92 if is_s20 else 0.38,
                lw=1.9 if is_s20 else 1.0, zorder=2)
    ax.scatter(np.full_like(v1, x1), v1, s=22, color="#64748B", edgecolor="white", lw=0.5, zorder=3, alpha=0.88)
    ax.scatter(np.full_like(v2, x2), v2, s=24, color=TEAL_SLATE, edgecolor="white", lw=0.5, zorder=3, alpha=0.92)

    # Mean ± SD anchors
    m1, s1 = v1.mean(), v1.std(ddof=1)
    m2, s2 = v2.mean(), v2.std(ddof=1)
    ax.errorbar(x1 - 0.02, m1, yerr=s1, fmt="o", color=SLATE_DARK, mfc="white", mec=SLATE_DARK,
                ms=6.6, mew=1.4, elinewidth=1.4, capsize=3.0, zorder=5)
    ax.errorbar(x2 + 0.02, m2, yerr=s2, fmt="o", color=TEAL_DARK, mfc=TEAL_MAIN, mec=TEAL_DARK,
                ms=6.8, mew=1.3, elinewidth=1.5, capsize=3.0, zorder=5)

    if gi == 0:
        ax.text(0.0, 0.96, "16/16 ↓\n" + r"$p < 10^{-4}$", ha="center", va="bottom",
                fontsize=9.8, color=TEAL_DARK, style="italic", fontweight="bold", linespacing=1.12)
    elif gi == 1:
        ax.text(1.36, 2.48, "16/16 ↓\n" + r"$p < 10^{-4}$", ha="center", va="bottom",
                fontsize=9.8, color=TEAL_DARK, style="italic", fontweight="bold", linespacing=1.12)
    else:
        ax.text(2.04, 2.26, "16/16 ↓\n" + r"$p < 10^{-4}$", ha="center", va="bottom",
                fontsize=9.8, color=TEAL_DARK, style="italic", fontweight="bold", linespacing=1.12)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels([g[0] for g in groups], fontsize=11.4)
ax.set_xlim(-0.56, 2.58)
ax.set_ylim(0, 3.85)
ax.set_ylabel("Normalized energy distance", labelpad=5)
ax.set_title("(a) Cross-site alignment (all 16 sites)", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

leg_h = [
    Line2D([0], [0], color=SLATE_DARK, lw=1.4, marker="o", mfc="white", mec=SLATE_DARK, ms=6.2, label="Shared ERM (mean ± SD)"),
    Line2D([0], [0], color=TEAL_DARK, lw=1.4, marker="o", mfc=TEAL_MAIN, mec=TEAL_DARK, ms=6.4, label="MS-DiffNet (mean ± SD)"),
    Line2D([0], [0], color=CRIMSON_TGT, lw=1.9, label="S20 (largest site, n=470)"),
]
ax.legend(handles=leg_h, frameon=False, loc="upper right", fontsize=9.8, handletextpad=0.4)

# --- (b) Top-Right: Clinical Deployment Curve (Online n_t=1 -> Full Site) ---
ax = fig.add_subplot(gs[0, 1])
dep = supp["deployment_sensitivity"]
labels_d = ["n = 1\n(Online)", "n ≤ 16", "n ≤ 32", "n ≤ 64", "Full\nsite"]
full_ref = posthoc["ablations"]["Full MS-DiffNet (Nested LOSO)"]
mac_m = np.array([
    dep["Online Inductive (n_t=1)"]["mac_auc"],
    dep["Unlabeled Batch n_t <= 16"]["mac_auc"][0],
    dep["Unlabeled Batch n_t <= 32"]["mac_auc"][0],
    dep["Unlabeled Batch n_t <= 64"]["mac_auc"][0],
    full_ref["mac_auc"],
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
    full_ref["pool_auc"],
])
pool_sd = np.array([
    0.0,
    dep["Unlabeled Batch n_t <= 16"]["pool_auc"][1],
    dep["Unlabeled Batch n_t <= 32"]["pool_auc"][1],
    dep["Unlabeled Batch n_t <= 64"]["pool_auc"][1],
    0.0,
])
xd = np.arange(5)

ax.axhline(73.56, color=TEAL_SLATE, ls=":", lw=1.35, alpha=0.85, zorder=1)
ax.text(4.25, 73.46, "Fixed GMVE (73.56%)", va="top", ha="right", fontsize=10.0, color=TEAL_SLATE, style="italic")
ax.axhline(70.98, color=SIENNA_MAIN, ls=":", lw=1.35, alpha=0.85, zorder=1)
ax.text(4.25, 71.08, "Fixed GMVE (70.98%)", va="bottom", ha="right", fontsize=10.0, color=SIENNA_MAIN, style="italic")

ax.fill_between(xd, mac_m - mac_sd, mac_m + mac_sd, color=TEAL_SOFT, alpha=0.38, zorder=2)
ax.plot(xd, mac_m, "-o", color=TEAL_MAIN, mfc="white", mec=TEAL_DARK, mew=1.8, lw=2.3, ms=7.2, zorder=4, label="MS-DiffNet Macro AUC")
ax.fill_between(xd, pool_m - pool_sd, pool_m + pool_sd, color=SIENNA_SOFT, alpha=0.38, zorder=2)
ax.plot(xd, pool_m, "-s", color=SIENNA_MAIN, mfc="white", mec=SIENNA_DARK, mew=1.8, lw=2.3, ms=6.8, zorder=4, label="MS-DiffNet Pooled AUC")

for xi in (0, 1, 4):
    ax.text(xi, mac_m[xi] + 0.22, f"{mac_m[xi]:.2f}", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=TEAL_DARK)
    ax.text(xi, pool_m[xi] + 0.22, f"{pool_m[xi]:.2f}", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=SIENNA_DARK)

ax.set_xticks(xd); ax.set_xticklabels(labels_d, fontsize=11.0)
ax.set_xlim(-0.45, 4.45)
ax.set_ylim(70.50, 75.50)
ax.set_ylabel("ROC-AUC (%)", labelpad=5)
ax.set_title("(b) Target pool size & online deployment", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=10.2)

# --- (c) Full-Width Bottom: 16-Site Vertical Diverging Lollipop-Bars (BA Gain vs GMVE) ---
ax = fig.add_subplot(gs[1, :])
st_df["dBA"] = st_df["msd_ba"] - st_df["gmve_ba"]
st_s = st_df.sort_values("dBA").reset_index(drop=True)
xp = np.arange(len(st_s))

for idx, r in st_s.iterrows():
    val = r["dBA"]
    is_s20 = (r["site"] == "S20")
    if is_s20:
        ax.axvspan(idx - 0.44, idx + 0.44, facecolor=TEAL_PALE, alpha=0.85, zorder=0)
    col = TEAL_DARK if is_s20 else (TEAL_SLATE if val > 0.01 else (SLATE_LIGHT if abs(val) <= 0.01 else SIENNA_MAIN))
    ax.bar(idx, val, width=0.56, color=col, alpha=0.92 if is_s20 else 0.85, edgecolor="none", zorder=3)
    # Crisp circular cap at bar tip for sleek editorial polish
    ax.scatter(idx, val, s=36 if is_s20 else 24, color=col, edgecolor="white", lw=0.7, zorder=4)
    if val >= 0:
        ax.text(idx, val + 0.42, f"+{val:.1f}", ha="center", va="bottom",
                fontsize=9.6, fontweight="bold" if is_s20 else "normal",
                color=TEAL_DARK if is_s20 else SLATE_DARK)
    else:
        ax.text(idx, val - 0.48, f"{val:.1f}", ha="center", va="top",
                fontsize=9.6, color=SIENNA_DARK)

ax.axhline(0, color=SLATE_MID, lw=1.0, zorder=4)
ax.set_xticks(xp)
xt_lbls = [f"{r['site']}\n({r['n']})" for _, r in st_s.iterrows()]
ax.set_xticklabels(xt_lbls, fontsize=10.0)
for tick_lbl, (_, r) in zip(ax.get_xticklabels(), st_s.iterrows()):
    if r["site"] == "S20":
        tick_lbl.set_fontweight("bold")
        tick_lbl.set_color(TEAL_DARK)
ax.set_xlim(-0.7, 15.7)
ax.set_ylim(-6.6, 10.6)
ax.set_ylabel("BA gain vs. GMVE (%)", labelpad=5)
ax.set_xlabel("Held-out target site (sample size n)", labelpad=5)
ax.set_title("(c) Per-site balanced accuracy gain vs. Fixed GMVE (12/16 improved; S20 +2.7%)", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.savefig(os.path.join(OUT_DIR, "difference_site_before_after.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded difference_site_before_after.pdf")


# ==============================================================================
# FIGURE 7: full_connection_consistency.pdf  (Compact 9.6x8.0 in, Large Crisp Typography)
# ==============================================================================
set_editorial_serif()
top16 = interp["top16_connections"]
atl_order = {"CC200": 0, "AAL": 1, "HO": 2, "Dosenbach": 3}
top16_ord = sorted(top16, key=lambda c: atl_order[c["atlas"]])

sens_mat = np.array([c["sens_norm"] for c in top16_ord])
g_mat = np.array([c["hedges_g"] for c in top16_ord])
short_sites = [f"{h:02d}" for h in UNIQUE_SITES]

def compact_conn_label(c):
    atl_tag = {"AAL": "AAL", "CC200": "CC200", "HO": "HO", "Dosenbach": "DOS"}[c["atlas"]]
    nm = (c["name"]
          .replace("Frontal Mid Orb L", "Mid. OFC (L)")
          .replace("Frontal Inf Orb L", "Inf. OFC (L)")
          .replace("Frontal Inf Orb R", "Inf. OFC (R)")
          .replace("Temporal Inf L", "ITG (L)")
          .replace("Precuneus R", "Precuneus (R)")
          .replace("Cerebelum Crus2 L", "Cereb. Crus2 (L)")
          .replace(" — ", "–"))
    return f"[{atl_tag}] {nm}"

row_lbls = [compact_conn_label(c) for c in top16_ord]

fig = plt.figure(figsize=(9.8, 7.8))
gs = fig.add_gridspec(2, 2, height_ratios=[18, 1.0], width_ratios=[1.0, 1.0], hspace=0.25, wspace=0.10)
ax0 = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
cax0 = fig.add_subplot(gs[1, 0])
cax1 = fig.add_subplot(gs[1, 1])

im0 = ax0.imshow(sens_mat, aspect="auto", cmap=CMAP_TEAL, vmin=0.65, vmax=1.35)
ax0.set_xticks(np.arange(16)); ax0.set_xticklabels(short_sites, fontsize=9.8)
ax0.set_yticks(np.arange(16)); ax0.set_yticklabels(row_lbls, fontsize=10.6)
ax0.set_xlabel("Held-out site", fontsize=12.4, labelpad=5)
ax0.set_title("(a) Fold-normalized attribution", loc="left", fontsize=13.0, fontweight="bold", pad=8)

im1 = ax1.imshow(g_mat, aspect="auto", cmap=CMAP_DIV, vmin=-0.95, vmax=0.95)
ax1.set_xticks(np.arange(16)); ax1.set_xticklabels(short_sites, fontsize=9.8)
plt.setp(ax1.get_yticklabels(), visible=False)
ax1.tick_params(axis="y", length=0)
ax1.set_xlabel("Held-out site", fontsize=12.4, labelpad=5)
ax1.set_title("(b) MDD − HC effect & agreement", loc="left", fontsize=13.0, fontweight="bold", pad=8)

for ax in (ax0, ax1):
    for sep in [3.5, 7.5, 11.5]:
        ax.axhline(sep, color="white", lw=2.2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)

for r_i, c in enumerate(top16_ord):
    arr_sym = "↑" if c["maj_dir"] == "+" else ("↓" if c["maj_dir"] == "-" else "↕")
    qv = c["adj_edu"]["q"]
    stars = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else ""))
    col_t = TEAL_DARK if (c["maj_dir"] == "-" and stars) else (SIENNA_DARK if (c["maj_dir"] == "+" and stars) else SLATE_MID)
    ax1.text(15.75, r_i, f"{c['maj_cnt']}/16 {arr_sym} {stars}".strip(), va="center", ha="left",
             fontsize=10.2, fontweight="bold" if stars else "normal", color=col_t)

cb0 = fig.colorbar(im0, cax=cax0, orientation="horizontal")
cb0.set_label("Attribution / edge mean (16-fold)", fontsize=11.4)
cb0.ax.tick_params(labelsize=10.4)
cb0.outline.set_linewidth(0.75)

cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
cb1.set_label("Hedges' g (MDD > HC in warm sienna)", fontsize=11.4)
cb1.ax.tick_params(labelsize=10.4)
cb1.outline.set_linewidth(0.75)

fig.suptitle("Complete-path connection evidence across 16 sites (14/16 BH-FDR significant)",
             fontsize=13.8, fontweight="bold", y=0.985)
fig.text(0.5, 0.942, "Adjusted for Age, Sex, Mean FD & Education  (* q < 0.05, ** q < 0.01, *** q < 0.001)",
         ha="center", va="center", fontsize=11.0, color=SLATE_MID)

fig.savefig(os.path.join(OUT_DIR, "full_connection_consistency.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded full_connection_consistency.pdf")


# ==============================================================================
# FIGURE 9: connection_forest.pdf  (Lancet / NEJM 3-Panel Forest, Large Crisp Typography)
# ==============================================================================
set_editorial_sans()
top3_keys = [
    ("CC200", "CC144 (DMN) — CC168 (FPN)", "CC144 (Default Mode)\nCC168 (Frontoparietal)"),
    ("HO",    "L ITG (temp-occ) — R Precuneus", "Left inf. temporal (temp-occ.)\nRight precuneus cortex"),
    ("AAL",   "Frontal Mid Orb L — Temporal Inf L", "Left middle orbitofrontal\nLeft inferior temporal"),
]
top3_f = []
for atl_k, nm_k, nice_title in top3_keys:
    m = [c for c in top16 if c["atlas"] == atl_k and c["name"] == nm_k][0]
    top3_f.append((m, nice_title))

fig, axes = plt.subplots(1, 3, figsize=(9.8, 7.8), sharey=True, gridspec_kw={"wspace": 0.10})
y_sites = np.arange(16, 0, -1, dtype=float)
y_pool = -0.75

def draw_diamond(ax, est, lo, hi, yc, hh, fc, ec, lw=1.25, zorder=6):
    pts = np.array([[lo, yc], [est, yc + hh], [hi, yc], [est, yc - hh]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

for pi, (c, nice_title) in enumerate(top3_f):
    ax = axes[pi]
    for si, yy in enumerate(y_sites):
        if si % 2 == 0:
            ax.axhspan(yy - 0.5, yy + 0.5, facecolor=ICE_ZEBRA, edgecolor="none", zorder=0)
    ax.axhspan(y_pool - 0.78, y_pool + 0.78, facecolor=TEAL_PALE, edgecolor="none", zorder=0)
    for xv in [-0.4, -0.2, 0.2, 0.4]:
        ax.axvline(xv, color="#E6ECEF", lw=0.75, zorder=1)
    ax.axvline(0.0, color="#64748B", lw=1.05, zorder=2)

    for si, h in enumerate(UNIQUE_SITES):
        sk = f"S{h:02d}"
        bu, seu = c["unadj"]["sites"][sk]
        ba, sea = c["adj_edu"]["sites"][sk]
        yy = y_sites[si]
        ax.errorbar(bu, yy + 0.17, xerr=1.96 * seu, fmt="o",
                    mfc="white", mec="#64748B", mew=1.15, ecolor="#64748B", elinewidth=1.15, ms=4.8, zorder=4)
        ax.errorbar(ba, yy - 0.17, xerr=1.96 * sea, fmt="o",
                    mfc=TEAL_MAIN, mec=TEAL_MAIN, mew=1.0, ecolor=TEAL_MAIN, elinewidth=1.35, ms=5.0, zorder=5)

    pu, pa = c["unadj"], c["adj_edu"]
    draw_diamond(ax, pu["beta"], pu["ci_lo"], pu["ci_hi"], y_pool + 0.25, 0.22, "white", "#475569", lw=1.25)
    draw_diamond(ax, pa["beta"], pa["ci_lo"], pa["ci_hi"], y_pool - 0.25, 0.23, TEAL_MAIN, TEAL_DARK, lw=1.25)

    q_txt = "q < 0.0001" if pa["q"] < 1e-4 else f"q = {pa['q']:.4f}"
    ax.set_title(f"{nice_title}\n", fontsize=11.6, fontweight="bold", color=SLATE_DARK, pad=12, linespacing=1.32)
    ax.text(0.5, 1.012, f"Adj. β = {pa['beta']:+.3f} · {q_txt} · I² = {pa['I2']:.1f}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=TEAL_DARK)

    ax.set_xlim(-0.42, 0.42)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2", "0.4"], fontsize=10.8)
    ax.set_ylim(y_pool - 1.05, 16.8)
    for sp in ["top", "right", "left", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", length=0)

    if pi == 0:
        ax.set_yticks(list(y_sites) + [y_pool])
        ax.set_yticklabels(SITE_LBLS + ["Pooled"], fontsize=11.2)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.get_yticklabels()[-1].set_color(TEAL_DARK)
        ax.text(-0.46, 16.55, "Site", fontsize=11.4, fontweight="bold", color=SLATE_DARK, ha="right", va="bottom")

fig.text(0.51, 0.052, "MDD minus healthy controls (Fisher-z connectivity)", ha="center", va="center",
         fontsize=12.6, fontweight="bold", color=SLATE_DARK)

leg_handles = [
    Line2D([0], [0], color="#64748B", lw=1.4, marker="o", mfc="white", mec="#64748B", mew=1.2, ms=6.5, label="Unadjusted"),
    Line2D([0], [0], color=TEAL_MAIN, lw=1.55, marker="o", mfc=TEAL_MAIN, mec=TEAL_MAIN, ms=6.5, label="Age-, sex-, motion- and education-adjusted"),
]
fig.legend(handles=leg_handles, loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(0.51, -0.008), fontsize=11.4, columnspacing=2.2, handlelength=2.2)

plt.subplots_adjust(bottom=0.115, top=0.86)
fig.savefig(os.path.join(OUT_DIR, "connection_forest.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded connection_forest.pdf")


# ==============================================================================
# FIGURE 8: significant_connectome_brain.pdf  (Monumental Nature Neuroscience 2-Row Stack)
# ==============================================================================
set_editorial_serif()

# Build exact MNI coordinates & Yeo 7-network mapping from local atlases + nilearn
def build_local_atlas_meta():
    meta_cache = os.path.join(SCRATCH, "local_atlas_meta.json")
    if os.path.exists(meta_cache):
        with open(meta_cache, "r") as f:
            return json.load(f)

    schaefer_nii = nib.load(os.path.join(ATLAS_DIR, "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"))
    schaefer_txt = os.path.join(ATLAS_DIR, "Schaefer2018_100Parcels_7Networks_order.txt")
    net_names = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    parcel_to_net = {}
    with open(schaefer_txt, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                pid = int(parts[0]); pname = parts[1]
                found = -1
                for ni, nname in enumerate(net_names):
                    if f"_{nname}_" in pname:
                        found = ni; break
                parcel_to_net[pid] = found
    s_data = np.rint(schaefer_nii.get_fdata()).astype(np.int32)
    s_net_data = np.zeros_like(s_data, dtype=np.int32)
    for pid, ni in parcel_to_net.items():
        if ni >= 0:
            s_net_data[s_data == pid] = ni + 1
    s_net_img = nib.Nifti1Image(s_net_data, schaefer_nii.affine, schaefer_nii.header)

    def get_3d_centroids_and_nets(img, ids):
        resamp = resample_to_img(s_net_img, img, interpolation="nearest", force_resample=True, copy_header=True)
        net_vol = np.rint(resamp.get_fdata()).astype(np.int32)
        atl_vol = np.rint(img.get_fdata()).astype(np.int32)
        coords, nets = [], []
        for rid in ids:
            mask = (atl_vol == rid)
            if mask.any():
                com = center_of_mass(mask)
                coords.append(nib.affines.apply_affine(img.affine, com).tolist())
                vals = net_vol[mask]; labeled = vals[vals > 0]
                if len(labeled) / float(mask.sum()) >= 0.30 and len(labeled) > 0:
                    u, c = np.unique(labeled, return_counts=True)
                    bi = int(np.argmax(c))
                    nets.append(int(u[bi] - 1) if c[bi] / float(len(labeled)) >= 0.50 else -1)
                else:
                    nets.append(-1)
            else:
                coords.append([0.0, 0.0, 0.0]); nets.append(-1)
        return coords, nets

    meta = {}
    # AAL (DPABI AAL116 exact REST-meta-MDD template)
    aal_img = nib.load(os.path.join(ATLAS_DIR, "aal_dpabi.nii"))
    aal_ids = list(range(1, 117))
    c_aal, n_aal = get_3d_centroids_and_nets(aal_img, aal_ids)
    meta["AAL"] = {"coords": c_aal, "nets": n_aal}

    # HO
    ho_c = nd.fetch_atlas_harvard_oxford("cortl-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
    ho_s = nd.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=NILEARN_DIR)
    ho_c_img = nib.load(ho_c.maps) if isinstance(ho_c.maps, str) else ho_c.maps
    ho_s_img = nib.load(ho_s.maps) if isinstance(ho_s.maps, str) else ho_s.maps
    sub_keep = [i for i, nm in enumerate(ho_s.labels) if i > 0 and not any(k in nm for k in ["White Matter", "Cerebral Cortex", "Lateral Ventricle"])]
    c_hc, n_hc = get_3d_centroids_and_nets(ho_c_img, list(range(1, 97)))
    c_hs, n_hs = get_3d_centroids_and_nets(ho_s_img, sub_keep)
    meta["HO"] = {"coords": c_hc + c_hs, "nets": n_hc + n_hs}

    # CC200 (extract locally)
    crad_dir = os.path.join(ATLAS_DIR, "craddock_2011")
    os.makedirs(crad_dir, exist_ok=True)
    cc_file = None
    for root, _, files in os.walk(crad_dir):
        for fn in files:
            if "tcorr05_2level_all" in fn and fn.endswith(".nii.gz"):
                cc_file = os.path.join(root, fn)
    if cc_file is None:
        with tarfile.open(os.path.join(ATLAS_DIR, "craddock_2011_parcellations.tar.gz"), "r:gz") as tf:
            tf.extractall(crad_dir)
        for root, _, files in os.walk(crad_dir):
            for fn in files:
                if "tcorr05_2level_all" in fn and fn.endswith(".nii.gz"):
                    cc_file = os.path.join(root, fn)
    cc_4d = nib.load(cc_file)
    cc_3d = nib.Nifti1Image(np.rint(cc_4d.get_fdata()[..., 19]).astype(np.int32), cc_4d.affine, cc_4d.header)
    cc_ids = sorted([int(x) for x in np.unique(cc_3d.get_fdata()) if x > 0])
    c_cc, n_cc = get_3d_centroids_and_nets(cc_3d, cc_ids)
    meta["CC200"] = {"coords": c_cc, "nets": n_cc}

    # Dosenbach 160
    dos = nd.fetch_coords_dosenbach_2010()
    coords_dos = np.asarray(dos.rois[["x", "y", "z"]].values, dtype=np.float64)
    shape = s_net_data.shape
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = nib.affines.apply_affine(schaefer_nii.affine, ijk)
    s_flat = s_net_data.reshape(-1)
    n_dos = []
    for c in coords_dos:
        mask = np.sum((xyz - c) ** 2, axis=1) <= 25.0
        vals = s_flat[mask]; labeled = vals[vals > 0]
        if len(labeled) / float(max(int(mask.sum()), 1)) >= 0.30 and len(labeled) > 0:
            u, cnt = np.unique(labeled, return_counts=True)
            bi = int(np.argmax(cnt))
            n_dos.append(int(u[bi] - 1) if cnt[bi] / float(len(labeled)) >= 0.50 else -1)
        else:
            n_dos.append(-1)
    meta["Dosenbach"] = {"coords": coords_dos.tolist(), "nets": n_dos}

    with open(meta_cache, "w") as f:
        json.dump(meta, f)
    return meta

atlas_meta = build_local_atlas_meta()
sig14 = [c for c in top16 if c["adj_edu"]["q"] < 0.05]
sig14_sorted = sorted(sig14, key=lambda c: c["adj_edu"]["beta"])

NET_SHORT = ["VIS", "SMN", "DAN", "SAL", "LIM", "FPN", "DMN"]
NET_COLS = {
    "DMN": TEAL_DARK,
    "VIS": "#3D6E91",
    "SMN": "#4F8A77",
    "SAL": "#C85A3F",
    "DAN": "#9E7B4F",
    "LIM": "#8C6D8A",
    "FPN": "#2B7382",
    "Sub": "#64748B",
}

node_keys, node_coords, node_colors, edges_idx = {}, [], [], []
for c in sig14_sorted:
    atl = c["atlas"]
    coords_a = atlas_meta[atl]["coords"]
    nets_a = atlas_meta[atl]["nets"]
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
node_coords = np.asarray(node_coords, dtype=np.float64)

fig = plt.figure(figsize=(9.2, 9.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.38], hspace=0.34)

# --- (a) Top Full-Width: Giant 3-View MNI Glass-Brain Connectome ---
ax_g = fig.add_subplot(gs[0, 0])
plotting.plot_connectome(
    adj, node_coords,
    node_color=node_colors,
    node_size=62,
    edge_cmap=CMAP_EDGE,
    edge_vmin=-0.095,
    edge_vmax=0.095,
    edge_kwargs={"linewidth": 2.6, "alpha": 0.90},
    node_kwargs={"edgecolors": "#0F172A", "linewidths": 0.7},
    display_mode="lzr",
    colorbar=False,
    axes=ax_g,
    title=None,
)
ax_g.set_title("(a) 14 BH-FDR significant MDD–HC functional connections in MNI space",
               loc="left", fontsize=13.4, fontweight="bold", pad=10, color=SLATE_DARK)

leg_brain = [
    Line2D([0], [0], color="#24577A", lw=2.8, label="Hypo-connectivity in MDD (Adj. β < 0, n = 8)"),
    Line2D([0], [0], color="#B06230", lw=2.8, label="Hyper-connectivity in MDD (Adj. β > 0, n = 6)"),
]
leg_nets = [
    Line2D([0], [0], marker="o", color="w", mfc=NET_COLS[k], mec="#0F172A", mew=0.6, ms=7.8, label=k)
    for k in ["DMN", "FPN", "VIS", "SMN", "SAL", "DAN", "LIM", "Sub"]
]
l1 = ax_g.legend(handles=leg_brain, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                 ncol=2, frameon=False, fontsize=11.0, columnspacing=1.8)
ax_g.add_artist(l1)
ax_g.legend(handles=leg_nets, loc="upper center", bbox_to_anchor=(0.5, -0.11),
            ncol=8, frameon=False, fontsize=10.4, columnspacing=0.9, handletextpad=0.3)

# --- (b) Bottom Full-Width: Covariate-Adjusted Effect-Size Forest/Lollipop ---
ax_r = fig.add_subplot(gs[1, 0])
y_e = np.arange(len(sig14_sorted))[::-1]
ax_r.axvline(0.0, color=SLATE_MID, lw=1.05, ls="--", zorder=2)

def clean_edge_lbl(c):
    atl_tag = {"AAL": "AAL", "CC200": "CC200", "HO": "HO", "Dosenbach": "DOS"}[c["atlas"]]
    nm = (c["name"]
          .replace("Frontal Mid Orb L", "Mid. OFC (L)")
          .replace("Frontal Inf Orb R", "Inf. OFC (R)")
          .replace("Temporal Inf L", "ITG (L)")
          .replace("Cerebelum Crus2 L", "Cereb. Crus2 (L)")
          .replace(" — ", " – "))
    return f"[{atl_tag}] {nm}"

for i_e, c in enumerate(sig14_sorted):
    yy = y_e[i_e]
    a = c["adj_edu"]
    b_val, lo, hi, qv = a["beta"], a["ci_lo"], a["ci_hi"], a["q"]
    col = STEEL_BLUE if b_val < 0 else SIENNA_MAIN
    if i_e % 2 == 0:
        ax_r.axhspan(yy - 0.5, yy + 0.5, facecolor=ICE_ZEBRA, edgecolor="none", zorder=0)
    ax_r.plot([lo, hi], [yy, yy], color=col, lw=2.0, zorder=3)
    ax_r.scatter(b_val, yy, s=58, color=col, edgecolor="white", lw=0.8, zorder=4)
    stars = "***" if qv < 0.001 else ("**" if qv < 0.01 else "*")
    arr = "↓" if c["maj_dir"] == "-" else "↑"
    ax_r.text(0.112, yy, f"{c['maj_cnt']}/16 {arr} {stars}", va="center", ha="left",
              fontsize=10.6, fontweight="bold" if qv < 0.001 else "normal",
              color=STEEL_DARK if b_val < 0 else SIENNA_DARK)

ax_r.set_yticks(y_e)
ax_r.set_yticklabels([clean_edge_lbl(c) for c in sig14_sorted], fontsize=10.8)
ax_r.set_xlim(-0.145, 0.165)
ax_r.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10])
ax_r.set_xticklabels(["−0.10", "−0.05", "0", "+0.05", "+0.10"], fontsize=11.4)
ax_r.set_ylim(-0.7, 13.7)
ax_r.set_xlabel("Adjusted MDD − HC effect β (95% CI, Fisher-z)", labelpad=5)
ax_r.set_title("(b) Covariate-adjusted meta-analytic effects (Age, Sex, Mean FD & Education)",
               loc="left", fontsize=13.2, fontweight="bold", pad=9, color=SLATE_DARK)
ax_r.xaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax_r.set_axisbelow(True)
ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)

fig.savefig(os.path.join(OUT_DIR, "significant_connectome_brain.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded significant_connectome_brain.pdf")

print(f"\nALL 5 UPGRADED TOP-JOURNAL FIGURES RENDERED in {time.time() - t0:.1f}s!")
