"""
43_upgrade_remaining_4_figures_5090.py
--------------------------------------
Top-journal (Nature Medicine / Nature Communications) redesign & typography
upgrade for the 4 patient-level / ROI-cache figures on 5090:
  1. S20_within_class_alignment.pdf        (Fig. 4: 2x2 Joint Marginal Density + 2D KDE)
  2. S08_within_class_alignment.pdf        (Fig. A1: 2x2 Joint Marginal Density + 2D KDE)
  3. clinical_validation_and_confounders.pdf (Fig. 5: 2-Row Layout + True Raincloud Plots)
  4. full_roi_maps.pdf                     (Fig. 6: Body-Matched Large Typography 4-Atlas Maps)

Matches the exact visual palette, fonts, and MDPI Biology 5.43-in print scaling
rule (width ~9.4-9.8 in, axis labels 12.5-13.2 pt, ticks 10.8-11.8 pt) of Figs. 2, 3, 7, 8, 9.
"""
import os, time, math, json
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from nilearn import plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
OUT_DIR = os.path.join(WORK_DIR, "final_benchmark")
FIG_DIR = os.path.join(OUT_DIR, "figures_v3")
PHENO_XLSX = os.environ.get("REST_META_MDD_PHENO_XLSX", "./data/REST_meta_MDD/REST-meta-MDD-PhenotypicData_WithHAMDSubItem_V4.xlsx")
os.makedirs(FIG_DIR, exist_ok=True)

# ==============================================================================
# UNIFIED EDITORIAL DESIGN SYSTEM (Matches Figs. 2, 3, 7, 8, 9 1:1)
# ==============================================================================
TEAL_DARK   = "#0B4F5A"
TEAL_MAIN   = "#0F766E"
TEAL_SLATE  = "#2B7382"
TEAL_MID    = "#4F95A1"
TEAL_SOFT   = "#A4CDD4"
TEAL_PALE   = "#E6F4F3"
ICE_ZEBRA   = "#F3F8F9"
STEEL_BLUE  = "#3D6E91"
SLATE_DARK  = "#1E293B"
SLATE_MID   = "#475569"
SLATE_LIGHT = "#94A3B8"
GRID_LIGHT  = "#E2E8F0"
SIENNA_DARK = "#8C4A22"
SIENNA_MAIN = "#B86B35"
SIENNA_SOFT = "#E8C7AC"
CRIMSON_TGT = "#C94A4A"

SITE_PALETTE = [
    "#3B6E8C", "#6A9AB0", "#2F5E5B", "#52857C",
    "#6B9E78", "#8AB27E", "#998842", "#C4A35A",
    "#B37742", "#CC9466", "#8B5E4B", "#AD8575",
    "#5A6B7C", "#8392A0", "#766A8B", "#9A8FAD",
]

CMAP_TEAL = LinearSegmentedColormap.from_list(
    "editorial_teal",
    ["#F4F9FA", "#CBE4E8", "#74B4BE", "#2B7A88", "#0B4652"],
    N=256,
)
CMAP_BRAIN = LinearSegmentedColormap.from_list(
    "editorial_brain",
    ["#B8DCE0", "#5DA3AE", "#25707E", "#0B4350"],
    N=256,
)

def set_editorial_serif():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.6,
        "axes.titlesize": 13.0,
        "axes.labelsize": 12.6,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 10.6,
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
# LOAD CACHED ARRAYS (ZERO RE-TRAINING!)
# ==============================================================================
cohort = pd.read_csv(os.path.join(CACHE_DIR, "cohort_1563.csv"))
pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
sites = pack["sites"].astype(np.int32)
UNIQUE_SITES = sorted(np.unique(sites).tolist())

msd_res = np.load(os.path.join(OUT_DIR, "msdiffnet_nested_results.npz"))
abl_npz = np.load(os.path.join(OUT_DIR, "msdiffnet_ablations_probs.npz"))
rcache = np.load(os.path.join(OUT_DIR, "figure_render_cache.npz"))

with open(os.path.join(OUT_DIR, "msdiffnet_posthoc_master.json"), "r") as f:
    posthoc = json.load(f)
with open(os.path.join(OUT_DIR, "supplementary_studies.json"), "r") as f:
    supp = json.load(f)
with open(os.path.join(OUT_DIR, "atlas_meta_cache.json"), "r") as f:
    atlas_info = json.load(f)

ATLAS_LIST = ["AAL", "CC200", "HO", "Dosenbach"]
NET_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NET_DISPLAY = ["Visual", "Somatomotor", "Dorsal Attn", "Salience / VA", "Limbic", "Frontoparietal", "Default Mode"]
NET_SHORT = ["VIS", "SMN", "DAN", "SAL", "LIM", "FPN", "DMN"]

for atl in ATLAS_LIST:
    atlas_info[atl]["coords"] = np.asarray(atlas_info[atl]["coords"], dtype=np.float64)
roi_sens_folds = {atl: rcache[f"roi_{atl}"] for atl in ATLAS_LIST}
net_pair_folds = rcache["net_pair_folds"]
ed_df = pd.DataFrame(posthoc["energy_distance"])

# ==============================================================================
# FIGURES 4 & A1: S20 & S08 Within-Class Joint Marginal Density Alignment
# ==============================================================================
def plot_joint_marginal_alignment(site_h, out_name):
    set_editorial_serif()
    ls_e = rcache[f"S{site_h:02d}_ls_e"]; lt_e = rcache[f"S{site_h:02d}_lt_e"]
    ls_m = rcache[f"S{site_h:02d}_ls_m"]; lt_m = rcache[f"S{site_h:02d}_lt_m"]
    ys = rcache[f"S{site_h:02d}_ys"]; yt = rcache[f"S{site_h:02d}_yt"]; ss = rcache[f"S{site_h:02d}_ss"]
    ed_row = ed_df[ed_df["site"] == f"S{site_h:02d}"].iloc[0]

    def norm_bio(Ls, Lt):
        diffs = []
        for s_id in np.unique(ss):
            for cv in (0, 1):
                m = (ss == s_id) & (ys == cv)
                if m.sum() >= 3:
                    diffs.append(Ls[m] - Ls[m].mean(0, keepdims=True))
        scale = float(np.sqrt(np.mean(np.vstack(diffs) ** 2))) + 1e-6
        mu_ref = 0.5 * (Ls[ys == 0].mean(0, keepdims=True) + Ls[ys == 1].mean(0, keepdims=True))
        return (Ls - mu_ref) / scale, (Lt - mu_ref) / scale

    Ls_e, Lt_e = norm_bio(ls_e, lt_e)
    Ls_m, Lt_m = norm_bio(ls_m, lt_m)
    site_color_map = {s: SITE_PALETTE[i % len(SITE_PALETTE)] for i, s in enumerate(UNIQUE_SITES)}
    src_sites_sorted = sorted(np.unique(ss).tolist())

    fig = plt.figure(figsize=(9.6, 8.8))
    outer_gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.26)
    panel_tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    for row_i, (cls_val, cls_lbl, ed_pre, ed_post, marker) in enumerate([
        (0, "HC",  ed_row["lg_hc_pre"],  ed_row["lg_hc_post"],  "o"),
        (1, "MDD", ed_row["lg_mdd_pre"], ed_row["lg_mdd_post"], "^"),
    ]):
        proj_pair = []
        for Xs, Xt in [(Ls_e[ys == cls_val], Lt_e[yt == cls_val]), (Ls_m[ys == cls_val], Lt_m[yt == cls_val])]:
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
            (proj_pair[0], "Shared ERM (pre)", ed_pre),
            (proj_pair[1], "MS-DiffNet (aligned)", ed_post),
        ]):
            # Nested 2x2 GridSpec inside each cell: Top 1D KDE, Main 2D Scatter+KDE, Right 1D KDE!
            sub_gs = gridspec.GridSpecFromSubplotSpec(
                2, 2, subplot_spec=outer_gs[row_i, col_i],
                height_ratios=[1.0, 4.8], width_ratios=[4.8, 1.0],
                hspace=0.05, wspace=0.05,
            )
            ax_top = fig.add_subplot(sub_gs[0, 0])
            ax = fig.add_subplot(sub_gs[1, 0])
            ax_right = fig.add_subplot(sub_gs[1, 1])

            # 1D Marginal KDEs (Top & Right)
            xg = np.linspace(xlim[0], xlim[1], 140)
            yg = np.linspace(ylim[0], ylim[1], 140)
            for pts, col_c, fc_c, ls_c, lw_c, alp in [
                (xy_s, TEAL_SLATE, TEAL_SOFT, "-", 1.35, 0.34),
                (xy_t, CRIMSON_TGT, CRIMSON_TGT, "--", 1.45, 0.22),
            ]:
                if len(pts) >= 10:
                    dx_kde = gaussian_kde(pts[:, 0])(xg)
                    dy_kde = gaussian_kde(pts[:, 1])(yg)
                    ax_top.fill_between(xg, 0, dx_kde, color=fc_c, alpha=alp, zorder=2)
                    ax_top.plot(xg, dx_kde, color=col_c, ls=ls_c, lw=lw_c, zorder=3)
                    ax_right.fill_betweenx(yg, 0, dy_kde, color=fc_c, alpha=alp, zorder=2)
                    ax_right.plot(dy_kde, yg, color=col_c, ls=ls_c, lw=lw_c, zorder=3)

            ax_top.set_xlim(xlim); ax_top.set_ylim(bottom=0)
            ax_top.axis("off")
            ax_top.set_title(f"{panel_tags[row_i][col_i]} {cls_lbl} | {method_lbl}",
                             loc="left", fontsize=12.4, fontweight="bold", pad=5, color=SLATE_DARK)
            ax_right.set_ylim(ylim); ax_right.set_xlim(left=0)
            ax_right.axis("off")

            # Main 2D KDE contours
            gx, gy = np.mgrid[xlim[0]:xlim[1]:70j, ylim[0]:ylim[1]:70j]
            grid_pts = np.vstack([gx.ravel(), gy.ravel()])
            for pts, col_c, ls_c, lw_c in [(xy_s, TEAL_SLATE, "-", 1.05), (xy_t, CRIMSON_TGT, "--", 1.25)]:
                if len(pts) >= 12:
                    try:
                        kde = gaussian_kde(pts.T)
                        zz = kde(grid_pts).reshape(gx.shape)
                        z_pts = np.sort(kde(pts.T))
                        lvls = [z_pts[int(0.20 * len(z_pts))], z_pts[int(0.50 * len(z_pts))]]
                        if lvls[0] < lvls[1]:
                            ax.contour(gx, gy, zz, levels=lvls, colors=[col_c], linewidths=lw_c,
                                       linestyles=ls_c, alpha=0.62, zorder=2)
                    except Exception:
                        pass

            # Scatter points
            for s_id in src_sites_sorted:
                ms = (s_sub == s_id)
                ax.scatter(xy_s[ms, 0], xy_s[ms, 1], s=14, alpha=0.40,
                           color=site_color_map[s_id], marker=marker, edgecolors="none", zorder=3)
            ax.scatter(xy_t[:, 0], xy_t[:, 1], s=36 if site_h == 8 else 22,
                       color=CRIMSON_TGT, edgecolor="#2B1414", linewidth=0.55,
                       marker=marker, alpha=0.88, zorder=4)

            # Centroid shift arrow
            cs = xy_s.mean(axis=0); ct = xy_t.mean(axis=0)
            ax.annotate("", xy=(ct[0], ct[1]), xytext=(cs[0], cs[1]),
                        arrowprops=dict(arrowstyle="-|>", color=SLATE_DARK, lw=1.6, shrinkA=3, shrinkB=4),
                        zorder=6)
            ax.scatter(cs[0], cs[1], s=82, color=TEAL_DARK, edgecolor="white", lw=1.2, marker="s", zorder=7)
            ax.scatter(ct[0], ct[1], s=88, color=CRIMSON_TGT, edgecolor="white", lw=1.2, marker="D", zorder=7)

            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_xlabel("Decision-space PC 1", fontsize=11.8, labelpad=4)
            ax.set_ylabel("Decision-space PC 2", fontsize=11.8, labelpad=4)
            ax.tick_params(labelsize=10.6)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.grid(True, color="#EEF2F5", lw=0.6, zorder=0); ax.set_axisbelow(True)

            if col_i == 1:
                pct = (ed_post - ed_pre) / ed_pre * 100.0
                txt = f"ED: {ed_val:.3f} ({pct:+.1f}%)"
                fc_box = TEAL_PALE; ec_box = "#8FBEC6"
            else:
                txt = f"ED: {ed_val:.3f}"
                fc_box = "#F8FAFC"; ec_box = "#CBD5E1"
            ax.text(0.03, 0.04, txt, transform=ax.transAxes, fontsize=10.4, fontweight="bold" if col_i == 1 else "normal",
                    color=TEAL_DARK if col_i == 1 else SLATE_DARK, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=fc_box, edgecolor=ec_box, lw=0.85, alpha=0.95),
                    zorder=8)

    fig.suptitle(f"Within-class cross-site representation alignment | target S{site_h:02d}",
                 fontsize=13.8, fontweight="bold", y=0.975)

    handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=site_color_map[s], markersize=6.4, label=f"S{s:02d}")
               for s in src_sites_sorted]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON_TGT, markeredgecolor="#2B1414", markeredgewidth=0.7, markersize=7.2, label=f"Target S{site_h:02d}"))
    handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL_DARK, markeredgecolor="white", markersize=7.5, label="Source mean"))
    handles.append(Line2D([0], [0], marker="D", color="w", markerfacecolor=CRIMSON_TGT, markeredgecolor="white", markersize=7.5, label="Target mean"))
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE_MID, markersize=6.5, label="HC"))
    handles.append(Line2D([0], [0], marker="^", color="w", markerfacecolor=SLATE_MID, markersize=6.8, label="MDD"))

    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, -0.025), fontsize=9.8, columnspacing=1.0, handletextpad=0.35)
    plt.subplots_adjust(bottom=0.11, top=0.92)
    fig.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved upgraded {out_name}")

plot_joint_marginal_alignment(20, "S20_within_class_alignment.pdf")
plot_joint_marginal_alignment(8,  "S08_within_class_alignment.pdf")


# ==============================================================================
# FIGURE 5: clinical_validation_and_confounders.pdf
# Nature Medicine 2-Row Layout:
#   Top Full-Width (a): Clinical Subgroup Generalization Dumbbell
#   Bottom-Left (b): True Raincloud Plots (Half-Violin + Jitter + IQR)
#   Bottom-Right (c): HAMD-17, HAMA vs. Illness Duration Quartile Trends
# ==============================================================================
set_editorial_serif()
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
for col_src, col_dst in [
    ("If first episode?", "fe_num"),
    ("On medication?", "med_num"),
    ("Illness duration (months)", "dur_num"),
    ("HAMD", "hamd_num"),
    ("HAMA", "hama_num"),
]:
    mdd_sub[col_dst] = pd.to_numeric(mdd_sub[col_src], errors="coerce")
for c in ("dur_num", "hamd_num", "hama_num"):
    mdd_sub[c] = mdd_sub[c].where(mdd_sub[c] >= 0, np.nan)

uniq_med = sorted(mdd_sub["med_num"].dropna().unique().tolist())
no_med_val = 0 if 0 in uniq_med else (-1 if -1 in uniq_med else 2)
rec_val = -1 if -1 in mdd_sub["fe_num"].dropna().unique() else 2
mdd_sub["logit_ws"] = mdd_sub["logit_msd"] - mdd_sub.groupby("Site")["logit_msd"].transform("mean")

fig = plt.figure(figsize=(9.4, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.02, 1.05],
                      hspace=0.38, wspace=0.30)

# --- (a) Top Full-Width: Clinical Subgroup Generalization Dumbbell ---
ax = fig.add_subplot(gs[0, :])
cs = supp["clinical_subgroups"]
sub_list = [
    ("First-Episode Drug-Naive (n=225, 7 sites)",  "First-Episode Drug-Naive (FEDN)"),
    ("Drug-Naive MDD, all (n=298, 10 sites)",      "Drug-Naive MDD (all)"),
    ("First-Episode MDD, all (n=400, 11 sites)",   "First-Episode (all)"),
    ("Recurrent MDD (n=208, 9 sites)",             "Recurrent MDD"),
    ("Medicated MDD, all (n=219, 10 sites)",       "Medicated MDD (all)"),
]
ys_c = np.arange(len(sub_list))[::-1]

for idx, (lbl, key) in enumerate(sub_list):
    yy = ys_c[idx]
    d = cs[key]
    if idx == 0:
        ax.axhspan(yy - 0.44, yy + 0.44, facecolor=TEAL_PALE, alpha=0.80, zorder=0)
    elif idx % 2 == 0:
        ax.axhspan(yy - 0.44, yy + 0.44, facecolor=ICE_ZEBRA, alpha=0.85, zorder=0)
    ax.plot([d["gmve_pool_auc"], d["msd_pool_auc"]], [yy, yy], color=SIENNA_MAIN, lw=2.6, zorder=3)
    ax.plot([d["msd_pool_auc"], d["msd_mac_auc"]], [yy, yy], color=TEAL_SOFT, lw=1.6, ls=":", zorder=2)
    ax.scatter(d["gmve_pool_auc"], yy, s=74, color="white", edgecolor=SLATE_MID, lw=1.7, marker="o", zorder=4,
               label="Fixed GMVE (Pooled AUC)" if idx == 0 else None)
    ax.scatter(d["msd_pool_auc"], yy, s=84, color=SIENNA_MAIN, edgecolor=SIENNA_DARK, lw=1.0, marker="s", zorder=5,
               label="MS-DiffNet (Pooled AUC)" if idx == 0 else None)
    ax.scatter(d["msd_mac_auc"], yy, s=96, color=TEAL_MAIN, edgecolor=TEAL_DARK, lw=1.0, marker="D", zorder=5,
               label="MS-DiffNet (Macro AUC)" if idx == 0 else None)
    ax.text(d["gmve_pool_auc"] - 0.28, yy, f"{d['gmve_pool_auc']:.1f}", ha="right", va="center", fontsize=10.6, color=SLATE_MID)
    ax.text(d["msd_pool_auc"], yy + 0.26, f"{d['msd_pool_auc']:.1f}", ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=SIENNA_DARK)
    ax.text(d["msd_mac_auc"] + 0.28, yy, f"{d['msd_mac_auc']:.1f}", ha="left", va="center", fontsize=10.8, fontweight="bold", color=TEAL_DARK)

ax.set_yticks(ys_c); ax.set_yticklabels([x[0] for x in sub_list], fontsize=11.0)
ax.get_yticklabels()[0].set_fontweight("bold"); ax.get_yticklabels()[0].set_color(TEAL_DARK)
ax.set_xlim(66.8, 81.8)
ax.set_ylim(-1.15, 4.75)
ax.set_xlabel("Subgroup vs. site-matched healthy controls ROC-AUC (%)", labelpad=5)
ax.set_title("(a) Clinical subgroup generalization across all 810 matched MDD records", loc="left", fontweight="bold", pad=9)
ax.xaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=3, fontsize=10.4, handletextpad=0.3, columnspacing=1.4)

# --- (b) Bottom-Left: True Raincloud Plots (Half-Violin Cloud + Jitter Rain + IQR) ---
ax = fig.add_subplot(gs[1, 0])
g_dn  = mdd_sub.loc[mdd_sub["med_num"] == no_med_val, "logit_msd"].dropna().values
g_med = mdd_sub.loc[mdd_sub["med_num"] == 1, "logit_msd"].dropna().values
g_fe  = mdd_sub.loc[mdd_sub["fe_num"] == 1, "logit_msd"].dropna().values
g_rec = mdd_sub.loc[mdd_sub["fe_num"] == rec_val, "logit_msd"].dropna().values

pos_b = [0.0, 1.05, 2.45, 3.50]
data_b = [g_dn, g_med, g_fe, g_rec]
cols_b = [TEAL_SLATE, SIENNA_MAIN, TEAL_SLATE, SIENNA_MAIN]
lbls_b = [f"Drug-\nNaive\n({len(g_dn)})", f"Medicated\n\n({len(g_med)})",
          f"First-\nEpisode\n({len(g_fe)})", f"Recurrent\n\n({len(g_rec)})"]

rng = np.random.default_rng(42)
for px, vals, col in zip(pos_b, data_b, cols_b):
    # Left half-violin cloud
    yg = np.linspace(vals.min(), vals.max(), 140)
    dens = gaussian_kde(vals)(yg)
    dens = dens / (dens.max() + 1e-12) * 0.34
    ax.fill_betweenx(yg, px - 0.04, px - 0.04 - dens, facecolor=col, alpha=0.32, edgecolor="none", zorder=2)
    ax.plot(px - 0.04 - dens, yg, color=col, lw=1.0, alpha=0.75, zorder=2)
    # Right jittered rain drops
    jit = rng.uniform(0.06, 0.26, size=len(vals))
    ax.scatter(px + jit, vals, s=11, color=col, alpha=0.28, edgecolors="none", zorder=2)
    # Central crisp IQR bar + white median dot
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    ax.plot([px, px], [q25, q75], color=SLATE_DARK, lw=3.0, solid_capstyle="round", zorder=4)
    ax.scatter(px, med, s=42, color="white", edgecolor=SLATE_DARK, lw=1.4, zorder=5)

ax.axhline(0.0, color=SLATE_LIGHT, ls=":", lw=1.0, zorder=1)
ax.axvline(1.75, color="#CBD5E1", ls="--", lw=1.0, zorder=1)

def add_bracket(ax, x1, x2, y_b, txt):
    ax.plot([x1, x1, x2, x2], [y_b - 0.14, y_b, y_b, y_b - 0.14], color=SLATE_MID, lw=1.05)
    ax.text(0.5 * (x1 + x2), y_b + 0.09, txt, ha="center", va="bottom", fontsize=10.2, color=SLATE_DARK, style="italic")

add_bracket(ax, 0.0, 1.05, 4.95, "p = 0.143 (n.s.)")
add_bracket(ax, 2.45, 3.50, 4.95, "p = 0.991 (n.s.)")

ax.set_xticks(pos_b); ax.set_xticklabels(lbls_b, fontsize=10.2)
ax.set_xlim(-0.52, 4.00)
ax.set_ylim(-2.55, 5.75)
ax.set_ylabel("MS-DiffNet MDD risk logit", labelpad=5)
ax.set_title("(b) Immunity to medication & chronicity", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# --- (c) Bottom-Right: Symptom Severity Quartile Trends ---
ax = fig.add_subplot(gs[1, 1])
def quartile_trend(df_in, col_name):
    sub = df_in[["Site", col_name, "logit_ws"]].dropna().copy()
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
ax.axhline(0.0, color=SLATE_LIGHT, ls=":", lw=1.0, zorder=1)
ax.fill_between(xq, m_hamd - se_hamd, m_hamd + se_hamd, color=TEAL_SOFT, alpha=0.38, zorder=2)
ax.plot(xq, m_hamd, "-o", color=TEAL_MAIN, mfc="white", mec=TEAL_DARK, mew=1.8, lw=2.4, ms=7.2, zorder=5,
        label=f"HAMD-17 (n={n_hamd}): ρ=+0.129, p=0.0005")
ax.fill_between(xq, m_hama - se_hama, m_hama + se_hama, color=SIENNA_SOFT, alpha=0.35, zorder=2)
ax.plot(xq, m_hama, "-s", color=SIENNA_MAIN, mfc="white", mec=SIENNA_DARK, mew=1.6, lw=2.2, ms=6.6, zorder=4,
        label=f"HAMA (n={n_hama}): ρ=+0.125, p=0.0041")
ax.errorbar(xq, m_dur, yerr=se_dur, fmt="--^", color=SLATE_LIGHT, mfc="white", mec=SLATE_MID,
            lw=1.6, ms=6.2, capsize=3.2, zorder=3,
            label=f"Duration (n={n_dur}): ρ=+0.028, p=0.46")

ax.set_xticks(xq); ax.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"], fontsize=10.8)
ax.set_xlim(-0.30, 3.30)
ax.set_ylim(-0.35, 0.39)
ax.set_xlabel("Within-site clinical score quartile (MDD)", labelpad=5)
ax.set_ylabel("Within-site mean risk logit (± SEM)", labelpad=5)
ax.set_title("(c) Symptom severity vs. illness duration", loc="left", fontweight="bold", pad=9)
ax.yaxis.grid(True, color=GRID_LIGHT, lw=0.65, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
          loc="upper left", fontsize=9.6, handletextpad=0.35)

fig.savefig(os.path.join(FIG_DIR, "clinical_validation_and_confounders.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded clinical_validation_and_confounders.pdf")


# ==============================================================================
# FIGURE 6: full_roi_maps.pdf  (Compact 9.8x11.6 in, Large Legible Typography!)
# ==============================================================================
set_editorial_serif()
fig = plt.figure(figsize=(9.8, 12.1))
gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.38], width_ratios=[1.18, 1.0],
                      hspace=0.52, wspace=0.44)
panel_letters = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
atlas_titles = {"AAL": "AAL-116", "CC200": "CC200", "HO": "Harvard–Oxford-112", "Dosenbach": "Dosenbach-160"}

for row_i, atl in enumerate(ATLAS_LIST):
    m_r = roi_sens_folds[atl].mean(axis=0)
    s_r = roi_sens_folds[atl].std(axis=0, ddof=1)
    top20 = np.argsort(-m_r)[:20]
    top8 = top20[:8]

    ax_gb = fig.add_subplot(gs[row_i, 0])
    coords20 = atlas_info[atl]["coords"][top20]
    vals20 = m_r[top20]
    norm_v = (vals20 - vals20.min()) / (vals20.max() - vals20.min() + 1e-8)
    node_sizes = 28 + 82 * norm_v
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
        node_kwargs={"edgecolors": "#0F343D", "linewidths": 0.55},
    )
    ax_gb.set_title(f"({panel_letters[row_i][0]}) {atlas_titles[atl]}: top 20 ROIs",
                    loc="left", fontsize=11.8, fontweight="bold", pad=4, color=SLATE_DARK)

    ax_bar = fig.add_subplot(gs[row_i, 1])
    y_b = np.arange(8)[::-1]
    lbls8 = [atlas_info[atl]["labels"][i] for i in top8]
    bar_cols = [TEAL_DARK if k == 0 else TEAL_SLATE for k in range(8)]
    ax_bar.barh(y_b, m_r[top8], xerr=s_r[top8], height=0.64, color=bar_cols, alpha=0.90,
                edgecolor="none", error_kw=dict(ecolor=SLATE_MID, lw=1.0, capsize=2.2, capthick=0.9), zorder=3)
    ax_bar.set_yticks(y_b)
    ax_bar.set_yticklabels(lbls8, fontsize=9.8)
    ax_bar.tick_params(axis="x", labelsize=10.0)
    if row_i == 3:
        ax_bar.set_xlabel("Within-atlas attribution share (%)", fontsize=11.0)
    ax_bar.set_title(f"({panel_letters[row_i][1]}) {atlas_titles[atl]}: top 8 ROIs",
                     loc="left", fontsize=11.8, fontweight="bold", pad=4, color=SLATE_DARK)
    ax_bar.xaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0); ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)

# Bottom Left: (i) 7-Network Share
ax_net = fig.add_subplot(gs[4, 0])
net_att = posthoc["net_attribution"]
order_idx = sorted(range(7), key=lambda i: -net_att[NET_NAMES[i]]["mean"])
nm = [net_att[NET_NAMES[i]]["mean"] for i in order_idx]
nsd = [net_att[NET_NAMES[i]]["sd"] for i in order_idx]
ndisp = [NET_DISPLAY[i] for i in order_idx]
cols_n = [TEAL_DARK if NET_NAMES[i] == "Default" else TEAL_MID for i in order_idx]
xn = np.arange(7)
ax_net.bar(xn, nm, yerr=nsd, width=0.58, color=cols_n, alpha=0.92, edgecolor="none",
           error_kw=dict(ecolor=SLATE_DARK, lw=1.0, capsize=2.8), zorder=3)
for xi, val in enumerate(nm):
    ax_net.text(xi, val + nsd[xi] + 0.65, f"{val:.1f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold" if xi == 0 else "normal",
                color=TEAL_DARK if xi == 0 else SLATE_DARK)
ax_net.set_xticks(xn); ax_net.set_xticklabels(ndisp, rotation=24, ha="right", fontsize=10.2)
ax_net.tick_params(axis="y", labelsize=10.4)
ax_net.set_ylabel("Attribution share (%)", fontsize=11.4)
ax_net.set_ylim(0, 33.5)
ax_net.set_title("(i) Seven-network attribution share", loc="left", fontsize=12.0, fontweight="bold", pad=6)
ax_net.yaxis.grid(True, color=GRID_LIGHT, lw=0.6, zorder=0); ax_net.set_axisbelow(True)
ax_net.spines["top"].set_visible(False); ax_net.spines["right"].set_visible(False)

# Bottom Right: (j) 7x7 Lower-Triangular Matrix
ax_mat = fig.add_subplot(gs[4, 1])
pair_mean = net_pair_folds.mean(axis=0)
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
                    fontsize=9.4, fontweight="bold" if v >= 5.3 else "normal",
                    color="white" if v >= 6.0 else SLATE_DARK)
ax_mat.set_xticks(np.arange(7)); ax_mat.set_xticklabels(short_ord, fontsize=10.2)
ax_mat.set_yticks(np.arange(7)); ax_mat.set_yticklabels(short_ord, fontsize=10.2)
for spine in ["top", "right"]:
    ax_mat.spines[spine].set_visible(False)
cb_m = fig.colorbar(im_m, ax=ax_mat, fraction=0.046, pad=0.03)
cb_m.set_label("Pair share (%)", fontsize=10.4)
cb_m.ax.tick_params(labelsize=9.6)
cb_m.outline.set_linewidth(0.7)
ax_mat.set_title("(j) Network-pair matrix (%, top 6 in DMN)", loc="left", fontsize=12.0, fontweight="bold", pad=6)

fig.savefig(os.path.join(FIG_DIR, "full_roi_maps.pdf"), bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved upgraded full_roi_maps.pdf")

print(f"\nALL 4 REMAINING TOP-JOURNAL FIGURES RENDERED in {time.time() - t0:.1f}s!")
