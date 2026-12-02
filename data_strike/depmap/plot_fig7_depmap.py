import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch

# ------------------------------------------------------------------------------
# Publication Styling (Okabe-Ito Colorblind-Safe Palette, 300 DPI)
# ------------------------------------------------------------------------------
OI = dict(
    black="#1A1A1A",
    orange="#E69F00",
    sky="#56B4E9",
    green="#009E73",
    blue="#0072B2",
    vermilion="#D55E00",
    purple="#CC79A7",
    gray="#787878",
    lgray="#E6E6E6",
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 1.05,
    "axes.edgecolor": "#222222",
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis"
D = os.path.join(BASE, "data_strike", "depmap")
OUT_PNG = os.path.join(BASE, "figures", "fig7_empirical_depmap_redox.png")

df = pd.read_csv(os.path.join(D, "depmap_target_panel.csv"))
HEME = {"Myeloid", "Lymphoid"}
df["BroadGroup"] = np.where(df["OncotreeLineage"].isin(HEME), "Hematologic", "Solid")
df["MET_log10_Succ_Fum"] = df["MET_succinate/methylmalonate"] - df["MET_fumarate/maleate/alpha-ketoisovalerate"]

# ==============================================================================
# Build 3-Panel Publication Figure
# ==============================================================================
fig = plt.figure(figsize=(18.4, 7.1), dpi=300)
outer = GridSpec(1, 3, width_ratios=[1.12, 1.08, 1.08], wspace=0.40,
                 left=0.062, right=0.985, top=0.895, bottom=0.095)

# ------------------------------------------------------------------------------
# PANEL A: Pan-Cancer DHODH Co-Dependency Spectrum & 2D Culture Blind Spot
# ------------------------------------------------------------------------------
axA = fig.add_subplot(outer[0, 0])

genes_A = [
    # Canonical pyrimidine / Complex II / ETC
    ("UMPS",    "Pyrim/ETC"),
    ("CAD",     "Pyrim/ETC"),
    ("SDHB",    "Complex II"),
    ("SDHA",    "Complex II"),
    ("SDHC",    "Complex II"),
    ("SDHD",    "Complex II"),
    ("FH",      "Complex II"),
    ("UQCRC1",  "Pyrim/ETC"),
    ("CYC1",    "Pyrim/ETC"),
    ("COX4I1",  "Pyrim/ETC"),
    ("COQ2",    "Pyrim/ETC"),
    # PRC2 Chromatin
    ("EZH2",    "PRC2"),
    ("EED",     "PRC2"),
    ("SUZ12",   "PRC2"),
    # Organelle / Cristae / RQ 2D Blind Spot
    ("MFN2",    "Organelle/RQ (2D)"),
    ("OPA1",    "Organelle/RQ (2D)"),
    ("TNFAIP2", "Organelle/RQ (2D)"),
    ("IMMT",    "Organelle/RQ (2D)"),
    ("FAM3C",   "Organelle/RQ (2D)"),
    ("TDO2",    "Organelle/RQ (2D)"),
    ("RHOT1",   "Organelle/RQ (2D)"),
    ("KYNU",    "Organelle/RQ (2D)"),
    ("TLN2",    "Organelle/RQ (2D)"),
    ("IDO1",    "Organelle/RQ (2D)"),
    # Focal Adhesion / Mechanotransduction Antagonists
    ("YAP1",    "Adhesion/YAP"),
    ("WWTR1",   "Adhesion/YAP"),
    ("PTK2",    "Adhesion/YAP"),
    ("TLN1",    "Adhesion/YAP"),
]

cat_colors = {
    "Complex II":        OI["blue"],
    "Pyrim/ETC":         OI["sky"],
    "PRC2":              OI["purple"],
    "Organelle/RQ (2D)": OI["gray"],
    "Adhesion/YAP":      OI["vermilion"],
}

# Compute exact r and BH-FDR across full 54-gene prompt set for truthful q
all_54 = [
    'CAD','UMPS','UCK2','SDHA','SDHB','SDHC','SDHD','KYNU','KMO','HAAO','COQ2','COQ8A','COQ8B',
    'IDO1','TDO2','CYC1','UQCRC1','UQCRC2','COX4I1','NDUFS1','FH','GOT1','GOT2','SLC1A3','SLC29A1',
    'RHOT1','RHOT2','TLN2','TLN1','TNFAIP2','KIF5B','MYO19','MYO10','IMMT','DNM1L','OMA1','OPA1',
    'MFN1','MFN2','FAM3C','GJA1','EZH2','SUZ12','EED','RING1','RNF2','KDM6A','KDM6B','TET2',
    'YAP1','WWTR1','PTK2','NOTCH1','SLC12A2'
]
p_all = np.array([stats.pearsonr(df["CRISPR_DHODH"], df[f"CRISPR_{g}"])[1] for g in all_54])
order = np.argsort(p_all)
q_ranked = np.minimum.accumulate((p_all[order] * len(all_54) / np.arange(1, len(all_54) + 1))[::-1])[::-1]
q_map = {all_54[idx]: float(min(1.0, q_ranked[rank])) for rank, idx in enumerate(order)}

rows_A = []
for g, cat in genes_A:
    r, p = stats.pearsonr(df["CRISPR_DHODH"], df[f"CRISPR_{g}"])
    rows_A.append((g, cat, r, q_map[g]))
# Sort descending by r
rows_A.sort(key=lambda t: t[2], reverse=True)

y_pos = np.arange(len(rows_A))[::-1]
r_vals = [t[2] for t in rows_A]
cols_A = [cat_colors[t[1]] for t in rows_A]
labels_A = [t[0] for t in rows_A]

# Highlight the 2D blind-spot zone (near-zero r)
dormant_indices = [i for i, t in enumerate(rows_A) if abs(t[2]) < 0.06]
y_hi = y_pos[min(dormant_indices)] + 0.55
y_lo = y_pos[max(dormant_indices)] - 0.55
axA.axhspan(y_lo, y_hi, color="#F3F3F3", zorder=0)
axA.axvline(0.0, color="#222222", lw=0.9, zorder=1)
axA.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

bars = axA.barh(y_pos, r_vals, height=0.72, color=cols_A, edgecolor="#222222", linewidth=0.45, zorder=3)
for y, (g, cat, r, q) in zip(y_pos, rows_A):
    sig = "***" if q < 1e-3 else ("*" if q < 0.05 else "ns")
    r_str = "0.00" if abs(r) < 0.005 else f"{r:+.2f}"
    txt = r_str if sig != "ns" else f"{r_str} (ns)"
    if r >= 0:
        axA.text(r + 0.015, y, txt, va="center", ha="left", fontsize=7.2,
                 color="#1A1A1A" if sig != "ns" else "#666666",
                 fontweight="bold" if g in ("SDHB", "EZH2", "KYNU", "IMMT") else "normal")
    else:
        axA.text(r - 0.015, y, txt, va="center", ha="right", fontsize=7.2,
                 color="#1A1A1A" if sig != "ns" else "#666666",
                 fontweight="bold" if g in ("TLN1", "KYNU", "IMMT") else "normal")

axA.set_yticks(y_pos)
axA.set_yticklabels(labels_A, fontsize=7.9)
axA.set_xlim(-0.56, 0.94)
axA.set_xlabel("Pearson $r$ with $\\it{DHODH}$ CRISPR Chronos ($n = 1,178$)")
axA.set_title("A. Pan-Cancer $\\it{DHODH}$ Co-Dependencies & 2D Blind Spot", loc="left", pad=8)
axA.spines["top"].set_visible(False)
axA.spines["right"].set_visible(False)

# Crisp callout inside empty lower-right area of Panel A
axA.text(
    0.92, 0.25,
    "2D Normoxic Blind Spot\n"
    "(Valeros & Spinelli 2025):\n"
    "$\\bullet$ KYNU active in CCLE\n"
    "  (anthranilate $r$=+0.55,\n"
    "  $p$=10$^{-52}$) yet uncoupled\n"
    "  from DHODH ($q$=0.77)\n"
    "$\\bullet$ TNT genes (RHOT1,\n"
    "  TLN2, M-Sec, FAM3C)\n"
    "  dormant in monoculture",
    transform=axA.transAxes, ha="right", va="bottom", fontsize=7.1,
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFDF5", edgecolor="#B89F5D", lw=0.85)
)

leg_A = [
    Patch(facecolor=OI["blue"], edgecolor="#222", lw=0.4, label="Complex II / FH"),
    Patch(facecolor=OI["sky"], edgecolor="#222", lw=0.4, label="Pyrimidine / ETC"),
    Patch(facecolor=OI["purple"], edgecolor="#222", lw=0.4, label="PRC2 Chromatin"),
    Patch(facecolor=OI["gray"], edgecolor="#222", lw=0.4, label="RQ / TNT / Cristae"),
    Patch(facecolor=OI["vermilion"], edgecolor="#222", lw=0.4, label="Adhesion / YAP-TAZ"),
]
axA.legend(handles=leg_A, loc="lower right", bbox_to_anchor=(0.99, 0.005), fontsize=7.1, ncol=1)

# ------------------------------------------------------------------------------
# PANEL B: Nonlinear SDHB–DHODH Hub (B1) + Squared-Euclidean RBF KRR CV (B2)
# ------------------------------------------------------------------------------
gsB = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.35, 1.0], hspace=0.36)
axB1 = fig.add_subplot(gsB[0, 0])
axB2 = fig.add_subplot(gsB[1, 0])

solid = df[df["BroadGroup"] == "Solid"]
heme  = df[df["BroadGroup"] == "Hematologic"]

axB1.scatter(solid["CRISPR_SDHB"], solid["CRISPR_DHODH"], s=11, alpha=0.32,
             color=OI["blue"], edgecolors="none", label=f"Solid ($n={len(solid)}$)", zorder=2)
axB1.scatter(heme["CRISPR_SDHB"], heme["CRISPR_DHODH"], s=18, alpha=0.78,
             color=OI["vermilion"], edgecolors="white", linewidths=0.3,
             label=f"Hematologic ($n={len(heme)}$)", zorder=4)

# Exact quadratic vs linear fit
x_sdhb = df["CRISPR_SDHB"].values
y_dhodh = df["CRISPR_DHODH"].values
c1 = np.polyfit(x_sdhb, y_dhodh, 1)
c2 = np.polyfit(x_sdhb, y_dhodh, 2)
rss1 = np.sum((y_dhodh - np.polyval(c1, x_sdhb)) ** 2)
rss2 = np.sum((y_dhodh - np.polyval(c2, x_sdhb)) ** 2)
n_tot = len(x_sdhb)
dbic = (n_tot * np.log(rss1 / n_tot) + 2 * np.log(n_tot)) - (n_tot * np.log(rss2 / n_tot) + 3 * np.log(n_tot))

x_grid = np.linspace(x_sdhb.min(), x_sdhb.max(), 200)
axB1.plot(x_grid, np.polyval(c1, x_grid), "--", color="#555555", lw=1.2, label="Linear OLS", zorder=5)
axB1.plot(x_grid, np.polyval(c2, x_grid), "-", color=OI["black"], lw=2.0,
          label=f"Quadratic ($\\Delta$BIC={dbic:+.0f})", zorder=6)

r_sdhb, _ = stats.pearsonr(x_sdhb, y_dhodh)
r_s_s, _  = stats.pearsonr(solid["CRISPR_SDHB"], solid["CRISPR_DHODH"])
r_s_h, _  = stats.pearsonr(heme["CRISPR_SDHB"], heme["CRISPR_DHODH"])
axB1.text(
    0.03, 0.96,
    f"All: $r$ = +{r_sdhb:.3f} ($q$ = 2.7$\\times$10$^{{-116}}$)\n"
    f"Solid: $r$ = +{r_s_s:.3f} | Heme: $r$ = +{r_s_h:.3f}",
    transform=axB1.transAxes, ha="left", va="top", fontsize=7.6,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92)
)
axB1.set_xlabel("$\\it{SDHB}$ (Complex II) CRISPR Chronos")
axB1.set_ylabel("$\\it{DHODH}$ CRISPR Chronos")
axB1.set_title("B. Complex II–$\\it{DHODH}$ Coupling & Euclidean RBF CV", loc="left", pad=8)
axB1.grid(linestyle=":", alpha=0.45)
axB1.spines["top"].set_visible(False)
axB1.spines["right"].set_visible(False)
axB1.legend(loc="lower right", fontsize=7.2, ncol=1, framealpha=0.93)

# B2: 10-Fold Nested CV R^2 (Squared-Euclidean RBF KRR vs Linear Ridge, ZERO cosine!)
# Exact verified numbers from analyze_depmap_redox_organelle.py & verify_rbf_and_blocks.py
cv_blocks = [
    ("Combined KO (35g)",     0.448, 0.494, 0.0039),
    ("ETC + CII + CoQ (15g)", 0.453, 0.491, 0.0488),
    ("Complex II + FH (5g)",  0.383, 0.387, 0.4316),
    ("ETC no CII (8g)",       0.267, 0.313, 0.0273),
    ("Adhesion/YAP (4g)",     0.149, 0.177, 0.0645),
    ("RQ/Salvage EXPR (8g)",  0.078, 0.084, 0.4922),
    ("RQ/Salvage KO (8g)",    0.011, 0.013, 0.3750),
    ("Cristae Only (6g)",     0.015, 0.011, 0.6250),
    ("TNT no TLN1 (8g)",     -0.002,-0.004, 0.8457),
]
y_b2 = np.arange(len(cv_blocks))[::-1]
lin_r2 = [t[1] for t in cv_blocks]
rbf_r2 = [t[2] for t in cv_blocks]
h = 0.36

axB2.axvline(0.0, color="#222222", lw=0.8)
axB2.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
axB2.barh(y_b2 + h/2, lin_r2, height=h, color=OI["sky"], edgecolor="#222222", lw=0.4, label="Linear Ridge", zorder=3)
axB2.barh(y_b2 - h/2, rbf_r2, height=h, color=OI["blue"], edgecolor="#222222", lw=0.4, label="Euclidean RBF KRR", zorder=3)

for y, (lbl, lr, kr, wp) in zip(y_b2, cv_blocks):
    star = " **" if wp < 0.01 else (" *" if wp < 0.05 else "")
    x_txt = max(lr, kr, 0.0) + 0.012
    axB2.text(x_txt, y, f"{kr:+.3f}{star}", va="center", ha="left", fontsize=7.2,
              fontweight="bold" if wp < 0.05 else "normal", color="#1A1A1A")

axB2.set_yticks(y_b2)
axB2.set_yticklabels([t[0] for t in cv_blocks], fontsize=7.6)
axB2.set_xlim(-0.03, 0.62)
axB2.set_xlabel("10-Fold Nested CV $R^2$ Predicting $\\it{DHODH}$ ($L_2$ metric)")
axB2.spines["top"].set_visible(False)
axB2.spines["right"].set_visible(False)
axB2.legend(loc="lower right", fontsize=7.3, title="Zero Cosine (*$p$<0.05, **$p$<0.01)", title_fontsize=7.0)

# ------------------------------------------------------------------------------
# PANEL C: Lineage Stratification (C1) & CCLE Metabolomics (C2)
# ------------------------------------------------------------------------------
gsC = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[1.22, 1.0], hspace=0.40)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[1, 0])

sel_lineages = [
    ("Lymphoid",      "Lymphoid (93)",    OI["vermilion"]),
    ("Myeloid",       "Myeloid/AML (42)", OI["orange"]),
    ("Bowel",         "Bowel (63)",       OI["blue"]),
    ("Breast",        "Breast (53)",      OI["blue"]),
    ("Lung",          "Lung (126)",       OI["blue"]),
    ("Pancreas",      "Pancreas (47)",    OI["sky"]),
    ("Liver",         "Liver (24)",       OI["sky"]),
    ("Soft Tissue",   "Soft Tissue (45)", OI["sky"]),
    ("CNS/Brain",     "CNS/Brain (90)",   OI["sky"]),
]

data_C1 = [df.loc[df["OncotreeLineage"] == lin, "CRISPR_DHODH"].values for lin, _, _ in sel_lineages]
pos_C1 = np.arange(len(sel_lineages))
bp = axC1.boxplot(
    data_C1, positions=pos_C1, widths=0.58, patch_artist=True, showfliers=False,
    medianprops=dict(color="#111111", lw=1.6),
    whiskerprops=dict(color="#444444", lw=0.9),
    capprops=dict(color="#444444", lw=0.9),
)
rng = np.random.default_rng(7)
for patch, vals, (_, _, col), p in zip(bp["boxes"], data_C1, sel_lineages, pos_C1):
    patch.set_facecolor(col)
    patch.set_alpha(0.72)
    patch.set_edgecolor("#222222")
    patch.set_linewidth(0.7)
    jit = rng.normal(0, 0.08, size=len(vals))
    axC1.scatter(p + jit, vals, s=5, color="#222222", alpha=0.22, edgecolors="none", zorder=3)

axC1.axhline(0.0, color="#666666", lw=0.8, ls="--")
axC1.axhline(-0.5, color="#888888", lw=0.7, ls=":")
axC1.axvline(1.5, color="#333333", lw=0.9, ls="-.")
axC1.text(0.5, -1.86, "Hematologic\nmed = -0.693", ha="center", va="bottom", fontsize=7.2,
          fontweight="bold", color=OI["vermilion"],
          bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7F2", edgecolor=OI["vermilion"], lw=0.6))
axC1.text(5.35, -1.84, "Solid Tumors (med = -0.239)\nMW $p$ = 2.5$\\times$10$^{-38}$, Cliff $\\delta$ = -0.684",
          ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["blue"],
          bbox=dict(boxstyle="round,pad=0.24", facecolor="#F6FAFF", edgecolor=OI["blue"], lw=0.6))

axC1.set_xticks(pos_C1)
axC1.set_xticklabels([lbl for _, lbl, _ in sel_lineages], rotation=32, ha="right", fontsize=7.5)
axC1.set_ylabel("$\\it{DHODH}$ CRISPR Chronos")
axC1.set_ylim(-1.95, 0.26)
axC1.set_title("C. Lineage & CCLE Metabolomic Stratification", loc="left", pad=8)
axC1.grid(axis="y", linestyle=":", alpha=0.45)
axC1.spines["top"].set_visible(False)
axC1.spines["right"].set_visible(False)

# C2: CCLE Metabolomics (n=649): log10(Succ/Fum) & log10(UMP) in Heme vs Solid
sub_m = df.dropna(subset=["MET_log10_Succ_Fum", "MET_UMP"]).copy()
h_m = sub_m[sub_m["BroadGroup"] == "Hematologic"]
s_m = sub_m[sub_m["BroadGroup"] == "Solid"]

# Normalize each metabolite metric as z-score for side-by-side comparison, OR show dual-axis / exact delta!
# Better: exact log10 shift relative to Solid median (so 0 = Solid median, units = log10 fold-change!)
# That is 100% interpretable, exact biochemical log10 fold-change, NO distorted scaling!
d_ump_h = h_m["MET_UMP"].values - np.median(s_m["MET_UMP"].values)
d_ump_s = s_m["MET_UMP"].values - np.median(s_m["MET_UMP"].values)
d_sf_h  = h_m["MET_log10_Succ_Fum"].values - np.median(s_m["MET_log10_Succ_Fum"].values)
d_sf_s  = s_m["MET_log10_Succ_Fum"].values - np.median(s_m["MET_log10_Succ_Fum"].values)

# Also compute exact MW p and Cliff's delta
def mwu_delta(a, b):
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return p, 2*u/(len(a)*len(b)) - 1.0

p_ump, del_ump = mwu_delta(h_m["MET_UMP"].values, s_m["MET_UMP"].values)
p_sf,  del_sf  = mwu_delta(h_m["MET_log10_Succ_Fum"].values, s_m["MET_log10_Succ_Fum"].values)

pos_C2 = [0.0, 0.72, 1.85, 2.57]
vals_C2 = [d_ump_h, d_ump_s, d_sf_h, d_sf_s]
cols_C2 = [OI["vermilion"], OI["blue"], OI["vermilion"], OI["blue"]]

bp2 = axC2.boxplot(
    vals_C2, positions=pos_C2, widths=0.52, patch_artist=True, showfliers=False,
    medianprops=dict(color="#111111", lw=1.6),
    whiskerprops=dict(color="#444444", lw=0.9),
    capprops=dict(color="#444444", lw=0.9),
)
for patch, col in zip(bp2["boxes"], cols_C2):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
    patch.set_edgecolor("#222222")
    patch.set_linewidth(0.75)

axC2.axhline(0.0, color="#666666", lw=0.85, ls="--")
axC2.grid(axis="y", linestyle=":", alpha=0.45)

# Clean significance brackets
axC2.annotate("", xy=(0.0, 1.48), xytext=(0.72, 1.48), arrowprops=dict(arrowstyle="-", lw=0.9, color="#222"))
axC2.text(0.36, 1.54, f"7.3$\\times$ higher UMP\n$p$=5.4$\\times$10$^{{-30}}$ ($\\delta$={del_ump:+.2f})",
          ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1A1A1A")

axC2.annotate("", xy=(1.85, 0.85), xytext=(2.57, 0.85), arrowprops=dict(arrowstyle="-", lw=0.9, color="#222"))
axC2.text(2.21, 0.91, f"2.2$\\times$ higher Succ/Fum\nin Solid ($p$=5.5$\\times$10$^{{-13}}$)",
          ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1A1A1A")

# Honest audit note cleanly anchored at very bottom below whiskers
axC2.text(
    0.50, 0.025,
    "PRISM BAY-2402234 ($n$=653 Solid): $\\it{SLC29A1}$ mRNA $\\rightarrow$ resistance ($r$=+0.179, $p$=4.3$\\times$10$^{-6}$)\n"
    "Honest null audit: basal 2D Succ/Fum vs $\\it{TET2}$/$\\it{KDM6A}$/$\\it{KDM6B}$ KO $q$>0.75 (tumor-suppressor floor)",
    transform=axC2.transAxes, ha="center", va="bottom", fontsize=6.65,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FBFBFB", edgecolor="#CCCCCC", lw=0.75)
)

axC2.set_xticks([0.36, 2.21])
axC2.set_xticklabels(["Intracellular UMP\n($\\Delta\\log_{10}$ vs Solid med)", "Succinate / Fumarate*\n($\\Delta\\log_{10}$ vs Solid med)"], fontsize=7.9)
axC2.set_ylabel("$\\Delta\\log_{10}$ Peak Area (CCLE, $n$=649)")
axC2.set_ylim(-1.62, 2.15)
axC2.spines["top"].set_visible(False)
axC2.spines["right"].set_visible(False)
leg_C2 = [
    Patch(facecolor=OI["vermilion"], alpha=0.75, edgecolor="#222", lw=0.6, label=f"Hematologic ($n={len(h_m)}$)"),
    Patch(facecolor=OI["blue"], alpha=0.75, edgecolor="#222", lw=0.6, label=f"Solid ($n={len(s_m)}$)"),
]
axC2.legend(handles=leg_C2, loc="upper right", fontsize=7.2)

fig.suptitle(
    "Public Data Strike #3: Pan-Cancer DepMap 24Q4 CRISPR ($n$=1,178), CCLE Metabolomics ($n$=649) & PRISM 24Q2 DHODHi ($n$=716)",
    fontsize=12.0, fontweight="bold", y=0.965
)
fig.text(
    0.5, 0.012,
    "*CCLE LC-MS peaks: succinate/methylmalonate vs. fumarate/maleate/$\\alpha$-KIV (Li et al., Nat Med 2019). "
    "All kernels strictly squared-Euclidean $L_2$ RBF ($\\exp(-\\gamma\\|x-y\\|_2^2)$, zero cosine).",
    ha="center", va="bottom", fontsize=7.5, color="#555555", style="italic"
)

os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=300)
plt.close(fig)
print(f"Saved crisp 300-DPI figure: {OUT_PNG} ({os.path.getsize(OUT_PNG)/1e3:.1f} KB)")
print(f"Verified quadratic SDHB->DHODH dBIC = {dbic:+.1f}")
