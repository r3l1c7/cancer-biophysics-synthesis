"""
Generate 300-DPI publication-grade Figure 10:
Normal-Organ Somatic Mosaicism Bayesian Collapse
Strict Okabe-Ito colorblind-safe palette, ZERO cosine similarity, ZERO overlapping text.
"""

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis"
MOSAIC = os.path.join(BASE, "data_strike", "mosaicism")
OUT_FIG = os.path.join(BASE, "figures", "fig10_normal_organ_mosaicism_bayes.png")

# Load verified empirical results
res = json.load(open(os.path.join(MOSAIC, "mosaicism_bayes_results.json")))
df_e = pd.read_csv(os.path.join(MOSAIC, "esophagus_bayes_table.csv")).set_index("gene")
df_b = pd.read_csv(os.path.join(MOSAIC, "bladder_bayes_table.csv")).set_index("gene")
df_edon = pd.read_csv(os.path.join(MOSAIC, "esophagus_donor_ages.csv"))

# Okabe-Ito palette
C_VERM = "#D55E00"   # Vermilion (Esophagus / Cancer-enriched)
C_BLUE = "#0072B2"   # Deep Blue (Bladder)
C_TEAL = "#009E73"   # Bluish Green (Normal-dominant / Protective Class A)
C_ORNG = "#E69F00"   # Orange (Intermediate / Low-LR)
C_DARK = "#222222"
C_GRAY = "#666666"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.3,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
})

fig = plt.figure(figsize=(19.2, 7.2), dpi=300, facecolor="white")
gs = gridspec.GridSpec(
    2, 3,
    width_ratios=[1.14, 1.22, 1.04],
    height_ratios=[1.25, 0.95],
    wspace=0.33,
    hspace=0.45,
    left=0.055, right=0.985, top=0.875, bottom=0.135,
)

axA = fig.add_subplot(gs[:, 0])
axB = fig.add_subplot(gs[:, 1])
axC1 = fig.add_subplot(gs[0, 2])
axC2 = fig.add_subplot(gs[1, 2])

fig.suptitle(
    "Anti-Einstellung Hit #3: Normal-Organ Somatic Mosaicism & the Bayesian Collapse of Classical Driver Sufficiency",
    fontsize=13.2, fontweight="bold", y=0.962, color=C_DARK
)
fig.text(
    0.5, 0.918,
    "Real raw Sanger human normal tissue cohorts (Martincorena 2018 Esophagus, n=9 donors / 844 biopsies; Lawson 2020 Bladder, n=20 / 1,637 biopsies) vs. matched TCGA PanCancer carcinomas (ESCC n=95; BLCA n=410)",
    ha="center", fontsize=9.1, color="#444444"
)

# =============================================================================
# PANEL A: Normal Aged Organ vs. Matched Carcinoma Prevalence (sqrt-scale axes)
# =============================================================================
def fwd(x):
    return np.sqrt(np.clip(x, 0.0, None))

def inv(x):
    return np.square(np.clip(x, 0.0, None))

axA.set_xscale("function", functions=(fwd, inv))
axA.set_yscale("function", functions=(fwd, inv))

grid_xy = np.linspace(0, 1.0, 400)
axA.fill_between(grid_xy, 0, grid_xy, color=C_TEAL, alpha=0.09, zorder=0)
axA.plot([0, 1.0], [0, 1.0], linestyle="--", color=C_GRAY, linewidth=1.2, zorder=1, label="Identity (y = x, LR = 1)")

# Esophagus (aged >=44y, 2x diploid cell fraction) vs TCGA ESCC
esoph_plot_genes = [
    "NOTCH1", "TP53", "FAT1", "NOTCH2", "NOTCH3", "ARID1A",
    "PIK3CA", "CREBBP", "KMT2D", "KMT2C", "NFE2L2", "CUL3", "AJUBA", "RB1"
]
xe = [df_e.loc[g, "p_norm_aged_2x"] for g in esoph_plot_genes]
ye = [df_e.loc[g, "p_escc"] for g in esoph_plot_genes]
axA.scatter(
    xe, ye, s=56, color=C_VERM, edgecolor="white", linewidth=0.8,
    marker="o", zorder=4, label="Normal Esophagus (cells, ≥44y) vs. TCGA ESCC (n=95)"
)
# Conservative 1x biallelic lower bound bar for NOTCH1
n1_x1 = df_e.loc["NOTCH1", "p_norm_aged_1x"]
n1_x2 = df_e.loc["NOTCH1", "p_norm_aged_2x"]
n1_y = df_e.loc["NOTCH1", "p_escc"]
axA.plot([n1_x1, n1_x2], [n1_y, n1_y], color=C_VERM, linewidth=1.9, linestyle="-", zorder=3)
axA.scatter([n1_x1], [n1_y], s=44, facecolors="white", edgecolors=C_VERM, linewidth=1.5, marker="o", zorder=4)

# Bladder (clean 17-donor normal biopsies, n=1,344) vs TCGA BLCA (n=410)
bld_plot_genes = [
    "RBM10", "NOTCH2", "KMT2D", "KDM6A", "ARID1A", "STAG2", "EP300",
    "CDKN1A", "FOXQ1", "RHOA", "TP53", "PIK3CA", "RB1", "FGFR3", "ERBB2", "RHOB"
]
xb = [df_b.loc[g, "biop_freq_clean17"] for g in bld_plot_genes]
yb = [df_b.loc[g, "tcga_blca_freq"] for g in bld_plot_genes]
axA.scatter(
    xb, yb, s=56, color=C_BLUE, edgecolor="white", linewidth=0.8,
    marker="D", zorder=4, label="Normal Bladder (biopsies) vs. TCGA BLCA (n=410)"
)

# Zero-overlap curated annotations (exact data coords -> clean point offsets)
ann_esoph = [
    ("NOTCH1", (-18, 28),  "center", "NOTCH1 (Esoph)\n70.8% norm (1×: 35.4%)\nvs. 13.7% ESCC", True),
    ("TP53",   (-12, -3),  "right",  "TP53 (Esoph)\n13.9% vs. 92.6%", True),
    ("NFE2L2", (36, 10),   "left",   "NFE2L2 (E)", False),
    ("KMT2D",  (30, -3),   "left",   "KMT2D (E)", False),
    ("NOTCH3", (22, -4),   "left",   "NOTCH3 (E)", False),
]
for g, (dx, dy), ha, txt, bold in ann_esoph:
    x0, y0 = df_e.loc[g, "p_norm_aged_2x"], df_e.loc[g, "p_escc"]
    axA.annotate(
        txt, (x0, y0), xytext=(dx, dy), textcoords="offset points",
        fontsize=7.6, fontweight="bold" if bold else "normal",
        color="#8F3800", ha=ha, va="center",
        arrowprops=dict(arrowstyle="-", color="#B85A1A", lw=0.7, shrinkA=0, shrinkB=4),
        zorder=6,
    )

ann_bld = [
    ("TP53",   (12, 4),    "left",   "TP53 (Blad)\n0.4% vs. 49.3%", True),
    ("KMT2D",  (12, 10),   "left",   "KMT2D (Blad)\n15.1% vs. 28.5%", True),
    ("KDM6A",  (12, -13),  "left",   "KDM6A (Blad)\n14.9% vs. 25.9%", True),
    ("ARID1A", (-10, 24),  "right",  "ARID1A (B)", False),
    ("PIK3CA", (18, 22),   "left",   "PIK3CA (B)", False),
    ("FGFR3",  (4, 92),    "left",   "FGFR3 (Blad)\n0.0% vs. 14.4%", True),
    ("RBM10",  (28, -11),  "left",   "RBM10 (Blad)\n4.6% vs. 3.9%", True),
    ("NOTCH2", (22, -25),  "left",   "NOTCH2 (Blad) 3.3% vs. 2.9%", False),
]
for g, (dx, dy), ha, txt, bold in ann_bld:
    x0, y0 = df_b.loc[g, "biop_freq_clean17"], df_b.loc[g, "tcga_blca_freq"]
    axA.annotate(
        txt, (x0, y0), xytext=(dx, dy), textcoords="offset points",
        fontsize=7.5, fontweight="bold" if bold else "normal",
        color="#004C7A", ha=ha, va="center",
        arrowprops=dict(arrowstyle="-", color="#3A7CA5", lw=0.7, shrinkA=0, shrinkB=4),
        zorder=6,
    )

ticks_pct = [0.0, 0.01, 0.05, 0.15, 0.30, 0.50, 0.75, 1.0]
axA.set_xticks(ticks_pct)
axA.set_yticks(ticks_pct)
axA.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v*100))}%"))
axA.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v*100))}%"))
axA.set_xlim(-0.002, 1.04)
axA.set_ylim(-0.002, 1.04)
axA.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)

# Clean placement of CLASS A badge (bottom right below diagonal)
axA.text(
    0.58, 0.018,
    "CLASS A ZONE (y < x, LR < 1)\nMore prevalent in NORMAL organ\nthan in matched carcinoma",
    fontsize=7.6, fontweight="bold", color="#00664B", ha="center", va="bottom",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=C_TEAL, alpha=0.95, lw=0.9)
)

# Legend in upper-right empty space (above diagonal, right of TP53)
axA.legend(
    loc="upper right", bbox_to_anchor=(0.99, 0.99),
    frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2
)

# Euclidean L2 distance callout box cleanly below legend in upper-right empty space
l2_e = res["esophagus"]["euclidean_l2_16drivers"]
l2_b = res["bladder"]["euclidean_l2_23drivers"]
axA.text(
    0.99, 0.805,
    f"Euclidean L₂ Spectrum Distance\n"
    f"• Esoph vs ESCC: ‖Δp‖₂ = {l2_e['l2_dist_2x']:.3f}\n"
    f"  ({100*l2_e['notch1_sq_l2_share_2x']:.1f}% of L₂² from NOTCH1 below y=x)\n"
    f"• Blad vs BLCA: ‖Δp‖₂ = {l2_b['l2_biop_vs_tcga']:.3f}\n"
    f"  (TCGA vs PCAWG baseline: {l2_b['l2_tcga_vs_pcawg_baseline']:.3f})",
    transform=axA.transAxes, fontsize=7.2, ha="right", va="top", color=C_DARK,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.95, lw=0.8)
)

axA.set_xlabel("Normal Aged Organ Prevalence (√-scale)\n[Esophagus: cell fraction; Bladder: microbiopsy freq.]", labelpad=6)
axA.set_ylabel("Matched Human Carcinoma Prevalence (√-scale)\n[TCGA ESCC n=95; TCGA BLCA n=410]", labelpad=6)
axA.set_title("A. Canonical Driver Prevalence: Normal Organ vs. Carcinoma", pad=9)

# =============================================================================
# PANEL B: Empirical Bayes log2(LR) Forest Plot with 95% Katz CIs
# =============================================================================
n_blca = res["bladder"]["tcga_blca_n"]
n_clean = res["bladder"]["n_biopsies_clean17"]

def exact_ci(kc, nc, kn, nn):
    kca = kc + 0.5 if (kc == 0 or kn == 0) else kc
    kna = kn + 0.5 if (kc == 0 or kn == 0) else kn
    nca = nc + 1.0 if (kc == 0 or kn == 0) else nc
    nna = nn + 1.0 if (kc == 0 or kn == 0) else nn
    lr = (kca / nca) / (kna / nna)
    se = math.sqrt(1/kca - 1/nca + 1/kna - 1/nna)
    z = 1.959964
    return lr, math.exp(math.log(lr) - z*se), math.exp(math.log(lr) + z*se)

forest_specs = [
    ("NOTCH1 [Esoph]", "E", "NOTCH1", "1× LR=0.39", df_e.loc["NOTCH1", "lr_1x"]),
    ("RBM10 [Blad]",   "B", "RBM10",  "w_non 12.4× norm", None),
    ("NOTCH2 [Blad]",  "B", "NOTCH2", "w_non=31.9 norm", None),
    ("FAT1 [Esoph]",   "E", "FAT1",   "p=0.78 (null)", None),
    ("NOTCH2 [Esoph]", "E", "NOTCH2", "p=0.52 (null)", None),
    ("RHOA [Blad]",    "B", "RHOA",   "w_mis 3.6× norm", None),
    ("KDM6A [Blad]",   "B", "KDM6A",  "w_non 7.0× norm", None),
    ("KMT2D [Blad]",   "B", "KMT2D",  "w_non 5.6× norm", None),
    ("FOXQ1 [Blad]",   "B", "FOXQ1",  "w_non 3.8× norm", None),
    ("ARID1A [Blad]",  "B", "ARID1A", "w_non 2.9× norm", None),
    ("TP53 [Esoph]",   "E", "TP53",   "13.9% norm cells", df_e.loc["TP53", "lr_1x"]),
    ("PIK3CA [Esoph]", "E", "PIK3CA", "504 clones/organ", None),
    ("KMT2D [Esoph]",  "E", "KMT2D",  "1,177 clones/org", None),
    ("PIK3CA [Blad]",  "B", "PIK3CA", "0.4% vs 22.0%", None),
    ("TP53 [Blad]",    "B", "TP53",   "0.4% vs 49.3%", None),
    ("NFE2L2 [Esoph]", "E", "NFE2L2", "273 clones/organ", None),
    ("FGFR3 [Blad]",   "B", "FGFR3",  "0/1,344 norm*", None),
]

cleaned_forest = []
for lbl, org, g, note, alt1x in forest_specs:
    if org == "E":
        lr, lo, hi = df_e.loc[g, "lr_2x"], df_e.loc[g, "lr_2x_ci_lo"], df_e.loc[g, "lr_2x_ci_hi"]
    else:
        lr, lo, hi = exact_ci(int(df_b.loc[g, "tcga_blca_n"]), n_blca, int(df_b.loc[g, "biops_clean"]), n_clean)
    cleaned_forest.append((lbl, org, lr, lo, hi, note, alt1x))

cleaned_forest.sort(key=lambda r: math.log2(r[2]))

y_pos = np.arange(len(cleaned_forest))
axB.axvspan(-3.8, 0.0, color=C_TEAL, alpha=0.10, zorder=0)
axB.axvspan(0.0, 1.0, color=C_ORNG, alpha=0.06, zorder=0)
axB.axvline(0.0, color=C_DARK, linestyle="--", linewidth=1.2, zorder=1)

for idx, (lbl, org, lr, lo, hi, note, alt1x) in enumerate(cleaned_forest):
    l2 = math.log2(lr)
    l2_lo = max(-3.6, math.log2(lo))
    l2_hi = min(11.3, math.log2(hi))
    if lr <= 1.05:
        col = C_TEAL
    elif lr <= 2.2:
        col = C_ORNG
    else:
        col = C_VERM if org == "E" else C_BLUE
    mk = "o" if org == "E" else "D"

    axB.plot([l2_lo, l2_hi], [idx, idx], color=col, linewidth=1.7, zorder=2)
    axB.scatter([l2], [idx], s=48, color=col, edgecolor="white", linewidth=0.7, marker=mk, zorder=3)
    if alt1x is not None:
        axB.scatter([math.log2(alt1x)], [idx], s=34, facecolors="white", edgecolors=col, linewidth=1.3, marker=mk, zorder=4)

    lr_str = f"{lr:.2f}" if lr < 10 else f"{lr:.0f}"
    axB.text(11.6, idx, f"LR={lr_str:>4s}  ({note})", va="center", ha="left", fontsize=7.3, color="#333333")

axB.set_yticks(y_pos)
axB.set_yticklabels([r[0] for r in cleaned_forest], fontsize=8.1, fontweight="bold")
axB.set_xlim(-3.7, 17.8)
axB.set_ylim(-0.85, len(cleaned_forest) - 0.15)
axB.set_xticks([-3, -2, -1, 0, 2, 4, 6, 8, 10])
axB.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.55)

# Cleanly placed badges in 100% open space
axB.text(
    -1.85, 11.8,
    "Class A Zone\nNormal > Cancer\n(LR < 1)",
    fontsize=7.6, fontweight="bold", color="#00664B", ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_TEAL, alpha=0.94, lw=0.8)
)
axB.text(
    5.6, 0.75,
    "Class B: Cancer-Enriched\n(LR > 2, yet per-clone PPV < 10⁻⁵)",
    fontsize=7.6, fontweight="bold", color="#8F3800", ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D55E00", alpha=0.94, lw=0.8)
)

axB.set_xlabel("Empirical Bayes Log₂ Likelihood Ratio:  log₂[P(mut|Cancer) / P(mut|Normal)]\n(Filled: primary + 95% CI; Hollow: conservative 1× biallelic bound)", labelpad=6)
axB.set_title("B. Empirical Bayes Likelihood Ratio Ranking (Class A vs. Class B)", pad=9)

# =============================================================================
# PANEL C1 (Top Right): Age-Dependent Accumulation in Healthy Human Esophagus
# =============================================================================
ages = df_edon["age_mid"].values
n1_2x = df_edon["notch1_frac_2x"].values * 100.0
n1_1x = df_edon["notch1_frac_1x"].values * 100.0
tp_2x = df_edon["tp53_frac_2x"].values * 100.0

axC1.fill_between(ages, n1_1x, n1_2x, color=C_TEAL, alpha=0.18, label="NOTCH1 (1× biallelic to 2× diploid)")
axC1.plot(ages, n1_2x, "-o", color=C_TEAL, linewidth=2.0, markersize=5.5, markeredgecolor="white", markeredgewidth=0.7,
          label="NOTCH1 diploid % (r=0.80, p=0.009)")
axC1.plot(ages, tp_2x, "-s", color=C_VERM, linewidth=1.9, markersize=5.2, markeredgecolor="white", markeredgewidth=0.7,
          label="TP53 diploid % (ρ=0.82, p=0.007)")

escc_n1 = df_e.loc["NOTCH1", "p_escc"] * 100.0
axC1.axhline(escc_n1, color=C_DARK, linestyle="--", linewidth=1.15, zorder=1)
axC1.text(19.2, escc_n1 + 2.8, f"ESCC NOTCH1 = {escc_n1:.1f}%", fontsize=7.5, fontweight="bold", color=C_DARK, va="bottom", ha="left")

axC1.set_xlim(18, 78)
axC1.set_ylim(-3, 134)
axC1.set_yticks([0, 20, 40, 60, 80, 100])
axC1.set_xlabel("Healthy Cancer-Free Donor Age (years, n=9 donors)", fontsize=8.8)
axC1.set_ylabel("Normal Esophageal\nCells Mutated (%)", fontsize=8.8)
axC1.set_title("C. Age Scaling in Normal Human Esophagus (Martincorena 2018)", pad=7, fontsize=9.8)
axC1.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
axC1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.1, borderpad=0.35, labelspacing=0.28)

# =============================================================================
# PANEL C2 (Bottom Right): Per-Clone Positive Predictive Value (PPV) Collapse
# =============================================================================
ppv_genes = ["NOTCH1", "NOTCH2", "FAT1", "KMT2D", "TP53", "PIK3CA", "NFE2L2"]
ppv_vals = [df_e.loc[g, "ppv_clone_upper"] for g in ppv_genes]
clones_org = [df_e.loc[g, "clones_per_organ_aged"] for g in ppv_genes]
log_ppv = [math.log10(v) for v in ppv_vals]
bar_cols = [C_TEAL if g in ("NOTCH1", "NOTCH2", "FAT1") else (C_VERM if g in ("TP53", "NFE2L2") else C_ORNG) for g in ppv_genes]

x_p = np.arange(len(ppv_genes))
base_log = -8.5
heights = [lp - base_log for lp in log_ppv]
axC2.bar(x_p, heights, bottom=base_log, color=bar_cols, edgecolor="white", linewidth=0.8, width=0.62, alpha=0.92)

axC2.axhline(-3.0, color=C_GRAY, linestyle=":", linewidth=1.0)
axC2.text(len(ppv_genes) - 0.52, -2.85, "0.1% (10⁻³)", fontsize=7.3, color=C_GRAY, ha="right", va="bottom")

for i, (lp, cl) in enumerate(zip(log_ppv, clones_org)):
    cl_lbl = f"{cl/1000:.1f}k" if cl >= 1000 else f"{int(round(cl))}"
    axC2.text(i, lp + 0.14, f"$10^{{{lp:.1f}}}$\n({cl_lbl})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)

axC2.set_xticks(x_p)
axC2.set_xticklabels(ppv_genes, fontsize=8.0, fontweight="bold")
axC2.set_ylim(-8.5, -2.1)
axC2.set_yticks([-8, -7, -6, -5, -4, -3])
axC2.set_yticklabels(["$10^{-8}$", "$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$"])
axC2.set_ylabel("Max Per-Clone PPV\nP(ESCC | Mutated Clone)", fontsize=8.6)
axC2.set_xlabel("Driver Gene  (Annotated: Clones per Aged Healthy Esophagus)", fontsize=8.5, labelpad=5)
axC2.set_title("D. Per-Clone PPV Collapse (>99.999% Never Transform)", pad=7, fontsize=9.8)
axC2.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.55)

fig.text(
    0.055, 0.015,
    "*FGFR3 has 0/1,637 mutated normal bladder biopsies (+0.5 continuity correction for CI). Per-clone PPV upper bound assumes SEER lifetime esophageal cancer risk 0.5% and 120 cm² adult esophageal mucosa.",
    fontsize=7.6, color="#555555", style="italic"
)

os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
fig.savefig(OUT_FIG, dpi=300)
plt.close(fig)
print("Saved polished 300-DPI figure:", OUT_FIG, f"({os.path.getsize(OUT_FIG):,} bytes)")
