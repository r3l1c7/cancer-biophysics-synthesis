import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from lifelines import KaplanMeierFitter

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\pcawg"
FIG_OUT = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures\fig9_pcawg_zero_driver_genomes.png"

# Colorblind-safe Okabe-Ito palette
C_VERMILION = "#D55E00"   # 0 coding drivers
C_TEAL = "#009E73"        # Quiet genomes (0 drv, <10 SV, no WGD)
C_BLUE = "#0072B2"        # >=1 / >=3 coding drivers
C_SKY = "#56B4E9"         # 1-2 coding drivers
C_ORANGE = "#E69F00"      # Normal solid tissue
C_GRAY = "#666666"        # Naive unstratified / reference
C_DARK = "#222222"


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def main():
    setup_style()

    df = pd.read_csv(os.path.join(DATA_DIR, "pcawg_master_2583.csv"))
    hist_tab = pd.read_csv(os.path.join(DATA_DIR, "pcawg_histology_zero_driver_summary.csv"))
    with open(os.path.join(DATA_DIR, "pcawg_zero_driver_results.json"), "r") as f:
        res = json.load(f)

    fig = plt.figure(figsize=(19.8, 7.8), dpi=300)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.05, 1.05], wspace=0.38,
                              left=0.085, right=0.988, top=0.87, bottom=0.095)

    fig.suptitle(
        "PCAWG Whole-Genome Audit (N = 2,567 Malignant Human Genomes): Purity-Controlled Zero-Driver Lethal Cancers & CNMAT Euclidean L2 Convergence",
        fontsize=12.0, fontweight="bold", y=0.965, color=C_DARK
    )
    fig.text(
        0.54, 0.922,
        "Official UCSC Xena PCAWG Whitelist (16 Bone-Benign excluded)  |  Primary High-Purity Cohort: purity ≥ 0.40 (N = 2,153)  |  Sensitivity: purity ≥ 0.60 (N = 1,512)",
        ha="center", fontsize=9.0, color="#444444"
    )

    # =========================================================================
    # PANEL A: Prevalence of Purity-Controlled 0-Driver & Quiet Genomes
    # =========================================================================
    axA = fig.add_subplot(outer[0, 0])

    # Select top 15 malignant histologies with n_p40 >= 15 and n_0drv_p40 >= 1
    subA = hist_tab[(hist_tab["n_p40"] >= 15) & (hist_tab["n_0drv_p40"] >= 1)].copy()
    subA = subA.sort_values("frac_0drv_p40", ascending=False).head(15)
    subA = subA.iloc[::-1].reset_index(drop=True)  # bottom to top

    y = np.arange(len(subA))
    frac_0 = subA["frac_0drv_p40"].values * 100.0
    frac_q = subA["frac_quiet_p40"].values * 100.0
    frac_60 = subA["frac_0drv_p60"].values * 100.0

    # Bars
    axA.barh(y, frac_0, height=0.66, color=C_VERMILION, alpha=0.35,
             edgecolor=C_VERMILION, linewidth=1.0, label="0 coding drivers (purity ≥ 0.40)")
    axA.barh(y, frac_q, height=0.42, color=C_TEAL, alpha=0.90,
             edgecolor="#00664B", linewidth=0.7, label="Quiet WGS (0 drv, <10 SVs, no WGD)")
    axA.scatter(frac_60, y, marker="D", s=26, color=C_DARK, zorder=5,
                label="0 coding drivers (purity ≥ 0.60)")

    # Format y labels with honest SV footnotes
    ylabels = []
    for _, row in subA.iterrows():
        h = row["histology"]
        if h == "CNS-PiloAstro":
            ylabels.append("CNS-PiloAstro*")
        elif h == "Prost-AdenoCA":
            ylabels.append("Prost-AdenoCA**")
        else:
            ylabels.append(h)

    axA.set_yticks(y)
    axA.set_yticklabels(ylabels, fontsize=8.3)
    axA.set_xlabel("% of High-Purity Whitelisted WGS Tumors", fontweight="bold")
    axA.set_xlim(0, 114)
    axA.set_ylim(-0.7, len(subA) - 0.25)
    axA.grid(axis="x", linestyle=":", alpha=0.45, color="#AAAAAA")
    axA.set_axisbelow(True)

    # Right-side annotations: n/N + confirmed deaths
    for i, row in subA.iterrows():
        x_pos = max(row["frac_0drv_p40"] * 100.0,
                    row["frac_0drv_p60"] * 100.0 if pd.notna(row["frac_0drv_p60"]) else 0.0) + 2.2
        d0 = int(row["deaths_0drv_p40"])
        dq = int(row["deaths_quiet_p40"])
        txt = f"{int(row['n_0drv_p40'])}/{int(row['n_p40'])}"
        if d0 > 0:
            txt += f"  ({d0}†" + (f", {dq}q" if dq > 0 else "") + ")"
            col_txt = "#9E2A00"
            fw = "bold"
        else:
            col_txt = "#555555"
            fw = "normal"
        axA.text(x_pos, i, txt, va="center", ha="left", fontsize=7.6, color=col_txt, fontweight=fw)

    axA.set_title("A. Zero-Coding-Driver & Quiet WGS Prevalence", loc="left", pad=8)
    axA.legend(loc="lower right", bbox_to_anchor=(0.99, 0.23), fontsize=7.5)

    # Summary callout box in lower-right whitespace
    summary_txt = (
        "Pan-PCAWG Malignant Totals:\n"
        "• Purity ≥ 0.40: 366/2,153 (17.0%) 0-drv\n"
        "   40 deaths†  |  209 quiet (9.7%, 21 deaths)\n"
        "• Purity ≥ 0.60: 270/1,512 (17.9%) 0-drv\n"
        "   32 deaths†  |  169 quiet (11.2%, 17 deaths)\n"
        "*88.7% KIAA1549-BRAF SV; **76.1% ETS SV\n"
        "Red (X†, Yq) = confirmed 0-drv / quiet deaths"
    )
    axA.text(
        0.985, 0.015, summary_txt, transform=axA.transAxes,
        ha="right", va="bottom", fontsize=7.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8F9FA", edgecolor="#BBBBBB", linewidth=0.8)
    )

    # =========================================================================
    # PANEL B: Survival — Top: Stratified Cox Forest | Bottom: 2 Within-Hist KM
    # =========================================================================
    gsB = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1],
                                           height_ratios=[1.12, 1.0], hspace=0.42)
    axB1 = fig.add_subplot(gsB[0, 0])

    # Collect Cox models
    mods = res["survival"]["models"]
    forest_items = [
        ("Naive Pooled (Simpson's Trap!)\n≥3 vs 0 drivers (p ≥ 0.40)",
         mods["naive_unstratified_p40"]["terms"]["drv_ge3"], C_GRAY, "s", True),
        ("All Malignant Stratified + Adj\n0 vs ≥1 drivers (N=2,144, 698†)",
         mods["all_malignant_0vsPos_adj"]["terms"]["is_zero"], C_BLUE, "o", False),
        ("Primary Purity ≥ 0.40 Stratified + Adj\n0 vs ≥1 drivers (N=1,814, 600†)",
         mods["purity_ge_040_0vsPos_adj"]["terms"]["is_zero"], C_VERMILION, "o", False),
        ("Ultra-High Purity ≥ 0.60 Stratified + Adj\n0 vs ≥1 drivers (N=1,301, 436†)",
         mods["purity_ge_060_0vsPos_adj"]["terms"]["is_zero"], C_VERMILION, "D", False),
        ("Lethal Cancers Only (p ≥ 0.40) + Adj\n0 vs ≥1 drivers (N=721, 413†)",
         mods["lethal_p40_0vsPos_adj"]["terms"]["is_zero"], "#9E2A00", "o", False),
        ("Quiet WGS vs ≥1 drivers (p ≥ 0.40)\nStratified + Purity + Age (N=1,731)",
         mods["purity_ge_040_QuietVsPos_adj"]["terms"]["is_quiet"], C_TEAL, "^", False),
    ]

    axB1.axvspan(0.80, 1.25, color="#EFEFEF", alpha=0.75, zorder=0)
    axB1.axvline(1.0, color=C_DARK, linestyle="--", linewidth=1.1, zorder=1)

    yf = np.arange(len(forest_items))[::-1]
    for idx, (lbl, t, col, mk, is_naive) in enumerate(forest_items):
        yy = yf[idx]
        hr, lo, hi, pv = t["HR"], t["CI_low"], t["CI_high"], t["p"]
        axB1.errorbar(
            hr, yy, xerr=[[hr - lo], [hi - hr]], fmt=mk, color=col,
            ecolor=col, elinewidth=1.6, capsize=3.5, markersize=6.2,
            markerfacecolor="white" if is_naive else col, markeredgewidth=1.5, zorder=4
        )
        p_str = f"p={pv:.1e}" if pv < 0.001 else f"p={pv:.2f}"
        axB1.text(
            4.65, yy, f"HR={hr:.2f} [{lo:.2f}–{hi:.2f}]\n{p_str}",
            va="center", ha="left", fontsize=7.2,
            color=C_GRAY if is_naive else C_DARK,
            fontweight="bold" if idx == 2 else "normal"
        )

    axB1.axhline(len(forest_items) - 1.5, color="#BBBBBB", linestyle="-", linewidth=0.9)
    axB1.set_xscale("log")
    axB1.set_xlim(0.35, 4.4)
    axB1.set_xticks([0.5, 1.0, 2.0, 3.0])
    axB1.set_xticklabels(["0.5", "1.0", "2.0", "3.0"])
    axB1.set_yticks(yf)
    axB1.set_yticklabels([x[0] for x in forest_items], fontsize=7.3)
    axB1.set_xlabel("Mortality Hazard Ratio (log scale; adj. purity, age, WGD, SV)", fontsize=8.3, fontweight="bold")
    axB1.set_title("B. Histology-Stratified Mortality Hazard (HR ≈ 1)", loc="left", pad=8)
    axB1.grid(axis="x", linestyle=":", alpha=0.45)
    # Give extra right room via clip_on=False text; adjust xlim nicely? Better: set xlim to (0.35, 11.0) and tick up to 4!
    axB1.set_xlim(0.38, 12.8)
    axB1.set_xticks([0.5, 1.0, 2.0, 4.0])
    axB1.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])

    # Bottom half of Panel B: Two raw within-histology KM curves (CNS-Medullo & Kidney-RCC)
    gsB2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gsB[1, 0], wspace=0.30)
    hp_surv = df[(~df["is_benign"]) & (df["purity"] >= 0.40) & (df["valid_surv"])].copy()

    km_specs = [
        ("CNS-Medullo", "CNS-Medullo (p ≥ 0.40)", "LR p = 0.98 | HR = 0.97", 10.0),
        ("Kidney-RCC", "Kidney-RCC (p ≥ 0.40)", "LR p = 0.026 | HR = 2.59", 10.0),
    ]
    for j, (hname, title_s, stat_s, xmax) in enumerate(km_specs):
        axK = fig.add_subplot(gsB2[0, j])
        sub = hp_surv[hp_surv["histology_abbreviation"] == hname]
        s0 = sub[sub["zero_coding"]]
        sp = sub[~sub["zero_coding"]]

        km0 = KaplanMeierFitter()
        km0.fit(s0["OS_years"], s0["OS"], label=f"0 drv (n={len(s0)}, {int(s0['OS'].sum())}†)")
        km0.plot_survival_function(ax=axK, color=C_VERMILION, linewidth=2.0, ci_alpha=0.14)

        kmp = KaplanMeierFitter()
        kmp.fit(sp["OS_years"], sp["OS"], label=f"≥1 drv (n={len(sp)}, {int(sp['OS'].sum())}†)")
        kmp.plot_survival_function(ax=axK, color=C_BLUE, linewidth=2.0, ci_alpha=0.14)

        axK.set_title(title_s, fontsize=8.6, fontweight="bold", pad=4)
        axK.set_xlabel("Years from Diagnosis", fontsize=8.0)
        if j == 0:
            axK.set_ylabel("Overall Survival Prob.", fontsize=8.3, fontweight="bold")
        else:
            axK.set_ylabel("")
        axK.set_xlim(0, xmax)
        axK.set_ylim(0.0, 1.05)
        axK.grid(True, linestyle=":", alpha=0.45)
        axK.legend(loc="lower left", fontsize=7.0, handlelength=1.4)
        axK.text(
            0.97, 0.94, stat_s, transform=axK.transAxes, ha="right", va="top",
            fontsize=7.1, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.9)
        )

    # =========================================================================
    # PANEL C: Matched PCAWG RNA-seq CNMAT 4-Field Euclidean L2 Convergence
    # =========================================================================
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2],
                                           height_ratios=[1.15, 0.95], hspace=0.44)

    # C1 (Top): Same-Organ 42-Gene CNMAT Euclidean L2 Distance to Normal Solid Tissue
    axC1 = fig.add_subplot(gsC[0, 0])
    same_org = res["rnaseq_cnmat"]["same_organ_normal_vs_tumor_L2"]
    org_labels = [r["histology"] for r in same_org]
    x = np.arange(len(org_labels))
    w = 0.25

    v_norm = [r["sample_L2_norm_LOO"] for r in same_org]
    v_0drv = [r["sample_L2_0drv_to_norm"] for r in same_org]
    v_pos = [r["sample_L2_pos_to_norm"] for r in same_org]

    axC1.bar(x - w, v_norm, width=w, color=C_ORANGE, edgecolor="#9A6800", linewidth=0.8,
             label="Same-Organ Normal (LOO)")
    axC1.bar(x, v_0drv, width=w, color=C_VERMILION, edgecolor="#8C3D00", linewidth=0.8,
             label="0-Driver Tumor (p ≥ 0.40)")
    axC1.bar(x + w, v_pos, width=w, color=C_BLUE, edgecolor="#004C78", linewidth=0.8,
             label="≥1-Driver Tumor (p ≥ 0.40)")

    # Annotate exact p-values (0-drv vs Normal, and 0-drv vs >=1-drv) cleanly above bars
    for i, r in enumerate(same_org):
        top_y = max(r["sample_L2_0drv_to_norm"], r["sample_L2_pos_to_norm"])
        p_n = r["mw_0drv_vs_norm_p"]
        p_t = r["mw_0drv_vs_pos_p"]
        p_n_s = f"p={p_n:.1e}" if p_n < 0.001 else f"p={p_n:.3f}"
        p_t_s = "ns" if p_t >= 0.05 else f"p={p_t:.3f}"
        axC1.text(
            i, top_y + 0.25,
            f"0 vs N: {p_n_s}\n0 vs ≥1: {p_t_s}",
            ha="center", va="bottom", fontsize=6.7, color=C_DARK
        )

    axC1.set_xticks(x)
    axC1.set_xticklabels(
        [f"{r['histology']}\n(N={r['n_norm']}|0:{r['n_0drv']}|+:{r['n_pos']})" for r in same_org],
        fontsize=7.3
    )
    axC1.set_ylabel("Euclidean L2 Dist. to\nSame-Organ Normal", fontsize=8.3, fontweight="bold")
    axC1.set_ylim(0, 10.3)
    axC1.grid(axis="y", linestyle=":", alpha=0.45)
    axC1.set_axisbelow(True)
    axC1.legend(loc="upper right", fontsize=7.0, ncol=1)
    axC1.set_title("C. Matched RNA-seq: 42-Gene CNMAT Euclidean L2 Manifold", loc="left", pad=8)

    # C2 (Bottom): Within-Histology + Purity Adjusted CNMAT 4-Field Module Shifts (N = 1,047)
    axC2 = fig.add_subplot(gsC[1, 0])
    mod_ols = res["rnaseq_cnmat"]["module_ols"]
    mod_order = [
        ("ECM_Stiffening", "ECM / Mechano\n(12 genes)"),
        ("Bioelectric_Ion", "Bioelectric / Ion\n(8 genes)"),
        ("Chromatin_PRC2_EMT", "Chromatin / PRC2 / EMT\n(12 genes)"),
        ("Hypoxia_Redox_Org", "Hypoxia / Redox / Org.\n(10 genes)"),
    ]
    ym = np.arange(len(mod_order))[::-1]
    axC2.axvline(0.0, color=C_DARK, linestyle="--", linewidth=1.1, zorder=1)
    axC2.axvspan(-0.10, 0.10, color="#EFEFEF", alpha=0.75, zorder=0)

    for idx, (mkey, mlbl) in enumerate(mod_order):
        yy = ym[idx]
        r = mod_ols[mkey]
        beta = r["p40_z_beta_0vsPos"]
        ci = 1.96 * r["p40_z_se"]
        pv = r["p40_z_p"]
        col = C_VERMILION if pv < 0.05 else C_BLUE
        axC2.errorbar(
            beta, yy, xerr=ci, fmt="o", color=col, ecolor=col,
            elinewidth=1.8, capsize=3.5, markersize=6.5, zorder=4
        )
        axC2.text(
            0.165, yy, f"β={beta:+.3f} (p={pv:.3f})",
            va="center", ha="left", fontsize=7.6, color=C_DARK,
            fontweight="bold" if pv < 0.05 else "normal"
        )

    axC2.set_yticks(ym)
    axC2.set_yticklabels([x[1] for x in mod_order], fontsize=7.8)
    axC2.set_xlim(-0.22, 0.44)
    axC2.set_ylim(-1.65, 3.55)
    axC2.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    axC2.set_xlabel("Within-Histology + Purity OLS Shift β (0-Driver minus ≥1-Driver, z-units)",
                    fontsize=7.9, fontweight="bold")
    axC2.grid(axis="x", linestyle=":", alpha=0.45)

    # Clean manifold equivalence callout banner cleanly below y=0 row (zero overlap!)
    conv_txt = (
        "9 Shared Histologies (N = 471, p ≥ 0.40):  Centroid L2 shift = 1.49 (perm p = 0.30)\n"
        "LOO L2 to ≥1-drv: 4.24 vs 4.34 (MW p = 0.51)  |  Mean RBF kernel ratio = 1.012 (0 cosine)"
    )
    axC2.text(
        0.50, 0.04, conv_txt, transform=axC2.transAxes,
        ha="center", va="bottom", fontsize=6.75, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#BBBBBB", linewidth=0.8)
    )

    plt.savefig(FIG_OUT, dpi=300)
    plt.close(fig)
    print(f"Saved crisp 300-DPI figure to {FIG_OUT}")


if __name__ == "__main__":
    main()
