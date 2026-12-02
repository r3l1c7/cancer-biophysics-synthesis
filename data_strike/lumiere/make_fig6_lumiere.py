r"""
Generate Publication-Grade Figure 6 (300 DPI, Okabe-Ito Palette):
Empirical Clinical Volume Conservation Audit on LUMIERE (91 GBM Patients, 599 MRI Scans)
Saved to:
  C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures\fig6_empirical_lumiere_conservation.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from analyze_lumiere_gbm import load_and_clean, BASE_DIR

OUT_FIG = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures\fig6_empirical_lumiere_conservation.png"
os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)

# Okabe-Ito colorblind-safe palette (matching generate_figures.py)
OI = dict(
    black="#1A1A1A",
    orange="#E69F00",
    sky="#56B4E9",
    green="#009E73",
    blue="#0072B2",
    vermilion="#D55E00",
    purple="#CC79A7",
    gray="#606060",
    lgray="#E6E6E6",
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 1.1,
    "axes.edgecolor": "#222222",
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 7.8,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})


def style_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC", alpha=0.85, zorder=0)


def main():
    df_hdg = pd.read_csv(os.path.join(BASE_DIR, "lumiere_intervals_hdg.csv"))
    demo, rano, hdg_scans, dbt_scans, _ = load_and_clean()

    ns_hdg = df_hdg[(df_hdg["dw"] > 0) & (~df_hdg["is_surgical"])].copy()
    tot_all = ns_hdg[(ns_hdg["V_tot_t"] >= 0.5) & (ns_hdg["dV_tot"] >= 1.0)].copy()
    tot_pd  = tot_all[tot_all["is_rano_pd"]].copy()
    cet_all = ns_hdg[(ns_hdg["V_CET_t"] >= 0.5) & (ns_hdg["dV_CET"] >= 1.0)].copy()
    cet_pd  = cet_all[cet_all["is_rano_pd"]].copy()

    fig = plt.figure(figsize=(17.2, 6.7))
    gs = GridSpec(1, 3, width_ratios=[1.16, 1.02, 1.12], wspace=0.28,
                  left=0.088, right=0.985, top=0.80, bottom=0.11, figure=fig)

    # Global suptitle safely above all panel titles and A/B/C labels
    fig.suptitle(
        "Empirical Clinical Volume Conservation Audit on LUMIERE (Suter et al., Sci Data 2022 — 91 GBM Patients, 599 MRI Scans, 396 Non-Surgical Intervals)",
        fontsize=11.6, fontweight="bold", y=0.968, color=OI["black"]
    )

    # ==========================================================================
    # PANEL A: Empirical Distribution of Gronwall Mitotic Index Omega_tot(60h)
    # ==========================================================================
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA)

    # Shaded regions: forbidden zone (Om60 > 1) and Hoshino-exceeding zone (0.30 < Om60 <= 1)
    axA.axvspan(1.0, 4.2, color="#FDE8E8", alpha=0.88, zorder=0)
    axA.axvspan(0.30, 1.0, color="#FFF5E0", alpha=0.58, zorder=0)

    cohorts = [
        ("Total Lesion\nAll NS (n=223)",     tot_all["Om60_tot"].values, OI["blue"],      "o", 3.0),
        ("Total Lesion\nRANO-PD (n=146)",    tot_pd["Om60_tot"].values,  OI["sky"],       "s", 2.0),
        ("Contrast-Enh.\nAll NS (n=71)",     cet_all["Om60_CET"].values, OI["vermilion"], "o", 1.0),
        ("Contrast-Enh.\nRANO-PD (n=55)",    cet_pd["Om60_CET"].values,  OI["orange"],    "s", 0.0),
    ]

    rng = np.random.default_rng(42)
    for lbl, vals, col, mkr, y0 in cohorts:
        vals = vals[np.isfinite(vals) & (vals > 0)]
        yj = y0 + rng.uniform(-0.23, 0.23, size=len(vals))
        axA.scatter(vals, yj, s=16, color=col, alpha=0.58, edgecolors="white",
                    linewidths=0.3, marker=mkr, zorder=3)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        axA.plot([q25, q75], [y0, y0], color=OI["black"], lw=2.6, zorder=5)
        axA.scatter([med], [y0], s=48, color="white", edgecolors=OI["black"],
                    linewidths=1.6, zorder=6)

    # Vertical Conservation Law III ceiling lines
    axA.axvline(1.0, color="#B22222", lw=2.0, ls="-", zorder=4)
    axA.axvline(0.50, color=OI["purple"], lw=1.4, ls="--", zorder=4)
    axA.axvline(0.30, color=OI["orange"], lw=1.6, ls="-.", zorder=4)
    axA.axvline(0.06, color=OI["green"], lw=1.3, ls=":", zorder=4)

    # Ceiling labels cleanly placed in open header band ABOVE top row (y=3.55..4.15)
    axA.text(1.08, 4.10, "Hard floor\n" + r"$T_{\mathrm{pot}}=60$ h" + "\n0/223 Tot\n0/71 CET",
             fontsize=7.3, fontweight="bold", color="#990000", va="top", ha="left")
    axA.text(0.285, 4.10, "Hoshino GBM\n" + r"$T_{\mathrm{pot}}=200$ h" + "\n0% Tot, 2.8% CET",
             fontsize=6.6, fontweight="bold", color="#9A6200", va="top", ha="right")
    axA.text(0.056, 4.10, r"GBM $\phi=0.80$" + "\n15% Tot, 48% CET",
             fontsize=7.0, color="#006B4E", va="top", ha="right")
    axA.text(0.47, -0.58, r"$\phi=0.50, 60$ h (1.4% CET)",
             fontsize=6.9, color="#7A2E5C", va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=7)

    # Reference marker: Khalatbari 7-day 44x claim in forbidden zone
    axA.scatter([1.95], [1.25], s=85, marker="D", color="#990000", edgecolors="white",
                linewidths=1.0, zorder=7)
    axA.annotate("Khalatbari\n7-d claim\n" + r"($\Omega_{60}=1.95$)",
                 xy=(1.95, 1.32), xytext=(2.05, 2.25),
                 fontsize=7.5, fontweight="bold", color="#880000", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#880000", lw=1.0, shrinkA=2, shrinkB=4))

    # Annotate the 2 CET intervals > Hoshino 200h ceiling with clean white pills
    axA.annotate("Pt-037 (2w,\n<3m pseudoprog.)",
                 xy=(0.447, 1.04), xytext=(0.145, 1.63),
                 fontsize=7.0, color=OI["vermilion"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.6, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9), zorder=8)
    axA.annotate("Pt-042 (1w)\n" + r"$\Omega_{200}=2.44$",
                 xy=(0.732, 0.94), xytext=(0.50, 0.25),
                 fontsize=7.1, color=OI["vermilion"], fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.7, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9), zorder=8)

    axA.set_xscale("log")
    axA.set_xlim(1.8e-3, 4.1)
    axA.set_ylim(-0.66, 4.22)
    axA.set_yticks([3.0, 2.0, 1.0, 0.0])
    axA.set_yticklabels([c[0] for c in cohorts], fontsize=8.3)
    axA.set_xlabel(r"Grönwall Mitotic Index  $\Omega_{\mathrm{tot}}(T_{\mathrm{pot}}=60\ \mathrm{h}) = N_D T_{\mathrm{pot}} / \Delta t$")

    # Top twin axis: Observed Volume Doubling Time VDT_obs (days) = 2.5 / Om60
    axA_top = axA.twiny()
    axA_top.set_xscale("log")
    axA_top.set_xlim(axA.get_xlim())
    vdt_ticks_d = [500, 100, 41.7, 8.3, 2.5, 1.0]
    om_ticks = [2.5 / d for d in vdt_ticks_d]
    axA_top.set_xticks(om_ticks)
    axA_top.set_xticklabels(["500", "100", "41.7", "8.3", "2.5", "1.0"], fontsize=7.9, color=OI["gray"])
    axA_top.set_xlabel(r"Observed Volume Doubling Time  $\mathrm{VDT}_{\mathrm{obs}}$ (days)",
                       fontsize=8.6, color=OI["gray"], labelpad=4)
    axA_top.spines["right"].set_visible(False)
    axA_top.spines["top"].set_color("#888888")
    axA_top.set_title("Empirical Mitotic Ceiling Audit (HD-GLIO-AUTO)", fontsize=10.5, fontweight="bold", pad=12)

    # ==========================================================================
    # PANEL B: Non-Mitotic Compartment Decomposition Across Growth Speeds
    # ==========================================================================
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, grid=False)
    axB.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CCCCCC", alpha=0.85, zorder=0)

    regimes = [
        ("Slow\n(VDT≥42d)\nn=189",     tot_all[tot_all["Om200_phi80_tot"] <= 1.0]),
        ("All NS\nClean\nn=223",       tot_all),
        ("RANO-PD\nClean\nn=146",      tot_pd),
        ("Rapid\n(VDT<42d)\nn=34",     tot_all[tot_all["Om200_phi80_tot"] > 1.0]),
        ("Ultra-Rapid\n(VDT<17d)\nn=5", tot_all[tot_all["Om200_phi50_tot"] > 1.0]),
    ]

    x_pos = np.arange(len(regimes))
    ed_vals, nec_vals, cet_vals, hdg_ne_vals = [], [], [], []
    for _, sub in regimes:
        hdg_ne_vals.append(100.0 * sub["dV_NE"].sum() / sub["dV_tot"].sum())
        sdp = sub[sub["dV_DBT_tot"] > 0]
        dtot = sdp["dV_DBT_tot"].sum()
        ed_vals.append(100.0 * sdp["dV_DBT_ED"].sum() / dtot)
        nec_vals.append(100.0 * sdp["dV_DBT_NEC"].sum() / dtot)
        cet_vals.append(100.0 * sdp["dV_DBT_CET"].sum() / dtot)

    ed_vals = np.array(ed_vals)
    nec_vals = np.array(nec_vals)
    cet_vals = np.array(cet_vals)
    hdg_ne_vals = np.array(hdg_ne_vals)

    w = 0.56
    axB.bar(x_pos, ed_vals, width=w, color=OI["sky"], edgecolor="white", lw=0.9,
            label="T2/FLAIR Edema (DBT)", zorder=3)
    axB.bar(x_pos, nec_vals, width=w, bottom=ed_vals, color=OI["orange"], edgecolor="white", lw=0.9,
            label="Necrosis / Cavity (DBT)", zorder=3)
    axB.bar(x_pos, cet_vals, width=w, bottom=ed_vals + nec_vals, color=OI["vermilion"], edgecolor="white", lw=0.9,
            label="Contrast-Enhancing (DBT)", zorder=3)

    # Overlay HD-GLIO-AUTO native-space Non-Enhancing % line + diamonds
    axB.plot(x_pos, hdg_ne_vals, color=OI["black"], lw=1.9, ls="-", marker="D", markersize=6.0,
             markerfacecolor="white", markeredgewidth=1.7, zorder=6,
             label="HD-GLIO-AUTO Non-Enh. % (above)")

    # Clean, non-overlapping percentage labels
    for i in range(len(x_pos)):
        # Edema % inside blue bar
        axB.text(x_pos[i], ed_vals[i] * 0.48, f"{ed_vals[i]:.1f}%",
                 ha="center", va="center", fontsize=8.2, fontweight="bold", color=OI["black"], zorder=5)
        # CET % inside vermilion bar
        axB.text(x_pos[i], ed_vals[i] + nec_vals[i] + cet_vals[i] * 0.50, f"{cet_vals[i]:.1f}%",
                 ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=5)
        # HDG native Non-Enh % cleanly above each bar (y = 101.6), zero overlap with orange necrosis band!
        axB.text(x_pos[i], 101.6, f"{hdg_ne_vals[i]:.1f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=OI["black"], zorder=7)

    axB.set_xticks(x_pos)
    axB.set_xticklabels([r[0] for r in regimes], fontsize=7.9)
    axB.set_xlim(-0.55, 4.55)
    axB.set_ylim(0, 123)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_ylabel(r"Share of Macroscopic Expansion  $\Delta V_{\mathrm{total}}$ (%)")
    axB.set_title("Non-Mitotic Edema Dominance Across Growth Speeds", fontsize=10.5, fontweight="bold", pad=12)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=7.1,
               columnspacing=0.8, handlelength=1.4, frameon=True)

    # ==========================================================================
    # PANEL C: Real Patient Longitudinal Trajectories (2 Stacked Sub-Panels)
    # ==========================================================================
    gsC = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.48)

    # --- C1 (Top): Patient-019 Reversible Non-Mitotic Edema Surges ---
    axC1 = fig.add_subplot(gsC[0, 0])
    style_ax(axC1)

    p19 = hdg_scans[hdg_scans["Patient"] == "Patient-019"].sort_values(["week", "sub"])
    w19 = p19["week"].values
    cet19 = p19["V_CET"].values
    tot19 = p19["V_total"].values

    axC1.fill_between(w19, 0, cet19, color=OI["vermilion"], alpha=0.82,
                      label="Contrast-Enhancing ($V_{\\mathrm{CET}}$)", zorder=3)
    axC1.fill_between(w19, cet19, tot19, color=OI["sky"], alpha=0.72,
                      label="Non-Enhancing Edema ($V_{\\mathrm{NE}}$)", zorder=2)
    axC1.plot(w19, tot19, color=OI["blue"], lw=1.6, marker="o", markersize=3.5, zorder=4)
    axC1.plot(w19, cet19, color="#8A2B00", lw=1.2, marker="s", markersize=2.7, zorder=4)

    # Zero-overlap annotations in open white space
    axC1.annotate("Surge 1: +96 mL (85% ed.)\ncollapses −104 mL (no surg.)",
                  xy=(22, 141.4), xytext=(32, 148),
                  fontsize=7.0, color=OI["blue"], fontweight="bold", ha="left",
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
                  arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.95), zorder=6)
    axC1.annotate("Surge 2: +146 mL\n(87% ed.) → −137 mL",
                  xy=(137, 178.8), xytext=(116, 102),
                  fontsize=7.0, color=OI["blue"], fontweight="bold", ha="right",
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
                  arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.95), zorder=6)

    axC1.set_xlim(0, 156)
    axC1.set_ylim(0, 245)
    axC1.set_yticks([0, 50, 100, 150, 200])
    axC1.set_ylabel("Volume (mL)", fontsize=9.0)
    axC1.set_xlabel("Time since surgery (weeks)", fontsize=8.6)
    axC1.set_title("Patient-019: Reversible Non-Mitotic Edema Oscillations", fontsize=9.6, pad=6)
    axC1.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=0.8,
                handlelength=1.4, framealpha=0.92)

    # --- C2 (Bottom): Acute BBB Pseudoprogression (Pt-037) vs Steady CET Growth (Pt-078) ---
    axC2 = fig.add_subplot(gsC[1, 0])
    style_ax(axC2)

    p37 = hdg_scans[(hdg_scans["Patient"] == "Patient-037") & (hdg_scans["Rating"] != "Pre-Op")].sort_values(["week", "sub"])
    p78 = hdg_scans[(hdg_scans["Patient"] == "Patient-078") & (hdg_scans["Rating"] != "Pre-Op")].sort_values(["week", "sub"])

    axC2.plot(p37["week"], p37["V_CET"], color=OI["vermilion"], lw=2.2, ls="-",
              marker="o", markersize=4.8, label="Pt-037 CET: Acute <3m BBB surge ($\\Omega_{200}=1.49$)", zorder=5)
    axC2.plot(p78["week"], p78["V_CET"], color=OI["green"], lw=2.0, ls="-",
              marker="s", markersize=3.8, label="Pt-078 CET: Steady sub-ceiling growth ($\\Omega_{60} \\leq 0.10$)", zorder=4)

    axC2.annotate("2w post-op jump\n1.6→9.2 mL (VDT=5.6d)",
                  xy=(2, 9.23), xytext=(11, 10.2),
                  fontsize=7.0, color=OI["vermilion"], fontweight="bold", ha="left",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
                  arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.95), zorder=6)
    axC2.annotate("Spontaneous collapse\n→ 0.2 mL (no surgery)",
                  xy=(25, 0.19), xytext=(55, 0.15),
                  fontsize=6.9, color=OI["vermilion"], ha="left", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
                  arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9), zorder=6)
    axC2.annotate("Steady recurrence\nVDT ≈ 35–134 d",
                  xy=(119, 9.36), xytext=(82, 7.6),
                  fontsize=7.0, color="#006B4E", fontweight="bold", ha="center",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
                  arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.95), zorder=6)

    axC2.set_xlim(-2, 125)
    axC2.set_ylim(-0.6, 16.2)
    axC2.set_yticks([0, 4, 8, 12])
    axC2.set_ylabel(r"$V_{\mathrm{CET}}$ (mL)", fontsize=9.0)
    axC2.set_xlabel("Time since surgery (weeks)", fontsize=8.6)
    axC2.set_title("Acute Reversible BBB Surge vs. Steady Enhancing Growth", fontsize=9.6, pad=6)
    axC2.legend(loc="upper right", fontsize=6.8, framealpha=0.93)

    # Uniform, perfectly aligned bold panel letters A, B, C in figure coordinates!
    fig.text(0.018, 0.895, "A", fontsize=15, fontweight="bold", color=OI["black"])
    fig.text(0.395, 0.895, "B", fontsize=15, fontweight="bold", color=OI["black"])
    fig.text(0.680, 0.895, "C", fontsize=15, fontweight="bold", color=OI["black"])

    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"Saved polished publication-grade figure to {OUT_FIG} ({os.path.getsize(OUT_FIG)} bytes)")


if __name__ == "__main__":
    main()
