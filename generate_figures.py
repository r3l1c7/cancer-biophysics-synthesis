"""
Publication-Grade Multi-Panel Figures (300 DPI, Okabe-Ito Colorblind-Safe Palette)
==================================================================================
Generates four Nature/Cell Biophysics-quality figures directly grounded in the
verified solvers of `verify_all_physics.py`:

  1. figures/fig1_tier1_kinetics_audit.png
  2. figures/fig2_brinkman_ratchet_protocol1.png
  3. figures/fig3_cnmat_cusp_attractors.png
  4. figures/fig4_redox_dhodh_rq_phase.png
"""

import os
import numpy as np
from scipy import integrate, special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.ticker as mticker

import verify_all_physics as vap

# ------------------------------------------------------------------------------
# Global Publication Styling (Nature / Cell Biophysics) + Okabe-Ito Palette
# ------------------------------------------------------------------------------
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
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def style_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC", alpha=0.85, zorder=0)


def panel_label(ax, letter, x=-0.11, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=14,
            fontweight="bold", va="bottom", ha="left", color=OI["black"])


# ==============================================================================
# FIGURE 1: TIER I KINETICS AUDIT (GARTNER ODE + KHALATBARI + HPD TGR)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(14.4, 6.4))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.27, figure=fig)

    # --------------------------------------------------------------------------
    # Panel A: Gartner (1996) State-Dependent Krogh ODE Trajectories D(t)
    # --------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA)
    panel_label(axA, "A", x=-0.10, y=1.04)

    qT = 0.40
    R0_tot = 0.05 / (qT**(1.0 / 3.0))  # D0_viable = 0.10 mm
    Rc = 3.0
    phi_max = 0.85
    t_max = 260.0
    t_grid = np.linspace(0.0, t_max, 600)

    def integrate_krogh_D(Tpot_d, phi_min):
        Kp = np.log(2.0) / Tpot_d
        def rhs(t, y):
            R = y[0]
            phi = phi_min + (phi_max - phi_min) * R**2 / (R**2 + Rc**2)
            return [(Kp / 3.0) * (1.0 - phi) * R]
        sol = integrate.solve_ivp(rhs, [0.0, t_max], [R0_tot], t_eval=t_grid, rtol=1e-10, atol=1e-12)
        return 2.0 * sol.y[0]

    # Plot Tpot = 2.0 d curves across phi_min = 0.15, 0.40, 0.60, 0.75
    specs_2d = [
        (0.15, OI["blue"],      r"$\phi_{\min}=0.15,\ T_{\mathrm{pot}}=2.0\ \mathrm{d}$ (95.1 d)"),
        (0.40, OI["green"],     r"$\phi_{\min}=0.40,\ T_{\mathrm{pot}}=2.0\ \mathrm{d}$ (120.7 d)"),
        (0.60, OI["orange"],    r"$\phi_{\min}=0.60,\ T_{\mathrm{pot}}=2.0\ \mathrm{d}$ (159.0 d)"),
        (0.75, OI["vermilion"], r"$\phi_{\min}=0.75,\ T_{\mathrm{pot}}=2.0\ \mathrm{d}$ (218.9 d)"),
    ]
    for pmin, col, lbl in specs_2d:
        D_t = integrate_krogh_D(2.0, pmin)
        axA.plot(t_grid, D_t, color=col, lw=2.2, label=lbl, zorder=4)

    # Plot Tpot = 3.8 d curves (dashed) for phi_min = 0.15 and 0.60
    D_38_15 = integrate_krogh_D(3.8, 0.15)
    D_38_60 = integrate_krogh_D(3.8, 0.60)
    axA.plot(t_grid, D_38_15, color=OI["blue"], lw=1.7, ls="--",
             label=r"$\phi_{\min}=0.15,\ T_{\mathrm{pot}}=3.8\ \mathrm{d}$ (180.7 d)", zorder=3)
    axA.plot(t_grid, D_38_60, color=OI["orange"], lw=1.7, ls="--",
             label=r"$\phi_{\min}=0.60,\ T_{\mathrm{pot}}=3.8\ \mathrm{d}$ (302.1 d)", zorder=3)

    # Constant-phi = 0.85 failure (input_file_0.md fallacy, Tpot = 3.8 d)
    D_const85 = 2.0 * R0_tot * 2.0**((1.0 - 0.85) * t_grid / (3.0 * 3.8))
    axA.plot(t_grid, D_const85, color=OI["gray"], lw=1.9, ls=":",
             label=r"Constant $\phi=0.85$ fallacy ($T_{\mathrm{pot}}=3.8\ \mathrm{d}$)", zorder=3)

    # Avascular Greenspan shell failure (delta_rim = 0.20 mm, phi_rim = 0.15, Tpot = 2.0 d)
    V0_10 = (np.pi / 6.0) * 0.10**3
    Kp_2 = np.log(2.0) / 2.0
    def rhs_gr(t, y):
        Vt = y[0]
        R = (3.0 * Vt / (4.0 * np.pi))**(1.0 / 3.0)
        Vs = Vt if R <= 0.20 else (4.0 / 3.0) * np.pi * (R**3 - (R - 0.20)**3)
        return [Kp_2 * (1.0 - 0.15) * Vs]
    sol_gr = integrate.solve_ivp(rhs_gr, [0.0, t_max], [V0_10], t_eval=t_grid, rtol=1e-10, atol=1e-14)
    D_gr = 2.0 * (3.0 * sol_gr.y[0] / (4.0 * np.pi))**(1.0 / 3.0)
    axA.plot(t_grid, D_gr, color=OI["purple"], lw=2.0, ls="-.",
             label=r"Avascular Greenspan ($\delta=0.2\ \mathrm{mm}$, 282.8 d)", zorder=3)

    # Clinical target crosshairs & star (150 d, 30 mm)
    axA.axhline(30.0, color=OI["black"], lw=1.0, ls="--", alpha=0.55, zorder=2)
    axA.axvline(150.0, color=OI["black"], lw=1.0, ls="--", alpha=0.55, zorder=2)
    axA.scatter([150.0], [30.0], marker="*", s=290, facecolor="#FFD700",
                edgecolor=OI["black"], linewidth=1.1, zorder=8)
    axA.annotate("Clinical Target\n(150 d, 30 mm)", xy=(150.0, 30.0),
                 xytext=(158.0, 33.0), fontsize=8.8, fontweight="bold",
                 color=OI["black"],
                 arrowprops=dict(arrowstyle="->", color=OI["black"], lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBE6", ec="#B89B00", lw=0.8),
                 zorder=9)

    # Clean crossing dots at D = 30 mm
    for t_hit, col in [(95.1, OI["blue"]), (120.7, OI["green"]), (159.0, OI["orange"]),
                       (180.7, OI["blue"]), (218.9, OI["vermilion"])]:
        axA.scatter([t_hit], [30.0], s=32, color=col, edgecolor="white", linewidth=0.7, zorder=7)

    axA.set_xlim(0.0, 260.0)
    axA.set_ylim(0.0, 40.5)
    axA.set_xlabel("Time post-inoculation, $t$ (days)")
    axA.set_ylabel("Total lesion diameter, $D(t)$ (mm)")
    axA.set_title(r"Gärtner (1996) State-Dependent Krogh ODE ($R_{\mathrm{tot}}$, $R_c=3.0\ \mathrm{mm}$)")
    axA.legend(loc="upper left", fontsize=7.6, handlelength=2.1, borderpad=0.45, labelspacing=0.32)

    # --------------------------------------------------------------------------
    # Panel B: Split vertically into B-top (Khalatbari 7-d GBM) & B-bottom (HPD TGR)
    # --------------------------------------------------------------------------
    gsB = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.95, 1.15], hspace=0.82)

    # --- B-top: Khalatbari 7-day GBM (20 mL in 168 h) ---
    axB1 = fig.add_subplot(gsB[0, 0])
    style_ax(axB1, grid=False)
    axB1.grid(True, axis="x", linestyle=":", linewidth=0.6, color="#CCCCCC", alpha=0.85, zorder=0)
    panel_label(axB1, "B", x=-0.12, y=1.10)

    # Volumes (mL) out of 20.0 mL total
    v_clonal_0 = 0.45 * 2.0**(168.0 / 60.0)         # 3.133 mL (15.7%)
    v_clonal_50 = 0.45 * 2.0**(168.0 * 0.5 / 60.0)  # 1.188 mL (5.9%)
    v_edema = (1.0e-13 * 0.10 * 2000.0) * 1e6 * 86400.0 * 7.0  # 12.096 mL (60.5%)
    v_hem_0 = 20.0 - v_clonal_0 - v_edema           # 4.771 mL
    v_hem_50 = 20.0 - v_clonal_50 - v_edema         # 6.716 mL

    y_pos = np.array([1.0, 0.0])
    bar_h = 0.50
    clonals = np.array([v_clonal_0, v_clonal_50])
    edemas = np.array([v_edema, v_edema])
    hems = np.array([v_hem_0, v_hem_50])

    axB1.barh(y_pos, clonals, height=bar_h, color=OI["vermilion"], edgecolor="white",
              label=r"Max clonal mitosis ($T_{\mathrm{pot}}=60\ \mathrm{h}$)", zorder=3)
    axB1.barh(y_pos, edemas, left=clonals, height=bar_h, color=OI["sky"], edgecolor="white",
              label=r"BBB Starling edema ($1.73\ \mathrm{mL/d} \rightarrow 12.1\ \mathrm{mL}$)", zorder=3)
    axB1.barh(y_pos, hems, left=clonals + edemas, height=bar_h, color=OI["orange"], edgecolor="white",
              label="Hemorrhage / cyst / myeloid influx", zorder=3)

    # Direct percentage/volume annotations inside bars
    axB1.text(v_clonal_0 / 2.0, 1.0, "15.7%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=5)
    axB1.text(v_clonal_50 + 0.18, 0.0, "5.9%", ha="left", va="center", color=OI["vermilion"], fontsize=7.8, fontweight="bold", zorder=5,
              bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75))
    axB1.text(v_clonal_0 + v_edema / 2.0, 1.0, "12.1 mL (60.5%)", ha="center", va="center", color=OI["black"], fontsize=8.2, fontweight="bold", zorder=5)
    axB1.text(v_clonal_50 + v_edema / 2.0 + 0.6, 0.0, "12.1 mL (60.5%)", ha="center", va="center", color=OI["black"], fontsize=8.2, fontweight="bold", zorder=5)
    axB1.text(v_clonal_0 + v_edema + v_hem_0 / 2.0, 1.0, "23.8%", ha="center", va="center", color=OI["black"], fontsize=8.0, fontweight="bold", zorder=5)
    axB1.text(v_clonal_50 + v_edema + v_hem_50 / 2.0, 0.0, "33.6%", ha="center", va="center", color=OI["black"], fontsize=8.0, fontweight="bold", zorder=5)

    # Bracket highlighting 84-94% non-mitotic dominance
    axB1.annotate("", xy=(3.15, 1.38), xytext=(20.0, 1.38),
                  arrowprops=dict(arrowstyle="<->", color=OI["blue"], lw=1.4))
    axB1.text(11.6, 1.44, r"84.3%–94.1% Non-Mitotic Volume (~17–19 mL)",
              ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=OI["blue"])

    axB1.set_yticks(y_pos)
    axB1.set_yticklabels([r"$\phi=0$ ceiling" + "\n(3.13 mL)", r"$\phi=0.50$" + "\n(1.19 mL)"], fontsize=8.8)
    axB1.set_xlim(0.0, 20.6)
    axB1.set_ylim(-0.45, 1.72)
    axB1.set_xlabel("7-day Khalatbari GBM lesion volume (mL)")
    axB1.set_title("Khalatbari (2011) 7-Day GBM Non-Mitotic Volume Dominance", pad=6)
    axB1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=2, fontsize=7.4, frameon=False, columnspacing=1.0)

    # --- B-bottom: Anti-PD-1 HPD Nonlinear TGR Audit ---
    axB2 = fig.add_subplot(gsB[1, 0])
    style_ax(axB2, grid=False)
    axB2.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CCCCCC", alpha=0.85, zorder=0)

    tgr_pres = [20.0, 30.0]
    vdt_exact = []
    vdt_naive = []
    speedups = []
    for tgr in tgr_pres:
        tg_pre = np.log(1.0 + tgr / 100.0)
        tg_post = np.log(1.0 + 20.7 * tgr / 100.0)
        vdt_pre = (np.log(2.0) / tg_pre) * 30.0
        vdt_exact.append((np.log(2.0) / tg_post) * 30.0)
        vdt_naive.append(vdt_pre / 20.7)
        speedups.append(tg_post / tg_pre)

    x_idx = np.arange(2)
    w = 0.25
    claimed_vals = [5.07, 3.38]  # input_file_0.md claimed 3.38-5.07 d

    b1 = axB2.bar(x_idx - w, claimed_vals, width=w, color=OI["lgray"], edgecolor=OI["gray"], hatch="//",
                  label=r"Claimed ($\mathrm{input\_file\_0}$: 3.38–5.07 d)", zorder=3)
    b2 = axB2.bar(x_idx, vdt_naive, width=w, color=OI["vermilion"], edgecolor="white",
                  label=r"Naive linear $T_{\mathrm{GR}}/20.7$ (3.83–5.51 d)", zorder=3)
    b3 = axB2.bar(x_idx + w, vdt_exact, width=w, color=OI["blue"], edgecolor="white",
                  label=r"Exact nonlinear $\mathrm{VDT}_{\mathrm{post}}$ (10.53–12.70 d)", zorder=3)

    for bars, fmt in [(b1, "{:.2f} d"), (b2, "{:.2f} d"), (b3, "{:.2f} d")]:
        for bar in bars:
            h = bar.get_height()
            axB2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.35, fmt.format(h),
                      ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI["black"])

    # Speedup badges
    axB2.text(0 + w, vdt_exact[0] * 0.50, f"{speedups[0]:.2f}x\n" + r"$\Omega_{\mathrm{tot}}=0.49$",
              ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=5)
    axB2.text(1 + w, vdt_exact[1] * 0.50, f"{speedups[1]:.2f}x\n" + r"$\Omega_{\mathrm{tot}}=0.59$",
              ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=5)

    axB2.set_xticks(x_idx)
    axB2.set_xticklabels([r"$\mathrm{TGR}_{\mathrm{pre}}=20\%/\mathrm{mo}$" + "\n" + r"($\rightarrow 414\%/\mathrm{mo}$)",
                          r"$\mathrm{TGR}_{\mathrm{pre}}=30\%/\mathrm{mo}$" + "\n" + r"($\rightarrow 621\%/\mathrm{mo}$)"],
                         fontsize=8.8)
    axB2.set_ylim(0.0, 18.8)
    axB2.set_ylabel(r"Post-treatment $\mathrm{VDT}_{\mathrm{post}}$ (days)")
    axB2.set_title(r"Anti-PD-1 HPD Nonlinear $\mathrm{TGR}=100(e^{T_G}-1)$ Audit ($20.7\times$ Jump)", pad=6)
    axB2.legend(loc="upper right", fontsize=7.3, borderpad=0.35, labelspacing=0.25)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.12)
    out_path = os.path.join(OUT_DIR, "fig1_tier1_kinetics_audit.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ==============================================================================
# FIGURE 2: BRINKMAN-STOKES COLLAPSE, PROTOCOL 1 RESCUE, 1D BVP RATCHET
# ==============================================================================
def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.14, wspace=0.33)
    axA, axB, axC = axes

    # --------------------------------------------------------------------------
    # Panel A: Exact Bessel Brinkman-Stokes Collapse of alpha_div & F_P,cap
    # --------------------------------------------------------------------------
    style_ax(axA)
    panel_label(axA, "A", x=-0.12, y=1.05)

    r_TNT, a_mito, L_TNT, L_m = 180e-9, 150e-9, 20e-6, 1.0e-6
    L_tube = L_TNT - L_m
    dP_Lap = 380.0
    A_cap = np.pi * a_mito**2
    F_max_pN = A_cap * dP_Lap * 1e12  # 26.8606 pN at alpha = 100%

    R_tube_Pois = 8.0 * 1.0 * L_tube / (np.pi * r_TNT**4)
    R_gap_Stokes = L_m / ((np.pi / 8.0) * (r_TNT**4 - a_mito**4 - (r_TNT**2 - a_mito**2)**2 / np.log(r_TNT / a_mito)))
    R_gap_bulge = R_gap_Stokes / (100.0 / 30.0)**3
    alpha_Pois_pct = 91.1  # manuscript lubrication Poiseuille baseline

    xi_grid = np.linspace(10.0, 60.0, 120)
    a2A_arr, a2B_arr, aBulge_arr = [], [], []
    for xi_nm in xi_grid:
        kappa = 0.1 * (xi_nm * 1e-9)**2
        beta = r_TNT / np.sqrt(kappa)
        ratio_B = (beta**2 / 8.0) / (1.0 - 2.0 * special.iv(1, beta) / (beta * special.iv(0, beta)))
        R_tB = R_tube_Pois * ratio_B
        Q_aB, _ = vap.solve_annular_brinkman(a_mito, r_TNT, kappa, 1.0)
        R_gB = L_m / Q_aB
        a2A_arr.append(100.0 * R_gB / (R_gB + R_tB))
        a2B_arr.append(100.0 * R_gap_Stokes / (R_gap_Stokes + R_tB))
        aBulge_arr.append(100.0 * R_gap_bulge / (R_gap_bulge + R_tB))

    # Single-kinesin stall force band (5-7 pN -> converted to alpha %)
    k_lo = 5.0 / F_max_pN * 100.0
    k_hi = 7.0 / F_max_pN * 100.0
    axA.axhspan(k_lo, k_hi, color=OI["green"], alpha=0.16, zorder=1)
    axA.text(59.2, (k_lo + k_hi) / 2.0, "1 kinesin stall\n(5–7 pN)",
             ha="right", va="center", fontsize=7.6, color="#00664B", fontweight="bold", zorder=4)

    axA.axhline(alpha_Pois_pct, color=OI["gray"], lw=1.8, ls="--",
                label=r"Newtonian Poiseuille (91.1%, 24.5 pN)", zorder=3)
    axA.plot(xi_grid, a2A_arr, color=OI["orange"], lw=2.1,
             label=r"Brinkman: actin in tube + gap (2A)", zorder=4)
    axA.plot(xi_grid, a2B_arr, color=OI["blue"], lw=2.4,
             label=r"Brinkman: cleared 30 nm gap (2B)", zorder=5)
    axA.plot(xi_grid, aBulge_arr, color=OI["vermilion"], lw=2.2, ls="-.",
             label=r"Compliant 100 nm bulge + Brinkman", zorder=5)

    # Benchmark callout points
    axA.scatter([15.0, 30.0], [4.67, 15.64], s=42, color=OI["blue"], edgecolor="white", lw=0.8, zorder=7)
    axA.scatter([30.0], [0.50], s=42, color=OI["vermilion"], edgecolor="white", lw=0.8, zorder=7)
    axA.annotate(r"4.67% (1.25 pN)", xy=(15.0, 4.67), xytext=(11.0, 29.0),
                 fontsize=7.8, fontweight="bold", color=OI["blue"],
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))
    axA.annotate(r"15.64% (4.20 pN)", xy=(30.0, 15.64), xytext=(33.0, 9.0),
                 fontsize=7.8, fontweight="bold", color=OI["blue"],
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))
    axA.annotate(r"0.50% (0.13 pN)", xy=(30.0, 0.50), xytext=(39.0, 2.2),
                 fontsize=7.7, fontweight="bold", color=OI["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9))

    axA.set_xlim(10.0, 60.0)
    axA.set_ylim(0.0, 102.0)
    axA.set_xlabel(r"Actin gel mesh spacing, $\xi$ (nm)")
    axA.set_ylabel(r"Hydraulic divider, $\alpha_{\mathrm{div}}$ (%)")
    axA.set_title("Exact Bessel Brinkman–Stokes Collapse")
    axA.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=7.5, borderpad=0.38)

    # Right twin y-axis for F_P,cap (pN)
    axA_r = axA.twinx()
    axA_r.spines["top"].set_visible(False)
    axA_r.set_ylim(0.0, 102.0 / 100.0 * F_max_pN)
    axA_r.set_ylabel(r"End-cap piston force, $F_{P,\mathrm{cap}}$ (pN)", color=OI["black"])

    # --------------------------------------------------------------------------
    # Panel B: Protocol 1 Physics Rescue (Osmotic Failure vs Hydrostatic Clamp)
    # --------------------------------------------------------------------------
    style_ax(axB)
    panel_label(axB, "B", x=-0.12, y=1.05)

    p1 = vap.get_protocol1_params()
    t_eval = np.concatenate([np.linspace(0.0, 1.0, 80), np.linspace(1.0, 15.0, 180)])
    t_eval = np.unique(t_eval)
    res_osm = vap.sim_2cell_protocol1(0.0, 0.0, p1["Pi_iso"] + 2.0 * vap.RT, p1["Pi_iso"],
                                      p1["R_TNT_Brink"], sigma_TNT=0.0, t_end=15.0, t_eval=t_eval)
    res_hyd = vap.sim_2cell_protocol1(0.0, 1000.0, p1["Pi_iso"], p1["Pi_iso"],
                                      p1["R_TNT_Brink"], sigma_TNT=0.0, t_end=15.0, t_eval=t_eval)

    # Add pre-step baseline t in [-2, 0] for crystal-clear step visualization
    t_pre = np.array([-2.0, 0.0])
    dP0 = 2.0 * p1["gamma1"] / p1["R1_0"] - 2.0 * p1["gamma2"] / p1["R2_0"]  # +511.316 Pa

    axB.axhspan(-750.0, 0.0, color=OI["green"], alpha=0.09, zorder=0)
    axB.axhline(0.0, color=OI["black"], lw=1.1, ls="--", alpha=0.7, zorder=2)
    axB.axvline(0.0, color=OI["gray"], lw=0.9, ls=":", zorder=2)

    axB.plot(np.concatenate([t_pre, res_osm["t"]]),
             np.concatenate([[dP0, dP0], res_osm["dP_intra_trace"]]),
             color=OI["vermilion"], lw=2.3, ls="--",
             label=r"Failed $+2\ \mathrm{mOsm}$ step ($\rightarrow +512.3\ \mathrm{Pa}$)", zorder=5)
    axB.plot(np.concatenate([t_pre, res_hyd["t"]]),
             np.concatenate([[dP0, dP0], res_hyd["dP_intra_trace"]]),
             color=OI["blue"], lw=2.5,
             label=r"Rescued $+1{,}000\ \mathrm{Pa}$ clamp ($\rightarrow -488.8\ \mathrm{Pa}$)", zorder=6)

    # Annotate wrong-sign osmotic collapse & rescued steady state
    axB.annotate(r"Wrong sign!" + "\n" + r"$+512.3\ \mathrm{Pa}$" + "\n" + r"($\Delta V_1=-0.54\%$)",
                 xy=(2.2, 512.3), xytext=(0.40, 155.0), fontsize=7.5, fontweight="bold",
                 color=OI["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4EE", ec=OI["vermilion"], lw=0.7))

    axB.annotate(r"Sustained $-488.8\ \mathrm{Pa}$ steady state" + "\n" + r"($|\Delta V_1|=0.072\% < 0.08\%$)",
                 xy=(6.5, -488.8), xytext=(1.2, -315.0), fontsize=7.6, fontweight="bold",
                 color=OI["blue"],
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EEF6FC", ec=OI["blue"], lw=0.7))

    # Crisp inset showing ~2 s donor volume collapse (dV1) under +2 mOsm vs +1000 Pa hydrostatic clamp
    axB_in = axB.inset_axes([0.59, 0.56, 0.39, 0.25])
    axB_in.set_facecolor("white")
    axB_in.axhline(0.0, color=OI["gray"], lw=0.7, ls=":")
    axB_in.plot(res_osm["t"], res_osm["dV1_trace"], color=OI["vermilion"], lw=1.8, ls="--")
    axB_in.plot(res_hyd["t"], res_hyd["dV1_trace"], color=OI["blue"], lw=1.8)
    axB_in.set_xlim(0.0, 8.0)
    axB_in.set_ylim(-0.68, 0.22)
    axB_in.set_xticks([0, 2, 4, 6, 8])
    axB_in.set_yticks([-0.5, 0.0])
    axB_in.tick_params(labelsize=6.5)
    axB_in.set_xlabel("$t$ (s)", fontsize=6.6, labelpad=1)
    axB_in.set_ylabel(r"$\Delta V_1$ (%)", fontsize=6.6, labelpad=1)
    axB_in.set_title(r"Donor shrinkage ($\tau_{\mathrm{osm}}\!\sim\!2\ \mathrm{s}$)", fontsize=6.8, fontweight="bold", pad=2)
    axB_in.spines["top"].set_visible(False)
    axB_in.spines["right"].set_visible(False)

    axB.text(14.6, -28.0, r"Pressure-reversal boundary ($\Delta P_{\mathrm{intra}}=0$)",
             ha="right", va="top", fontsize=7.4, color=OI["gray"])
    axB.text(-1.8, 560.0, "Step\n$t=0$", ha="left", va="bottom", fontsize=7.6, color=OI["gray"])

    axB.set_xlim(-2.0, 15.0)
    axB.set_ylim(-680.0, 740.0)
    axB.set_xlabel("Time after perturbation, $t$ (s)")
    axB.set_ylabel(r"Trans-TNT intracellular pressure, $\Delta P_{\mathrm{intra}}$ (Pa)")
    axB.set_title("Protocol 1 Rescue: Osmotic vs. Hydrostatic Clamp")
    axB.legend(loc="lower right", fontsize=7.4, borderpad=0.35)

    # --------------------------------------------------------------------------
    # Panel C: 1D BVP Mitochondrial Flux J_WT vs Delta P_intra (+380 to -5000 Pa)
    # --------------------------------------------------------------------------
    style_ax(axC)
    panel_label(axC, "C", x=-0.12, y=1.05)

    dP_sweep = np.concatenate([
        np.linspace(-5000.0, -1000.0, 28),
        np.linspace(-950.0, +450.0, 45),
    ])
    f_Manu, f_B30, f_B15, f_Bulge = 0.07711, 0.01105, 0.00330, 0.00037

    J_manu = [vap.solve_tnt_bvp(0.10, 1.50, dP * f_Manu)[0] for dP in dP_sweep]
    J_b30 = [vap.solve_tnt_bvp(0.10, 1.50, dP * f_B30)[0] for dP in dP_sweep]
    J_b15 = [vap.solve_tnt_bvp(0.10, 1.50, dP * f_B15)[0] for dP in dP_sweep]
    J_bulge = [vap.solve_tnt_bvp(0.10, 1.50, dP * f_Bulge)[0] for dP in dP_sweep]

    axC.axhline(0.0, color=OI["black"], lw=1.1, ls="--", alpha=0.7, zorder=2)
    axC.axvline(+380.0, color=OI["gray"], lw=0.9, ls=":", zorder=1)
    axC.axvline(-511.0, color=OI["purple"], lw=1.1, ls=":", zorder=1)

    axC.plot(dP_sweep, J_manu, color=OI["vermilion"], lw=2.1, ls="--",
             label=r"Manuscript Poiseuille ($\alpha=91.1\%$)", zorder=4)
    axC.plot(dP_sweep, J_b30, color=OI["orange"], lw=2.1,
             label=r"Exact Brinkman ($\xi=30\ \mathrm{nm}$)", zorder=5)
    axC.plot(dP_sweep, J_b15, color=OI["blue"], lw=2.4,
             label=r"Exact Brinkman ($\xi=15\ \mathrm{nm}$)", zorder=6)
    axC.plot(dP_sweep, J_bulge, color=OI["green"], lw=2.2,
             label=r"Compliant bulge + Brinkman", zorder=5)

    # Highlight Saha 2022 (+380 Pa) and Baldwin 2024 (-511 Pa) exact benchmarks
    axC.scatter([+380.0], [0.4655], s=48, color=OI["blue"], edgecolor="white", lw=0.8, zorder=8)
    axC.scatter([-511.0], [0.3759], s=48, color=OI["blue"], edgecolor="white", lw=0.8, zorder=8)
    axC.scatter([-511.0], [-0.0190], s=48, color=OI["vermilion"], marker="X", edgecolor="white", lw=0.6, zorder=8)

    axC.text(+380.0, 0.62, "Saha 2022\n(+380 Pa)", ha="center", va="bottom", fontsize=7.4, color=OI["gray"], fontweight="bold")
    axC.annotate("Baldwin 2024\n(-511 Pa, +0.376)", xy=(-511.0, 0.3759), xytext=(-260.0, 0.49),
                 ha="center", va="bottom", fontsize=7.2, color=OI["purple"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI["purple"], lw=0.9))
    axC.annotate("Poiseuille\nreverses (-0.019)", xy=(-511.0, -0.019), xytext=(-140.0, -0.108),
                 ha="center", va="center", fontsize=7.2, fontweight="bold", color=OI["vermilion"],
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9))

    axC.set_xscale("symlog", linthresh=600.0, linscale=1.15)
    axC.set_xlim(-5500.0, 620.0)
    axC.set_ylim(-0.15, 0.74)
    axC.set_xticks([-5000, -2000, -1000, -511, 0, 380])
    axC.set_xticklabels(["-5000", "-2000", "-1000", "-511", "0", "+380"], fontsize=8.2)
    axC.set_xlabel(r"Intracellular pressure difference, $\Delta P_{\mathrm{intra}}$ (Pa)")
    axC.set_ylabel(r"Net mitochondrial flux, $J_{\mathrm{WT}}$ (a.u.)")
    axC.set_title("1D BVP Polarized Ratchet vs. Adverse Pressure")
    axC.legend(loc="upper left", fontsize=7.1, borderpad=0.35, labelspacing=0.24)

    # Clean compact inset: Symmetric unpolarized track Miro1-WT vs Miro1-KK sign flip at Baldwin -511 Pa
    ax_in = axC.inset_axes([0.07, 0.11, 0.27, 0.23])
    ax_in.set_facecolor("white")
    ax_in.axhline(0.0, color=OI["black"], lw=0.8)
    j_wt_s, j_kk_s = +0.0145, -0.0934
    ax_in.bar([0, 1], [j_wt_s, j_kk_s], width=0.52, color=[OI["blue"], OI["vermilion"]], edgecolor="white", zorder=3)
    ax_in.text(0, j_wt_s + 0.008, "+0.015", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=OI["blue"])
    ax_in.text(1, j_kk_s - 0.008, "-0.093", ha="center", va="top", fontsize=6.4, fontweight="bold", color=OI["vermilion"])
    ax_in.set_xticks([0, 1])
    ax_in.set_xticklabels(["WT", "Miro1-KK"], fontsize=6.7)
    ax_in.set_ylim(-0.14, 0.06)
    ax_in.set_yticks([-0.1, 0.0])
    ax_in.tick_params(axis="y", labelsize=6.3)
    ax_in.set_title("Symmetric track (-511 Pa)", fontsize=6.4, fontweight="bold", pad=2)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    out_path = os.path.join(OUT_DIR, "fig2_brinkman_ratchet_protocol1.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ==============================================================================
# FIGURE 3: CNMAT CODIMENSION-2 CUSP PHASE DIAGRAM, TRAJECTORIES & GHOST SCALING
# ==============================================================================
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.14, wspace=0.30)
    axA, axB, axC = axes

    # --------------------------------------------------------------------------
    # Panel A: 2D Codimension-2 Cusp Phase Diagram in (A_int, h_eff) space
    # --------------------------------------------------------------------------
    style_ax(axA, grid=True)
    panel_label(axA, "A", x=-0.12, y=1.05)

    a_grid = np.linspace(0.0, 2.45, 400)
    h_fold = (2.0 / (3.0 * np.sqrt(3.0))) * a_grid**1.5

    axA.fill_between(a_grid, h_fold, 1.55, color=OI["vermilion"], alpha=0.10, zorder=0)
    axA.fill_between(a_grid, -1.55, -h_fold, color=OI["sky"], alpha=0.12, zorder=0)
    axA.fill_between(a_grid, -h_fold, h_fold, color=OI["lgray"], alpha=0.45, zorder=0)

    axA.plot(a_grid, h_fold, color=OI["black"], lw=2.2, zorder=4)
    axA.plot(a_grid, -h_fold, color=OI["black"], lw=2.2, zorder=4)
    axA.axvline(1.5, color=OI["gray"], lw=0.9, ls=":", alpha=0.8, zorder=2)

    # Region labels
    axA.text(0.55, 1.28, "Monostable\nMalignant ($+s$)", ha="center", va="center",
             fontsize=8.3, fontweight="bold", color="#9E3B00")
    axA.text(0.55, -1.28, "Monostable\nHomeostatic ($-s$)", ha="center", va="center",
             fontsize=8.3, fontweight="bold", color="#004C7A")
    axA.text(1.88, -0.04, "Bistable\nHysteresis\nWedge", ha="center", va="center",
             fontsize=8.1, fontweight="bold", color="#3A3A3A")

    # 1. Parreno 2024 / EZHIP zero-mutation latching
    axA.annotate("", xy=(1.35, +0.92), xytext=(1.35, +0.30),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.8))
    axA.annotate("", xy=(1.42, +0.30), xytext=(1.42, +0.92),
                 arrowprops=dict(arrowstyle="->", color=OI["orange"], lw=1.8, ls="--"))
    axA.scatter([1.35, 1.42], [+0.92, +0.30], s=36, color=[OI["vermilion"], OI["orange"]], edgecolor="white", lw=0.7, zorder=7)
    axA.text(1.36, 1.02, "1. Parreno 2024 / EZHIP\n" + r"($\mu_{\mathrm{DNA}}=0$ latched)", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color=OI["vermilion"])

    # 2. Martincorena 2018 high-mutation homeostatic trapping
    axA.scatter([1.65], [+0.40], s=58, marker="s", color=OI["blue"], edgecolor="white", lw=0.8, zorder=7)
    axA.annotate("2. Martincorena 2018\n(aged normal, trapped)", xy=(1.65, +0.40), xytext=(2.03, +0.62),
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OI["blue"],
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0))

    # 3. Mintz 1975 / Hochedlinger 2004 / Chernet & Levin 2014 permanent reprogramming
    axA.annotate("", xy=(1.45, -0.92), xytext=(1.45, +0.30),
                 arrowprops=dict(arrowstyle="->", color=OI["green"], lw=1.9))
    axA.annotate("", xy=(1.53, +0.30), xytext=(1.53, -0.92),
                 arrowprops=dict(arrowstyle="->", color=OI["green"], lw=1.6, ls="--"))
    axA.scatter([1.45, 1.53], [-0.92, +0.30], s=36, color=OI["green"], edgecolor="white", lw=0.7, zorder=7)
    axA.text(1.42, -1.03, "3. Mintz / Hochedlinger /\nChernet & Levin", ha="center", va="top",
             fontsize=7.2, fontweight="bold", color="#00664B")

    # 4. Weaver 1997 partial clamp (high A_int, fails to cross lower fold -> relapses on release)
    axA.annotate("", xy=(2.20, -0.78), xytext=(2.20, +0.32),
                 arrowprops=dict(arrowstyle="<->", color=OI["purple"], lw=1.8))
    axA.scatter([2.20], [-0.78], s=42, color=OI["purple"], edgecolor="white", lw=0.7, zorder=7)
    axA.annotate("4. Weaver 1997\n(partial clamp)", xy=(2.20, -0.78), xytext=(1.92, -0.60),
                 ha="center", va="center", fontsize=7.2, fontweight="bold", color="#8A3B6A",
                 arrowprops=dict(arrowstyle="->", color=OI["purple"], lw=0.9))

    # Irreversibility bound callout on lower fold
    axA.annotate(r"Irreversibility bound: $h_{\min} < -h_{\mathrm{crit}}$",
                 xy=(0.95, -0.356), xytext=(0.10, -0.78),
                 fontsize=7.3, fontweight="bold", color=OI["black"],
                 arrowprops=dict(arrowstyle="->", color=OI["black"], lw=0.9))

    axA.set_xlim(0.0, 2.45)
    axA.set_ylim(-1.55, 1.55)
    axA.set_xlabel(r"Intrinsic attractor coupling, $\mathcal{A}_{\mathrm{int}}$")
    axA.set_ylabel(r"Co-equal tilt field, $h_{\mathrm{eff}}$")
    axA.set_title(r"CNMAT Cusp Phase Diagram ($h_{\mathrm{crit}}=\pm\frac{2}{3\sqrt{3}}\mathcal{A}_{\mathrm{int}}^{3/2}$)")

    # --------------------------------------------------------------------------
    # Panel B: Time-Course s(t) of the 4 Verified ODE Trajectories (A_int = 1.5)
    # --------------------------------------------------------------------------
    style_ax(axB)
    panel_label(axB, "B", x=-0.12, y=1.05)

    a_val = 1.5
    t_eval = np.linspace(0.0, 40.0, 500)

    def run_ode(s0, h_fn):
        sol = integrate.solve_ivp(lambda t, y: [-y[0]**3 + a_val * y[0] + h_fn(t)],
                                  [0.0, 40.0], [s0], t_eval=t_eval, rtol=1e-10, atol=1e-12)
        return sol.y[0]

    s1 = run_ode(-1.225, lambda t: +0.90)
    s2 = run_ode(-1.225, lambda t: +0.40)
    s3 = run_ode(+1.225, lambda t: -0.90 if t < 10.0 else +0.30)
    s4 = run_ode(-1.225, lambda t: +0.90 if t < 10.0 else +0.30)

    axB.axvspan(0.0, 10.0, color=OI["lgray"], alpha=0.35, zorder=0)
    axB.axvline(10.0, color=OI["gray"], lw=1.0, ls=":", zorder=2)
    axB.axhline(0.0, color=OI["black"], lw=1.0, ls="--", alpha=0.65, zorder=2)

    axB.plot(t_eval, s1, color=OI["vermilion"], lw=2.3,
             label=r"1. Pure field / EZHIP ($h=+0.90 \rightarrow +1.46$)", zorder=5)
    axB.plot(t_eval, s4, color=OI["orange"], lw=2.2, ls="--",
             label=r"4. Transient shock ($+0.90\rightarrow +0.30$: $+1.31$)", zorder=6)
    axB.plot(t_eval, s2, color=OI["blue"], lw=2.3,
             label=r"2. Martincorena aged ($h=+0.40 \rightarrow -1.06$)", zorder=5)
    axB.plot(t_eval, s3, color=OI["green"], lw=2.3,
             label=r"3. Mintz/Hochedlinger ($-0.90\rightarrow +0.30$: $-1.11$)", zorder=6)

    axB.text(5.0, 1.75, "Transient pulse\n($t<10$)", ha="center", va="top", fontsize=7.6, color=OI["gray"], fontweight="bold")
    axB.text(25.0, 1.56, "Malignant basin ($+s$)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9E3B00")
    axB.text(25.0, -1.56, "Homeostatic basin ($-s$)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#004C7A")

    axB.set_xlim(0.0, 40.0)
    axB.set_ylim(-1.78, 1.84)
    axB.set_xlabel(r"Dimensionless time, $t / \tau_0$")
    axB.set_ylabel(r"Morphostatic order parameter, $s(t)$")
    axB.set_title(r"Verified Cusp Trajectories ($\mathcal{A}_{\mathrm{int}}=1.5,\ h_{\mathrm{crit}}=0.7071$)")
    axB.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.1, borderpad=0.35, labelspacing=0.25)

    # --------------------------------------------------------------------------
    # Panel C: Exact Saddle-Node Ghost Critical Slowing Down (Log-Log)
    # --------------------------------------------------------------------------
    style_ax(axC)
    panel_label(axC, "C", x=-0.12, y=1.05)

    h_crit = (2.0 / (3.0 * np.sqrt(3.0))) * a_val**1.5
    eps_vals = np.logspace(-4, -0.8, 16)
    tau_ode_vals = []
    for eps in eps_vals:
        ev = lambda t, y: y[0] - 0.8 * np.sqrt(a_val)
        ev.terminal = True
        ev.direction = 1
        sol = integrate.solve_ivp(lambda t, y, _e=eps: [-y[0]**3 + a_val * y[0] + h_crit + _e],
                                  [0.0, 1e4], [-np.sqrt(a_val)], events=ev, rtol=1e-11, atol=1e-13)
        tau_ode_vals.append(sol.t_events[0][0])
    tau_ode_vals = np.array(tau_ode_vals)

    eps_line = np.logspace(-4.15, -0.7, 200)
    tau_exact_line = np.pi / ((3.0 * a_val)**0.25 * np.sqrt(eps_line))

    axC.loglog(eps_line, tau_exact_line, color=OI["black"], lw=2.1, ls="--",
               label=r"Exact asymptote: $\frac{\pi\tau_0}{(3\mathcal{A}_{\mathrm{int}})^{1/4}}\,\epsilon^{-1/2}$", zorder=4)
    axC.loglog(eps_vals, tau_ode_vals, "o", color=OI["blue"], markersize=6.0,
               markeredgecolor="white", markeredgewidth=0.7, label=r"Full cusp ODE $\tau_{\mathrm{relapse}}$", zorder=6)

    # Clean slope -1/2 triangle cleanly below the data curve (zero overlap!)
    e1, e2 = 1.2e-3, 1.2e-2
    t_top = np.pi / ((3.0 * a_val)**0.25 * np.sqrt(e1)) * 0.48
    t_bot = t_top * np.sqrt(e1 / e2)
    axC.plot([e1, e1, e2, e1], [t_top, t_bot, t_bot, t_top], color=OI["vermilion"], lw=1.4, zorder=5)
    axC.text(e1 * 2.5, t_bot * 1.15, r"slope $= -1/2$", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color=OI["vermilion"])

    # Verified ratio box
    ratio_txt = (
        "ODE / Asymptote Ratio:\n"
        r"  $\epsilon=10^{-2}$: $0.9737$" + "\n"
        r"  $\epsilon=10^{-3}$: $0.9921$" + "\n"
        r"  $\epsilon=10^{-4}$: $0.9975$"
    )
    axC.text(0.05, 0.07, ratio_txt, transform=axC.transAxes, fontsize=7.8,
             va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", fc="#EEF6FC", ec=OI["blue"], lw=0.8))

    axC.set_xlim(7e-5, 2.2e-1)
    axC.set_ylim(3.5, 380.0)
    axC.set_xlabel(r"Supercritical bifurcation distance, $\epsilon = h_{\mathrm{eff}} - h_{\mathrm{crit}}$")
    axC.set_ylabel(r"Relapse lag time, $\tau_{\mathrm{relapse}} / \tau_0$")
    axC.set_title(r"Saddle-Node Ghost Critical Slowing Down ($\propto \epsilon^{-1/2}$)")
    axC.legend(loc="upper right", fontsize=7.6, borderpad=0.38)

    out_path = os.path.join(OUT_DIR, "fig3_cnmat_cusp_attractors.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ==============================================================================
# FIGURE 4: REVERSE-SDH / RQ THERMODYNAMIC PHASE MAP + BELL-KRAMERS TIM23
# ==============================================================================
def make_fig4():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.8, 5.5))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.14, wspace=0.30)

    # --------------------------------------------------------------------------
    # Panel A: Reverse-SDH Fumarate Respiration Phase Map (CoQ vs RQ)
    # --------------------------------------------------------------------------
    panel_label(axA, "A", x=-0.12, y=1.05)

    q_vals = np.logspace(-1, 2, 300)    # [QH2]/[Q] in [0.1, 100]
    fs_vals = np.logspace(-3, 2, 300)   # [Fum]/[Succ] in [1e-3, 100]
    QQ, FS = np.meshgrid(q_vals, fs_vals)

    # Standard potentials at pH 7.0, 310.15 K
    dG0_CoQ = -2.0 * vap.F_FARADAY * ((30.0 - 65.0) * 1e-3) / 1000.0   # +6.754 kJ/mol
    dG0_RQ = -2.0 * vap.F_FARADAY * ((30.0 - (-63.0)) * 1e-3) / 1000.0  # -17.946 kJ/mol
    RT_kJ = vap.RT / 1000.0  # 2.5787 kJ/mol

    # Actual Delta G' for CoQH2 + Fum -> CoQ + Succ (kJ/mol)
    dG_CoQ = dG0_CoQ - RT_kJ * np.log(QQ * FS)

    levels = np.linspace(-24.0, 24.0, 25)
    cf = axA.contourf(QQ, FS, dG_CoQ, levels=levels, cmap="RdBu_r", alpha=0.72, extend="both", zorder=0)
    cbar = fig.colorbar(cf, ax=axA, pad=0.02, aspect=26)
    cbar.set_label(r"$\Delta G'_{\mathrm{CoQ}}$ (kJ/mol) for $\mathrm{CoQH}_2 + \mathrm{Fum} \rightarrow \mathrm{CoQ} + \mathrm{Succ}$", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.2)

    # Exact Ubiquinone reversal boundary: [CoQH2/CoQ]*[Fum/Succ] = 13.72
    req_CoQ = np.exp(dG0_CoQ / RT_kJ)   # 13.7235
    fs_coq_line = req_CoQ / q_vals
    axA.plot(q_vals, fs_coq_line, color=OI["black"], lw=2.5,
             label=r"Ubiquinone ($\mathrm{CoQ}$) boundary: product $= 13.72$", zorder=5)

    # Exact Rhodoquinone (RQ) boundary: product = 1 / K_eq = 1 / 1053 = 9.50e-4
    K_eq_RQ = np.exp(-dG0_RQ / RT_kJ)  # 1052.94
    fs_rq_line = (1.0 / K_eq_RQ) / q_vals
    axA.plot(q_vals, fs_rq_line, color=OI["green"], lw=2.5, ls="--",
             label=r"Mammalian $\mathrm{RQ}$ boundary ($K_{\mathrm{eq}}=1{,}053$, $\Delta G^{\circ\prime}=-17.95$)", zorder=6)

    # Physiological regime boxes
    # 1. Normoxic / perivascular rho0
    rect_norm = Rectangle((0.25, 0.25), 1.75, 1.5, facecolor="none", edgecolor=OI["vermilion"], lw=2.0, ls="-", zorder=7)
    axA.add_patch(rect_norm)
    axA.annotate("Normoxic / perivascular $\\rho^0$\n(CoQ endergonic $\\rightarrow$\nTNT rescue)",
                 xy=(0.75, 0.25), xytext=(0.13, 0.036), fontsize=7.4, fontweight="bold",
                 ha="left", va="center", color="#9E3B00",
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4EE", ec=OI["vermilion"], lw=0.8),
                 zorder=8)

    # 2. Hypoxic / CIII-blocked core (90-98% reduced CoQ: [CoQH2]/[CoQ] = 9 to 49)
    rect_hyp = Rectangle((9.0, 0.45), 40.0, 2.55, facecolor="none", edgecolor=OI["blue"], lw=2.2, ls="-", zorder=7)
    axA.add_patch(rect_hyp)
    axA.annotate("Hypoxic / CIII-blocked core\n(90–98% reduced CoQ $\\rightarrow$ reverse-SDH\n+ succinate $\\rightarrow$ TET/JmjC lock)",
                 xy=(22.0, 3.0), xytext=(1.2, 22.0), fontsize=7.5, fontweight="bold",
                 color="#004C7A",
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=OI["blue"], lw=0.8),
                 zorder=8)

    # Label universally exergonic RQ regime cleanly in open mid-right space (zero overlap!)
    axA.annotate(r"Universally Exergonic via Mammalian RQ" + "\n" +
                 r"(Valeros & Spinelli 2025; $K_{\mathrm{eq}}=1{,}053$;" + "\n" +
                 r"overall $\Delta G^{\circ\prime}=-54.42\ \mathrm{kJ/mol}$)",
                 xy=(0.50, (1.0 / K_eq_RQ) / 0.50), xytext=(19.5, 0.036),
                 ha="center", va="center", fontsize=7.3, fontweight="bold", color="#005A40",
                 arrowprops=dict(arrowstyle="->", color=OI["green"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
                 bbox=dict(boxstyle="round,pad=0.26", fc="#ECF9F4", ec=OI["green"], lw=0.9), zorder=8)

    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlim(0.1, 100.0)
    axA.set_ylim(1e-3, 100.0)
    axA.set_xlabel(r"Quinone pool reduction ratio, $[\mathrm{QH}_2]/[\mathrm{Q}]$")
    axA.set_ylabel(r"Dicarboxylate ratio, $[\mathrm{Fumarate}]/[\mathrm{Succinate}]$")
    axA.set_title("Reverse-SDH Fumarate Respiration Phase Map")
    axA.legend(loc="lower right", fontsize=7.1, borderpad=0.35, framealpha=0.96)
    axA.grid(True, which="major", linestyle=":", linewidth=0.5, color="#FFFFFF", alpha=0.55)

    # --------------------------------------------------------------------------
    # Panel B: Bell-Kramers Smooth Sigmoidal TIM23 Import vs |Delta Psi_m|
    # --------------------------------------------------------------------------
    style_ax(axB)
    panel_label(axB, "B", x=-0.12, y=1.05)

    psi = np.linspace(20.0, 180.0, 400)
    V_kBT = vap.KBT / vap.E_CHG * 1000.0  # 26.727 mV
    z_pre = 4.0

    # Shaded biological regions
    axB.axvspan(140.0, 180.0, color=OI["lgray"], alpha=0.45, zorder=0)
    axB.text(160.0, 0.05, "Physiological\nOXPHOS\n(140–180 mV)", ha="center", va="bottom",
             fontsize=7.6, color=OI["gray"], fontweight="bold")
    axB.axvspan(20.0, 100.0, color=OI["vermilion"], alpha=0.06, zorder=0)
    axB.text(52.0, 0.72, r"Depolarized zone" + "\n" + r"(OMA1 cleaves L-OPA1)",
             ha="center", va="top", fontsize=7.6, color="#9E3B00", fontweight="bold")

    # Rigid 85 mV step-function cliff from input_file_0.md
    psi_cliff = np.array([20.0, 85.0, 85.0, 180.0])
    j_cliff = np.array([0.0, 0.0, 1.0, 1.0])
    axB.plot(psi_cliff, j_cliff, color=OI["vermilion"], lw=2.2, ls="--",
             label=r"$\mathrm{input\_file\_0}$ rigid 85 mV cliff", zorder=4)

    # Smooth Bell-Kramers + PAM mtHsp70 ratcheting curves
    bk_specs = [
        (0.25, OI["blue"],   r"$x^\ddagger/d=0.25$ ($V_{\mathrm{char}}=26.7\ \mathrm{mV}$, 41.4% @ 85 mV)"),
        (0.50, OI["orange"], r"$x^\ddagger/d=0.50$ ($V_{\mathrm{char}}=13.4\ \mathrm{mV}$,  3.9% @ 85 mV)"),
        (0.75, OI["green"],  r"$x^\ddagger/d=0.75$ ($V_{\mathrm{char}}=\ 8.9\ \mathrm{mV}$,  0.2% @ 85 mV)"),
    ]
    for xf, col, lbl in bk_specs:
        Vc = V_kBT / (z_pre * xf)
        k_rel = np.exp((psi - 160.0) / Vc)
        J_rel = (10.0 * k_rel / (1.0 + 10.0 * k_rel)) / (10.0 / 11.0)
        axB.plot(psi, J_rel, color=col, lw=2.4, label=lbl, zorder=5)

        # Mark exact value at 85 mV
        k85 = np.exp((85.0 - 160.0) / Vc)
        J85 = (10.0 * k85 / (1.0 + 10.0 * k85)) / (10.0 / 11.0)
        axB.scatter([85.0], [J85], s=44, color=col, edgecolor="white", lw=0.8, zorder=7)

    axB.annotate(r"41.4% import persists" + "\n" + r"at 85 mV ($x^\ddagger/d=0.25$)",
                 xy=(85.0, 0.4144), xytext=(28.0, 0.47),
                 fontsize=7.7, fontweight="bold", color=OI["blue"],
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=OI["blue"], lw=0.8))

    axB.set_xlim(20.0, 180.0)
    axB.set_ylim(-0.03, 1.24)
    axB.set_xlabel(r"Inner-membrane potential magnitude, $|\Delta\Psi_m|$ (mV)")
    axB.set_ylabel(r"Relative coupled TIM23 + PAM import, $J / J(160\ \mathrm{mV})$")
    axB.set_title("Bell–Kramers TIM23 Import vs. Rigid 85 mV Cliff")
    axB.legend(loc="upper left", fontsize=7.2, borderpad=0.35, labelspacing=0.25, framealpha=0.96)

    out_path = os.path.join(OUT_DIR, "fig4_redox_dhodh_rq_phase.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = make_fig1()
    print(f"[OK] Saved {p1}")
    p2 = make_fig2()
    print(f"[OK] Saved {p2}")
    p3 = make_fig3()
    print(f"[OK] Saved {p3}")
    p4 = make_fig4()
    print(f"[OK] Saved {p4}")
    print("ALL 4 PUBLICATION FIGURES GENERATED CLEANLY.")
