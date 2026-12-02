"""
Generate Figure 13: Corrected Conservation Law III Graphical Abstract (300 DPI).
Shows:
  - Panel A: Exact multiphase lesion decomposition (Net cell-number change N_pop,
    hypertrophy gamma_hyp vs volume-conserving fusion/unjamming, host cellular
    infiltrate pi_T, and acellular water/necrosis/ECM q_T).
  - Panel B: Parameterized Kinetic Triage curves Omega(T_min) = T_min / VDT_obs
    across T_min in {48, 60, 108, 200} h (no unsupported universal 60 h floor).
  - Panel C: Conditional 7-day GBM stress test (Khalatbari 2011) sensitivity
    contours across initial precursor V_0 and T_pot (explicitly conditional).
  - Panel D: Protocol 4 dimensionally consistent 4-compartment absolute volume
    reconstruction (Delta V_i in mL, Voogt/Busch 2007 D2O + cell counts + water).
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = pathlib.Path(
    r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures\fig13_conservation_law3_graphical_abstract.png"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
})

fig = plt.figure(figsize=(17.0, 9.6), dpi=300, facecolor="white")
gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.15, 1.0],
    height_ratios=[1.05, 1.0],
    left=0.04, right=0.975, top=0.895, bottom=0.068,
    wspace=0.22, hspace=0.34,
)

fig.suptitle(
    "Conservation Law III: Separating Radiographic Lesion Expansion from Net Tumor-Cell Population Kinetics",
    fontsize=13.5, fontweight="bold", color="#0F172A", y=0.968,
)
fig.text(
    0.5, 0.933,
    "Exact multiphase volume accounting  |  Parameterized kinetic bounds Ω(T_min)  |  Conditional stress-test sensitivity  |  Dimensionally closed Protocol 4 volume ledger",
    ha="center", va="center", fontsize=9.4, color="#475569", style="italic",
)

# =====================================================================
# PANEL A (TOP LEFT): MULTIPHASE VOLUME ACCOUNTING & EXACT EQUATIONS
# =====================================================================
axA = fig.add_subplot(gs[0, 0])
axA.set_xlim(0, 10)
axA.set_ylim(0, 6.2)
axA.axis("off")
axA.set_title("A. Multiphase Volumetric Conservation & Corrected Purity Distinction",
              loc="left", fontweight="bold", color="#0F172A", pad=6)

def boxA(x, y, w, h, title, body, fc, ec, tc="#0F172A", ts=8.3, bs=7.4):
    axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.14",
                                 facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))
    axA.text(x + 0.13, y + h - 0.14, title, fontsize=ts, fontweight="bold", color=tc, va="top", zorder=4)
    axA.text(x + 0.13, y + h - 0.44, body, fontsize=bs, color="#1E293B", va="top", linespacing=1.28, zorder=4)

# 4 compartment cards in a clean 2x2 grid at top of Panel A
boxA(0.08, 4.15, 4.72, 1.85,
     "1. Net Tumor-Cell Population Change (N_pop)",
     "• Exact cell-number ODE: dN_cell/dt = k_p(1 − φ) N_cell\n"
     "• N_pop = log₂(N_f / N_0) = ∫ (1 − φ)/T_pot dt\n"
     "• Net change (birth − loss ± migration/fusion)",
     fc="#EFF6FF", ec="#2563EB", tc="#1E3A8A")

boxA(5.10, 4.15, 4.80, 1.85,
     "2. Cell-Volume Change (γ_hyp = v̄_f / v̄_0)",
     "• Viable vol: d(ln V_viab)/dt = k_p(1 − φ) + d(ln v̄_cell)/dt\n"
     "• Volume-conserving fusion (N_f v̄_f = N_0 v̄_0) → ΔV = 0\n"
     "• Unjamming alters spatial footprint/q_T, not biomass",
     fc="#F5F3FF", ec="#7C3AED", tc="#4C1D95")

boxA(0.08, 2.08, 4.72, 1.85,
     "3. Host Cellular Infiltrate (Myeloid / Stroma)",
     "• CD45+ macrophages, lymphocytes, CD31+ vessels, CAFs\n"
     "• Dilutes BOTH volume purity q_T AND DNA purity π_T\n"
     "• Candidate Fc-dependent HPD mechanism (Lo Russo '19)",
     fc="#FEF3C7", ec="#D97706", tc="#78350F")

boxA(5.10, 2.08, 4.80, 1.85,
     "4. Acellular Compartments (Water / Necrosis / ECM)",
     "• Vasogenic edema, necrotic fluid, hemorrhage, ECM\n"
     "• Drops volume purity q_T WITHOUT adding host DNA π_T!\n"
     "• MRI non-enhancing ≠ proven pure vasogenic water",
     fc="#ECFDF5", ec="#059669", tc="#064E3B")

# Bottom exact equations banner
eq_box = FancyBboxPatch((0.08, 0.12), 9.82, 1.66, boxstyle="round,pad=0.07,rounding_size=0.14",
                        facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.6, zorder=3)
axA.add_patch(eq_box)
axA.text(0.24, 1.63, "Exact Accounting Identities (Equations 1, 2 & 7):", fontsize=8.4, fontweight="bold", color="#0F172A", va="top", zorder=4)
axA.text(
    0.24, 1.24,
    r"Eq. (1):  $N_D \equiv \log_2\!\left(\frac{V_f}{V_0}\right) = N_{\mathrm{pop}} + \log_2\!\left(\frac{q_{T,0}}{q_{T,f}}\right) + \log_2 \gamma_{\mathrm{hyp}}$"
    r"       |       "
    r"Eq. (7):  $\mathrm{VAF} = \frac{f_{\mathrm{CCF}}\,c_{\mathrm{mut}}\,\pi_T}{\pi_T P_T + 2(1 - \pi_T)}$   ($\pi_T \neq q_T$)",
    fontsize=8.1, color="#1E293B", va="top", zorder=4,
)
axA.text(
    0.24, 0.56,
    r"Eq. (2):  $\frac{d\ln V_{\mathrm{viab}}}{dt} = k_p(t)[1 - \phi(t)] + \frac{d\ln \bar{v}_{\mathrm{cell}}}{dt}$"
    r"   (strictly separates population doubling from cellular hypertrophy)",
    fontsize=7.9, color="#334155", va="top", zorder=4,
)

# =====================================================================
# PANEL B (TOP RIGHT): PARAMETERIZED KINETIC TRIAGE CURVES Omega(T_min)
# =====================================================================
axB = fig.add_subplot(gs[0, 1])

vdt_d = np.logspace(np.log10(1.5), np.log10(150.0), 400)
vdt_h = vdt_d * 24.0

curves = [
    (48.0, "#1D4ED8", "-",  r"$T_{\min} = 48\,$h (2.0 d; Hoshino glioma lower tail)"),
    (60.0, "#0F766E", "--", r"$T_{\min} = 60\,$h (2.5 d; reference scenario)"),
    (108.0, "#D97706", "-.", r"$T_{\min} = 108\,$h (4.5 d; aggressive breast ref.)"),
    (200.0, "#B91C1C", ":",  r"$T_{\min} = 200\,$h (8.3 d; slow-cycling glioma ref.)"),
]

# Shade Omega > 1 zone
axB.axhspan(1.0, 12.0, color="#FEE2E2", alpha=0.42, zorder=1)
axB.axhline(1.0, color="#991B1B", lw=1.6, ls="-", zorder=2)

for Tmin, col, ls, lbl in curves:
    axB.plot(vdt_d, Tmin / vdt_h, color=col, lw=2.2, ls=ls, label=lbl, zorder=4)

# Plot empirical LUMIERE fastest growing intervals (Total max VDT=9.36d, CET max VDT=3.42d)
axB.axvline(9.36, color="#0F766E", lw=1.2, ls=":", alpha=0.8)
axB.annotate("Fastest LUMIERE\nclean Total (VDT=9.4 d)",
             xy=(9.36, 0.267), xytext=(20.0, 0.145),
             fontsize=7.3, color="#115E59", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#99F6E4", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0))
axB.plot(3.42, 60.0 / (3.42 * 24.0), "o", ms=7, color="#0F766E", markeredgecolor="white", zorder=6)
axB.annotate("Fastest LUMIERE CET\n(Pt-042, VDT=3.4 d:\nΩ₄₈=0.59, Ω₆₀=0.73)",
             xy=(3.42, 60.0 / (3.42 * 24.0)), xytext=(13.5, 1.55),
             fontsize=7.3, fontweight="bold", color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94A3B8", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0))

axB.text(132.0, 3.8, "Ω(T_min) > 1\nRequires faster cycling,\nlower purity q_T, γ_hyp > 1,\nor larger occult V_0",
         fontsize=7.6, fontweight="bold", color="#991B1B", ha="right", va="center",
         bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FCA5A5", alpha=0.94))

axB.set_xscale("log")
axB.set_yscale("log")
axB.set_xlim(1.5, 150.0)
axB.set_ylim(0.08, 10.0)
axB.set_xlabel(r"Observed Radiographic Volume Doubling Time  $\mathrm{VDT}_{\mathrm{obs}}$ (days)", fontweight="bold")
axB.set_ylabel(r"Parameterized Index  $\Omega(T_{\min}) = T_{\min} / \mathrm{VDT}_{\mathrm{obs}}$", fontweight="bold")
axB.set_title("B. Parameterized Kinetic Bounds (No Universal 60 h Constant)", loc="left", fontweight="bold", color="#0F172A", pad=6)
axB.grid(True, which="both", alpha=0.22, lw=0.6)
axB.legend(loc="lower left", fontsize=7.1, framealpha=0.94, edgecolor="#CBD5E1")

# =====================================================================
# PANEL C (BOTTOM LEFT): CONDITIONAL 7-DAY STRESS TEST (KHALATBARI 2011)
# =====================================================================
axC = fig.add_subplot(gs[1, 0])

v0_grid = np.linspace(0.10, 2.50, 220)
tpot_grid = np.linspace(36.0, 72.0, 220)
V0_m, TP_m = np.meshgrid(v0_grid, tpot_grid)

# Max cellular volume at phi=0 over 168 h -> implied non-cellular/non-mitotic % of 20 mL
v_cell_phi0 = np.minimum(20.0, V0_m * (2.0 ** (168.0 / TP_m)))
nonmit_pct_phi0 = 100.0 * (1.0 - v_cell_phi0 / 20.0)

# Also compute phi=0.50 contour for 80% non-cellular
v_cell_phi50 = np.minimum(20.0, V0_m * (2.0 ** (84.0 / TP_m)))
nonmit_pct_phi50 = 100.0 * (1.0 - v_cell_phi50 / 20.0)

cf = axC.contourf(V0_m, TP_m, nonmit_pct_phi0, levels=np.linspace(0, 100, 21), cmap="YlOrRd", alpha=0.88)
cb = fig.colorbar(cf, ax=axC, pad=0.02, aspect=22)
cb.set_label(r"Implied Non-Cellular Share of 20 mL ($\phi = 0$, %)", fontsize=8.3, fontweight="bold")

cs0 = axC.contour(V0_m, TP_m, nonmit_pct_phi0, levels=[0.1, 25, 50, 75, 90], colors="#0F172A", linewidths=1.2)
axC.clabel(cs0, fmt={0.1: "0% (φ=0)", 25: "25%", 50: "50%", 75: "75%", 90: "90%"}, fontsize=7.5, inline=True)

cs50 = axC.contour(V0_m, TP_m, nonmit_pct_phi50, levels=[80], colors="#1D4ED8", linewidths=1.8, linestyles="--")
axC.clabel(cs50, fmt={80: "80% (φ=0.5)"}, fontsize=7.6, inline=True)

# Mark illustrative reference scenario (V0=0.45 mL, Tpot=60 h)
axC.plot(0.45, 60.0, "ko", ms=7.2, markerfacecolor="white", markeredgewidth=2.0, zorder=6)
axC.annotate("Illustrative Ref.\n(V₀=0.45 mL, T_pot=60 h)\n→ 84.3% (φ=0) / 94.1% (φ=0.5)",
             xy=(0.45, 60.0), xytext=(1.15, 63.5),
             fontsize=7.3, fontweight="bold", color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#334155", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.1))

# Mark fast/large-precursor boundary where mitosis alone can reach 20 mL
axC.annotate("Mitosis-compatible\nzone if V₀ ≥ 1.2 mL\n& T_pot ≤ 42 h (φ=0)",
             xy=(2.0, 40.0), xytext=(1.42, 41.0),
             fontsize=7.3, fontweight="bold", color="#14532D",
             bbox=dict(boxstyle="round,pad=0.18", fc="#DCFCE7", ec="#16A34A", alpha=0.95))

axC.set_xlabel(r"Unmeasured Occult Precursor Viable Volume  $V_0$ (mL)", fontweight="bold")
axC.set_ylabel(r"Assumed Potential Doubling Time  $T_{\mathrm{pot}}$ (h)", fontweight="bold")
axC.set_title("C. Conditional 7-Day Stress Test (Khalatbari 2011: 20 mL in 168 h)", loc="left", fontweight="bold", color="#0F172A", pad=6)

# =====================================================================
# PANEL D (BOTTOM RIGHT): PROTOCOL 4 DIMENSIONALLY CLOSED VOLUME LEDGER
# =====================================================================
axD = fig.add_subplot(gs[1, 1])
axD.set_xlim(0, 10)
axD.set_ylim(0, 6.2)
axD.axis("off")
axD.set_title("D. Protocol 4: Dimensionally Consistent 4-Compartment Volume Ledger",
              loc="left", fontweight="bold", color="#0F172A", pad=6)

# Top warning strip (dimensional correction)
axD.add_patch(FancyBboxPatch((0.08, 5.26), 9.82, 0.72, boxstyle="round,pad=0.06,rounding_size=0.12",
                             facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.2, zorder=3))
axD.text(5.0, 5.62,
         "Dimensional Rule: NEVER compare fractional D₂O DNA label (f_new) directly against volumetric rate (ΔV/Δt).\n"
         "Reconstruct absolute compartment volume increments ΔV_i (mL) ± propagated uncertainty (σ_i).",
         fontsize=7.5, fontweight="bold", color="#991B1B", ha="center", va="center", linespacing=1.30, zorder=4)

# Four measured compartment boxes feeding into Volume Budget Bar
c_specs = [
    (0.08, 3.05, 2.30, 1.92, "1. Tumor Cells\nΔV_tum (mL)",
     "• Oral ²H₂O GC-P-IRMS\n  (Busch/Voogt '07;\n   ~10⁷ cells → resection)\n• Abs. count + loss\n• Mean vol v̄_cell", "#EFF6FF", "#2563EB", "#1E3A8A"),
    (2.58, 3.05, 2.30, 1.92, "2. Host Cells\nΔV_host (mL)",
     "• CD45+ immune\n  (CD163+/CD33+)\n• CD31+ vessels\n• Fibroblasts/CAFs\n• Abs. cell volume", "#FEF3C7", "#D97706", "#78350F"),
    (5.08, 3.05, 2.30, 1.92, "3. Non-Cellular\nΔV_nc (mL)",
     "• Wet/dry gravimetry\n  (interstitial water)\n• Necrotic debris\n• Hemorrhage\n• Extracellular matrix", "#ECFDF5", "#059669", "#064E3B"),
    (7.58, 3.05, 2.32, 1.92, "4. Calibrated MRI\nΔV_MRI (mL)",
     "• Longitudinal MRI\n  volumetry (CET+NE)\n• DCE (K^trans ≠ L_p)\n• IVIM-DWI & T2-H₂O\n  (v_e ≠ 1 − q_T)", "#F5F3FF", "#7C3AED", "#4C1D95"),
]
for x, y, w, h, t, b, fc, ec, tc in c_specs:
    axD.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                 facecolor=fc, edgecolor=ec, lw=1.3, zorder=3))
    axD.text(x + 0.10, y + h - 0.12, t, fontsize=7.8, fontweight="bold", color=tc, va="top", zorder=4)
    axD.text(x + 0.10, y + h - 0.68, b, fontsize=6.9, color="#1E293B", va="top", linespacing=1.25, zorder=4)
    axD.add_patch(FancyArrowPatch((x + w/2, 3.02), (x + w/2, 2.34), arrowstyle="-|>",
                                  mutation_scale=12, color=ec, lw=1.6, zorder=5))

# Bottom Volume Conservation Bar & Closure Equation
axD.add_patch(FancyBboxPatch((0.08, 0.15), 9.82, 2.12, boxstyle="round,pad=0.07,rounding_size=0.14",
                             facecolor="#F8FAFC", edgecolor="#0F172A", lw=1.6, zorder=3))
axD.text(5.0, 2.10,
         r"Closed Absolute Volume Ledger:   $\Delta V_{\mathrm{MRI}} = \Delta V_{\mathrm{tum,cell}} + \Delta V_{\mathrm{host,cell}} + \Delta V_{\mathrm{water/nec/ECM}} \pm \sigma_{\mathrm{prop}}$",
         fontsize=8.1, fontweight="bold", color="#0F172A", ha="center", va="top", zorder=4)

# Illustrative stacked horizontal bar showing partition
bar_y, bar_h = 1.12, 0.56
segs = [
    (0.45, 2.15, "#3B82F6", "ΔV_tum\n(Mitosis+v̄)"),
    (2.60, 2.35, "#F59E0B", "ΔV_host\n(Myeloid/Stroma)"),
    (4.95, 4.60, "#10B981", "ΔV_non-cellular\n(Water / Necrosis / Hemorrhage / ECM)"),
]
for sx, sw, col, lbl in segs:
    axD.add_patch(FancyBboxPatch((sx, bar_y), sw, bar_h, boxstyle="square,pad=0.0",
                                 facecolor=col, edgecolor="white", lw=1.5, alpha=0.88, zorder=4))
    axD.text(sx + sw/2, bar_y + bar_h/2, lbl, fontsize=7.0, fontweight="bold", color="white",
             ha="center", va="center", zorder=5)

axD.text(5.0, 0.56,
         "Variance-Based Sample Size (α = 0.01, ≥90% Power, Δ = 25% share):  n = 9 (SD = 15%), 13 (20%), 19 (25%), 25 (30%)\n"
         "Pilot variance run calibrates final enrollment; resection cohorts satisfy Voogt 2007 (~10⁷ cell) GC-P-IRMS input",
         fontsize=7.1, color="#334155", ha="center", va="center", linespacing=1.32, zorder=4)

fig.savefig(OUT_PATH, dpi=300)
plt.close(fig)
print(f"Saved Conservation Law III Graphical Abstract to: {OUT_PATH}")
