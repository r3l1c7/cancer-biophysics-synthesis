"""
Generate Figure 12: Corrected CNMAT Master Schematic (300 DPI).
Publication-grade layout with zero clipping or text overlap.
"""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = pathlib.Path(
    r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures\fig12_cnmat_master_schematic.png"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
})

fig = plt.figure(figsize=(17.2, 9.8), dpi=300, facecolor="white")

gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.26, 1.0],
    height_ratios=[1.10, 1.0],
    left=0.025, right=0.978, top=0.895, bottom=0.062,
    wspace=0.20, hspace=0.33,
)

fig.suptitle(
    "Coupled Non-Equilibrium Morphogenetic Attractor Theory (CNMAT): Corrected Cross-Paper Architecture & Signed Cusp Geometry",
    fontsize=13.4, fontweight="bold", color="#0F172A", y=0.968,
)
fig.text(
    0.5, 0.933,
    "Explicit evidential tiers separating experimentally established links (solid) from testable hypotheses (dashed)  |  Nondimensionalized continuum fields  |  Signed 2D fold-overshoot",
    ha="center", va="center", fontsize=9.5, color="#475569", style="italic",
)

# =====================================================================
# PANEL A: CROSS-PAPER ARCHITECTURE & EVIDENTIAL TIERS
# =====================================================================
axA = fig.add_subplot(gs[:, 0])
axA.set_xlim(0, 10)
axA.set_ylim(0, 10)
axA.axis("off")
axA.set_title(
    "A. Four Nondimensionalized Fields, Paper 1 → Paper 2 Coupling & Evidential Tiers",
    loc="left", fontweight="bold", color="#0F172A", pad=8,
)

def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#0F172A", lw=1.5, ls="-", tsize=8.6, bsize=7.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.16",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + 0.14, y + h - 0.16, title, fontsize=tsize, fontweight="bold",
            color=title_color, va="top", ha="left", zorder=4)
    ax.text(x + 0.14, y + h - 0.44, body, fontsize=bsize, color="#1E293B",
            va="top", ha="left", linespacing=1.30, zorder=4)

def draw_arrow(ax, p1, p2, color, ls="-", lw=1.9, rad=0.0, label=None, lx=0, ly=0):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=13,
        color=color, linestyle=ls, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx, ly, label, fontsize=7.3, fontweight="bold",
            color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, lw=0.6, alpha=0.95),
            zorder=6,
        )

# Top Legend Strip
leg_box = FancyBboxPatch((0.08, 9.24), 9.80, 0.58, boxstyle="round,pad=0.05,rounding_size=0.12",
                         facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=2)
axA.add_patch(leg_box)
axA.plot([0.35, 1.05], [9.53, 9.53], color="#1D4ED8", lw=2.3, ls="-", zorder=4)
axA.text(1.18, 9.53, "Experimentally Established Link", fontsize=8.1, fontweight="bold", color="#1E3A8A", va="center")
axA.plot([4.65, 5.35], [9.53, 9.53], color="#C2410C", lw=2.3, ls="--", zorder=4)
axA.text(5.48, 9.53, "Candidate Testable Hypothesis (Pre-Registered)", fontsize=8.1, fontweight="bold", color="#9A3412", va="center")

# --- LAYER 1 (TOP): PAPER 1 ---
p1_frame = FancyBboxPatch((0.08, 7.05), 9.80, 1.98, boxstyle="round,pad=0.06,rounding_size=0.15",
                          facecolor="#EFF6FF", edgecolor="#60A5FA", linewidth=1.2, zorder=1)
axA.add_patch(p1_frame)
axA.text(0.24, 8.91, "PAPER 1: Intercellular Organelle Trafficking & Hypoxic Redox Foundation",
         fontsize=8.5, fontweight="bold", color="#1E40AF", va="top")

draw_box(
    axA, 0.24, 7.20, 4.46, 1.40,
    "1. Organelle Flux  J_mito  (Active Ratchet)",
    "• Brinkman/Starling/Bilayer No-Go (F_P ≤ 0.13–4.2 pN)\n"
    "• Modality I: Miro1/TLN2/motors + Ca²⁺ arrest (BVP)\n"
    "• Modality II: Substrate-anchored FAM3C+ MoVes",
    fc="white", ec="#2563EB", title_color="#1E3A8A",
)
draw_box(
    axA, 5.10, 7.20, 4.62, 1.40,
    "2. Hypoxic Redox  c_succ(O₂, UQH₂, SDH, Fum, RQ)",
    "• ESTABLISHED: Hypoxic UQH₂ → rev-SDH → DHODH\n"
    "• ESTABLISHED: Endogenous RQ in select tissues (Valeros '25)\n"
    "• HYPOTHESIS: Tumor RQ & unknown mammalian synthesis",
    fc="white", ec="#2563EB", title_color="#1E3A8A",
)
draw_arrow(axA, (4.76, 7.90), (5.06, 7.90), color="#1D4ED8", ls="-", lw=2.0)

# --- BAND BETWEEN LAYER 1 & LAYER 2 (Nondimensionalization Banner) ---
nd_box = FancyBboxPatch((0.85, 6.20), 8.26, 0.44, boxstyle="round,pad=0.04,rounding_size=0.10",
                        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=0.9, zorder=4)
axA.add_patch(nd_box)
axA.text(
    4.98, 6.42,
    r"Nondimensionalized Fields $\tilde{\Phi}_i = (\Phi_i - \Phi_{i,0})/\sigma_i$   |   "
    r"FW Action: $S[\tilde{\mathbf{\Phi}}] = \frac{1}{2}\iint \|\partial_t\tilde{\mathbf{\Phi}} - \mathbf{F}\|_{\mathbf{D}^{-1}}^2\,d\mathbf{r}\,dt$",
    fontsize=7.6, color="#1E293B", fontweight="bold", ha="center", va="center", zorder=5,
)

# --- LAYER 2: THREE ACTIVE FIELDS ---
draw_box(
    axA, 0.12, 4.54, 3.04, 1.40,
    "Field 1: Tissue Mechanics",
    "• Stress σ_mech, obs. q = P/√A\n"
    "• Xenium 150µm blocks (δ=+0.32–0.56)\n"
    "• Planar Voronoi <z>=5.98 (p_c≈0.50)",
    fc="#F0FDF4", ec="#16A34A", title_color="#14532D",
)
draw_box(
    axA, 3.46, 4.54, 3.04, 1.40,
    "Field 2: Bioelectric Poise",
    "• Transmembrane V_mem & G_gap\n"
    "• Kir2.1 override of KRAS (Levin)\n"
    "• Must calibrate [Cl⁻]_i & E_Cl directly",
    fc="#FAF5FF", ec="#9333EA", title_color="#581C87",
)
draw_box(
    axA, 6.80, 4.54, 3.04, 1.40,
    "Field 3: Chromatin / PcG",
    "• PRC1/PRC2, TET, KDM6A/B\n"
    "• Drosophila PRC1 latch (ΔBIC=+45)\n"
    "• Mouse MEF EZHIP vs H3K27M",
    fc="#FFFBEB", ec="#D97706", title_color="#78350F",
)

# Arrows from Paper 1 into Fields cleanly in the outer channels (x=0.42 and x=9.54, zero overlap with banner!)
draw_arrow(axA, (0.42, 7.05), (0.42, 6.00), color="#C2410C", ls="--", lw=1.8,
           label="β_mito J_mito", lx=1.55, ly=6.84)
draw_arrow(axA, (9.54, 7.05), (9.54, 6.00), color="#C2410C", ls="--", lw=1.9,
           label="c_succ ⊣ TET/KDM", lx=8.25, ly=6.84)

# --- LAYER 2B: NON-PRIVILEGED GENOME + REDOX-CHROMATIN BRIDGE ---
draw_box(
    axA, 0.38, 2.86, 4.44, 1.24,
    "Co-Equal Control Vector: Somatic Genome  θ_DNA",
    "• Major causal component — NOT sovereign alone\n"
    "• Normal bladder dN/dS 2.8–12.4× > BLCA; NOTCH1 70.8%\n"
    "• PCAWG: 17.9% no annot. coding driver (HR=0.99 [0.68–1.44])",
    fc="#F1F5F9", ec="#475569", title_color="#0F172A", bsize=7.3,
)
draw_box(
    axA, 5.10, 2.86, 4.74, 1.24,
    "Field 4 → Chromatin Bridge (Redox–Hysteresis)",
    "• ESTABLISHED: mM succinate ⊣ α-KG dioxygenases (TET/KDM)\n"
    "• HYPOTHESIS (α_r > 0): Hypoxic rev-SDH succinate locks PcG\n"
    "  and widens mechanical hysteresis Δh_hyst ∝ A_int^(3/2)",
    fc="#FFF7ED", ec="#C2410C", title_color="#9A3412", ls="--", bsize=7.3,
)
draw_arrow(axA, (8.35, 4.52), (7.60, 4.14), color="#C2410C", ls="--", lw=1.9)

# --- LAYER 3 (BOTTOM): PAPER 2 PHENOMENOLOGICAL CUSP ---
cusp_box = FancyBboxPatch((0.08, 0.14), 9.80, 2.22, boxstyle="round,pad=0.06,rounding_size=0.15",
                          facecolor="#F8FAFC", edgecolor="#0F172A", linewidth=1.7, zorder=2)
axA.add_patch(cusp_box)
axA.text(0.24, 2.25, "PAPER 2: Phenomenological Codimension-2 Cusp Reduction",
         fontsize=8.6, fontweight="bold", color="#0F172A", va="top")
axA.text(5.85, 2.25, "(Organizing-Center Hypothesis: f = f_s = f_ss = 0, f_sss ≠ 0)",
         fontsize=7.6, style="italic", color="#475569", va="top")

axA.text(
    0.24, 1.84,
    r"$\mathbf{A_{int}}$ (Bistability Depth): "
    r"$A_{\mathrm{int}} = a_0 + \alpha_{\mathrm{tis}}\tilde{\mu}_{\mathrm{tis}} - \alpha_{\mathrm{PRC2}}\tilde{\mu}_{\mathrm{PRC2}} + \alpha_r\,\tilde{c}_{\mathrm{succ}}(\mathrm{O}_2,\mathrm{UQH}_2,\mathrm{SDH},\mathrm{Fum},\mathrm{RQ},\tilde{J}_{\mathrm{mito}}) + \alpha_{\mathrm{DNA}}\tilde{\mu}_{\mathrm{DNA,stab}}$",
    fontsize=7.35, color="#1E293B", va="top",
)
axA.text(
    0.24, 1.36,
    r"$\mathbf{h_{eff}}$ (Tilt Field):  "
    r"$h_{\mathrm{eff}} = h_0 + \beta_{\mathrm{field}}\tilde{\mu}_{\mathrm{field}} + \beta_{\mathrm{bio}}\tilde{\mu}_{V_{\mathrm{mem}}} + \beta_{\mathrm{epi}}\tilde{\mu}_{\mathrm{epi}} + \beta_{\mathrm{mito}}\tilde{J}_{\mathrm{mito}} + \beta_{\mathrm{DNA}}\tilde{\mu}_{\mathrm{DNA}}$",
    fontsize=7.45, color="#1E293B", va="top",
)
axA.text(
    0.24, 0.88,
    r"Reduced 1D Slow Dynamics:  $\tau_0\,\dot{s} = -s^3 + A_{\mathrm{int}}\,s + h_{\mathrm{eff}}$",
    fontsize=7.8, color="#0F172A", fontweight="bold", va="top",
)
axA.text(
    0.24, 0.48,
    r"Paper 3 Macroscopic Anchor:  Conservation Law III ($\Omega_{60}$, LUMIERE T2/FLAIR, oral $^{2}\mathrm{H}_2\mathrm{O}$ GC-P-IRMS)",
    fontsize=7.5, color="#334155", fontweight="bold", va="top",
)

# Coupling arrows into Bottom Cusp Box (cleanly routed in open vertical gutters: x=0.18, x=4.96, x=2.60, x=7.45!)
draw_arrow(axA, (0.18, 4.52), (0.18, 2.40), color="#1D4ED8", ls="-", lw=1.8)
draw_arrow(axA, (4.96, 4.52), (4.96, 2.40), color="#C2410C", ls="--", lw=1.7)
draw_arrow(axA, (2.60, 2.84), (2.60, 2.40), color="#1D4ED8", ls="-", lw=1.9)
draw_arrow(axA, (7.45, 2.84), (7.45, 2.40), color="#C2410C", ls="--", lw=2.0,
           label="α_r (Test: Arm 3A-i)", lx=8.72, ly=2.62)

# =====================================================================
# PANEL B (TOP RIGHT): SIGNED 2D (A_int, h_eff) CUSP CONTROL PLANE
# =====================================================================
axB = fig.add_subplot(gs[0, 1])

A_vals = np.linspace(0.0, 2.3, 400)
h_crit = (2.0 / (3.0 * np.sqrt(3.0))) * (A_vals ** 1.5)

axB.fill_between(A_vals, h_crit, 1.58, color="#FEE2E2", alpha=0.58, label="Monostable Malignant ($s_+$ only)")
axB.fill_between(A_vals, -h_crit, h_crit, color="#FEF3C7", alpha=0.68, label="Bistable Hysteresis Zone ($s_-, s_+$)")
axB.fill_between(A_vals, -1.58, -h_crit, color="#DCFCE7", alpha=0.58, label="Monostable Homeostatic ($s_-$ only)")

axB.plot(A_vals, h_crit, color="#B91C1C", lw=2.3)
axB.plot(A_vals, -h_crit, color="#15803D", lw=2.3)
axB.axhline(0, color="#64748B", lw=0.8, ls=":")
axB.plot(0, 0, "ko", ms=5.5, zorder=6)
axB.annotate("Organizing\ncenter (0,0)", xy=(0.02, 0.03), xytext=(0.24, 0.72),
             fontsize=7.6, fontweight="bold", color="#0F172A", ha="center",
             arrowprops=dict(arrowstyle="->", color="#334155", lw=1.1))

axB.text(1.52, 1.25, r"Upper fold $+h_{\mathrm{crit}} = +\frac{2}{3\sqrt{3}}A_{\mathrm{int}}^{3/2}$" + "\n(+h reinforces malignancy)",
         fontsize=7.6, fontweight="bold", color="#991B1B", ha="center",
         bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#FCA5A5", alpha=0.93))
axB.text(1.50, -1.30, r"Lower fold $-h_{\mathrm{crit}} = -\frac{2}{3\sqrt{3}}A_{\mathrm{int}}^{3/2}$" + "\n(Signed reversal: $h_{\mathrm{eff}} < -h_{\mathrm{crit}}$)",
         fontsize=7.6, fontweight="bold", color="#166534", ha="center",
         bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#86EFAC", alpha=0.93))

# Baseline malignant point (A0=1.5, h0=+0.30)
A0, h0 = 1.50, 0.30
axB.plot(A0, h0, marker="s", ms=7.2, color="#991B1B", markeredgecolor="white", markeredgewidth=1.0, zorder=8)
axB.text(A0 + 0.06, h0 + 0.07, r"Malignant $(A_0, h_0)$", fontsize=7.9, fontweight="bold", color="#7F1D1D")

# Failed single-axis path (clean FancyArrowPatch, no oversized head!)
arr_fail = FancyArrowPatch((1.50, 0.24), (1.50, -0.58), arrowstyle="-|>", mutation_scale=13,
                           color="#DC2626", lw=2.1, ls="--", zorder=7)
axB.add_patch(arr_fail)
axB.text(1.94, -0.18, "Single-axis therapy:\nstalls in ghost\n($\\tau_{\\mathrm{rel}} \\propto \\epsilon^{-1/2}$)",
         fontsize=7.4, color="#991B1B", ha="center",
         bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", alpha=0.92))

# Successful signed 2D overshoot trajectory (loop lowering A_int and crossing -h_crit)
t_seg = np.linspace(0, 1, 80)
A_path = A0 - 0.58 * np.sin(np.pi * t_seg)
h_path = h0 - 1.24 * np.sin(np.pi * t_seg) - 0.10 * np.sin(2 * np.pi * t_seg)
axB.plot(A_path[:42], h_path[:42], color="#15803D", lw=2.3, zorder=7)
axB.plot(A_path[41:], h_path[41:], color="#0D9488", lw=2.0, ls=":", zorder=7)

# Sleek directional arrowheads on 2D path
axB.add_patch(FancyArrowPatch((A_path[22], h_path[22]), (A_path[26], h_path[26]),
                              arrowstyle="-|>", mutation_scale=13, color="#15803D", lw=2.0, zorder=8))
axB.add_patch(FancyArrowPatch((A_path[60], h_path[60]), (A_path[64], h_path[64]),
                              arrowstyle="-|>", mutation_scale=13, color="#0D9488", lw=2.0, zorder=8))

axB.text(0.46, -0.96, "Signed 2D overshoot:\n$h_{\\mathrm{eff}}(t) < -h_{\\mathrm{crit}}(A_{\\mathrm{int}}(t))$\n+ hold $s(T_{\\mathrm{tx}}) < s_u(A_0,h_0)$",
         fontsize=7.4, fontweight="bold", color="#14532D", ha="center",
         bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#4ADE80", alpha=0.95))

axB.set_xlim(-0.04, 2.30)
axB.set_ylim(-1.58, 1.58)
axB.set_xlabel(r"Intrinsic Attractor Depth  $A_{\mathrm{int}}$", fontweight="bold")
axB.set_ylabel(r"Symmetry-Breaking Tilt Field  $h_{\mathrm{eff}}$", fontweight="bold")
axB.set_title("B. Exact Signed 2D Cusp Control Plane (Proposition IV)", loc="left", fontweight="bold", color="#0F172A", pad=8)
axB.grid(True, alpha=0.22, lw=0.6)
axB.legend(loc="upper left", fontsize=7.2, framealpha=0.93, edgecolor="#CBD5E1")

# =====================================================================
# PANEL C (BOTTOM RIGHT): 1D EFFECTIVE POTENTIAL & BASIN OCCUPANCY
# =====================================================================
axC = fig.add_subplot(gs[1, 1])

s = np.linspace(-1.75, 1.85, 500)
U_base = 0.25 * s**4 - 0.5 * A0 * s**2 - h0 * s
A_tx, h_tx = 1.0, -0.95
U_tx = 0.25 * s**4 - 0.5 * A_tx * s**2 - h_tx * s

roots = np.sort(np.real(np.roots([1.0, 0.0, -A0, -h0])))
s_minus, s_u, s_plus = roots[0], roots[1], roots[2]
U_sm = 0.25 * s_minus**4 - 0.5 * A0 * s_minus**2 - h0 * s_minus
U_su = 0.25 * s_u**4 - 0.5 * A0 * s_u**2 - h0 * s_u
U_sp = 0.25 * s_plus**4 - 0.5 * A0 * s_plus**2 - h0 * s_plus

tx_roots = np.roots([1.0, 0.0, -A_tx, -h_tx])
s_tx_min = float(np.real(tx_roots[np.argmin(np.abs(np.imag(tx_roots)))]))
U_tx_min = 0.25 * s_tx_min**4 - 0.5 * A_tx * s_tx_min**2 - h_tx * s_tx_min

axC.axvspan(-1.75, s_u, color="#DCFCE7", alpha=0.35, zorder=1)
axC.axvspan(s_u, 1.85, color="#FEE2E2", alpha=0.28, zorder=1)
axC.axvline(s_u, color="#475569", lw=1.4, ls="--", zorder=2)

axC.plot(s, U_base, color="#1E293B", lw=2.3, label=r"Baseline / Post-withdrawal $U(s; A_0=1.5, h_0=+0.30)$", zorder=4)
axC.plot(s, U_tx, color="#15803D", lw=2.1, ls="-.", label=r"Active signed overshoot $U(s; A_{\mathrm{tx}}=1.0, h_{\mathrm{tx}}=-0.95)$", zorder=4)

axC.plot(s_plus, U_sp, "o", ms=7.8, color="#B91C1C", markeredgecolor="white", zorder=6)
axC.plot(s_u, U_su, "^", ms=7.4, color="#475569", markeredgecolor="white", zorder=6)
axC.plot(s_minus, U_sm, "o", ms=7.8, color="#15803D", markeredgecolor="white", zorder=6)
axC.plot(s_tx_min, U_tx_min, "D", ms=7.0, color="#047857", markeredgecolor="white", zorder=6)

axC.annotate(f"Malignant well\n$s_+ = {s_plus:+.2f}$", xy=(s_plus, U_sp), xytext=(0.95, -1.42),
             fontsize=7.6, fontweight="bold", color="#991B1B", ha="center",
             arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1))
axC.annotate(f"Unstable separatrix\n$s_u(A_0,h_0) = {s_u:+.2f}$", xy=(s_u, U_su), xytext=(0.48, 0.72),
             fontsize=7.6, fontweight="bold", color="#334155", ha="center",
             arrowprops=dict(arrowstyle="->", color="#334155", lw=1.1))
axC.annotate(f"Homeostatic well\n$s_- = {s_minus:+.2f}$", xy=(s_minus, U_sm), xytext=(-1.12, 0.78),
             fontsize=7.6, fontweight="bold", color="#166534", ha="center",
             arrowprops=dict(arrowstyle="->", color="#166534", lw=1.1))
axC.annotate("Durable reversal requires\n$s(T_{\\mathrm{tx}}) < s_u(A_0, h_0)$\nbefore drug withdrawal",
             xy=(s_tx_min, U_tx_min), xytext=(-0.48, -1.72),
             fontsize=7.4, fontweight="bold", color="#065F46", ha="center",
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#34D399", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2))

axC.text(-1.68, 1.38, r"Homeostatic basin $\mathcal{B}_-$", fontsize=7.6, fontweight="bold", color="#166534")
axC.text(1.78, 1.38, r"Malignant basin $\mathcal{B}_+$", fontsize=7.6, fontweight="bold", color="#991B1B", ha="right")

axC.set_xlim(-1.75, 1.85)
axC.set_ylim(-2.15, 1.65)
axC.set_xlabel(r"Reduced Slow Coordinate  $s$  ($q - q^*$, $\Delta V_{\mathrm{mem}}$, H3K27me3 loss)", fontweight="bold")
axC.set_ylabel(r"1D Effective Potential  $U(s)$", fontweight="bold")
axC.set_title("C. 1D Effective Potential (Non-Equilibrium) & Post-Withdrawal Basin",
              loc="left", fontweight="bold", color="#0F172A", pad=8)
axC.grid(True, alpha=0.22, lw=0.6)
axC.legend(loc="lower right", fontsize=7.0, framealpha=0.94, edgecolor="#CBD5E1")

fig.savefig(OUT_PATH, dpi=300)
plt.close(fig)
print(f"Regenerated clean Figure 12: {OUT_PATH}")
