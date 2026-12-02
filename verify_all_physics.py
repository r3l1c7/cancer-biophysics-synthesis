"""
Comprehensive Numerical & Symbolic Biophysics Audit Script (v2 — Full Audit)
============================================================================
Audits BOTH the original manuscript (Somatic Mitotic Falsification Criterion &
Poroelastic-Electrophoretic Siphon) AND the adversarial critique (Sections 1-5),
explicitly breaks Einstellung against BOTH SMT dogma AND sloppy anti-SMT physics,
audits Experiment 1 (Osmotic Clamp vs Direct Hydrostatic Clamp), audits reverse-SDH
(fumarate respiration) / rhodoquinone bioenergetics, and derives & numerically solves
co-equal Codimension-2 Cusp Model A and Polarized Ratchet + Ca2+/Miro1 Diode Model B.

Author: Computational Biophysics Audit Subagent
"""

import numpy as np
from scipy import integrate, special, linalg
import sympy as sp

# Physical constants (CODATA 2018)
R_GAS = 8.314462618      # J / (mol * K)
K_B = 1.380649e-23       # J / K
E_CHG = 1.602176634e-19  # C
F_FARADAY = 96485.33212  # C / mol
T_PHYS = 310.15          # K (37.0 C)
RT = R_GAS * T_PHYS      # 2578.7306 J / mol
KBT = K_B * T_PHYS       # 4.282083e-21 J = 4.282083 pN*nm
V_W = 18.015e-6          # m^3 / mol (molar volume of water)
V_W_37C = 18.136e-6      # m^3 / mol at 37 C (rho = 993.3 kg/m^3)

def banner(title):
    print("\n" + "=" * 84)
    print(f" {title}")
    print("=" * 84)


def krogh_time_exact(R0, Rf, Tpot_d, phi_min, phi_max, Rc):
    """Exact closed-form integral of dt = (3 Tpot / ln 2) * dR / [R * (1 - phi(R))]."""
    a_min = 1.0 - phi_min
    a_max = 1.0 - phi_max
    I = (1.0 / a_min) * np.log(Rf / R0) + \
        ((a_min - a_max) / (2.0 * a_min * a_max)) * \
        np.log((a_min * Rc**2 + a_max * Rf**2) / (a_min * Rc**2 + a_max * R0**2))
    return (3.0 * Tpot_d / np.log(2.0)) * I


def solve_annular_brinkman(a, r0, kappa, mu=1.0):
    """Exact Bessel-function annular Brinkman-Stokes flow & shear stress at r = a."""
    lam = np.sqrt(kappa)
    ba, b0 = a / lam, r0 / lam
    M = np.array([
        [np.exp(ba - b0) * special.i0e(ba), special.k0e(ba)],
        [special.i0e(b0), np.exp(ba - b0) * special.k0e(b0)]
    ])
    C1_s, C2_s = linalg.solve(M, np.array([-1.0, -1.0]))
    term_I = C1_s * (b0 * special.i1e(b0) - ba * np.exp(ba - b0) * special.i1e(ba))
    term_K = -C2_s * (b0 * np.exp(ba - b0) * special.k1e(b0) - ba * special.k1e(ba))
    Q_anal = (np.pi * kappa / mu) * ((r0**2 - a**2) + 2.0 * lam**2 * (term_I + term_K))
    du_dr_a = (kappa / (mu * lam)) * (C1_s * np.exp(ba - b0) * special.i1e(ba) - C2_s * special.k1e(ba))
    return Q_anal, mu * du_dr_a


def get_protocol1_params():
    """Canonical two-cell Kedem-Katchalsky + Brinkman TNT parameters (T-cell + Tumor cell)."""
    R1_0, gamma1 = 3.8e-6, 1.0e-3
    R2_0, gamma2 = 20.0e-6, 0.15e-3
    V1_0 = (4.0 / 3.0) * np.pi * R1_0**3
    V2_0 = (4.0 / 3.0) * np.pi * R2_0**3
    f_osm = 0.70
    Vb1, Vb2 = (1.0 - f_osm) * V1_0, (1.0 - f_osm) * V2_0
    Pi_iso = 300.0 * RT
    n1_RT = (Pi_iso + 2.0 * gamma1 / R1_0) * (V1_0 - Vb1)
    n2_RT = (Pi_iso + 2.0 * gamma2 / R2_0) * (V2_0 - Vb2)
    Lp = (100e-6) * V_W / RT
    r_TNT, L_TNT, mu_w = 180e-9, 20e-6, 0.002
    kappa = 0.1 * (30e-9)**2
    beta = r_TNT / np.sqrt(kappa)
    R_TNT_Brink = (L_TNT * mu_w) / (np.pi * r_TNT**2 * kappa * (special.iv(2, beta) / special.iv(0, beta)))
    R_TNT_Pois_aq = 8.0 * mu_w * L_TNT / (np.pi * r_TNT**4)
    R_TNT_Manu = 8.0 * 1.0 * L_TNT / (np.pi * r_TNT**4)
    return dict(
        R1_0=R1_0, gamma1=gamma1, R2_0=R2_0, gamma2=gamma2,
        V1_0=V1_0, V2_0=V2_0, Vb1=Vb1, Vb2=Vb2,
        Pi_iso=Pi_iso, n1_RT=n1_RT, n2_RT=n2_RT, Lp=Lp,
        r_TNT=r_TNT, L_TNT=L_TNT, mu_w=mu_w,
        R_TNT_Brink=R_TNT_Brink, R_TNT_Pois_aq=R_TNT_Pois_aq, R_TNT_Manu=R_TNT_Manu,
    )


def sim_2cell_protocol1(P_ext1, P_ext2, Pi_e1, Pi_e2, R_TNT, sigma_TNT=0.0, t_end=60.0, t_eval=None):
    """Coupled Kedem-Katchalsky + Brinkman TNT two-cell ODE simulator."""
    p = get_protocol1_params()
    gamma1, gamma2 = p['gamma1'], p['gamma2']
    V1_0, V2_0, Vb1, Vb2 = p['V1_0'], p['V2_0'], p['Vb1'], p['Vb2']
    n1_RT, n2_RT, Lp = p['n1_RT'], p['n2_RT'], p['Lp']

    def rhs(t, y):
        V1, V2 = y
        R1 = (3.0 * V1 / (4.0 * np.pi))**(1.0 / 3.0)
        R2 = (3.0 * V2 / (4.0 * np.pi))**(1.0 / 3.0)
        P1, P2 = P_ext1 + 2.0 * gamma1 / R1, P_ext2 + 2.0 * gamma2 / R2
        Pi1, Pi2 = n1_RT / (V1 - Vb1), n2_RT / (V2 - Vb2)
        J1 = 4.0 * np.pi * R1**2 * Lp * ((Pi1 - Pi_e1) - (P1 - P_ext1))
        J2 = 4.0 * np.pi * R2**2 * Lp * ((Pi2 - Pi_e2) - (P2 - P_ext2))
        Q12 = ((P1 - P2) - sigma_TNT * (Pi1 - Pi2)) / R_TNT
        return [J1 - Q12, J2 + Q12]

    sol = integrate.solve_ivp(rhs, [0.0, t_end], [V1_0, V2_0], method='Radau',
                              t_eval=t_eval, rtol=1e-11, atol=1e-24)
    V1_arr, V2_arr = sol.y[0], sol.y[1]
    R1_arr = (3.0 * V1_arr / (4.0 * np.pi))**(1.0 / 3.0)
    R2_arr = (3.0 * V2_arr / (4.0 * np.pi))**(1.0 / 3.0)
    P1_arr = P_ext1 + 2.0 * gamma1 / R1_arr
    P2_arr = P_ext2 + 2.0 * gamma2 / R2_arr
    Pi1_arr = n1_RT / (V1_arr - Vb1)
    Pi2_arr = n2_RT / (V2_arr - Vb2)
    Q12_arr = ((P1_arr - P2_arr) - sigma_TNT * (Pi1_arr - Pi2_arr)) / R_TNT
    return dict(
        t=sol.t,
        dV1=(V1_arr[-1] - V1_0) / V1_0 * 100.0,
        dV2=(V2_arr[-1] - V2_0) / V2_0 * 100.0,
        dP_intra=P1_arr[-1] - P2_arr[-1],
        dPi=Pi1_arr[-1] - Pi2_arr[-1],
        Q12=Q12_arr[-1],
        dP_intra_trace=P1_arr - P2_arr,
        dV1_trace=(V1_arr - V1_0) / V1_0 * 100.0,
        dV2_trace=(V2_arr - V2_0) / V2_0 * 100.0,
        Q12_trace=Q12_arr,
    )


def solve_tnt_bvp(Ca_don, Ca_rec, F_hyd_pN, Kd=0.75, G_TLN2=1.0,
                  k_on_p0=0.40, k_on_m0=0.08, v0_f=0.50, v0_r=0.30,
                  L=20.0, N=200, F_stall=18.0, D0=0.005,
                  k_base=0.05, k_max=2.0, n_Hill=2.0):
    """1D 3-state advection-reaction-diffusion BVP for Polarized Ratchet + Ca2+/Miro1 Sink Diode."""
    dx = L / N
    x = np.linspace(0.0, L, N + 1)
    v_p = v0_f * np.clip(1.0 + F_hyd_pN / F_stall, 0.0, 1.2)
    v_m = v0_r * np.clip(1.0 - F_hyd_pN / F_stall, 0.0, 1.2)

    lam_Ca = 3.0
    Ca_x = 0.10 + (Ca_don - 0.10) * np.exp(-x / lam_Ca) + (Ca_rec - 0.10) * np.exp(-(L - x) / lam_Ca)
    if np.isinf(Kd):
        hill = np.zeros_like(Ca_x)
        p_eng = np.ones_like(Ca_x)
    else:
        hill = (Ca_x**n_Hill) / (Kd**n_Hill + Ca_x**n_Hill)
        p_eng = 1.0 - hill

    k_off = k_base + k_max * hill
    k_on_p = k_on_p0 * p_eng
    k_on_m = k_on_m0 * p_eng

    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    M_dim = 3 * (N + 1)
    A = sparse.lil_matrix((M_dim, M_dim))
    b = np.zeros(M_dim)
    ip = lambda i: i
    im = lambda i: (N + 1) + i
    i0 = lambda i: 2 * (N + 1) + i

    A[ip(0), ip(0)] = 1.0
    b[ip(0)] = G_TLN2 * p_eng[0]
    for i in range(1, N + 1):
        A[ip(i), ip(i)] = v_p / dx + k_off[i]
        A[ip(i), ip(i - 1)] = -v_p / dx
        A[ip(i), i0(i)] = -k_on_p[i]

    A[im(N), im(N)] = 1.0
    b[im(N)] = G_TLN2 * p_eng[N]
    for i in range(0, N):
        A[im(i), im(i)] = v_m / dx + k_off[i]
        A[im(i), im(i + 1)] = -v_m / dx
        A[im(i), i0(i)] = -k_on_m[i]

    A[i0(0), i0(0)] = 1.0
    b[i0(0)] = G_TLN2 * (1.0 - p_eng[0]) * 0.1
    A[i0(N), i0(N)] = 1.0
    b[i0(N)] = G_TLN2 * (1.0 - p_eng[N]) * 0.1
    for i in range(1, N):
        A[i0(i), i0(i - 1)] = -D0 / dx**2
        A[i0(i), i0(i)] = 2.0 * D0 / dx**2 + k_on_p[i] + k_on_m[i]
        A[i0(i), i0(i + 1)] = -D0 / dx**2
        A[i0(i), ip(i)] = -k_off[i]
        A[i0(i), im(i)] = -k_off[i]

    sol = spsolve(A.tocsc(), b)
    rp, rm, r0 = sol[0:N+1], sol[N+1:2*(N+1)], sol[2*(N+1):3*(N+1)]
    mid = N // 2
    J_mid = v_p * rp[mid] - v_m * rm[mid] - D0 * (r0[mid+1] - r0[mid-1]) / (2.0 * dx)
    return J_mid, v_p, v_m


# ==============================================================================
# PART 1: TIER I CLINICAL KINETICS AUDITS (BREAKING BOTH SMT & ANTI-SMT BIAS)
# ==============================================================================
def audit_tier1():
    banner("PART 1: TIER I CLINICAL KINETICS AUDITS")

    # --------------------------------------------------------------------------
    # 1.1 Dataset 1: Gartner et al. (NEJM 1996) - Surgeon Palmar Inoculation
    # --------------------------------------------------------------------------
    print("\n--- 1.1 Dataset 1: Gartner et al. (1996) ---")
    dt_d = 150.0
    dt_h = dt_d * 24.0
    Df = 30.0  # mm
    Rf = 15.0  # mm
    Vf = (np.pi / 6.0) * Df**3  # 14137.17 mm^3
    print(f"Final mass: Df = {Df} mm -> Vf = {Vf:.2f} mm^3 = {Vf/1000:.3f} cm^3")

    for D0 in [0.05, 0.10, 0.25]:
        V0 = (np.pi / 6.0) * D0**3
        n_cells = V0 / 1e-6  # v_cell = 1000 um^3 = 1e-6 mm^3
        ND = 3.0 * np.log2(Df / D0)
        VDT_d = dt_d / ND
        VDT_h = dt_h / ND
        print(f"\n  D0 = {D0:.2f} mm (V0 = {V0:.3e} mm^3, ~{n_cells:.1f} cells):")
        print(f"    N_D = {ND:.4f} doublings | VDT_obs = {VDT_d:.3f} d ({VDT_h:.2f} h)")
        for Tpot in [91.2, 108.0, 60.0, 45.6]:
            Om_tot = Tpot / VDT_h
            Om_80 = Om_tot / (1.0 - 0.80)
            Om_88 = Om_tot / (1.0 - 0.88)
            print(f"    Tpot={Tpot:5.1f} h: Omega_tot(phi=0)={Om_tot:.4f} | "
                  f"Omega(phi=0.80)={Om_80:.3f} | Omega(phi=0.88)={Om_88:.3f}")

    # Verify manuscript constant-phi corpse-retention identity
    print("\n  Manuscript constant-phi corpse-retention check (mu_clear = 0):")
    for phi in [0.80, 0.88]:
        for Tpot in [91.2, 108.0]:
            N_vert = (dt_h / Tpot) * (1.0 - phi)
            D_eff = np.log2((2.0**N_vert - phi) / (1.0 - phi))
            print(f"    phi={phi:.2f}, Tpot={Tpot:5.1f} h: N_vert={N_vert:.2f}, "
                  f"log2[(2^N_vert - phi)/(1-phi)] = {D_eff:.2f} doublings")

    # --------------------------------------------------------------------------
    # 1.1b Exact Krogh State-Dependent Attrition ODE + Provenance of Critique's 84/126/159.6 d
    # --------------------------------------------------------------------------
    print("\n--- 1.1b Exact Krogh State-Dependent Attrition ODE (Analytical + Numerical) ---")
    R_sym, Rc_sym, amin_sym, amax_sym = sp.symbols('R Rc a_min a_max', positive=True)
    integrand_sym = (Rc_sym**2 + R_sym**2) / (R_sym * (amin_sym * Rc_sym**2 + amax_sym * R_sym**2))
    antideriv_sym = sp.simplify(sp.integrate(integrand_sym, R_sym))
    print(f"  Symbolic antiderivative: {antideriv_sym}")

    phi_min, phi_max, qT = 0.15, 0.85, 0.40

    print("\n  [Audit of Critique's Claimed 84.0 / 126.0 / 159.6 d (ratio = 42.00 * Tpot)]:")
    # Test 4 interpretations of R(t) and initial/final conditions!
    # Interp 1: R = R_total, R0 = D0/2, Rf = 15 mm (V_viab = qT * V_tot throughout)
    # Interp 2: V_viab(0) = pi/6 D0^3, V_tot = V_viab/qT => R0_tot = (D0/2)/qT^(1/3), Rf_tot = 15 mm
    # Interp 3: R = R_viable = (3 V_viab / 4pi)^(1/3) in phi(R), from R_viab(0)=D0/2 to R_viab(f)=15*qT^(1/3)=11.052 mm
    # Interp 4: Dynamic V_tot = V_viab + V_dead (mu_clear = 0), V_viab(0)=pi/6 D0^3, stop at V_tot = Vf
    for D0 in [0.10, 0.05]:
        R0 = D0 / 2.0
        R0_tot = R0 / (qT**(1.0 / 3.0))
        Rf_viab = Rf * (qT**(1.0 / 3.0))
        for Rc in [2.0, 3.0]:
            t1 = [krogh_time_exact(R0, Rf, Tp, phi_min, phi_max, Rc) for Tp in [2.0, 3.0, 3.8]]
            t2 = [krogh_time_exact(R0_tot, Rf, Tp, phi_min, phi_max, Rc) for Tp in [2.0, 3.0, 3.8]]
            t3 = [krogh_time_exact(R0, Rf_viab, Tp, phi_min, phi_max, Rc) for Tp in [2.0, 3.0, 3.8]]
            print(f"    D0={D0:.2f}mm, Rc={Rc:.1f}mm (Tpot=2.0 / 3.0 / 3.8 d):")
            print(f"      Interp 1 (R_tot: {R0:.3f}->{Rf:.1f} mm):       {t1[0]:6.2f} / {t1[1]:6.2f} / {t1[2]:6.2f} d (mult={t1[0]/2:.2f})")
            print(f"      Interp 2 (R_tot: {R0_tot:.3f}->{Rf:.1f} mm):       {t2[0]:6.2f} / {t2[1]:6.2f} / {t2[2]:6.2f} d (mult={t2[0]/2:.2f})")
            print(f"      Interp 3 (R_viab:{R0:.3f}->{Rf_viab:.2f} mm):     {t3[0]:6.2f} / {t3[1]:6.2f} / {t3[2]:6.2f} d (mult={t3[0]/2:.2f})")

    # Check exact Rc that reproduces 84.0 / 126.0 / 159.6 d (mult = 42.0) under Interp 1 & 2 & 3!
    from scipy.optimize import brentq
    Rc_match_1 = brentq(lambda rc: krogh_time_exact(0.05, 15.0, 2.0, 0.15, 0.85, rc) - 84.0, 0.5, 20.0)
    Rc_match_2 = brentq(lambda rc: krogh_time_exact(0.05/0.4**(1/3), 15.0, 2.0, 0.15, 0.85, rc) - 84.0, 0.5, 20.0)
    Rc_match_3 = brentq(lambda rc: krogh_time_exact(0.05, 15.0*0.4**(1/3), 2.0, 0.15, 0.85, rc) - 84.0, 0.5, 20.0)
    print(f"    Exact Rc needed for 84.0/126.0/159.6 d (D0=0.10mm): Interp1={Rc_match_1:.2f} mm | "
          f"Interp2={Rc_match_2:.2f} mm | Interp3(R_viab)={Rc_match_3:.2f} mm")

    # Dynamic Necrosis-Coupled ODE (mu_clear = 0 vs 0.05/d)
    print("\n  [Case C: Dynamic V_tot = V_viable + V_dead (no artificial qT=0.4 at t=0), D0=0.10 mm, Rc=3.0 mm]:")
    V0_10 = (np.pi / 6.0) * 0.10**3
    for mu_c in [0.0, 0.05]:
        res_s = []
        for Tp in [2.0, 3.0, 3.8]:
            Kp = np.log(2.0) / Tp
            def rhs_d(t, y):
                Vv, Vd = y
                R = (3.0 * (Vv + Vd) / (4.0 * np.pi))**(1.0 / 3.0)
                phi = phi_min + (phi_max - phi_min) * R**2 / (R**2 + 3.0**2)
                return [Kp * (1.0 - phi) * Vv, Kp * phi * Vv - mu_c * Vd]
            ev_d = lambda t, y: (y[0] + y[1]) - Vf
            ev_d.terminal = True
            sol = integrate.solve_ivp(rhs_d, [0, 2000], [V0_10, 0.0], events=ev_d, rtol=1e-11, atol=1e-15)
            Vv_f, Vd_f = sol.y_events[0][0]
            res_s.append(f"Tp={Tp:.1f}d -> {sol.t_events[0][0]:.2f}d (qT_f={Vv_f/(Vv_f+Vd_f):.2f})")
        print(f"    mu_clear={mu_c:.2f}/d: " + " | ".join(res_s))

    # BREAKING SMT EINSTELLUNG: Allogeneic Immune Attrition Audit in Gartner (1996)!
    print("\n  [BREAKING SMT BIAS — Gartner Allogeneic Immune Attrition Sweep (Immunocompetent Host!)]:")
    print("  Critique assumed phi_min = 0.15, silently ignoring MHC-mismatched allogeneic NK/CD8+ killing!")
    print("  Sweep phi_min in {0.15, 0.40, 0.60, 0.75} (phi_max=0.85, Rc=3.0 mm, D0=0.10 mm, Interp 2 qT=0.40):")
    R0_tot10 = 0.05 / (0.40**(1.0 / 3.0))
    for pmin in [0.15, 0.40, 0.60, 0.75]:
        ts = [krogh_time_exact(R0_tot10, Rf, Tp, pmin, 0.85, 3.0) for Tp in [2.0, 3.0, 3.8]]
        # Also if host leukocyte/stroma makes up 75% of final mass (qT = 0.25 -> viable target smaller!)
        R0_q25 = 0.05 / (0.25**(1.0 / 3.0))
        ts25 = [krogh_time_exact(R0_q25, Rf, Tp, pmin, 0.85, 3.0) for Tp in [2.0, 3.0, 3.8]]
        print(f"    phi_min={pmin:.2f}: (qT=0.40) {ts[0]:6.1f} / {ts[1]:6.1f} / {ts[2]:6.1f} d  |  "
              f"(qT=0.25, 75% host/ECM) {ts25[0]:6.1f} / {ts25[1]:6.1f} / {ts25[2]:6.1f} d")

    # Avascular Greenspan Shell Constraint
    print("\n  [Case D: Avascular Greenspan Shell (delta_rim=0.20 mm, NO internal vessels) vs Angiogenic Co-option]:")
    delta_rim = 0.20
    for Tp in [2.0, 3.0, 3.8]:
        Kp = np.log(2.0) / Tp
        def solve_gr(phi_r):
            def rhs(t, y):
                Vt = y[0]
                R = (3.0 * Vt / (4.0 * np.pi))**(1.0 / 3.0)
                Vs = Vt if R <= delta_rim else (4.0 / 3.0) * np.pi * (R**3 - (R - delta_rim)**3)
                return [Kp * (1.0 - phi_r) * Vs]
            ev = lambda t, y: y[0] - Vf
            ev.terminal = True
            return integrate.solve_ivp(rhs, [0, 20000], [V0_10], events=ev, rtol=1e-10).t_events[0][0]
        print(f"    Tpot={Tp:.1f}d (avascular): phi_rim=0.15 -> {solve_gr(0.15):6.1f} d | phi_rim=0.85 -> {solve_gr(0.85):7.1f} d")

    # --------------------------------------------------------------------------
    # 1.2 Dataset 2: Interval Breast Cancer (180 d -> 30 mm)
    # --------------------------------------------------------------------------
    print("\n--- 1.2 Dataset 2: Interval Breast Cancer (180 d -> 30 mm) ---")
    dt_b = 180.0 * 24.0
    for D0 in [0.20, 1.0, 2.0, 3.0]:
        ND = 3.0 * np.log2(30.0 / D0)
        VDT_h = dt_b / ND
        print(f"  D0={D0:4.2f} mm: N_D={ND:5.2f} | VDT={VDT_h/24:5.2f} d ({VDT_h:6.1f} h) | "
              f"Om_tot(300h)={300/VDT_h:.3f} | Om_tot(108h)={108/VDT_h:.3f} | "
              f"Om_tot(72h)={72/VDT_h:.3f} | Om_tot(48h)={48/VDT_h:.3f}")

    # --------------------------------------------------------------------------
    # 1.3 Dataset 3A: Szankai (2025) 35 d & Khalatbari (2011) 7 d — Biophysical Compartment Budget
    # --------------------------------------------------------------------------
    print("\n--- 1.3 Dataset 3A: Szankai (35 d) & Khalatbari (7 d) Compartment Decomposition ---")
    Vf_sz = (np.pi / 6.0) * 39.0 * 32.0 * 32.0 / 1000.0  # 20.9104 mL
    V0_diff = 0.015 * 30.0  # 0.45 mL
    print(f"  Szankai ellipsoid: 39x32x32 mm -> Vf = {Vf_sz:.4f} mL")
    for label, Vf_v in [("Viable 10.0 mL (48% of 20.91 mL)", 10.0), ("Full 20.91 mL (100% solid)", Vf_sz)]:
        ND = np.log2(Vf_v / V0_diff)
        VDT_d = 35.0 / ND
        VDT_h = VDT_d * 24.0
        print(f"  0.45 mL -> {label} in 35 d: ND={ND:.4f}, VDT={VDT_d:.2f} d ({VDT_h:.1f} h)")
        for Tp in [60.0, 200.0]:
            print(f"    Tpot={Tp:5.1f}h: Om_tot={Tp/VDT_h:.3f} | Om(phi=0.5)={Tp/(VDT_h*0.5):.3f} | Om(phi=0.8)={Tp/(VDT_h*0.2):.3f}")

    # Quantitative Non-Mitotic Volume Budget for 7-day Khalatbari GBM (168 h, 20 mL lesion)!
    # Even at Tpot = 60 h and phi = 0, 7 days allows at most 168/60 = 2.80 doublings (6.96x expansion).
    # From 0.45 mL diffuse precursor -> max viable clonal volume = 0.45 * 6.96 = 3.13 mL (15.7% of 20 mL)!
    # At realistic phi = 0.50 -> 1.40 doublings (2.64x) -> max 1.19 mL (5.9% of 20 mL)!
    # Remaining 84% - 94% (~17-19 mL) MUST be non-mitotic: BBB Starling vasogenic edema + hemorrhage/cyst + myeloid influx!
    # Check Starling BBB edema rate: disrupted GBM capillary Lp_BBB ~ 1e-13 m/(s*Pa) (100x intact tight BBB ~ 1e-15 m/(s*Pa)),
    # microvascular surface area S/V ~ 100 cm^2/cm^3 -> in 10 cm^3 bed S = 0.1 m^2, net dP = 15 mmHg = 2000 Pa:
    # Q_edema = Lp_BBB * S * dP = 1e-13 * 0.1 * 2000 = 2e-11 m^3/s = 1.728 mL/day -> 12.10 mL in 7 days!
    max_mult_60_0 = 2.0**(168.0 / 60.0)
    max_mult_60_50 = 2.0**(168.0 * 0.5 / 60.0)
    Q_edema_mL_d = (1.0e-13 * 0.10 * 2000.0) * 1e6 * 86400.0
    print(f"\n  7-Day Khalatbari GBM (20 mL in 168 h) Quantitative Mitotic vs Non-Mitotic Budget:")
    print(f"    Max clonal fold-expansion at Tpot=60h: phi=0 -> {max_mult_60_0:.2f}x (3.13 mL = 15.7%) | "
          f"phi=0.50 -> {max_mult_60_50:.2f}x (1.19 mL = 5.9%)")
    print(f"    => 84%-94% (~17-19 mL) MUST be non-mitotic (BBB Starling edema, hemorrhage/cyst, myeloid influx, hypertrophy)!")
    print(f"    Starling disrupted-BBB edema flux (Lp=1e-13 m/s/Pa, S=0.1 m^2, dP=2 kPa): {Q_edema_mL_d:.2f} mL/day "
          f"({Q_edema_mL_d*7:.1f} mL in 7 d — easily supplies the missing edema/cyst volume without alien biology!)")

    # --------------------------------------------------------------------------
    # 1.4 Dataset 4 (HPD) - TGR Nonlinearity Bug Audit
    # --------------------------------------------------------------------------
    print("\n--- 1.4 Dataset 4: Anti-PD-1 HPD — Exact TGR = 100*(exp(TG)-1) Audit ---")
    for TGR_pre in [20.0, 30.0]:
        TG_pre = np.log(1.0 + TGR_pre / 100.0)
        VDT_pre_d = (np.log(2.0) / TG_pre) * 30.0
        TGR_post = 20.7 * TGR_pre
        TG_post = np.log(1.0 + TGR_post / 100.0)
        VDT_post_ex = (np.log(2.0) / TG_post) * 30.0
        VDT_post_naive = VDT_pre_d / 20.7
        print(f"  TGR_pre={TGR_pre:.0f}%/mo (VDT_pre={VDT_pre_d:.1f}d) -> 20.7x TGR = {TGR_post:.1f}%/mo:")
        print(f"    EXACT TG speedup = {TG_post/TG_pre:.2f}x (NOT 20.7x!) -> EXACT VDT_post = {VDT_post_ex:.2f} d ({VDT_post_ex*24:.1f} h) "
              f"[Manuscript naive: {VDT_post_naive:.2f} d]")
        print(f"    EXACT Om_tot(150h) = {150/(VDT_post_ex*24):.3f} | Om(150h, phi=0.8) = {150/(VDT_post_ex*24*0.2):.2f} | "
              f"Om(60h, phi=0.8) = {60/(VDT_post_ex*24*0.2):.2f}")

    # --------------------------------------------------------------------------
    # 1.5 Dataset 5: Gingras et al. (2021)
    # --------------------------------------------------------------------------
    print("\n--- 1.5 Dataset 5: Gingras et al. (2021) (Recipient Liver Ki-67 = 70%) ---")
    for D0 in [0.50, 2.0, 4.0]:
        ND = 3.0 * np.log2(50.0 / D0)
        VDT_56 = (56.0 * 24.0) / ND
        print(f"  D0={D0:.2f}mm -> 50mm in 56 d: ND={ND:5.2f}, VDT={VDT_56:5.1f}h | "
              f"Om_tot(200h)={200/VDT_56:.2f} | Om_tot(60h)={60/VDT_56:.2f} | Om_tot(47h)={47/VDT_56:.2f} | Om_tot(36h)={36/VDT_56:.2f}")
    print("  Krogh ODE under tacrolimus/MMF immunosuppression (phi_min=0.05, phi_max=0.75, Rc=3.0mm, D0=0.50->50mm):")
    for Tp_h in [36.0, 47.0, 60.0]:
        print(f"    Tpot={Tp_h:4.1f} h -> {krogh_time_exact(0.25, 25.0, Tp_h/24.0, 0.05, 0.75, 3.0):.1f} d")


# ==============================================================================
# PART 2: TIER II SIPHON FAILURES 1-4 + REVERSE-SDH / RHODOQUINONE AUDIT
# ==============================================================================
def audit_tier2():
    banner("PART 2: TIER II SIPHON FAILURES 1-4 & REVERSE-SDH BIOENERGETICS")

    r_TNT, a_mito, L_TNT, L_m = 180e-9, 150e-9, 20e-6, 1.0e-6
    h_gap = r_TNT - a_mito
    L_tube = L_TNT - L_m
    dP_Lap = 380.0

    # --- 2.1 Failure 1 Horn 1: Starling Leakage ---
    print("\n--- 2.1 Failure 1 Horn 1: Starling Leakage (lambda_hyd) ---")
    for Pf_um_s in [50.0, 100.0, 200.0]:
        Lp = (Pf_um_s * 1e-6) * V_W / RT
        print(f"  Pf={Pf_um_s:5.1f} um/s (Lp={Lp:.3e} m/s/Pa):")
        for mu_eff in [0.5, 1.0, 5.0]:
            lam = np.sqrt(r_TNT**3 / (16.0 * mu_eff * Lp))
            print(f"    Poiseuille mu_eff={mu_eff:3.1f} Pa*s: lam={lam*1e6:6.2f} um | "
                  f"exp(-10/lam)={np.exp(-10e-6/lam):.3f}, 1/cosh(10/lam)={1/np.cosh(10e-6/lam):.3f} | "
                  f"exp(-20/lam)={np.exp(-20e-6/lam):.3f}, 1/cosh(20/lam)={1/np.cosh(20e-6/lam):.3f}")
    # Also check thin TNT (r = 100 nm) and Brinkman aqueous (mu_w = 2 mPa*s)
    Lp_100 = (100e-6) * V_W / RT
    print("  Brinkman aqueous solvent (mu_w=2 mPa*s, Pf=100 um/s) for r_TNT=180 nm vs 100 nm:")
    for r_t in [180e-9, 100e-9]:
        for xi_nm in [15.0, 30.0, 50.0]:
            kappa = 0.1 * (xi_nm * 1e-9)**2
            b = r_t / np.sqrt(kappa)
            C_ax = (np.pi * r_t**2 * kappa / 0.002) * (special.iv(2, b) / special.iv(0, b))
            lam_B = np.sqrt(C_ax / (2.0 * np.pi * r_t * Lp_100))
            print(f"    r={r_t*1e9:3.0f}nm, xi={xi_nm:2.0f}nm: lam_Brink={lam_B*1e6:6.2f} um | exp(-20/lam)={np.exp(-20e-6/lam_B):.3f}")

    # --- 2.2 Failure 1 Horn 2: Exact Brinkman vs Darcy vs Poiseuille ---
    print("\n--- 2.2 Failure 1 Horn 2: Exact Brinkman-Stokes vs Darcy ---")
    mu_ref = 1.0
    R_tube_Pois = 8.0 * mu_ref * L_tube / (np.pi * r_TNT**4)
    R_gap_lub = 6.0 * mu_ref * L_m / (np.pi * a_mito * h_gap**3)
    R_gap_Stokes = L_m / ((np.pi / (8.0 * mu_ref)) * (r_TNT**4 - a_mito**4 - (r_TNT**2 - a_mito**2)**2 / np.log(r_TNT / a_mito)))
    A_cap = np.pi * a_mito**2
    A_eff_exact = np.pi * (r_TNT**2 - a_mito**2) / (2.0 * np.log(r_TNT / a_mito))

    def solve_annular_brinkman(a, r0, kappa, mu=1.0):
        lam = np.sqrt(kappa)
        ba, b0 = a / lam, r0 / lam
        M = np.array([
            [np.exp(ba - b0) * special.i0e(ba), special.k0e(ba)],
            [special.i0e(b0), np.exp(ba - b0) * special.k0e(b0)]
        ])
        C1_s, C2_s = linalg.solve(M, np.array([-1.0, -1.0]))
        term_I = C1_s * (b0 * special.i1e(b0) - ba * np.exp(ba - b0) * special.i1e(ba))
        term_K = -C2_s * (b0 * np.exp(ba - b0) * special.k1e(b0) - ba * special.k1e(ba))
        Q_anal = (np.pi * kappa / mu) * ((r0**2 - a**2) + 2.0 * lam**2 * (term_I + term_K))
        du_dr_a = (kappa / (mu * lam)) * (C1_s * np.exp(ba - b0) * special.i1e(ba) - C2_s * special.k1e(ba))
        return Q_anal, mu * du_dr_a

    for xi_nm in [15.0, 30.0, 50.0]:
        kappa = 0.1 * (xi_nm * 1e-9)**2
        beta = r_TNT / np.sqrt(kappa)
        ratio_B = (beta**2 / 8.0) / (1.0 - 2.0 * special.iv(1, beta) / (beta * special.iv(0, beta)))
        ratio_D = beta**2 / 8.0
        R_tB = R_tube_Pois * ratio_B
        R_tD = R_tube_Pois * ratio_D
        Q_aB, tau_a = solve_annular_brinkman(a_mito, r_TNT, kappa, mu_ref)
        R_gB = L_m / Q_aB
        a_2A = R_gB / (R_gB + R_tB)
        a_2B = R_gap_Stokes / (R_gap_Stokes + R_tB)
        a_2C = R_gap_lub / (R_gap_lub + R_tD)
        print(f"  xi={xi_nm:2.0f}nm (beta={beta:5.2f}): R_tB/R_P={ratio_B:6.2f}x (Darcy {ratio_D:6.2f}x), R_gB/R_S={R_gB/R_gap_Stokes:.2f}x")
        print(f"    2A (Actin in tube+gap): alpha={a_2A*100:5.2f}%, F_cap=+{a_2A*A_cap*dP_Lap*1e12:5.2f} pN, "
              f"F_tot=+{a_2A*(A_cap+2*np.pi*a_mito*tau_a)*dP_Lap*1e12:5.2f} pN")
        print(f"    2B (Cleared gap+Brink): alpha={a_2B*100:5.2f}%, F_cap=+{a_2B*A_cap*dP_Lap*1e12:5.2f} pN, "
              f"F_tot=+{a_2B*A_eff_exact*dP_Lap*1e12:5.2f} pN")
        print(f"    2C (Critique Darcy):    alpha={a_2C*100:5.2f}%, F_cap=+{a_2C*A_cap*dP_Lap*1e12:5.2f} pN")

    # --- 2.3 Failure 2: Compliant Bilayer & Marangoni ---
    print("\n--- 2.3 Failure 2: Compliant Bilayer & Marangoni Shear ---")
    kappa_b = 20.0 * KBT
    print(f"  kappa_b = 20 kBT = {kappa_b:.3e} J; sigma=1.0 mN/m -> r_eq={np.sqrt(kappa_b/2e-3)*1e9:.2f} nm, P_wall={1e-3/r_TNT:.1f} Pa")
    print(f"  sigma=0.05 mN/m (lipid) -> r_eq={np.sqrt(kappa_b/1e-4)*1e9:.2f} nm, P_wall={0.05e-3/r_TNT:.1f} Pa (< 380 Pa!)")
    print(f"  Gap bulge 30 -> 100 nm: R_gap drops {(100/30)**3:.2f}x; alpha_Pois: 91.1% -> 21.65%; "
          f"alpha_Brink(xi=30nm, cleared): 15.64% -> {(R_gap_Stokes/(100/30)**3)/(R_gap_Stokes/(100/30)**3 + R_tube_Pois*50.14)*100:.2f}% "
          f"(F_cap = +{(R_gap_Stokes/(100/30)**3)/(R_gap_Stokes/(100/30)**3 + R_tube_Pois*50.14)*A_cap*dP_Lap*1e12:.2f} pN!)")
    A_lat = 2.0 * np.pi * a_mito * L_m
    print(f"  Marangoni 100%-coupled upper bound: d_sigma=0.05 mN/m -> {A_lat*(0.05e-3/L_TNT)*1e12:.2f} pN | "
          f"d_sigma=0.85 mN/m -> {A_lat*(0.85e-3/L_TNT)*1e12:.2f} pN")

    # --- 2.4 Failure 3: Kedem-Katchalsky Osmotic Equilibration & Lactate ---
    print("\n--- 2.4 Failure 3: Kedem-Katchalsky Osmotic Time & Lactate ---")
    Pi_0 = 300.0 * RT
    Pi_lac = 10.0 * RT
    print(f"  Pi_0 = {Pi_0:,.1f} Pa | 10 mM lactate = {Pi_lac:,.2f} Pa ({Pi_lac/380:.2f}x 380 Pa)")
    for R_um in [3.8, 20.0]:
        taus = [R_um*1e-6 / (3.0 * ((Pf*1e-6)*V_W/RT) * Pi_0) for Pf in [50.0, 200.0]]
        print(f"  R={R_um:4.1f} um: tau_osm(Pf=50..200 um/s) = {taus[1]:.2f} - {taus[0]:.2f} s "
              f"[f_osm=0.7: {0.7*taus[1]:.2f} - {0.7*taus[0]:.2f} s]")

    # --- 2.5 Failure 4: TIM23 Bell-Kramers + Reverse-SDH / Rhodoquinone Thermodynamics ---
    print("\n--- 2.5 Failure 4: TIM23 Bell-Kramers & Reverse-SDH / Rhodoquinone Audit ---")
    V_kBT = KBT / E_CHG * 1000.0  # 26.727 mV
    print(f"  Bell-Kramers (z=+4, d=5 nm, kBT/e={V_kBT:.2f} mV):")
    for xf in [0.25, 0.50, 0.75]:
        Vc = V_kBT / (4.0 * xf)
        k85 = np.exp((85.0 - 160.0) / Vc)
        J85 = (10.0 * k85 / (1.0 + 10.0 * k85)) / (10.0 / 11.0)
        print(f"    x_ts/d={xf:.2f} (V_char={Vc:5.2f} mV): at 85 mV, k/k(160)={k85:.3e}, coupled TIM23+PAM J/J(160)={J85:.4f}")

    # Reverse-SDH (Fumarate Respiration, Spinelli et al. Science 2021) & Rhodoquinone Thermodynamics!
    # Standard biochemical redox potentials E_m' (pH 7.0, 2e- transfers):
    #   DHO / Orotate (DHODH):       E_m' = -252 mV (range -250 to -270 mV)
    #   Fumarate / Succinate (SDH):  E_m' = +30 mV
    #   Ubiquinone (CoQ / CoQH2):    E_m' = +65 mV (in IMM; +100 mV in aqueous)
    #   Rhodoquinone (RQ / RQH2):    E_m' = -63 mV
    print("\n  [Bioenergetic Audit: DHODH -> Reverse-SDH (Fumarate Respiration, Spinelli 2021) & Rhodoquinone]:")
    n_e = 2.0
    RT_over_nF_mV = (RT / (n_e * F_FARADAY)) * 1000.0  # 13.36 mV per ln unit (30.77 mV per decade!)
    Em_DHO = -252.0
    Em_Fum = +30.0
    Em_CoQ = +65.0
    Em_RQ = -63.0

    # Overall reaction 1: DHO + Fumarate -> Orotate + Succinate (via CoQ or RQ!)
    dEm_overall = Em_Fum - Em_DHO  # +282 mV! Strongly exergonic!
    dG0_overall = -n_e * F_FARADAY * (dEm_overall * 1e-3) / 1000.0  # kJ/mol
    # Step 2 (CoQH2 + Fumarate -> CoQ + Succinate via reverse-SDH):
    dEm_CoQ_Fum = Em_Fum - Em_CoQ  # -35 mV (mildly endergonic at standard 1:1!)
    dG0_CoQ_Fum = -n_e * F_FARADAY * (dEm_CoQ_Fum * 1e-3) / 1000.0
    # Required [CoQH2]/[CoQ] * [Fum]/[Succ] ratio for reverse-SDH to become exergonic (dG < 0):
    K_eq_CoQ_Fum = np.exp(-dG0_CoQ_Fum * 1000.0 / RT)  # ([CoQ][Succ])/([CoQH2][Fum]) at eq
    req_ratio_CoQ = 1.0 / K_eq_CoQ_Fum  # required ([CoQH2]/[CoQ])*([Fum]/[Succ]) > req_ratio_CoQ!
    # With Rhodoquinone (RQH2 + Fumarate -> RQ + Succinate):
    dEm_RQ_Fum = Em_Fum - Em_RQ  # +93 mV (spontaneously exergonic even at 1:1!)
    dG0_RQ_Fum = -n_e * F_FARADAY * (dEm_RQ_Fum * 1e-3) / 1000.0

    print(f"    Overall DHODH + Reverse-SDH (DHO + Fumarate -> Orotate + Succinate):")
    print(f"      Delta E_m' = +{dEm_overall:.0f} mV -> Delta G^0' = {dG0_overall:.2f} kJ/mol (STRONGLY EXERGONIC!)")
    print(f"    Intermediate step via Ubiquinone (CoQH2 + Fumarate -> CoQ + Succinate):")
    print(f"      Delta E_m' = {dEm_CoQ_Fum:+.0f} mV -> Delta G^0' = {dG0_CoQ_Fum:+.2f} kJ/mol")
    print(f"      Reversal threshold: ([CoQH2]/[CoQ]) * ([Fum]/[Succ]) > {req_ratio_CoQ:.2f}")
    print(f"      -> In hypoxic/CIII-blocked cells where CoQ pool is 90-98% reduced ([CoQH2]/[CoQ] = 9 to 49),")
    print(f"         reverse-SDH is thermodynamically EXERGONIC even at [Fum]/[Succ] = {req_ratio_CoQ/20:.2f} (1:1 to 1:1.5)!")
    print(f"    Intermediate step via Rhodoquinone (RQH2 + Fumarate -> RQ + Succinate):")
    print(f"      Delta E_m' = {dEm_RQ_Fum:+.0f} mV -> Delta G^0' = {dG0_RQ_Fum:+.2f} kJ/mol (spontaneously exergonic; K_eq = {np.exp(-dG0_RQ_Fum*1000/RT):.0f}!)")
    print(f"    => FALSIFIES manuscript claim that Complex III/IV loss creates an absolute DHODH pyrimidine deadlock;")
    print(f"       reverse-SDH (Spinelli et al., Science 2021) sustains DHODH until fumarate/aspartate is depleted!")


# ==============================================================================
# PART 3: CRITICAL AUDIT OF EXPERIMENT 1 (OSMOTIC vs HYDROSTATIC CLAMP)
# ==============================================================================
def audit_experiment1():
    banner("PART 3: CRITICAL AUDIT OF EXPERIMENT 1 (OSMOTIC vs HYDROSTATIC CLAMP)")

    R1_0, gamma1 = 3.8e-6, 1.0e-3
    R2_0, gamma2 = 20.0e-6, 0.15e-3
    V1_0 = (4.0 / 3.0) * np.pi * R1_0**3
    V2_0 = (4.0 / 3.0) * np.pi * R2_0**3
    f_osm = 0.70
    Vb1, Vb2 = (1.0 - f_osm) * V1_0, (1.0 - f_osm) * V2_0
    Pi_iso = 300.0 * RT
    n1_RT = (Pi_iso + 2.0 * gamma1 / R1_0) * (V1_0 - Vb1)
    n2_RT = (Pi_iso + 2.0 * gamma2 / R2_0) * (V2_0 - Vb2)
    Lp = (100e-6) * V_W / RT

    r_TNT, L_TNT, mu_w = 180e-9, 20e-6, 0.002
    kappa = 0.1 * (30e-9)**2
    beta = r_TNT / np.sqrt(kappa)
    R_TNT_Brink = (L_TNT * mu_w) / (np.pi * r_TNT**2 * kappa * (special.iv(2, beta) / special.iv(0, beta)))
    R_TNT_Pois_aq = 8.0 * mu_w * L_TNT / (np.pi * r_TNT**4)
    R_TNT_Manu = 8.0 * 1.0 * L_TNT / (np.pi * r_TNT**4)

    def sim_2cell(P_ext1, P_ext2, Pi_e1, Pi_e2, R_TNT, sigma_TNT=0.0):
        def rhs(t, y):
            V1, V2 = y
            R1 = (3.0 * V1 / (4.0 * np.pi))**(1.0 / 3.0)
            R2 = (3.0 * V2 / (4.0 * np.pi))**(1.0 / 3.0)
            P1, P2 = P_ext1 + 2.0 * gamma1 / R1, P_ext2 + 2.0 * gamma2 / R2
            Pi1, Pi2 = n1_RT / (V1 - Vb1), n2_RT / (V2 - Vb2)
            J1 = 4.0 * np.pi * R1**2 * Lp * ((Pi1 - Pi_e1) - (P1 - P_ext1))
            J2 = 4.0 * np.pi * R2**2 * Lp * ((Pi2 - Pi_e2) - (P2 - P_ext2))
            Q12 = ((P1 - P2) - sigma_TNT * (Pi1 - Pi2)) / R_TNT
            return [J1 - Q12, J2 + Q12]
        sol = integrate.solve_ivp(rhs, [0, 60.0], [V1_0, V2_0], method='Radau', rtol=1e-11, atol=1e-24)
        V1_f, V2_f = sol.y[:, -1]
        R1_f, R2_f = (3.0*V1_f/(4*np.pi))**(1/3), (3.0*V2_f/(4*np.pi))**(1/3)
        P1_f, P2_f = P_ext1 + 2*gamma1/R1_f, P_ext2 + 2*gamma2/R2_f
        Pi1_f, Pi2_f = n1_RT/(V1_f - Vb1), n2_RT/(V2_f - Vb2)
        Q12_f = ((P1_f - P2_f) - sigma_TNT * (Pi1_f - Pi2_f)) / R_TNT
        return dict(dV1=(V1_f-V1_0)/V1_0*100, dV2=(V2_f-V2_0)/V2_0*100,
                    dP_intra=P1_f-P2_f, dPi=Pi1_f-Pi2_f, Q12=Q12_f)

    # Case A: Critique's +2 mOsm step on donor bath
    rA0 = sim_2cell(0.0, 0.0, Pi_iso + 2.0*RT, Pi_iso, R_TNT_Brink, sigma_TNT=0.0)
    rA1 = sim_2cell(0.0, 0.0, Pi_iso + 2.0*RT, Pi_iso, R_TNT_Brink, sigma_TNT=1.0)
    print(f"  [CASE A — Critique's +2 mOsm Donor Bath Step, P_ext1=P_ext2=0]:")
    print(f"    Open TNT (sigma=0): dV1={rA0['dV1']:+.3f}%, dP_intra={rA0['dP_intra']:+.2f} Pa (WRONG SIGN! +0.95 Pa shift, NOT -5,000 Pa!)")
    print(f"    Semiperm (sigma=1): dV1={rA1['dV1']:+.3f}%, dP_intra={rA1['dP_intra']:+.2f} Pa, Q_TNT={rA1['Q12']*1e18:+.3f} um^3/s")
    print(f"    Small-ion diffusion relaxation across 20 um TNT: tau_diff = L^2/(2*1e-9) = 0.200 s")

    # Case B: Rescued Protocol 1 (Direct Trans-Chamber Hydrostatic Head, Isotonic Matched Baths)
    print(f"\n  [CASE B — RESCUED PROTOCOL 1: Direct Hydrostatic Head P_ext2 - P_ext1 = +1,000 Pa & +5,000 Pa]:")
    for dP_ext in [1000.0, 5000.0]:
        for name, Rt in [("Brinkman(30nm)", R_TNT_Brink), ("AqPoiseuille", R_TNT_Pois_aq), ("Manu(1Pa*s)", R_TNT_Manu)]:
            rB = sim_2cell(0.0, dP_ext, Pi_iso, Pi_iso, Rt, sigma_TNT=0.0)
            v_mean = (rB['Q12'] / (np.pi * r_TNT**2)) * 1e6
            print(f"    dP_ext=+{dP_ext:4.0f} Pa | {name:14s}: dP_intra={rB['dP_intra']:+7.1f} Pa | "
                  f"dV1={rB['dV1']:+6.3f}%, dV2={rB['dV2']:+6.4f}% | Q={rB['Q12']*1e18:+.3f} um^3/s (v={v_mean:+.2f} um/s)")


# ==============================================================================
# PART 4: MODEL A — CO-EQUAL NON-GENETIC / GENETIC CODIMENSION-2 CUSP LANDSCAPE
# ==============================================================================
def audit_model_a():
    banner("PART 4: MODEL A — CO-EQUAL CODIMENSION-2 CUSP BIFURCATION LANDSCAPE")

    s, a, h = sp.symbols('s a h', real=True)
    U = sp.Rational(1, 4)*s**4 - sp.Rational(1, 2)*a*s**2 - h*s
    dU = sp.diff(U, s)
    d2U = sp.diff(U, s, 2)
    s_folds = sp.solve(d2U, s)
    h_crits = [sp.simplify(sp.solve(dU.subs(s, sf), h)[0]) for sf in s_folds]
    print(f"  Normal-Form Potential: U(s; a, h_eff) = {U}")
    print(f"  Symmetry-Breaking Co-Equal Field Decomposition:")
    print(f"    h_eff = h_0 + beta_field * mu_field + beta_bioelec * mu_Vmem + beta_epi * mu_epi + beta_DNA * mu_DNA")
    print(f"    a     = a_0 + alpha_tissue * mu_tissue_integrity - alpha_PRC2 * mu_PRC2")
    print(f"    (Neither mu_DNA nor mu_field is privileged: BOTH are co-equal additive/splitting axes;")
    print(f"     non-genetic fields alone can cross +/- h_crit at mu_DNA = 0, AND developmental fields can")
    print(f"     permanently snap high-mu_DNA cells back below -h_crit!)")
    print(f"  Exact Fold Points: s_fold = {s_folds} | Exact Cusp Boundary: h_crit = {h_crits}")

    a_val = 1.5
    h_crit = (2.0 / (3.0 * np.sqrt(3.0))) * a_val**1.5  # 0.707107
    print(f"\n  Benchmark (a = {a_val} -> h_crit = +/- {h_crit:.4f}, Hysteresis width Delta_h = {2*h_crit:.4f}):")

    def simulate_trajectory(name, s0, h_fn, t_span=(0, 30)):
        sol = integrate.solve_ivp(lambda t, y: [-y[0]**3 + a_val*y[0] + h_fn(t)],
                                  t_span, [s0], rtol=1e-10, atol=1e-12)
        sf = sol.y[0, -1]
        state = "MALIGNANT (+s)" if sf > 0.5 else "HOMEOSTATIC (-s)"
        print(f"    {name:62s} | s(0)={s0:+.3f} -> s(end)={sf:+.4f} [{state}]")

    # 4 Canonical Trajectories Breaking SMT Einstellung:
    # 1. Pure non-genetic carcinogenesis (mu_DNA = 0): EZHIP / Maffini 2004 / V_mem depolarization -> h_eff = +0.90 > h_crit
    simulate_trajectory("1. Pure Field/EZHIP/Maffini/Vmem (mu_DNA = 0, h = +0.90)", -1.225, lambda t: +0.90)
    # 2. High-mutation normal tissue (Martincorena 2015/2018): mu_DNA = +1.0, intact NOTCH1/ECM = -0.60 -> h_eff = +0.40 < h_crit
    simulate_trajectory("2. Martincorena Aged Normal (mu_DNA=+1.0, Field=-0.6 -> h=+0.40)", -1.225, lambda t: +0.40)
    # 3. Developmental reprogramming (Mintz 1975 / Hochedlinger 2004): starts malignant (+1.225) with mu_DNA=+0.80,
    #    embryonic niche applies strong morphogenetic field (-1.70 -> h=-0.90 < -h_crit) for t in [0,10],
    #    then returns to normal adult niche (-0.50 -> h=+0.30, INSIDE hysteresis loop!): stays PERMANENTLY benign!
    simulate_trajectory("3. Mintz/Hochedlinger Reprogramming (mu_DNA=+0.80, pulse->adult)", +1.225,
                        lambda t: -0.90 if t < 10.0 else +0.30, t_span=(0, 40))
    # 4. Transient non-genetic shock (wound/inflammation h=+0.90 for t<10, then returns to h=+0.30 inside loop):
    #    stays PERMANENTLY latched in malignant attractor at mu_DNA = 0!
    simulate_trajectory("4. Transient Field-Only Shock Latched (mu_DNA=0, pulse->normal)", -1.225,
                        lambda t: +0.90 if t < 10.0 else +0.30, t_span=(0, 40))

    # Relapse lag time scaling tau_relapse = pi * tau0 / ((3a)^(1/4) * sqrt(eps))
    print("\n  Saddle-Node Ghost Relapse Lag Time (h_eff = h_crit + eps):")
    for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
        ev = lambda t, y: y[0] - 0.8 * np.sqrt(a_val)
        ev.terminal = True
        ev.direction = 1
        sol = integrate.solve_ivp(lambda t, y: [-y[0]**3 + a_val*y[0] + h_crit + eps],
                                  [0, 1e4], [-np.sqrt(a_val)], events=ev, rtol=1e-11, atol=1e-13)
        tau_ode = sol.t_events[0][0]
        tau_ex = np.pi / ((3.0 * a_val)**0.25 * np.sqrt(eps))
        print(f"    eps={eps:7.1e}: tau_ODE={tau_ode:9.4f} | exact pi/((3a)^0.25 sqrt(eps))={tau_ex:9.4f} | ratio={tau_ode/tau_ex:.4f}")


# ==============================================================================
# PART 5: MODEL B — POLARIZED CYTOSKELETAL RATCHET + Ca2+/MIRO1 SINK DIODE
# ==============================================================================
def audit_model_b():
    banner("PART 5: MODEL B — POLARIZED RATCHET + Ca2+/MIRO1 SINK DIODE")

    # 1D 3-state advection-reaction-diffusion along L = 20 um TNT:
    #   rho_+ (anterograde KIF5B/Myo19), rho_- (retrograde dynein), rho_0 (detached/Ca2+-Miro1 arrested)
    # Two regimes audited:
    #   (i) Polarized TNT cytoskeletal track (k_on_+ = 0.40 s^-1, k_on_- = 0.08 s^-1; plus-ends/barbed-ends toward target)
    #   (ii) Symmetric unpolarized track (k_on_+ = k_on_- = 0.25 s^-1) — to explicitly show what Ca2+ diode alone achieves!
    #
    # Hydraulic force coupling (pN/Pa):
    #   * Manuscript rigid Poiseuille:                  0.07711 pN/Pa  (alpha = 91.1%)
    #   * Exact Brinkman (xi=30nm, cleared gap):        0.01105 pN/Pa  (alpha = 15.6%)
    #   * Exact Brinkman (xi=15nm, cleared gap):        0.00330 pN/Pa  (alpha = 4.67%)
    #   * Brinkman (xi=30nm) + Compliant bulge (100nm): 0.00037 pN/Pa  (alpha = 0.50%)

    L, N = 20.0, 200
    dx = L / N
    x = np.linspace(0.0, L, N + 1)

    v0_fwd, v0_rev = 0.50, 0.30   # um/s (KIF5B/Myo19 vs reverse)
    F_stall = 18.0                # pN (3 engaged motors x 6 pN)
    D0 = 0.005                    # um^2/s
    k_base, k_max = 0.05, 2.0     # s^-1
    Kd_WT, n_Hill = 0.75, 2.0     # uM

    def solve_tnt(Ca_don, Ca_rec, F_hyd_pN, Kd=Kd_WT, G_TLN2=1.0,
                  k_on_p0=0.40, k_on_m0=0.08, v0_f=v0_fwd, v0_r=v0_rev):
        # Force-velocity: forward motor slows under negative F_hyd, stalls at -F_stall;
        # reverse motor slows under positive F_hyd, capped at 1.2*v0 under assisting load (enzymatic ATPase ceiling!)
        v_p = v0_f * np.clip(1.0 + F_hyd_pN / F_stall, 0.0, 1.2)
        v_m = v0_r * np.clip(1.0 - F_hyd_pN / F_stall, 0.0, 1.2)

        lam_Ca = 3.0  # um cytosolic Ca2+ buffering length
        Ca_x = 0.10 + (Ca_don - 0.10) * np.exp(-x / lam_Ca) + (Ca_rec - 0.10) * np.exp(-(L - x) / lam_Ca)

        if np.isinf(Kd):
            hill = np.zeros_like(Ca_x)
            p_eng = np.ones_like(Ca_x)
        else:
            hill = (Ca_x**n_Hill) / (Kd**n_Hill + Ca_x**n_Hill)
            p_eng = 1.0 - hill

        k_off = k_base + k_max * hill
        k_on_p = k_on_p0 * p_eng
        k_on_m = k_on_m0 * p_eng

        M_dim = 3 * (N + 1)
        A = np.zeros((M_dim, M_dim))
        b = np.zeros(M_dim)
        ip = lambda i: i
        im = lambda i: (N + 1) + i
        i0 = lambda i: 2 * (N + 1) + i

        # Anterograde rho_+
        A[ip(0), ip(0)] = 1.0
        b[ip(0)] = G_TLN2 * p_eng[0]
        for i in range(1, N + 1):
            A[ip(i), ip(i)] = v_p / dx + k_off[i]
            A[ip(i), ip(i - 1)] = -v_p / dx
            A[ip(i), i0(i)] = -k_on_p[i]

        # Retrograde rho_-
        A[im(N), im(N)] = 1.0
        b[im(N)] = G_TLN2 * p_eng[N]
        for i in range(0, N):
            A[im(i), im(i)] = v_m / dx + k_off[i]
            A[im(i), im(i + 1)] = -v_m / dx
            A[im(i), i0(i)] = -k_on_m[i]

        # Detached/arrested rho_0
        A[i0(0), i0(0)] = 1.0
        b[i0(0)] = G_TLN2 * (1.0 - p_eng[0]) * 0.1
        A[i0(N), i0(N)] = 1.0
        b[i0(N)] = G_TLN2 * (1.0 - p_eng[N]) * 0.1
        for i in range(1, N):
            A[i0(i), i0(i - 1)] = -D0 / dx**2
            A[i0(i), i0(i)] = 2.0 * D0 / dx**2 + k_on_p[i] + k_on_m[i]
            A[i0(i), i0(i + 1)] = -D0 / dx**2
            A[i0(i), ip(i)] = -k_off[i]
            A[i0(i), im(i)] = -k_off[i]

        sol = linalg.solve(A, b)
        rp, rm, r0 = sol[0:N+1], sol[N+1:2*(N+1)], sol[2*(N+1):3*(N+1)]
        mid = N // 2
        J_mid = v_p * rp[mid] - v_m * rm[mid] - D0 * (r0[mid+1] - r0[mid-1]) / (2.0 * dx)
        # Rectification ratio: fraction of entering donor mitochondria captured in recipient
        return J_mid, v_p, v_m

    f_Brink15 = 0.00330    # pN/Pa (xi=15 nm, cleared gap, alpha=4.67%)
    f_Brink30 = 0.01105    # pN/Pa (xi=30 nm, cleared gap, alpha=15.64%)
    f_Bulge30 = 0.00037    # pN/Pa (xi=30 nm + compliant 100 nm bulge, alpha=0.50%)
    f_Manu = 0.07711       # pN/Pa (manuscript rigid Newtonian, alpha=91.1%)

    print("  [A] Polarized Cytoskeletal TNT (KIF5B/Myo19 + Ca2+/Miro1 Sink Diode, xi=15nm Brinkman f=0.0033 pN/Pa):")
    print("  Scenario                                                        | F_hyd(pN) | J_WT(Miro1) | J_Miro1-KK | J_TLN2-KO")
    cases = [
        ("Saha 2022 (T-cell -> Tumor, +380 Pa, Ca: 0.1 -> 1.5 uM)",        0.10, 1.50, +380.0,  f_Brink15),
        ("Baldwin 2024 (BMSC -> T-cell, -511 Pa ADVERSE, Ca: 0.1 -> 1.5)", 0.10, 1.50, -511.0,  f_Brink15),
        ("Baldwin 2024 (BMSC -> T-cell, -511 Pa, xi=30nm Brinkman)",     0.10, 1.50, -511.0,  f_Brink30),
        ("Protocol 1 Hydrostatic Clamp (-1,000 Pa, xi=30nm Brinkman)",   0.10, 1.50, -1000.0, f_Brink30),
        ("Protocol 1 Hydrostatic Clamp (-5,000 Pa, xi=15nm Brinkman)",   0.10, 1.50, -5000.0, f_Brink15),
        ("Protocol 1 Hydrostatic Clamp (-5,000 Pa, compliant+Brinkman)", 0.10, 1.50, -5000.0, f_Bulge30),
        ("Reversed Ca2+ Control (+380 Pa, Ca: 1.5 -> 0.1 uM)",           1.50, 0.10, +380.0,  f_Brink15),
    ]
    for name, cd, cr, dP, fpa in cases:
        Fh = dP * fpa
        J_wt, _, _ = solve_tnt(cd, cr, Fh, Kd=Kd_WT, G_TLN2=1.0)
        J_kk, _, _ = solve_tnt(cd, cr, Fh, Kd=np.inf, G_TLN2=1.0)
        J_tln, _, _ = solve_tnt(cd, cr, Fh, Kd=Kd_WT, G_TLN2=0.1)
        print(f"  {name:63s} | {Fh:+8.2f}  |  {J_wt:+9.4f}  |  {J_kk:+8.4f}  | {J_tln:+8.4f}")

    print("\n  [B] Symmetric Unpolarized Track (k_on_+ = k_on_- = 0.25, v0_+ = v0_- = 0.50) — Isolating Pure Ca2+/Miro1 Diode:")
    for name, cd, cr, dP, fpa in [
        ("Saha 2022 (+380 Pa, xi=15nm Brinkman, Ca: 0.1 -> 1.5)",         0.10, 1.50, +380.0, f_Brink15),
        ("Baldwin 2024 (-511 Pa, xi=15nm Brinkman, Ca: 0.1 -> 1.5)",      0.10, 1.50, -511.0, f_Brink15),
        ("Baldwin 2024 (-511 Pa, compliant+Brinkman, Ca: 0.1 -> 1.5)",    0.10, 1.50, -511.0, f_Bulge30),
        ("Zero-pressure pure Ca2+ diode (0 Pa, Ca: 0.1 -> 1.5)",          0.10, 1.50,    0.0, f_Brink15),
        ("Reversed Ca2+ diode (0 Pa, Ca: 1.5 -> 0.1)",                    1.50, 0.10,    0.0, f_Brink15),
    ]:
        Fh = dP * fpa
        J_wt, _, _ = solve_tnt(cd, cr, Fh, Kd=Kd_WT, G_TLN2=1.0, k_on_p0=0.25, k_on_m0=0.25, v0_f=0.50, v0_r=0.50)
        J_kk, _, _ = solve_tnt(cd, cr, Fh, Kd=np.inf, G_TLN2=1.0, k_on_p0=0.25, k_on_m0=0.25, v0_f=0.50, v0_r=0.50)
        print(f"    {name:60s} | F_h={Fh:+6.2f} pN | J_WT={J_wt:+.4f} | J_KK={J_kk:+.4f}")

    print("\n  [C] Protocol 1 Hydrostatic Sweep (Polarized Ratchet: Manuscript Poiseuille vs Exact Brinkman xi=30nm vs Compliant):")
    print("    dP_intra (Pa) | J_WT (Manu Pois) | J_WT (Brink 30nm) | J_WT (Brink 15nm) | J_WT (Compliant+Brink)")
    for dP in [+380.0, 0.0, -150.0, -511.0, -1000.0, -2000.0, -5000.0]:
        Jm, _, _ = solve_tnt(0.10, 1.50, dP * f_Manu)
        Jb30, _, _ = solve_tnt(0.10, 1.50, dP * f_Brink30)
        Jb15, _, _ = solve_tnt(0.10, 1.50, dP * f_Brink15)
        Jc, _, _ = solve_tnt(0.10, 1.50, dP * f_Bulge30)
        print(f"      {dP:+8.1f}    |     {Jm:+8.4f}     |      {Jb30:+8.4f}     |      {Jb15:+8.4f}     |        {Jc:+8.4f}")


def run_assertions():
    """Automated regression assertion suite verifying every headline manuscript number."""
    banner("AUTOMATED REGRESSION ASSERTION SUITE (run_assertions)")
    checks = []

    def check(label, actual, expected, tol):
        err = abs(actual - expected)
        assert err <= tol, f"FAILED [{label}]: actual={actual:.6g}, expected={expected:.6g}, err={err:.6g} > tol={tol}"
        checks.append((label, actual, expected, tol))

    # --- 1. Gartner (1996) Krogh ODE & Avascular Greenspan ---
    Rf = 15.0
    qT = 0.40
    R0_tot = 0.05 / (qT**(1.0 / 3.0))
    Rf_viab = Rf * (qT**(1.0 / 3.0))

    for Tp, exp_tot3, exp_tot2, exp_viab, exp_p60 in [
        (2.0, 95.10, 111.79, 84.02, 159.0),
        (3.0, 142.65, 167.69, 126.03, 238.5),
        (3.8, 180.68, 212.40, 159.64, 302.1),
    ]:
        check(f"Gartner R_tot (Rc=3mm, Tpot={Tp}d)", krogh_time_exact(R0_tot, Rf, Tp, 0.15, 0.85, 3.0), exp_tot3, 0.10)
        check(f"Gartner R_tot (Rc=2mm, Tpot={Tp}d)", krogh_time_exact(R0_tot, Rf, Tp, 0.15, 0.85, 2.0), exp_tot2, 0.10)
        check(f"Gartner R_viab (Rc=3mm, Tpot={Tp}d)", krogh_time_exact(0.05, Rf_viab, Tp, 0.15, 0.85, 3.0), exp_viab, 0.10)
        check(f"Gartner Allogeneic phi_min=0.60 (Tpot={Tp}d)", krogh_time_exact(R0_tot, Rf, Tp, 0.60, 0.85, 3.0), exp_p60, 0.15)

    # Avascular Greenspan (delta_rim=0.20 mm, phi_rim=0.15)
    Vf_g = (np.pi / 6.0) * 30.0**3
    V0_10 = (np.pi / 6.0) * 0.10**3
    for Tp, exp_gr in [(2.0, 282.8), (3.8, 537.4)]:
        Kp = np.log(2.0) / Tp
        def rhs_gr(t, y, _Kp=Kp):
            Vt = y[0]
            R = (3.0 * Vt / (4.0 * np.pi))**(1.0 / 3.0)
            Vs = Vt if R <= 0.20 else (4.0 / 3.0) * np.pi * (R**3 - (R - 0.20)**3)
            return [_Kp * (1.0 - 0.15) * Vs]
        ev_gr = lambda t, y: y[0] - Vf_g
        ev_gr.terminal = True
        t_gr = integrate.solve_ivp(rhs_gr, [0, 5000], [V0_10], events=ev_gr, rtol=1e-10).t_events[0][0]
        check(f"Gartner Greenspan avascular (Tpot={Tp}d)", t_gr, exp_gr, 0.25)

    # --- 2. Interval Breast Cancer (180 d -> 30 mm) ---
    for D0, exp_om108 in [(1.0, 0.368), (3.0, 0.249)]:
        ND_b = 3.0 * np.log2(30.0 / D0)
        VDT_b_h = (180.0 * 24.0) / ND_b
        check(f"Breast Cancer Om_tot(108h, D0={D0}mm)", 108.0 / VDT_b_h, exp_om108, 0.002)

    # --- 3. Szankai (2025) & Khalatbari (2011) 7-day GBM ---
    Vf_sz = (np.pi / 6.0) * 39.0 * 32.0 * 32.0 / 1000.0
    ND_sz = np.log2(10.0 / 0.45)
    Om_sz = 60.0 / ((35.0 / ND_sz) * 24.0)
    check("Szankai Vf (mL)", Vf_sz, 20.9104, 0.005)
    check("Szankai diffuse N_D", ND_sz, 4.474, 0.002)
    check("Szankai Omega_tot (Tpot=60h)", Om_sz, 0.320, 0.002)

    non_mit_phi0 = 1.0 - (0.45 * 2.0**(168.0 / 60.0)) / 20.0
    non_mit_phi50 = 1.0 - (0.45 * 2.0**(168.0 * 0.5 / 60.0)) / 20.0
    check("Khalatbari 7-d non-mitotic fraction (phi=0)", non_mit_phi0 * 100.0, 84.33, 0.15)
    check("Khalatbari 7-d non-mitotic fraction (phi=0.50)", non_mit_phi50 * 100.0, 94.06, 0.15)
    Q_edema_7d = (1.0e-13 * 0.10 * 2000.0) * 1e6 * 86400.0 * 7.0
    check("Khalatbari Starling BBB 7-d edema (mL)", Q_edema_7d, 12.10, 0.05)

    # --- 4. HPD Nonlinear TGR Correction ---
    for TGR_pre, exp_sp, exp_vdt, exp_om in [
        (20.0, 8.98, 12.70, 0.492),
        (30.0, 7.53, 10.53, 0.594),
    ]:
        TG_pre = np.log(1.0 + TGR_pre / 100.0)
        TG_post = np.log(1.0 + 20.7 * TGR_pre / 100.0)
        VDT_post = (np.log(2.0) / TG_post) * 30.0
        check(f"HPD exact TG speedup (TGR_pre={TGR_pre:.0f}%)", TG_post / TG_pre, exp_sp, 0.02)
        check(f"HPD exact VDT_post (TGR_pre={TGR_pre:.0f}%)", VDT_post, exp_vdt, 0.02)
        check(f"HPD exact Om_tot(150h, TGR_pre={TGR_pre:.0f}%)", 150.0 / (VDT_post * 24.0), exp_om, 0.005)

    # --- 5. Gingras (2021) Immunosuppressed Krogh ODE ---
    for Tp_h, exp_d in [(36.0, 59.8), (47.0, 78.0), (60.0, 99.6)]:
        check(f"Gingras Krogh ODE (Tpot={Tp_h:.0f}h)", krogh_time_exact(0.25, 25.0, Tp_h / 24.0, 0.05, 0.75, 3.0), exp_d, 0.15)

    # --- 6. Tier II Brinkman-Stokes, Starling, Compliant Bulge, Lactate, Bell-Kramers, Reverse-SDH/RQ ---
    r_TNT, a_mito, L_TNT, L_m = 180e-9, 150e-9, 20e-6, 1.0e-6
    L_tube = L_TNT - L_m
    dP_Lap = 380.0
    A_cap = np.pi * a_mito**2
    R_tube_Pois = 8.0 * 1.0 * L_tube / (np.pi * r_TNT**4)
    R_gap_Stokes = L_m / ((np.pi / 8.0) * (r_TNT**4 - a_mito**4 - (r_TNT**2 - a_mito**2)**2 / np.log(r_TNT / a_mito)))

    for Pf_um_s, exp_lam in [(50.0, 14.45), (200.0, 7.22)]:
        Lp_m = (Pf_um_s * 1e-6) * V_W / RT
        lam_um = np.sqrt(r_TNT**3 / (16.0 * 5.0 * Lp_m)) * 1e6
        check(f"Starling lam_hyd (mu=5, Pf={Pf_um_s:.0f}um/s)", lam_um, exp_lam, 0.05)

    for xi_nm, exp_rat, exp_a2B, exp_F2B in [
        (15.0, 189.87, 4.67, 1.25),
        (30.0, 50.14, 15.64, 4.20),
        (50.0, 19.47, 32.32, 8.68),
    ]:
        kappa = 0.1 * (xi_nm * 1e-9)**2
        beta = r_TNT / np.sqrt(kappa)
        ratio_B = (beta**2 / 8.0) / (1.0 - 2.0 * special.iv(1, beta) / (beta * special.iv(0, beta)))
        R_tB = R_tube_Pois * ratio_B
        a_2B = R_gap_Stokes / (R_gap_Stokes + R_tB)
        check(f"Brinkman R_tube/R_Pois (xi={xi_nm:.0f}nm)", ratio_B, exp_rat, 0.10)
        check(f"Brinkman cleared-gap alpha (xi={xi_nm:.0f}nm)", a_2B * 100.0, exp_a2B, 0.05)
        check(f"Brinkman cleared-gap F_cap (xi={xi_nm:.0f}nm)", a_2B * A_cap * dP_Lap * 1e12, exp_F2B, 0.03)

    # Compliant 100 nm bulge + Brinkman (xi=30 nm)
    kappa30 = 0.1 * (30e-9)**2
    beta30 = r_TNT / np.sqrt(kappa30)
    ratio_B30 = (beta30**2 / 8.0) / (1.0 - 2.0 * special.iv(1, beta30) / (beta30 * special.iv(0, beta30)))
    R_gap_bulge = R_gap_Stokes / (100.0 / 30.0)**3
    alpha_bulge = R_gap_bulge / (R_gap_bulge + R_tube_Pois * ratio_B30)
    check("Compliant 100nm bulge + Brinkman alpha (%)", alpha_bulge * 100.0, 0.50, 0.02)
    check("Compliant 100nm bulge + Brinkman F_cap (pN)", alpha_bulge * A_cap * dP_Lap * 1e12, 0.13, 0.02)

    # Lactate osmotic pressure
    Pi_lac = 10.0 * RT
    check("10 mM lactate Delta Pi (Pa)", Pi_lac, 25787.3, 5.0)
    check("10 mM lactate / 380 Pa ratio", Pi_lac / 380.0, 67.86, 0.05)

    # Bell-Kramers TIM23
    V_kBT = KBT / E_CHG * 1000.0
    k85_025 = np.exp((85.0 - 160.0) / (V_kBT / (4.0 * 0.25)))
    J85_025 = (10.0 * k85_025 / (1.0 + 10.0 * k85_025)) / (10.0 / 11.0)
    check("TIM23 Bell-Kramers J/J(160) at 85mV (x/d=0.25)", J85_025, 0.4144, 0.002)

    # Reverse-SDH / Rhodoquinone thermodynamics
    dG0_overall = -2.0 * F_FARADAY * ((30.0 - (-252.0)) * 1e-3) / 1000.0
    dG0_CoQ_Fum = -2.0 * F_FARADAY * ((30.0 - 65.0) * 1e-3) / 1000.0
    req_ratio_CoQ = 1.0 / np.exp(-dG0_CoQ_Fum * 1000.0 / RT)
    dG0_RQ_Fum = -2.0 * F_FARADAY * ((30.0 - (-63.0)) * 1e-3) / 1000.0
    K_eq_RQ = np.exp(-dG0_RQ_Fum * 1000.0 / RT)
    check("Reverse-SDH overall Delta G0' (kJ/mol)", dG0_overall, -54.42, 0.05)
    check("Reverse-SDH CoQ reversal threshold", req_ratio_CoQ, 13.72, 0.05)
    check("Reverse-SDH RQ Delta G0' (kJ/mol)", dG0_RQ_Fum, -17.95, 0.05)
    check("Reverse-SDH RQ K_eq", K_eq_RQ, 1053.0, 5.0)

    # --- 7. Protocol 1: Osmotic Clamp Failure vs Direct Hydrostatic Clamp Rescue ---
    p1 = get_protocol1_params()
    rA0 = sim_2cell_protocol1(0.0, 0.0, p1['Pi_iso'] + 2.0 * RT, p1['Pi_iso'], p1['R_TNT_Brink'], sigma_TNT=0.0)
    rB1 = sim_2cell_protocol1(0.0, 1000.0, p1['Pi_iso'], p1['Pi_iso'], p1['R_TNT_Brink'], sigma_TNT=0.0)
    check("Protocol 1 +2 mOsm dP_intra (wrong sign, Pa)", rA0['dP_intra'], +512.26, 0.10)
    check("Protocol 1 +2 mOsm dV1 (%)", rA0['dV1'], -0.538, 0.01)
    check("Protocol 1 +1000 Pa hydrostatic dP_intra (Pa)", rB1['dP_intra'], -488.8, 0.20)
    assert abs(rB1['dV1']) < 0.08, f"Protocol 1 +1000 Pa volume shift {rB1['dV1']:.4f}% exceeds 0.08%"
    checks.append(("Protocol 1 +1000 Pa |dV1| < 0.08%", abs(rB1['dV1']), 0.072, 0.008))

    # --- 8. Model A: CNMAT Codimension-2 Cusp ---
    a_val = 1.5
    h_crit = (2.0 / (3.0 * np.sqrt(3.0))) * a_val**1.5
    check("CNMAT cusp h_crit (a=1.5)", h_crit, 0.7071, 1e-4)

    traj_specs = [
        ("CNMAT Traj 1 (Pure field/EZHIP, mu_DNA=0)", -1.225, lambda t: +0.90, 30.0, +1.4555),
        ("CNMAT Traj 2 (Martincorena aged normal)", -1.225, lambda t: +0.40, 30.0, -1.0595),
        ("CNMAT Traj 3 (Mintz/Hochedlinger reprogram)", +1.225, lambda t: -0.90 if t < 10.0 else +0.30, 40.0, -1.1088),
        ("CNMAT Traj 4 (Transient field shock latched)", -1.225, lambda t: +0.90 if t < 10.0 else +0.30, 40.0, +1.3146),
    ]
    for label, s0, h_fn, t_end, exp_sf in traj_specs:
        sol = integrate.solve_ivp(lambda t, y, _h=h_fn: [-y[0]**3 + a_val * y[0] + _h(t)],
                                  [0.0, t_end], [s0], rtol=1e-10, atol=1e-12)
        check(label, sol.y[0, -1], exp_sf, 0.005)

    # Saddle-node ghost ratio at eps = 1e-4
    eps = 1e-4
    ev_g = lambda t, y: y[0] - 0.8 * np.sqrt(a_val)
    ev_g.terminal = True
    ev_g.direction = 1
    sol_g = integrate.solve_ivp(lambda t, y: [-y[0]**3 + a_val * y[0] + h_crit + eps],
                                [0.0, 1e4], [-np.sqrt(a_val)], events=ev_g, rtol=1e-11, atol=1e-13)
    tau_ode = sol_g.t_events[0][0]
    tau_ex = np.pi / ((3.0 * a_val)**0.25 * np.sqrt(eps))
    ghost_ratio = tau_ode / tau_ex
    assert ghost_ratio > 0.99 and ghost_ratio < 1.005, f"Ghost ratio {ghost_ratio:.5f} outside (0.99, 1.005)"
    checks.append(("CNMAT saddle-node ghost ratio (eps=1e-4)", ghost_ratio, 0.9975, 0.005))

    # --- 9. Model B: 1D BVP Polarized Ratchet + Ca2+/Miro1 Sink Diode ---
    f_Brink15, f_Brink30, f_Manu = 0.00330, 0.01105, 0.07711
    J_saha, _, _ = solve_tnt_bvp(0.10, 1.50, +380.0 * f_Brink15)
    J_bald15, _, _ = solve_tnt_bvp(0.10, 1.50, -511.0 * f_Brink15)
    J_bald30, _, _ = solve_tnt_bvp(0.10, 1.50, -511.0 * f_Brink30)
    J_pois_bald, _, _ = solve_tnt_bvp(0.10, 1.50, -511.0 * f_Manu)
    J_sym_wt, _, _ = solve_tnt_bvp(0.10, 1.50, -511.0 * f_Brink15, Kd=0.75, k_on_p0=0.25, k_on_m0=0.25, v0_f=0.50, v0_r=0.50)
    J_sym_kk, _, _ = solve_tnt_bvp(0.10, 1.50, -511.0 * f_Brink15, Kd=np.inf, k_on_p0=0.25, k_on_m0=0.25, v0_f=0.50, v0_r=0.50)

    check("Model B Saha 2022 (+380 Pa, xi=15nm) J_WT", J_saha, +0.4655, 0.001)
    check("Model B Baldwin 2024 (-511 Pa, xi=15nm) J_WT", J_bald15, +0.3759, 0.001)
    check("Model B Baldwin 2024 (-511 Pa, xi=30nm) J_WT", J_bald30, +0.2619, 0.001)
    check("Model B Poiseuille (-511 Pa) J_WT reversal", J_pois_bald, -0.0190, 0.001)
    check("Model B Symmetric Track Baldwin J_WT (>0)", J_sym_wt, +0.0145, 0.001)
    check("Model B Symmetric Track Baldwin J_Miro1-KK (<0)", J_sym_kk, -0.0934, 0.001)

    for label, actual, expected, tol in checks:
        print(f"  [PASS] {label:52s} | actual={actual:10.4f} | target={expected:10.4f} (+/-{tol})")
    print(f"\n  >>> ALL {len(checks)}/{len(checks)} AUTOMATED REGRESSION ASSERTIONS PASSED! <<<")


if __name__ == "__main__":
    audit_tier1()
    audit_tier2()
    audit_experiment1()
    audit_model_a()
    audit_model_b()
    run_assertions()
    print("\n" + "=" * 84)
    print(" ALL v2 AUDITS & REGRESSION ASSERTIONS COMPLETED SUCCESSFULLY")
    print("=" * 84)
