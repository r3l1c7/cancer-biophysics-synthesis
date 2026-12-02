"""
5D Physiological Parameter-Space Sensitivity Sweep for Paper 1 Theorem 1
(Brinkman-Stokes + Starling wall leakage across the full mammalian TNT box).
"""
import sys
import json
import numpy as np
from scipy import special

sys.path.insert(0, r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis")
from verify_all_physics import solve_annular_brinkman, RT, V_W

rng = np.random.default_rng(20261202)
mu_w = 2.0e-3  # Pa*s aqueous cytosol
L_m = 1.0e-6   # 1.0 um mitochondrion length

def run_sweep(n_samples=4000, h_range=(15e-9, 100e-9), label="Full physiological box"):
    r_m = rng.uniform(100e-9, 200e-9, n_samples)          # mitochondrial radius 100-200 nm
    h_gap = rng.uniform(h_range[0], h_range[1], n_samples)
    r_tnt = r_m + h_gap
    xi = rng.uniform(15e-9, 50e-9, n_samples)             # actin mesh spacing 15-50 nm
    L_tnt = rng.uniform(10e-6, 50e-6, n_samples)          # TNT length 10-50 um
    P_f = rng.uniform(50e-6, 200e-6, n_samples)           # water permeability 50-200 um/s
    dP = rng.uniform(200.0, 511.0, n_samples)             # Laplace pressure head 200-511 Pa

    alpha_cleared = np.empty(n_samples)
    alpha_filled = np.empty(n_samples)
    F_cap_cleared = np.empty(n_samples)
    F_cap_filled = np.empty(n_samples)
    F_cap_cleared_starling = np.empty(n_samples)
    ratio_tube = np.empty(n_samples)
    lam_brink = np.empty(n_samples)

    for i in range(n_samples):
        a = r_m[i]
        r0 = r_tnt[i]
        L_open = L_tnt[i] - L_m
        kappa = 0.1 * xi[i]**2
        beta = r0 / np.sqrt(kappa)

        # Open tube Brinkman resistance (exact Bessel)
        R_pois = 8.0 * mu_w * L_open / (np.pi * r0**4)
        # Use iv ratio stably
        i0 = special.iv(0, beta)
        i2 = special.iv(2, beta)
        brink_mult = (beta**2 * i0) / (8.0 * i2)
        R_tube_brink = R_pois * brink_mult
        ratio_tube[i] = brink_mult

        # Starling decay length in Brinkman tube
        C_ax = L_open / R_tube_brink  # m^4 / (Pa*s)
        Lp = P_f[i] * V_W / RT
        lam = np.sqrt(C_ax / (2.0 * np.pi * r0 * Lp))
        lam_brink[i] = lam
        # Attenuation factor at midpoint (1 / cosh(L/(2*lam)))
        atten = 1.0 / np.cosh(0.5 * L_tnt[i] / lam)

        # Annular gap: cleared (exact coaxial Stokes) vs actin-filled (exact annular Brinkman)
        Q_stokes = (np.pi / (8.0 * mu_w)) * ((r0**4 - a**4) - ((r0**2 - a**2)**2) / np.log(r0 / a))
        R_gap_cleared = L_m / Q_stokes
        Q_brink_gap, _ = solve_annular_brinkman(a, r0, kappa, mu=mu_w)
        R_gap_filled = L_m / Q_brink_gap

        ac = R_gap_cleared / (R_gap_cleared + R_tube_brink)
        af = R_gap_filled / (R_gap_filled + R_tube_brink)
        alpha_cleared[i] = ac
        alpha_filled[i] = af

        A_cap = np.pi * a**2
        F_cap_cleared[i] = ac * A_cap * dP[i] * 1e12  # pN
        F_cap_filled[i] = af * A_cap * dP[i] * 1e12   # pN
        F_cap_cleared_starling[i] = F_cap_cleared[i] * atten

    res = {
        "label": label,
        "n_samples": n_samples,
        "h_gap_nm_range": [h_range[0]*1e9, h_range[1]*1e9],
        "R_tube_Brink_over_Pois_pct": [float(np.percentile(ratio_tube, q)) for q in (5, 50, 95)],
        "alpha_cleared_pct": [float(100*np.percentile(alpha_cleared, q)) for q in (5, 50, 95)],
        "alpha_filled_pct": [float(100*np.percentile(alpha_filled, q)) for q in (5, 50, 95)],
        "F_cap_cleared_pN_pct": [float(np.percentile(F_cap_cleared, q)) for q in (5, 50, 95)],
        "F_cap_cleared_starling_pN_pct": [float(np.percentile(F_cap_cleared_starling, q)) for q in (5, 50, 95)],
        "F_cap_filled_pN_pct": [float(np.percentile(F_cap_filled, q)) for q in (5, 50, 95)],
        "frac_cleared_lt_5pN": float(np.mean(F_cap_cleared < 5.0)),
        "frac_cleared_lt_18pN": float(np.mean(F_cap_cleared < 18.0)),
        "frac_cleared_starling_lt_5pN": float(np.mean(F_cap_cleared_starling < 5.0)),
        "frac_cleared_starling_lt_18pN": float(np.mean(F_cap_cleared_starling < 18.0)),
        "frac_filled_lt_18pN": float(np.mean(F_cap_filled < 18.0)),
        "lam_brink_um_pct": [float(1e6*np.percentile(lam_brink, q)) for q in (5, 50, 95)],
    }
    print(f"\n=== {label} (N={n_samples}) ===")
    for k, v in res.items():
        if k != "label":
            print(f"  {k}: {v}")
    return res

r_full = run_sweep(4000, (15e-9, 100e-9), "Full Physiological + Compliant Bulge Box (h=15-100 nm)")
r_tight = run_sweep(4000, (15e-9, 40e-9), "Tight Non-Bulged Steric Box (h=15-40 nm)")

out = {"full_box": r_full, "tight_box": r_tight}
with open(r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\sensitivity_sweep_paper1.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved sensitivity_sweep_paper1.json")
