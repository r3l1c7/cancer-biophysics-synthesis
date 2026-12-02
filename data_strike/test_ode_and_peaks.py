import os
import gzip
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, least_squares

GEO_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\geo"

# ============================================================
# 1. Exact genomic peak overlap (Ctrl vs Transient D11 vs Const)
# ============================================================
def load_peaks(fname):
    df = pd.read_csv(os.path.join(GEO_DIR, fname), sep="\t", header=None)
    # Keep canonical dmel chromosomes (chr*)
    df = df[df[0].str.startswith("chr")].copy()
    df["len"] = df[2] - df[1]
    return df

def interval_overlap_stats(df_ref, df_qry):
    # Count how many ref peaks overlap >=1bp with any qry peak, and total overlapping bp
    ref_overlapped = 0
    bp_overlap = 0
    for chrom, g_ref in df_ref.groupby(0):
        g_qry = df_qry[df_qry[0] == chrom]
        if len(g_qry) == 0:
            continue
        q_starts = g_qry[1].values
        q_ends = g_qry[2].values
        for s, e in zip(g_ref[1].values, g_ref[2].values):
            ov = np.maximum(0, np.minimum(e, q_ends) - np.maximum(s, q_starts))
            if np.any(ov > 0):
                ref_overlapped += 1
                # merge union length of overlaps for this ref interval
                bp_overlap += min(e - s, int(ov.sum()))
    tot_ref_bp = int(df_ref["len"].sum())
    tot_qry_bp = int(df_qry["len"].sum())
    return {
        "n_ref": len(df_ref),
        "n_qry": len(df_qry),
        "ref_ov_count": ref_overlapped,
        "ref_ov_frac": ref_overlapped / len(df_ref),
        "bp_ref": tot_ref_bp,
        "bp_qry": tot_qry_bp,
        "bp_ov": bp_overlap,
        "bp_ov_frac": bp_overlap / tot_ref_bp,
    }

print("=== 1. PEAK RECOVERY & GENOMIC OVERLAP (dm6 chr*) ===")
peak_sets = {
    "ChIP_PH": (
        "GSE222193_ChIP_PH_Control_no_ph-KD_confident_peaks.narrowPeak.gz",
        "GSE222193_ChIP_PH_Transient_ph-KD_D11_AEL_confident_peaks.narrowPeak.gz",
        "GSE222193_ChIP_PH_Constant_ph-KD_confident_peaks.narrowPeak.gz",
    ),
    "H3K27me3": (
        "GSE222193_CUTandRUN_H3K27me3_Control_no_ph-KD_confident_peaks.broadPeak.gz",
        "GSE222193_CUTandRUN_H3K27me3_Transient_ph-KD_D11_AEL_confident_peaks.broadPeak.gz",
        "GSE222193_CUTandRUN_H3K27me3_Constant_ph-KD_confident_peaks.broadPeak.gz",
    ),
    "H2AK118Ub": (
        "GSE222193_CUTandRUN_H2AK118Ub_Control_no_ph-KD_confident_peaks.broadPeak.gz",
        "GSE222193_CUTandRUN_H2AK118Ub_Transient_ph-KD_D11_AEL_confident_peaks.broadPeak.gz",
        "GSE222193_CUTandRUN_H2AK118Ub_Constant_ph-KD_confident_peaks.broadPeak.gz",
    ),
}
for mark, (f_ctrl, f_tr, f_co) in peak_sets.items():
    p_ctrl = load_peaks(f_ctrl)
    p_tr = load_peaks(f_tr)
    p_co = load_peaks(f_co)
    st_tr = interval_overlap_stats(p_ctrl, p_tr)
    st_co = interval_overlap_stats(p_ctrl, p_co)
    print(f"  {mark:10s}: Ctrl={st_tr['n_ref']:4d} ({st_tr['bp_ref']/1e6:5.2f} Mb) | "
          f"TransD11={st_tr['n_qry']:4d} ({st_tr['bp_qry']/1e6:5.2f} Mb, {100*st_tr['ref_ov_frac']:5.1f}% Ctrl peaks / {100*st_tr['bp_ov_frac']:5.1f}% bp) | "
          f"Const={st_co['n_qry']:4d} ({st_co['bp_qry']/1e6:5.2f} Mb, {100*st_co['ref_ov_frac']:5.1f}% Ctrl peaks / {100*st_co['bp_ov_frac']:5.1f}% bp)")

# ============================================================
# 2. Check Transient D9 vs D11 geometry (Irreversible axis & 2D)
# ============================================================
print("\n=== 2. TRANSIENT D9 -> D11 LATCH GEOMETRY ===")
rna = pd.read_csv(os.path.join(GEO_DIR, "GSE222193_RNA_Seq_normalized_counts.txt.gz"), sep="\t").set_index("FBgn")
atac = pd.read_csv(os.path.join(GEO_DIR, "GSE222193_ATAC_Seq_normalized_counts.txt.gz"), sep="\t").set_index("dm6_coordinates")
rna_gfp = pd.read_csv(os.path.join(GEO_DIR, "GSE222193_RNA_Seq_constGFP_normalized_counts.txt.gz"), sep="\t").set_index("FBgn")

def analyze_axes(df, g_ctrl, g_d9, g_d11, g_const, g_tw=None, label=""):
    Y = np.log2(1.0 + df.values.astype(float))
    cols = list(df.columns)
    def M(clist): return Y[:, [cols.index(c) for c in clist]]
    mu_ctrl = M(g_ctrl).mean(axis=1)
    mu_d9 = M(g_d9).mean(axis=1)
    mu_d11 = M(g_d11).mean(axis=1)
    mu_const = M(g_const).mean(axis=1)

    print(f"\n--- {label} ---")
    print(f"  L2(Ctrl, D9)={np.linalg.norm(mu_d9-mu_ctrl):.2f}, L2(Ctrl, D11)={np.linalg.norm(mu_d11-mu_ctrl):.2f}, L2(D9, D11)={np.linalg.norm(mu_d11-mu_d9):.2f}, L2(Ctrl, Const)={np.linalg.norm(mu_const-mu_ctrl):.2f}")

    # Axis 1: Control -> Constant ph-KD (rescaled to [-1, +1])
    ax1 = mu_const - mu_ctrl
    mid1 = 0.5 * (mu_ctrl + mu_const)
    # Axis 2: Control -> Transient D11 (rescaled to [-1, +1])
    ax2 = mu_d11 - mu_ctrl
    mid2 = 0.5 * (mu_ctrl + mu_d11)

    groups = [("Ctrl", g_ctrl), ("Trans_D9", g_d9), ("Trans_D11", g_d11), ("Const", g_const)]
    if g_tw is not None:
        groups.insert(1, ("Trans_wKD", g_tw))

    out = {}
    for gn, cl in groups:
        mat = M(cl)
        s1 = [2.0 * np.dot(mat[:, i] - mid1, ax1) / np.dot(ax1, ax1) for i in range(mat.shape[1])]
        s2 = [2.0 * np.dot(mat[:, i] - mid2, ax2) / np.dot(ax2, ax2) for i in range(mat.shape[1])]
        d2 = [np.linalg.norm(mat[:, i] - mu_ctrl) for i in range(mat.shape[1])]
        out[gn] = {"s_const": np.array(s1), "s_irrev": np.array(s2), "d2": np.array(d2)}
        print(f"  {gn:12s} | s(Ctrl->Const)={np.mean(s1):+6.3f} ({[round(x,3) for x in s1]}) | s(Ctrl->D11)={np.mean(s2):+6.3f} ({[round(x,3) for x in s2]}) | d2={np.mean(d2):6.2f}")
    return out

out_rna = analyze_axes(
    rna,
    ["no ph-KD rep1", "no ph-KD rep2", "no ph-KD rep3"],
    ["transient ph-KD d9 rep1", "transient ph-KD d9 rep2", "transient ph-KD d9 rep3"],
    ["transient ph-KD d11 rep1", "transient ph-KD d11 rep2", "transient ph-KD d11 rep3"],
    ["constant ph-KD rep1", "constant ph-KD rep2", "constant ph-KD rep3"],
    g_tw=["transient w-KD rep1", "transient w-KD rep2", "transient w-KD rep3"],
    label="Main RNA-seq (12,406 genes)"
)
out_gfp = analyze_axes(
    rna_gfp,
    ["no ph-KD rep1", "no ph-KD rep2", "no ph-KD rep3"],
    ["transient ph-KD d9 rep1", "transient ph-KD d9 rep2", "transient ph-KD d9 rep3"],
    ["transient ph-KD d11 rep1", "transient ph-KD d11 rep2", "transient ph-KD d11 rep3"],
    ["constant ph-KD rep1", "constant ph-KD rep2", "constant ph-KD rep3"],
    g_tw=["transient w-KD rep1", "transient w-KD rep2", "transient w-KD rep3"],
    label="constGFP RNA-seq (11,691 genes)"
)
out_atac = analyze_axes(
    atac,
    ["No_ph-KD_rep1", "No_ph-KD_rep2"],
    ["Transient_ph-KD_D9_rep1", "Transient_ph-KD_D9_rep2"],
    ["Transient_ph-KD_D11_rep1", "Transient_ph-KD_D11_rep2"],
    ["Constant_ph-KD_rep1", "Constant_ph-KD_rep2"],
    label="Main ATAC-seq (11,614 peaks)"
)

# ============================================================
# 3. Test CNMAT Cusp ODE vs Monostable Exponential Relaxation ODE
# ============================================================
# Experimental timeline in Parreno et al. 2024:
#   - Control (no ph-KD): h(t) = 0 permanently -> s_eq = s_ctrl
#   - Transient ph-KD: 24h (1 day) pulse h_pulse during L1 (t in [0, 1]), then h=0 for t > 1
#       measured at D9 AEL (t_post = 6 days -> t = 7 days since pulse start)
#       and D11 AEL (t_post = 8 days -> t = 9 days since pulse start)
#       (Wait: L1 at 18C starts at Day 2 AEL, 24h pulse = Day 2-3 AEL, so D9 AEL = 6 days post-pulse, D11 AEL = 8 days post-pulse!)
#   - Constant ph-KD: h(t) = h_pulse continuously for 4 days at 29C (t in [0, 4]), measured at t = 4 days!
#
# Let's test BOTH:
# (A) Fitting on s_irrev (Ctrl=-1, Trans D11=+1) + Const (with h_on for 4 days!)
# (B) Fitting on s_const (Ctrl=-1, Const=+1) across Ctrl, Trans D9, Trans D11, Const
#
# Notice: In the CNMAT Dynamical Cusp ODE:
#   tau0 * ds/dt = -s^3 + A_int * s + h_eff(t)
# At h_eff = 0, the bistable wells are at s_minus = -sqrt(A_int) and s_plus = +sqrt(A_int)!
# Wait: if s is normalized so Ctrl = -1, then either:
#   Model 1 (Canonical Cusp, symmetric wells at +/- sqrt(A_int)):
#     tau0 * ds/dt = -s^3 + A_int * s + h(t)
#     Parameters: (A_int, tau0, h_pulse) -> k = 3 parameters!
#     Initial condition at t=0: s(0) = -sqrt(A_int) (homeostatic well!)
#     - Control (h=0): s_pred = -sqrt(A_int)
#     - Transient D9 (h=h_pulse for t in [0,1], then h=0 until t=7): s_pred = s_tr(7)
#     - Transient D11 (h=h_pulse for t in [0,1], then h=0 until t=9): s_pred = s_tr(9)
#     - Constant ph-KD (h=h_pulse for t in [0,4]): s_pred = s_co(4)
#
#   Model 2 (Monostable Exponential Relaxation):
#     tau0 * ds/dt = -k * (s - s_ctrl) + h(t)   [note: k/tau0 is a single rate lambda = k/tau0, and h/tau0 is single forcing f_pulse!]
#     So exact ODE is: ds/dt = -lam * (s - s0) + f(t)  -> k = 3 parameters: (s0, lam, f_pulse)!
#     Exact analytical solution:
#       - Control: s_pred = s0
#       - Transient at t > 1 (pulse [0,1]): s(1) = s0 + (f_pulse/lam)*(1 - exp(-lam)); s(t) = s0 + (s(1)-s0)*exp(-lam*(t-1))
#       - Constant at t = 4 (pulse [0,4]):  s(4) = s0 + (f_pulse/lam)*(1 - exp(-4*lam))

def rk4_step(s, A_int, tau0, h, dt):
    inv_t = 1.0 / tau0
    k1 = (-s*s*s + A_int*s + h) * inv_t
    s2 = s + 0.5*dt*k1
    k2 = (-s2*s2*s2 + A_int*s2 + h) * inv_t
    s3 = s + 0.5*dt*k2
    k3 = (-s3*s3*s3 + A_int*s3 + h) * inv_t
    s4 = s + dt*k3
    k4 = (-s4*s4*s4 + A_int*s4 + h) * inv_t
    return s + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

def sim_cusp(params, t_d9=7.0, t_d11=9.0, t_const=4.0, t_pulse=1.0, dt=0.02):
    A_int, tau0, h_pulse = params
    if A_int <= 1e-4 or tau0 <= 1e-3:
        return np.array([1e6, 1e6, 1e6, 1e6])
    s0 = -np.sqrt(A_int)
    # Use adaptive sub-stepping if stiffness is high
    dt_eff = min(dt, 0.1 * tau0 / max(1.0, A_int, abs(h_pulse)))
    n_p = max(10, int(np.ceil(t_pulse / dt_eff)))
    dt_p = t_pulse / n_p
    s = s0
    for _ in range(n_p):
        s = rk4_step(s, A_int, tau0, h_pulse, dt_p)
        if abs(s) > 1e3:
            return np.array([1e6, 1e6, 1e6, 1e6])
    s_end_p = s
    # Continue h_pulse to t_const
    n_c = max(10, int(np.ceil((t_const - t_pulse) / dt_eff)))
    dt_c = (t_const - t_pulse) / n_c
    sc = s_end_p
    for _ in range(n_c):
        sc = rk4_step(sc, A_int, tau0, h_pulse, dt_c)
        if abs(sc) > 1e3:
            return np.array([1e6, 1e6, 1e6, 1e6])
    # Relax with h=0 from t_pulse to t_d9 and t_d11
    n_9 = max(10, int(np.ceil((t_d9 - t_pulse) / dt_eff)))
    dt_9 = (t_d9 - t_pulse) / n_9
    st = s_end_p
    for _ in range(n_9):
        st = rk4_step(st, A_int, tau0, 0.0, dt_9)
    s_d9 = st
    n_11 = max(10, int(np.ceil((t_d11 - t_d9) / dt_eff)))
    dt_11 = (t_d11 - t_d9) / n_11
    for _ in range(n_11):
        st = rk4_step(st, A_int, tau0, 0.0, dt_11)
    s_d11 = st
    return np.array([s0, s_d9, s_d11, sc])

def sim_mono(params, t_d9=7.0, t_d11=9.0, t_const=4.0, t_pulse=1.0):
    s0, lam, f_pulse = params
    if lam <= 1e-5:
        return np.array([1e6, 1e6, 1e6, 1e6])
    s1 = s0 + (f_pulse / lam) * (1.0 - np.exp(-lam * t_pulse))
    s_d9 = s0 + (s1 - s0) * np.exp(-lam * (t_d9 - t_pulse))
    s_d11 = s0 + (s1 - s0) * np.exp(-lam * (t_d11 - t_pulse))
    s_co = s0 + (f_pulse / lam) * (1.0 - np.exp(-lam * t_const))
    return np.array([s0, s_d9, s_d11, s_co])

def fit_compare(obs_dict, key, label, include_const=True):
    # obs_dict has Ctrl, Trans_D9, Trans_D11, Const
    groups = ["Ctrl", "Trans_D9", "Trans_D11", "Const"] if include_const else ["Ctrl", "Trans_D9", "Trans_D11"]
    y_all = []
    idx_all = []
    for gi, g in enumerate(groups):
        vals = obs_dict[g][key]
        y_all.extend(vals)
        idx_all.extend([gi] * len(vals))
    y_all = np.array(y_all)
    idx_all = np.array(idx_all)
    n = len(y_all)

    # Fit Cusp (multi-start)
    best_c = (1e18, None, None)
    for A0 in [0.5, 1.0, 1.6]:
        for tau0 in [0.3, 1.0, 3.0]:
            for hp in [1.5, 5.0]:
                def resid_c(p):
                    pred4 = sim_cusp(p)
                    return pred4[idx_all] - y_all
                res = least_squares(resid_c, [A0, tau0, hp], bounds=([0.05, 0.05, 0.05], [5.0, 20.0, 30.0]), max_nfev=200)
                sse = float(np.sum(res.fun**2))
                if sse < best_c[0]:
                    best_c = (sse, res.x, sim_cusp(res.x))

    # Fit Monostable (multi-start)
    best_m = (1e18, None, None)
    for s0 in [-1.0]:
        for lam in [0.01, 0.1, 0.5, 2.0]:
            for fp in [0.5, 3.0]:
                def resid_m(p):
                    pred4 = sim_mono(p)
                    return pred4[idx_all] - y_all
                res = least_squares(resid_m, [s0, lam, fp], bounds=([-2.0, 1e-4, 0.01], [0.0, 20.0, 100.0]), max_nfev=200)
                sse = float(np.sum(res.fun**2))
                if sse < best_m[0]:
                    best_m = (sse, res.x, sim_mono(res.x))

    # Also test Monostable constrained by PH recovery rate! (Wait: PH recovers by D11, half-life ~1-2d -> lam >= 0.35/day)
    # First report completely unconstrained 3-param vs 3-param!
    k_c, k_m = 3, 3
    bic_c = n * np.log(best_c[0] / n) + k_c * np.log(n)
    bic_m = n * np.log(best_m[0] / n) + k_m * np.log(n)
    eps_c = np.sqrt(best_c[0]) / np.linalg.norm(y_all)
    eps_m = np.sqrt(best_m[0]) / np.linalg.norm(y_all)
    dU = (best_c[1][0]**2) / 4.0

    print(f"\n=== ODE FIT: {label} [{key}] (n={n}) ===")
    print(f"  Observed means: {[round(float(np.mean(obs_dict[g][key])), 3) for g in groups]}")
    print(f"  CUSP (3p): A_int={best_c[1][0]:.4f}, tau0={best_c[1][1]:.4f}, h_p={best_c[1][2]:.4f} | dU={dU:.4f} | SSE={best_c[0]:.4f} | eps_L2={eps_c:.4f} | BIC={bic_c:.2f}")
    print(f"             Preds: {[round(x,3) for x in best_c[2][:len(groups)]]}")
    print(f"  MONO (3p): s0={best_m[1][0]:.4f}, lam={best_m[1][1]:.4f}, f_p={best_m[1][2]:.4f} | SSE={best_m[0]:.4f} | eps_L2={eps_m:.4f} | BIC={bic_m:.2f}")
    print(f"             Preds: {[round(x,3) for x in best_m[2][:len(groups)]]}")
    print(f"  Delta BIC (MONO - CUSP) = {bic_m - bic_c:+.2f}")

fit_compare(out_rna, "s_irrev", "Main RNA-seq (Ctrl->TransD11 axis)")
fit_compare(out_gfp, "s_irrev", "constGFP RNA-seq (Ctrl->TransD11 axis)")
fit_compare(out_atac, "s_irrev", "Main ATAC-seq (Ctrl->TransD11 axis)")
fit_compare(out_rna, "s_const", "Main RNA-seq (Ctrl->Const axis)")
fit_compare(out_gfp, "s_const", "constGFP RNA-seq (Ctrl->Const axis)")
fit_compare(out_atac, "s_const", "Main ATAC-seq (Ctrl->Const axis)")
