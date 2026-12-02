"""
Referee Statistical Re-Audit for Paper 3 (LUMIERE Patient-Clustered Inference,
Bland-Altman / ICC Label-Swap Agreement, Parameterized T_min Sweep,
Khalatbari 2011 Conditional Stress-Test Grid, and Protocol 4 Variance-Based Power).
"""
import json
import pathlib
import numpy as np
import pandas as pd
from scipy import stats

LDIR = pathlib.Path(r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere")
OUT = LDIR / "lumiere_referee_clustered_audit.json"
rng = np.random.default_rng(42)

hdg = pd.read_csv(LDIR / "lumiere_intervals_hdg.csv")
clean = hdg[(~hdg["is_surgical"].astype(bool)) & (hdg["dw"] > 0)].copy()

# Clean growing Total intervals (V_tot_t >= 0.5 mL, dV_tot >= 1.0 mL)
grow_tot = clean[(clean["V_tot_t"] >= 0.5) & (clean["dV_tot"] >= 1.0)].copy()
grow_tot["ne_share"] = grow_tot["dV_NE"] / grow_tot["dV_tot"]
grow_tot["speed_ml_wk"] = grow_tot["dV_tot"] / grow_tot["dw"]

grow_cet = clean[(clean["V_CET_t"] >= 0.5) & (clean["dV_CET"] >= 1.0)].copy()

print(f"Clean non-surgical intervals: {len(clean)} across {clean['Patient'].nunique()} patients")
print(f"Clean growing Total: {len(grow_tot)} across {grow_tot['Patient'].nunique()} patients")
print(f"Clean growing CET:   {len(grow_cet)} across {grow_cet['Patient'].nunique()} patients")

res = {}

# =====================================================================
# 1. PATIENT-CLUSTERED BOOTSTRAP CIs FOR AGGREGATE & MEDIAN NE SHARE
# =====================================================================
print("\n=== 1. PATIENT-CLUSTERED BOOTSTRAP CIs (LUMIERE NE IMAGING SHARE) ===")
strata = [
    ("Routine (VDT >= 41.7 d)", grow_tot[grow_tot["VDT_d_tot"] >= 41.6667]),
    ("RANO-PD (All Clean)", grow_tot[grow_tot["is_rano_pd"].astype(bool)]),
    ("All Clean Growing", grow_tot),
    ("Rapid (VDT < 41.7 d)", grow_tot[grow_tot["VDT_d_tot"] < 41.6667]),
    ("Ultra-Rapid (VDT < 16.7 d)", grow_tot[grow_tot["VDT_d_tot"] < 16.6667]),
]

strata_out = {}
for name, sub in strata:
    pats = sub["Patient"].unique()
    pat_groups = [sub[sub["Patient"] == p] for p in pats]
    obs_agg = float(sub["dV_NE"].sum() / sub["dV_tot"].sum()) * 100.0
    obs_med = float(sub["ne_share"].median()) * 100.0
    obs_iqr = [float(sub["ne_share"].quantile(0.25))*100.0, float(sub["ne_share"].quantile(0.75))*100.0]

    # Patient-clustered bootstrap (2000 resamples of patients)
    b_agg = np.empty(2000)
    b_med = np.empty(2000)
    n_p = len(pat_groups)
    for b in range(2000):
        idx = rng.integers(0, n_p, size=n_p)
        dne = sum(pat_groups[i]["dV_NE"].sum() for i in idx)
        dtot = sum(pat_groups[i]["dV_tot"].sum() for i in idx)
        b_agg[b] = (dne / dtot) * 100.0
        shares = np.concatenate([pat_groups[i]["ne_share"].values for i in idx])
        b_med[b] = np.median(shares) * 100.0

    strata_out[name] = {
        "n_intervals": int(len(sub)),
        "n_patients": int(n_p),
        "agg_ne_pct": round(obs_agg, 1),
        "agg_cluster_boot95": [round(float(np.percentile(b_agg, 2.5)), 1), round(float(np.percentile(b_agg, 97.5)), 1)],
        "med_ne_pct": round(obs_med, 1),
        "med_iqr_pct": [round(obs_iqr[0], 1), round(obs_iqr[1], 1)],
        "med_cluster_boot95": [round(float(np.percentile(b_med, 2.5)), 1), round(float(np.percentile(b_med, 97.5)), 1)],
    }
    print(f"  {name:28s}: n={len(sub):3d} ({n_p:2d} pts) | Agg={obs_agg:5.1f}% {strata_out[name]['agg_cluster_boot95']} | Med={obs_med:5.1f}% {strata_out[name]['med_cluster_boot95']}")

# Patient-clustered mixed-effects / cluster-bootstrap test: Rapid vs Routine difference in BOTH agg and per-interval share
sub_r = grow_tot[grow_tot["VDT_d_tot"] < 41.6667]
sub_s = grow_tot[grow_tot["VDT_d_tot"] >= 41.6667]
all_pats = grow_tot["Patient"].unique()
diff_agg_boot = []
diff_med_boot = []
for b in range(2000):
    chosen = rng.choice(all_pats, size=len(all_pats), replace=True)
    df_b = pd.concat([grow_tot[grow_tot["Patient"] == p] for p in chosen], ignore_index=True)
    br = df_b[df_b["VDT_d_tot"] < 41.6667]
    bs = df_b[df_b["VDT_d_tot"] >= 41.6667]
    if len(br) > 0 and len(bs) > 0:
        diff_agg_boot.append(100.0*(br["dV_NE"].sum()/br["dV_tot"].sum() - bs["dV_NE"].sum()/bs["dV_tot"].sum()))
        diff_med_boot.append(100.0*(br["ne_share"].median() - bs["ne_share"].median()))
diff_agg_obs = 100.0*(sub_r["dV_NE"].sum()/sub_r["dV_tot"].sum() - sub_s["dV_NE"].sum()/sub_s["dV_tot"].sum())
diff_med_obs = 100.0*(sub_r["ne_share"].median() - sub_s["ne_share"].median())
p_agg_two = float(2.0 * min(np.mean(np.array(diff_agg_boot) <= 0), np.mean(np.array(diff_agg_boot) >= 0)))
p_med_two = float(2.0 * min(np.mean(np.array(diff_med_boot) <= 0), np.mean(np.array(diff_med_boot) >= 0)))
print(f"  Rapid - Routine (patient-clustered): dAgg={diff_agg_obs:+.1f}% (95% CI [{np.percentile(diff_agg_boot,2.5):+.1f}, {np.percentile(diff_agg_boot,97.5):+.1f}], p={p_agg_two:.4f}) | dMed={diff_med_obs:+.1f}% (95% CI [{np.percentile(diff_med_boot,2.5):+.1f}, {np.percentile(diff_med_boot,97.5):+.1f}], p={p_med_two:.4f})")

# Patient-clustered mixed-effects model (random intercept for Patient): ne_share ~ log10(speed_ml_wk) & MGMT effect
try:
    import statsmodels.formula.api as smf
    grow_tot["log_speed"] = np.log10(np.maximum(grow_tot["speed_ml_wk"], 1e-4))
    # Clip extreme outlier ne_share ratios for stable linear mixed model, report both raw and clipped [0,1]
    grow_tot["ne_share_clip"] = grow_tot["ne_share"].clip(0.0, 1.0)
    md = smf.mixedlm("ne_share_clip ~ log_speed", grow_tot, groups=grow_tot["Patient"]).fit()
    lmm_slope = float(md.params["log_speed"])
    lmm_p = float(md.pvalues["log_speed"])
    print(f"  Patient-clustered LMM (per-interval NE share ~ log10(mL/wk)): slope={lmm_slope:+.4f}, p={lmm_p:.4f}")
    # Also patient-clustered LMM for MGMT effect on log10(Omega_60)
    m_sub = grow_tot[grow_tot["MGMT_clean"].isin(["methylated", "unmethylated"])].copy()
    m_sub["log_om"] = np.log10(np.maximum(m_sub["Om60_tot"], 1e-6))
    m_sub["is_unmeth"] = (m_sub["MGMT_clean"] == "unmethylated").astype(int)
    md_m = smf.mixedlm("log_om ~ is_unmeth", m_sub, groups=m_sub["Patient"]).fit()
    print(f"  Patient-clustered LMM (MGMT unmeth on log10 Om60_tot): beta={md_m.params['is_unmeth']:+.4f} ({10**md_m.params['is_unmeth']:.2f}x), p={md_m.pvalues['is_unmeth']:.4f}")
    res["lmm_patient_clustered"] = {
        "ne_share_vs_log_speed_slope": round(lmm_slope, 4),
        "ne_share_vs_log_speed_p": round(lmm_p, 4),
        "mgmt_log10_om_beta": round(float(md_m.params["is_unmeth"]), 4),
        "mgmt_fold_ratio": round(float(10**md_m.params["is_unmeth"]), 3),
        "mgmt_lmm_p": round(float(md_m.pvalues["is_unmeth"]), 4),
    }
except Exception as e:
    print("  LMM note:", e)

res["strata_patient_clustered"] = strata_out
res["rapid_vs_routine_clustered"] = {
    "diff_agg_pct": round(diff_agg_obs, 2),
    "diff_agg_ci95": [round(float(np.percentile(diff_agg_boot, 2.5)), 2), round(float(np.percentile(diff_agg_boot, 97.5)), 2)],
    "diff_agg_p": round(p_agg_two, 4),
    "diff_med_pct": round(diff_med_obs, 2),
    "diff_med_ci95": [round(float(np.percentile(diff_med_boot, 2.5)), 2), round(float(np.percentile(diff_med_boot, 97.5)), 2)],
    "diff_med_p": round(p_med_two, 4),
}

# =====================================================================
# 2. PARAMETERIZED T_min SENSITIVITY SWEEP ON LUMIERE
# =====================================================================
print("\n=== 2. PARAMETERIZED T_min SENSITIVITY SWEEP (LUMIERE) ===")
t_grid = [36.0, 48.0, 60.0, 72.0, 108.0, 150.0, 200.0]
sweep = []
for Tmin in t_grid:
    om_tot = Tmin / grow_tot["VDT_h_tot"]
    om_cet = Tmin / grow_cet["VDT_h_CET"]
    row = {
        "T_min_h": Tmin,
        "T_min_d": round(Tmin/24.0, 2),
        "tot_breach_n": int((om_tot > 1.0).sum()),
        "tot_breach_pct": round(100.0 * (om_tot > 1.0).mean(), 2),
        "tot_max_omega": round(float(om_tot.max()), 3),
        "cet_breach_n": int((om_cet > 1.0).sum()),
        "cet_breach_pct": round(100.0 * (om_cet > 1.0).mean(), 2),
        "cet_max_omega": round(float(om_cet.max()), 3),
    }
    sweep.append(row)
    print(f"  T_min={Tmin:5.1f}h ({Tmin/24:4.2f}d): Total breach={row['tot_breach_n']:2d}/{len(grow_tot)} ({row['tot_breach_pct']:4.1f}%, max={row['tot_max_omega']:.3f}) | CET breach={row['cet_breach_n']:2d}/{len(grow_cet)} ({row['cet_breach_pct']:4.1f}%, max={row['cet_max_omega']:.3f})")
res["parameterized_Tmin_sweep"] = sweep

# =====================================================================
# 3. BLAND-ALTMAN & ICC(3,1) AGREEMENT FOR DEEPBRATUMIA LABEL SWAP
# =====================================================================
print("\n=== 3. BLAND-ALTMAN & ICC AGREEMENT (HD-GLIO vs LABEL-SWAPPED DBT) ===")
# Extract unique scan pairs from hdg intervals (tp_t and tp_t1)
s1 = hdg[["Patient", "tp_t", "V_CET_t", "DBT_CET_t", "DBT_NEC_t"]].rename(
    columns={"tp_t": "tp", "V_CET_t": "hdg_cet", "DBT_CET_t": "dbt_l1_cet", "DBT_NEC_t": "dbt_l2_nec"})
s2 = hdg[["Patient", "tp_t1", "V_CET_t1", "DBT_CET_t1", "DBT_NEC_t1"]].rename(
    columns={"tp_t1": "tp", "V_CET_t1": "hdg_cet", "DBT_CET_t1": "dbt_l1_cet", "DBT_NEC_t1": "dbt_l2_nec"})
scans = pd.concat([s1, s2], ignore_index=True).drop_duplicates(subset=["Patient", "tp"]).dropna()

def icc_2_1(x, y):
    # Two-way random effects, absolute agreement, single measurement ICC(2,1)
    M = np.column_stack([x, y])
    n, k = M.shape
    grand = M.mean()
    row_m = M.mean(axis=1)
    col_m = M.mean(axis=0)
    SS_r = k * np.sum((row_m - grand) ** 2)
    SS_c = n * np.sum((col_m - grand) ** 2)
    SS_e = np.sum((M - row_m[:, None] - col_m[None, :] + grand) ** 2)
    MS_r = SS_r / (n - 1)
    MS_c = SS_c / (k - 1)
    MS_e = SS_e / ((n - 1) * (k - 1))
    return float((MS_r - MS_e) / (MS_r + (k - 1) * MS_e + k * (MS_c - MS_e) / n))

x = scans["hdg_cet"].values
y1 = scans["dbt_l1_cet"].values
y2 = scans["dbt_l2_nec"].values
diff1 = y1 - x
ba_bias = float(np.mean(diff1))
ba_sd = float(np.std(diff1, ddof=1))
ba_loa = [ba_bias - 1.96*ba_sd, ba_bias + 1.96*ba_sd]
icc_l1 = icc_2_1(x, y1)
icc_l2 = icc_2_1(x, y2)
print(f"  Unique paired scans: n={len(scans)}")
print(f"  Reassigned DBT Label 1 vs HDG CET: r={np.corrcoef(x,y1)[0,1]:.4f}, ICC(2,1)={icc_l1:.4f}, Bland-Altman bias={ba_bias:+.2f} mL (95% LoA [{ba_loa[0]:+.2f}, {ba_loa[1]:+.2f}] mL)")
print(f"  Raw DBT Label 2 vs HDG CET:        r={np.corrcoef(x,y2)[0,1]:.4f}, ICC(2,1)={icc_l2:.4f}")
res["bland_altman_icc"] = {
    "n_scans": int(len(scans)),
    "l1_vs_hdg_r": round(float(np.corrcoef(x, y1)[0, 1]), 4),
    "l1_vs_hdg_icc21": round(icc_l1, 4),
    "l1_vs_hdg_ba_bias_ml": round(ba_bias, 2),
    "l1_vs_hdg_ba_loa95_ml": [round(ba_loa[0], 2), round(ba_loa[1], 2)],
    "l2_vs_hdg_r": round(float(np.corrcoef(x, y2)[0, 1]), 4),
    "l2_vs_hdg_icc21": round(icc_l2, 4),
}

# =====================================================================
# 4. KHALATBARI 2011 CONDITIONAL STRESS-TEST SENSITIVITY GRID
# =====================================================================
print("\n=== 4. KHALATBARI 2011 (20 mL IN 7 d = 168 h) SENSITIVITY GRID ===")
k_grid = []
for V0 in [0.10, 0.45, 1.00, 2.00]:
    for Tpot in [36.0, 48.0, 60.0, 72.0]:
        v_max_phi0 = min(20.0, V0 * (2.0 ** (168.0 / Tpot)))
        v_max_phi50 = min(20.0, V0 * (2.0 ** (168.0 * 0.5 / Tpot)))
        f_nm_0 = 100.0 * (1.0 - v_max_phi0 / 20.0)
        f_nm_50 = 100.0 * (1.0 - v_max_phi50 / 20.0)
        k_grid.append({
            "V0_mL": V0, "T_pot_h": Tpot,
            "max_cell_mL_phi0": round(v_max_phi0, 2), "non_cell_pct_phi0": round(f_nm_0, 1),
            "max_cell_mL_phi50": round(v_max_phi50, 2), "non_cell_pct_phi50": round(f_nm_50, 1),
        })
        if V0 in [0.45, 2.00]:
            print(f"  V0={V0:4.2f} mL, Tpot={Tpot:4.1f}h: phi=0 -> {v_max_phi0:5.2f} mL ({f_nm_0:4.1f}% non-cell) | phi=0.5 -> {v_max_phi50:5.2f} mL ({f_nm_50:4.1f}% non-cell)")
res["khalatbari_sensitivity_grid"] = k_grid

# =====================================================================
# 5. PROTOCOL 4 VARIANCE-BASED SAMPLE-SIZE CALCULATION
# =====================================================================
print("\n=== 5. PROTOCOL 4 VARIANCE-BASED POWER CALCULATION (alpha=0.01, 90% power, delta=25% share) ===")
# Testing H0: tumor cellular volume share >= 50% vs HA: <= 25% (or paired delta = 25 percentage points)
p4_power = []
for sd_pct in [15.0, 20.0, 25.0, 30.0]:
    # Two-sided one-sample/paired t-test at alpha=0.01, power >= 0.90 for effect delta=25 percentage points
    delta = 25.0
    for n_req in range(6, 100):
        df_t = n_req - 1
        t_crit = stats.t.ppf(1.0 - 0.01 / 2.0, df_t)
        ncp = delta / (sd_pct / np.sqrt(n_req))
        pwr = 1.0 - stats.nct.cdf(t_crit, df_t, ncp) + stats.nct.cdf(-t_crit, df_t, ncp)
        if pwr >= 0.90:
            p4_power.append({"assumed_SD_pct": sd_pct, "delta_pct": delta, "alpha": 0.01, "n_required": n_req, "achieved_power": round(float(pwr), 3)})
            print(f"  SD={sd_pct:4.1f}%, delta={delta:4.1f}%: n={n_req:2d} patients/cohort (power={pwr:.3f})")
            break
res["protocol4_variance_power"] = p4_power

OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"\nSaved Paper 3 referee audit JSON to: {OUT}")
