import os
import pandas as pd
import numpy as np
from scipy import stats

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"
df_hdg = pd.read_csv(os.path.join(BASE, "lumiere_intervals_hdg.csv"))
df_dbt = pd.read_csv(os.path.join(BASE, "lumiere_intervals_dbt.csv"))

ns_hdg = df_hdg[(df_hdg["dw"] > 0) & (~df_hdg["is_surgical"])].copy()
ns_dbt = df_dbt[(df_dbt["dw"] > 0) & (~df_dbt["is_surgical"])].copy()

print("=== 1. INTERVAL DURATION (dw, weeks) DISTRIBUTION IN NON-SURGICAL FOLLOW-UP ===")
for name, sub in [
    ("All NS (n=399)", ns_hdg),
    ("HDG Tot Clean (n=224)", ns_hdg[(ns_hdg["V_tot_t"] >= 0.5) & (ns_hdg["dV_tot"] >= 1.0)]),
    ("HDG CET Clean (n=73)", ns_hdg[(ns_hdg["V_CET_t"] >= 0.5) & (ns_hdg["dV_CET"] >= 1.0)]),
]:
    q = sub["dw"].quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    print(f"  {name:24s}: min={sub['dw'].min()}w, p10={q[0.10]:.1f}w, med={q[0.50]:.1f}w (IQR {q[0.25]:.1f}-{q[0.75]:.1f}w), "
          f"dw<=2w: {(sub['dw']<=2).sum()}, dw<=4w: {(sub['dw']<=4).sum()}, dw<=6w: {(sub['dw']<=6).sum()}")

print("\n=== 2. SHORT-INTERVAL SUBSET (dw <= 4 weeks) IN HDG ===")
short = ns_hdg[ns_hdg["dw"] <= 4]
print(short[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
             "V_tot_t", "V_tot_t1", "dV_tot", "V_CET_t", "V_CET_t1", "dV_CET", "dV_NE",
             "Om60_tot", "Om200_tot", "Om60_CET", "Om200_CET", "LT3M_t1"]].round(2).to_string(index=False))

print("\n=== 3. ALL UNFILTERED CET INTERVALS WITH Om200 > 1 (HDG) ===")
cet_u = ns_hdg[(ns_hdg["V_CET_t"] > 0) & (ns_hdg["dV_CET"] > 0) & (ns_hdg["Om200_CET"] > 1.0)].sort_values("Om60_CET", ascending=False)
print(cet_u[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
             "V_CET_t", "V_CET_t1", "dV_CET", "dV_NE", "ND_CET", "VDT_d_CET",
             "Om60_CET", "Om60_phi50_CET", "Om200_CET", "LT3M_t1", "MGMT_clean"]].round(3).to_string(index=False))

print("\n=== 4. ALL UNFILTERED CET INTERVALS WITH Om200 > 1 (DBT label-corrected) ===")
cet_du = ns_dbt[(ns_dbt["V_CET_t"] > 0) & (ns_dbt["dV_CET"] > 0) & (ns_dbt["Om200_CET"] > 1.0)].sort_values("Om60_CET", ascending=False)
print(cet_du[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
              "V_CET_t", "V_CET_t1", "dV_CET", "dV_ED", "dV_NEC", "ND_CET", "VDT_d_CET",
              "Om60_CET", "Om60_phi50_CET", "Om200_CET", "LT3M_t1", "MGMT_clean"]].round(3).to_string(index=False))

print("\n=== 5. ZERO-TO-POSITIVE CET RECURRENCE INTERVALS (V_CET_t == 0, V_CET_t1 >= 1.0 mL) IN HDG ===")
z2p = ns_hdg[(ns_hdg["V_CET_t"] == 0) & (ns_hdg["V_CET_t1"] >= 1.0)].sort_values("dw")
print(f"Count: {len(z2p)} intervals")
print(z2p[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
           "V_CET_t", "V_CET_t1", "V_NE_t", "V_NE_t1", "dV_NE", "LT3M_t1"]].head(15).round(2).to_string(index=False))

print("\n=== 6. TOP 15 FASTEST CLEAN TOTAL-LESION INTERVALS (HDG, V0>=0.5, dV>=1.0) ===")
tot_c = ns_hdg[(ns_hdg["V_tot_t"] >= 0.5) & (ns_hdg["dV_tot"] >= 1.0)].sort_values("Om60_tot", ascending=False)
tot_c["NE_frac_pct"] = 100.0 * tot_c["dV_NE"] / tot_c["dV_tot"]
print(tot_c[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
             "V_tot_t", "V_tot_t1", "dV_tot", "dV_NE", "dV_CET", "NE_frac_pct",
             "VDT_d_tot", "Om60_tot", "Om200_tot", "DBT_ED_t", "DBT_ED_t1"]].head(15).round(2).to_string(index=False))

print("\n=== 7. TOP 15 BIGGEST ABSOLUTE EDEMA/NON-ENHANCING SURGES (HDG, dV_tot) ===")
big_ed = tot_c.sort_values("dV_NE", ascending=False)
print(big_ed[["Patient", "tp_t", "tp_t1", "dw", "rating_t", "rating_t1",
              "V_tot_t", "V_tot_t1", "dV_tot", "dV_NE", "dV_CET", "NE_frac_pct",
              "VDT_d_tot", "Om200_tot"]].head(15).round(2).to_string(index=False))

print("\n=== 8. PURE NON-ENHANCING EDEMA GROWTH RATE (Om on V_NE alone, V_NE_t>=0.5, dV_NE>=1.0) ===")
ne_c = ns_hdg[(ns_hdg["V_NE_t"] >= 0.5) & (ns_hdg["dV_NE"] >= 1.0)].copy()
ne_c["ND_NE"] = np.log2(ne_c["V_NE_t1"] / ne_c["V_NE_t"])
ne_c["VDT_d_NE"] = ne_c["dt_d"] / ne_c["ND_NE"]
ne_c["Om60_NE"] = ne_c["ND_NE"] * 60.0 / ne_c["dt_h"]
ne_c["Om200_NE"] = ne_c["ND_NE"] * 200.0 / ne_c["dt_h"]
print(f"n={len(ne_c)} clean non-enhancing growing intervals | Om60>1: {(ne_c['Om60_NE']>1).sum()}, Om200>1: {(ne_c['Om200_NE']>1).sum()} | "
      f"med VDT={ne_c['VDT_d_NE'].median():.1f} d, min VDT={ne_c['VDT_d_NE'].min():.2f} d, max Om200={ne_c['Om200_NE'].max():.3f}")

print("\n=== 9. REALISTIC HUMAN GBM ATTRITION CHECK (Hoshino Tpot=200h, phi=0.75 or 0.80 -> VDT_min = 33.3d / 41.7d) ===")
for name, sub, col_vdt in [
    ("HDG Tot Clean (n=224)", tot_c, "VDT_d_tot"),
    ("HDG Tot RANO-PD Clean (n=147)", tot_c[tot_c["is_rano_pd"]], "VDT_d_tot"),
    ("HDG CET Clean (n=73)", ns_hdg[(ns_hdg["V_CET_t"] >= 0.5) & (ns_hdg["dV_CET"] >= 1.0)], "VDT_d_CET"),
    ("HDG CET RANO-PD Clean (n=56)", ns_hdg[ns_hdg["is_rano_pd"] & (ns_hdg["V_CET_t"] >= 0.5) & (ns_hdg["dV_CET"] >= 1.0)], "VDT_d_CET"),
]:
    v = sub[col_vdt]
    print(f"  {name:30s}: VDT<2.5d (Om60>1): {(v<2.5).sum()}/{len(v)} ({100*(v<2.5).mean():.1f}%) | "
          f"VDT<5.0d (Om60_p50>1): {(v<5.0).sum()}/{len(v)} ({100*(v<5.0).mean():.1f}%) | "
          f"VDT<8.33d (Om200>1): {(v<8.333).sum()}/{len(v)} ({100*(v<8.333).mean():.1f}%) | "
          f"VDT<16.7d (Om200_p50>1): {(v<16.667).sum()}/{len(v)} ({100*(v<16.667).mean():.1f}%) | "
          f"VDT<41.7d (Om200_p80>1): {(v<41.667).sum()}/{len(v)} ({100*(v<41.667).mean():.1f}%)")

print("\n=== 10. FULL LONGITUDINAL TRAJECTORIES FOR CANDIDATE PANEL C PATIENTS ===")
# Check Patient-042, Patient-037, plus biggest edema surge patients and steady CET growers
from analyze_lumiere_gbm import load_and_clean
_, _, hdg_scans, dbt_scans = load_and_clean()
cand_pats = ["Patient-042", "Patient-037"] + list(big_ed["Patient"].drop_duplicates().head(6))
# Also find patients with steady monotonic CET growth (at least 4 scans, CET grows cleanly)
cet_grow_counts = ns_hdg[(ns_hdg["V_CET_t"] >= 0.5) & (ns_hdg["dV_CET"] >= 1.0)].groupby("Patient").size().sort_values(ascending=False)
print("Patients with most clean CET growing intervals:", cet_grow_counts.head(8).to_dict())
cand_pats += list(cet_grow_counts.head(4).index)
seen = set()
for pat in cand_pats:
    if pat in seen:
        continue
    seen.add(pat)
    g = hdg_scans[hdg_scans["Patient"] == pat].sort_values(["week", "sub"])
    print(f"\n--- {pat} ({len(g)} scans) ---")
    print(g[["TimePoint", "week", "Rating", "LT3M", "V_CET", "V_NE", "V_total", "DBT_CET", "DBT_NEC", "DBT_ED"]].round(2).to_string(index=False))
