import os
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"
rano = pd.read_csv(os.path.join(BASE, "21195556_LUMIERE-ExpertRating-v202211.csv"))
dbt  = pd.read_csv(os.path.join(BASE, "21187033_LUMIERE-pyradiomics-deepbratumia-features.csv"), low_memory=False)
hdg  = pd.read_csv(os.path.join(BASE, "21187030_LUMIERE-pyradiomics-hdglioauto-features.csv"), low_memory=False)
rano.columns = ["Patient", "TimePoint", "LessThan3Months", "NonMeasurableLesions", "Rating", "Rationale"]
rano["Rating_clean"] = rano["Rating"].astype(str).str.strip()

# 1. Cross-correlation matrix between DBT labels and HDG labels
dbt_p = dbt[dbt["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0.0) / 1000.0 # mL
hdg_p = hdg[hdg["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0.0) / 1000.0 # mL
m = dbt_p.join(hdg_p, lsuffix="_DBT", rsuffix="_HDG")
m["Total_DBT"] = m["Contrast-enhancing_DBT"] + m["Necrosis"] + m["Edema"]
m["Total_HDG"] = m["Contrast-enhancing_HDG"] + m["Non-enhancing"]
m["NonEnh_DBT"] = m["Necrosis"] + m["Edema"]

print("=== 1. CORRELATION MATRIX (ALL 599 SCANS, mL) ===")
print(m.corr().round(3).to_string())

print("\n=== 2. SUMMARY STATS PER LABEL (mL) ===")
print(m.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(2).to_string())

print("\n=== 3. WHERE DO DBT AND HDG DISAGREE ON CET? (Top 15 biggest |DBT_CET - HDG_CET|) ===")
m["CET_diff"] = m["Contrast-enhancing_DBT"] - m["Contrast-enhancing_HDG"]
m_rano = m.reset_index().merge(
    rano.drop_duplicates(["Patient", "TimePoint"]),
    left_on=["Patient", "Time point"], right_on=["Patient", "TimePoint"], how="left"
)
print(m_rano.reindex(m_rano["CET_diff"].abs().sort_values(ascending=False).index)[
    ["Patient", "Time point", "Rating_clean", "Contrast-enhancing_DBT", "Contrast-enhancing_HDG", "Necrosis", "Edema", "Non-enhancing"]
].head(20).round(2).to_string())

print("\n=== 4. CORRELATION BY RANO RATING (Pre-Op vs PD vs SD vs Post-Op) ===")
for r in ["Pre-Op", "Post-Op", "SD", "PD", "CR", "PR"]:
    sub = m_rano[m_rano["Rating_clean"] == r]
    if len(sub) >= 5:
        r_cet = sub["Contrast-enhancing_DBT"].corr(sub["Contrast-enhancing_HDG"])
        r_tot = sub["Total_DBT"].corr(sub["Total_HDG"])
        r_ed  = sub["NonEnh_DBT"].corr(sub["Non-enhancing"])
        r_nec_hdgcet = sub["Necrosis"].corr(sub["Contrast-enhancing_HDG"])
        r_ed_hdgcet  = sub["Edema"].corr(sub["Contrast-enhancing_HDG"])
        r_dbtcet_hdgne = sub["Contrast-enhancing_DBT"].corr(sub["Non-enhancing"])
        print(f"  {r:8s} (n={len(sub):3d}): r(CET)={r_cet:.3f}, r(Tot)={r_tot:.3f}, r(NonEnh)={r_ed:.3f} | "
              f"r(DBT_Nec,HDG_CET)={r_nec_hdgcet:.3f}, r(DBT_CET,HDG_NE)={r_dbtcet_hdgne:.3f} | "
              f"med CET DBT={sub['Contrast-enhancing_DBT'].median():.2f} vs HDG={sub['Contrast-enhancing_HDG'].median():.2f} mL")

print("\n=== 5. CHECK DUPLICATE (Patient, TimePoint) IN RANO ===")
dups = rano[rano.duplicated(["Patient", "TimePoint"], keep=False)]
print(dups.to_string())

print("\n=== 6. CHECK ALL PATIENTS WITH MISMATCHED TIMEPOINTS BETWEEN RANO AND PYRADIOMICS ===")
for pat in sorted(set(rano["Patient"]) | set(dbt["Patient"])):
    sr = sorted(rano[rano["Patient"] == pat]["TimePoint"].unique())
    sd = sorted(dbt[dbt["Patient"] == pat]["Time point"].unique())
    if sr != sd:
        only_r = sorted(set(sr) - set(sd))
        only_d = sorted(set(sd) - set(sr))
        if only_d: # scans in pyradiomics missing from RANO
            print(f"  {pat}: only_RANO={only_r} | only_PYRAD={only_d}")
