import os
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"
dbt = pd.read_csv(os.path.join(BASE, "21187033_LUMIERE-pyradiomics-deepbratumia-features.csv"), low_memory=False)
hdg = pd.read_csv(os.path.join(BASE, "21187030_LUMIERE-pyradiomics-hdglioauto-features.csv"), low_memory=False)
rano = pd.read_csv(os.path.join(BASE, "21195556_LUMIERE-ExpertRating-v202211.csv"))
rano.columns = ["Patient", "TimePoint", "LessThan3Months", "NonMeasurableLesions", "Rating", "Rationale"]
rano["Rating_clean"] = rano["Rating"].astype(str).str.strip()

print("=== 1. INTENSITY SIGNATURE BY LABEL & SEQUENCE (DeepBraTumIA) ===")
# Normalize each scan's sequence intensity by image mean to compare CT1 vs T1 vs T2 vs FLAIR cleanly
for name, df in [("DeepBraTumIA", dbt), ("HD-GLIO-AUTO", hdg)]:
    print(f"\n--- {name} ---")
    sub = df.dropna(subset=["original_firstorder_Mean", "diagnostics_Image-original_Mean"]).copy()
    sub["norm_mean"] = sub["original_firstorder_Mean"] / sub["diagnostics_Image-original_Mean"].replace(0, np.nan)
    piv_raw = sub.pivot_table(index=["Label", "Label name"], columns="Sequence", values="original_firstorder_Mean", aggfunc="median")
    piv_norm = sub.pivot_table(index=["Label", "Label name"], columns="Sequence", values="norm_mean", aggfunc="median")
    print("Median raw original_firstorder_Mean:")
    print(piv_raw.round(1).to_string())
    print("\nMedian normalized intensity (ROI_Mean / WholeImage_Mean):")
    print(piv_norm.round(3).to_string())

print("\n=== 2. CHECK CT1/T1 ENHANCEMENT RATIO WITHIN EACH SCAN (Pre-Op scans only) ===")
dbt_m = dbt.merge(rano.drop_duplicates(["Patient", "TimePoint"]), left_on=["Patient", "Time point"], right_on=["Patient", "TimePoint"])
hdg_m = hdg.merge(rano.drop_duplicates(["Patient", "TimePoint"]), left_on=["Patient", "Time point"], right_on=["Patient", "TimePoint"])

for name, df in [("DeepBraTumIA (Pre-Op)", dbt_m[dbt_m["Rating_clean"] == "Pre-Op"]),
                 ("HD-GLIO-AUTO (Pre-Op)", hdg_m[hdg_m["Rating_clean"] == "Pre-Op"])]:
    print(f"\n--- {name} ---")
    sub = df.dropna(subset=["original_firstorder_Mean", "diagnostics_Image-original_Mean"]).copy()
    sub["norm_mean"] = sub["original_firstorder_Mean"] / sub["diagnostics_Image-original_Mean"].replace(0, np.nan)
    p = sub.pivot_table(index=["Patient", "Time point", "Label", "Label name"], columns="Sequence", values="norm_mean").reset_index()
    p["CT1_over_T1"] = p["CT1"] / p["T1"]
    print(p.groupby(["Label", "Label name"])[["CT1", "T1", "T2", "FLAIR", "CT1_over_T1"]].median().round(3).to_string())

print("\n=== 3. CHECK VOLUME CHANGE Pre-Op -> Post-Op CRET (Complete Resection of Enhancing Tumor!) ===")
cret = rano[(rano["Rating_clean"] == "Post-Op") & (rano["Rationale"].fillna("").str.contains("CRET"))][["Patient", "TimePoint"]].drop_duplicates()
dbt_vol = dbt[dbt["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0) / 1000.0
hdg_vol = hdg[hdg["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0) / 1000.0
v = dbt_vol.join(hdg_vol, lsuffix="_DBT", rsuffix="_HDG").reset_index()
v_cret = v.merge(cret, left_on=["Patient", "Time point"], right_on=["Patient", "TimePoint"])
print(f"CRET Post-Op scans (n={len(v_cret)}) median volumes (mL):")
print(v_cret[["Necrosis", "Contrast-enhancing_DBT", "Edema", "Contrast-enhancing_HDG", "Non-enhancing"]].median().round(2).to_string())
print("Fraction with volume < 0.5 mL in CRET Post-Op scans:")
print((v_cret[["Necrosis", "Contrast-enhancing_DBT", "Edema", "Contrast-enhancing_HDG", "Non-enhancing"]] < 0.5).mean().round(3).to_string())

print("\n=== 4. CHECK LINEAR SLOPE & RATIO: DBT Label 1 ('Necrosis') vs HDG Contrast-enhancing ===")
valid = v[(v["Necrosis"] >= 1.0) & (v["Contrast-enhancing_HDG"] >= 1.0)]
print(f"n={len(valid)} scans with both >=1 mL:")
print(f"  median ratio DBT_Label1('Necrosis') / HDG_CET = {(valid['Necrosis']/valid['Contrast-enhancing_HDG']).median():.3f} "
      f"(IQR {(valid['Necrosis']/valid['Contrast-enhancing_HDG']).quantile(0.25):.3f} - {(valid['Necrosis']/valid['Contrast-enhancing_HDG']).quantile(0.75):.3f})")
print(f"  Pearson r = {valid['Necrosis'].corr(valid['Contrast-enhancing_HDG']):.4f}")
valid_ed = v[(v["Edema"] >= 1.0) & (v["Non-enhancing"] >= 1.0)]
print(f"Edema vs Non-enhancing (n={len(valid_ed)}):")
print(f"  median ratio DBT_Label3('Edema') / HDG_NonEnh = {(valid_ed['Edema']/valid_ed['Non-enhancing']).median():.3f} "
      f"(IQR {(valid_ed['Edema']/valid_ed['Non-enhancing']).quantile(0.25):.3f} - {(valid_ed['Edema']/valid_ed['Non-enhancing']).quantile(0.75):.3f})")
print(f"  Pearson r = {valid_ed['Edema'].corr(valid_ed['Non-enhancing']):.4f}")
