import os
import re
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"
demo = pd.read_csv(os.path.join(BASE, "21195559_LUMIERE-Demographics_Pathology.csv"))
rano = pd.read_csv(os.path.join(BASE, "21195556_LUMIERE-ExpertRating-v202211.csv"))
dbt  = pd.read_csv(os.path.join(BASE, "21187033_LUMIERE-pyradiomics-deepbratumia-features.csv"), low_memory=False)
hdg  = pd.read_csv(os.path.join(BASE, "21187030_LUMIERE-pyradiomics-hdglioauto-features.csv"), low_memory=False)

# Rename RANO columns for convenience
rano.columns = ["Patient", "TimePoint", "LessThan3Months", "NonMeasurableLesions", "Rating", "Rationale"]
rano["Rating_clean"] = rano["Rating"].astype(str).str.strip()
rano.loc[rano["Rating"].isna(), "Rating_clean"] = "MISSING"

print("=== 1. RANO RATINGS AUDIT ===")
print(rano["Rating_clean"].value_counts(dropna=False))
print("\nRows with MISSING or Post-Op/PD rating:")
print(rano[rano["Rating_clean"].isin(["MISSING", "Post-Op/PD"])].to_string())

print("\nLessThan3Months vs Rating:")
print(pd.crosstab(rano["Rating_clean"], rano["LessThan3Months"].fillna("No")))

print("\nCheck all unique TimePoint patterns:")
all_tps = sorted(set(rano["TimePoint"].unique()) | set(dbt["Time point"].unique()) | set(hdg["Time point"].unique()))
non_std = [tp for tp in all_tps if not re.match(r"^week-\d{3}(-\d+)?$", str(tp))]
print(f"Total unique TimePoint strings: {len(all_tps)}, non-standard: {non_std}")

# Check multi-scan same week (with -1, -2, etc.)
hyphen_tps = [tp for tp in all_tps if re.match(r"^week-\d{3}-\d+$", str(tp))]
print(f"Hyphenated TimePoints ({len(hyphen_tps)}): {hyphen_tps[:30]}")

print("\nRANO rows with hyphenated TimePoints after week-000:")
post_w0_hyphen = rano[rano["TimePoint"].str.contains(r"week-(?!000)\d{3}-", regex=True)]
print(post_w0_hyphen[["Patient", "TimePoint", "Rating_clean", "LessThan3Months", "Rationale"]].to_string())

print("\n=== 2. REPEAT SURGERIES (Post-Op after week-000) ===")
late_postop = rano[(rano["Rating_clean"].str.contains("Post-Op")) & (~rano["TimePoint"].str.startswith("week-000"))]
print(f"Count of Post-Op scans after week-000: {len(late_postop)}")
print(late_postop[["Patient", "TimePoint", "Rating_clean", "Rationale"]].head(25).to_string())

print("\n=== 3. SEQUENCE CONSISTENCY & MISSINGNESS IN PYRADIOMICS ===")
for name, df in [("DeepBraTumIA", dbt), ("HD-GLIO-AUTO", hdg)]:
    print(f"\n--- {name} ---")
    # Check if VoxelVolume is identical across CT1, T1, T2, FLAIR
    g = df.groupby(["Patient", "Time point", "Label name"])["original_shape_VoxelVolume"]
    nunique_vals = g.nunique(dropna=True)
    n_nonnull = g.count()
    print(f"Groups total: {len(nunique_vals)} | groups with >1 distinct VoxelVolume across seqs: {(nunique_vals > 1).sum()}")
    print(f"Distribution of non-null sequence counts per (Patient, TP, Label): {n_nonnull.value_counts().to_dict()}")
    # Check when VoxelVolume is NaN: is diagnostics_Mask-original_VoxelNum also NaN?
    na_rows = df[df["original_shape_VoxelVolume"].isna()]
    print(f"Rows with NaN VoxelVolume: {len(na_rows)} | non-null Mask VoxelNum in those rows: {na_rows['diagnostics_Mask-original_VoxelNum'].notna().sum()}")
    print("NaN VoxelVolume by Label name (unique scans):",
          na_rows.drop_duplicates(["Patient", "Time point", "Label name"])["Label name"].value_counts().to_dict())
    # Check spacing
    print("Top Mask-original_Spacing values:", df["diagnostics_Mask-original_Spacing"].value_counts(dropna=False).head(10).to_dict())
    # Check VoxelVolume vs MeshVolume difference
    valid = df.dropna(subset=["original_shape_VoxelVolume", "original_shape_MeshVolume"]).drop_duplicates(["Patient", "Time point", "Label name"])
    rel_diff = np.abs(valid["original_shape_VoxelVolume"] - valid["original_shape_MeshVolume"]) / np.maximum(valid["original_shape_VoxelVolume"], 1e-9)
    print(f"VoxelVolume vs MeshVolume relative diff (median / p95 / max): {np.median(rel_diff):.4f} / {np.percentile(rel_diff, 95):.4f} / {np.max(rel_diff):.4f}")
    print(f"Min/Median/Max VoxelVolume (mm^3): {valid['original_shape_VoxelVolume'].min():.1f} / {valid['original_shape_VoxelVolume'].median():.1f} / {valid['original_shape_VoxelVolume'].max():.1f}")

print("\n=== 4. SCAN COVERAGE: RANO vs DBT vs HDG ===")
s_rano = set(zip(rano["Patient"], rano["TimePoint"]))
s_dbt  = set(zip(dbt["Patient"], dbt["Time point"]))
s_hdg  = set(zip(hdg["Patient"], hdg["Time point"]))
print(f"Unique (Patient, TP): RANO={len(s_rano)}, DBT={len(s_dbt)}, HDG={len(s_hdg)}")
print(f"DBT == HDG exact set? {s_dbt == s_hdg}")
print(f"In RANO not in DBT: {len(s_rano - s_dbt)} | In DBT not in RANO: {len(s_dbt - s_rano)}")
if len(s_dbt - s_rano) > 0:
    print("Examples in DBT not in RANO:", sorted(list(s_dbt - s_rano))[:15])
if len(s_rano - s_dbt) > 0:
    print("Examples in RANO not in DBT:", sorted(list(s_rano - s_dbt))[:15])

print("\n=== 5. COMPARE DBT (ATLAS) vs HDG (REGISTERED) VOLUMES ===")
dbt_ct1 = dbt[dbt["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0.0)
hdg_ct1 = hdg[hdg["Sequence"] == "CT1"].pivot(index=["Patient", "Time point"], columns="Label name", values="original_shape_VoxelVolume").fillna(0.0)
comp = dbt_ct1.join(hdg_ct1, lsuffix="_dbt", rsuffix="_hdg")
comp["Total_dbt"] = comp["Contrast-enhancing_dbt"] + comp["Necrosis"] + comp["Edema"]
comp["Total_hdg"] = comp["Contrast-enhancing_hdg"] + comp["Non-enhancing"]

for col_a, col_b, lbl in [
    ("Contrast-enhancing_dbt", "Contrast-enhancing_hdg", "CET"),
    ("Total_dbt", "Total_hdg", "Total Lesion"),
]:
    sub = comp[(comp[col_a] >= 500) & (comp[col_b] >= 500)]
    ratio = sub[col_a] / sub[col_b]
    r_pear = np.corrcoef(sub[col_a], sub[col_b])[0, 1]
    l2_rel = np.linalg.norm(sub[col_a] - sub[col_b]) / np.linalg.norm(sub[col_b])
    print(f"{lbl} (n={len(sub)} with both>=0.5mL): median ratio DBT/HDG={np.median(ratio):.3f} (IQR {np.percentile(ratio,25):.3f}-{np.percentile(ratio,75):.3f}), Pearson r={r_pear:.4f}, rel L2={l2_rel:.3f}")
