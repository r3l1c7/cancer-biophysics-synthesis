import os
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"

files = {
    "demo": "21195559_LUMIERE-Demographics_Pathology.csv",
    "rano": "21195556_LUMIERE-ExpertRating-v202211.csv",
    "dbt":  "21187033_LUMIERE-pyradiomics-deepbratumia-features.csv",
    "hdg":  "21187030_LUMIERE-pyradiomics-hdglioauto-features.csv",
}

for k, fn in files.items():
    p = os.path.join(BASE, fn)
    print("=" * 80)
    print(f"FILE: {k} -> {fn}")
    df = pd.read_csv(p, low_memory=False)
    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns[:25])}")
    if len(df.columns) > 25:
        shape_cols = [c for c in df.columns if "shape" in c.lower() or "volume" in c.lower() or "voxel" in c.lower()]
        meta_cols = [c for c in df.columns if not c.startswith("original_") and not c.startswith("diagnostics_")]
        print(f"Non-feature meta cols: {meta_cols}")
        print(f"Shape/Volume cols ({len(shape_cols)}): {shape_cols[:25]}")
    print("Head (first 5 rows, first 10 cols):")
    print(df.iloc[:5, :min(10, df.shape[1])].to_string())
    print("\nMissingness in first 10 cols:")
    print(df.iloc[:, :min(10, df.shape[1])].isna().sum().to_dict())

    if k == "demo":
        print("\nValue counts:")
        for c in df.columns:
            if df[c].nunique() <= 20:
                print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")
    elif k == "rano":
        print("\nUnique patients:", df.iloc[:, 0].nunique())
        for c in df.columns:
            if df[c].nunique() <= 25:
                print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")
        print("\nSample Date/Week values:", df.iloc[:20, :4].to_string())
    else:
        meta_cols = [c for c in df.columns if not c.startswith("original_") and not c.startswith("diagnostics_")]
        for c in meta_cols:
            if df[c].nunique() <= 30:
                print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")
            else:
                print(f"  {c}: nunique={df[c].nunique()}, examples={df[c].dropna().unique()[:10].tolist()}")
