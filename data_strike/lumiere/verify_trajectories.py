import os
import pandas as pd
from analyze_lumiere_gbm import load_and_clean

demo, rano, hdg_scans, dbt_scans = load_and_clean()

pats = ["Patient-037", "Patient-042", "Patient-048", "Patient-031", "Patient-019", "Patient-028", "Patient-078", "Patient-040", "Patient-023", "Patient-072"]
for p in pats:
    d_row = demo[demo["Patient"] == p].iloc[0]
    print("=" * 95)
    print(f"{p} | Sex={d_row['Sex']}, Age={d_row['Age']}, OS={d_row['OS_weeks']}w, IDH={d_row['IDH_clean']}, MGMT={d_row['MGMT_clean']}")
    g = hdg_scans[hdg_scans["Patient"] == p].sort_values(["week", "sub"])
    print(g[["TimePoint", "week", "Rating", "LT3M", "V_CET", "V_NE", "V_total", "DBT_CET", "DBT_NEC", "DBT_ED", "Rationale"]].round(2).to_string(index=False))
    # Also check if RANO has extra rows not in pyradiomics
    r_all = rano[rano["Patient"] == p]
    extra = set(r_all["TimePoint"]) - set(g["TimePoint"])
    if extra:
        print("  [NOTE] Extra RANO rows not in pyradiomics:")
        print(r_all[r_all["TimePoint"].isin(extra)][["TimePoint", "Rating", "Rationale"]].to_string(index=False))
