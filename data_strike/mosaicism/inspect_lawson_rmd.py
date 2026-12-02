import os, glob, re

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]

for fname in ["Supplementary_code_driver_analyses.Rmd", "Supplementary_code_clonal_analyses.Rmd", "drivers_bladder.Rmd"]:
    p = os.path.join(LAWSON_ROOT, fname)
    txt = open(p, "r", encoding="utf-8", errors="ignore").read()
    print(f"=== {fname} ({len(txt):,} chars) ===")
    # look for PD IDs mapped to T01..T15 / C01..C05
    pds = sorted(set(re.findall(r'PD\d{5}[a-z]?', txt)))
    print("  PD IDs mentioned:", pds)
    # print lines mentioning T01 or PD375 or dndscv or donor or TableS1
    for i, line in enumerate(txt.splitlines()):
        if any(k in line for k in ["T01_", "T02_", "PD37", "PD38", "PD39", "PD40", "PD41", "PD42", "PD43", "PD44", "Patient_metadata", "sel_cv", "KMT2D", "KDM6A", "ARID1A", "RBM10"]):
            print(f"    L{i+1}: {line[:140]}")
