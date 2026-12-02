import glob, json, os, re
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]

print("=== 1. Check Lawson Rmd/HTML for cystectomy / transplant PD IDs and gene list ===")
for fn in ["drivers_bladder.Rmd", "Supplementary_code_driver_analyses.Rmd", "Supplementary_code_clonal_analyses.Rmd"]:
    txt = open(os.path.join(LAWSON_ROOT, fn), encoding="utf-8", errors="ignore").read()
    print(f"\n--- {fn} ---")
    for i, line in enumerate(txt.splitlines()):
        if any(k in line.lower() for k in ["cystect", "transplant", "cancer_pat", "donor", "c01", "t01", "pd3", "pd4", "321", "targetgenes"]):
            if len(line.strip()) > 0 and not line.strip().startswith("#"):
                print(f"  L{i+1}: {line[:150]}")

print("\n=== 2. Esophagus per-donor breakdown (Martincorena 2018) ===")
esoph = pd.read_csv(os.path.join(BASE, "martincorena2018_esophagus", "esophagus.csv"))
e_don = pd.read_csv(os.path.join(BASE, "martincorena2018_esophagus", "donorinfo.csv")).sort_values("Age2")
nonsyn_impacts = {"Missense", "Nonsense", "Essential_Splice", "no-SNV", "Stop_loss"}
e_ns = esoph[esoph["impact"].isin(nonsyn_impacts)].copy()

for _, dr in e_don.iterrows():
    pid = dr["patient"]
    age = dr["Age2"]
    nsamp = dr["Nsamples"]
    sub = e_ns[e_ns["donor"] == pid]
    n1 = sub[sub["gene"] == "NOTCH1"]
    tp = sub[sub["gene"] == "TP53"]
    f1 = sub[sub["gene"] == "FAT1"]
    n2 = sub[sub["gene"] == "NOTCH2"]
    print(f"  {pid} (Age {dr['Age']:5s}, {age:4.1f}y, N={nsamp:2d} biop = {nsamp*2:3d}mm2): "
          f"total_NS={len(sub):4d} | "
          f"NOTCH1 n={len(n1):3d}, 1x={n1['sumvaf'].sum()/nsamp:.3f}, 2x={min(1.0,2*n1['sumvaf'].sum()/nsamp):.3f} | "
          f"TP53 n={len(tp):3d}, 1x={tp['sumvaf'].sum()/nsamp:.3f}, 2x={min(1.0,2*tp['sumvaf'].sum()/nsamp):.3f} | "
          f"FAT1 n={len(f1):2d}, 2x={min(1.0,2*f1['sumvaf'].sum()/nsamp):.3f} | "
          f"NOTCH2 n={len(n2):2d}, 2x={min(1.0,2*n2['sumvaf'].sum()/nsamp):.3f}")

print("\n=== 3. Skin per-donor breakdown (Martincorena 2015) ===")
skin = pd.read_csv(os.path.join(BASE, "martincorena2015_skin", "skin_mutation.csv"))
s_don = pd.read_csv(os.path.join(BASE, "martincorena2015_skin", "donorinfo.csv")).sort_values("Age")
# Map MLL2->KMT2D, MLL3->KMT2C, MLL->KMT2A
alias = {"MLL2": "KMT2D", "MLL3": "KMT2C", "MLL": "KMT2A"}
skin["gene"] = skin["gene_name"].replace(alias)
# Check NaN impact rows in skin
print("Skin NaN impact sample:")
print(skin[skin["impact"].isna()].head(5).to_string())
# Compute total clone area / total sequenced area per donor for top genes
per_b = skin.groupby(["patient", "sampleID"])["size"].first().reset_index()
area_by_p = per_b.groupby("patient")["size"].sum().to_dict()
s_ns = skin[skin["impact"] != "Synonymous"].copy()
for g in ["NOTCH1", "NOTCH2", "FAT1", "TP53", "NOTCH3", "KMT2D", "RBM10", "ARID1A", "FGFR3", "PIK3CA"]:
    sg = s_ns[s_ns["gene"] == g]
    fracs = []
    for p in s_don["patient"]:
        ca = sg[sg["patient"] == p]["clone.area"].sum()
        fracs.append(min(1.0, ca / area_by_p[p]))
    print(f"  Skin {g:7s}: n_ns={len(sg):3d}, donors={sg['patient'].nunique()}/4, mean_area_frac={np.mean(fracs):.4f}, per_donor={[round(x,3) for x in fracs]}")
