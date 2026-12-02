import os, json
import pandas as pd

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
hist = pd.read_csv(os.path.join(BASE, "pcawg", "pcawg_specimen_histology_August2016_v9_donor.tsv"), sep="\t", low_memory=False)
maf = pd.read_csv(os.path.join(BASE, "pcawg", "October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.tsv"), sep="\t", low_memory=False)

maf_samples = set(maf["Sample"].unique())
hist_in_maf = hist[hist["icgc_specimen_id"].isin(maf_samples)].drop_duplicates("icgc_specimen_id")
print("PCAWG tumors matched in coding MAF by histology:")
for h in ["Bladder-TCC", "Eso-AdenoCA", "Head-SCC", "Lung-SCC", "Skin-Melanoma", "Uterus-AdenoCA", "ColoRect-AdenoCA", "Liver-HCC"]:
    s = set(hist_in_maf[hist_in_maf["histology_abbreviation"] == h]["icgc_specimen_id"])
    # Check non-silent mutations in key genes
    sub = maf[(maf["Sample"].isin(s)) & (maf["effect"] != "Silent")]
    freqs = {g: round(sub[sub["gene"] == g]["Sample"].nunique() / max(1, len(s)), 3) for g in ["TP53", "NOTCH1", "NOTCH2", "FAT1", "KMT2D", "KDM6A", "ARID1A", "RBM10", "PIK3CA", "FGFR3"]}
    print(f"  {h:18s} (n={len(s):3d}): {freqs}")
