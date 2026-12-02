import hashlib
import json
import os
import glob
import urllib.request
import pandas as pd

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
MOSAIC = os.path.join(BASE, "mosaicism")
LAWSON_ROOT = glob.glob(os.path.join(MOSAIC, "lawson2020_bladder", "*"))[0]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

# Download bld_exometgs_subsindels_combined.tsv from im3sanger GitHub master
tgs_url = "https://raw.githubusercontent.com/im3sanger/Lawson_etal_2020_somatic_mutations_bladder/master/bld_exometgs_subsindels_combined.tsv"
tgs_dest = os.path.join(LAWSON_ROOT, "bld_exometgs_subsindels_combined.tsv")
if not os.path.exists(tgs_dest):
    req = urllib.request.Request(tgs_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp, open(tgs_dest, "wb") as out:
        out.write(resp.read())
    h = hashlib.sha256(open(tgs_dest, "rb").read()).hexdigest()
    sz = os.path.getsize(tgs_dest)
    print(f"Downloaded bld_exometgs_subsindels_combined.tsv ({sz:,} bytes, sha256={h[:16]}...)")
    mpath = os.path.join(MOSAIC, "download_manifest.json")
    manifest = json.load(open(mpath))
    manifest.append({"url": tgs_url, "path": tgs_dest, "bytes": sz, "sha256": h})
    json.dump(manifest, open(mpath, "w"), indent=2)

print("\n=== bld_exometgs_subsindels_combined.tsv ===")
exotgs = pd.read_csv(tgs_dest, sep="\t", low_memory=False)
print("Shape:", exotgs.shape)
print("Columns:", list(exotgs.columns))
print(exotgs.head(5).to_string())

print("\n=== bld_exome_caveman_and_pindel_calls.tsv ===")
exome = pd.read_csv(os.path.join(LAWSON_ROOT, "bld_exome_caveman_and_pindel_calls.tsv"), sep="\t", low_memory=False)
print("Shape:", exome.shape)
print("Columns:", list(exome.columns))
print(exome.head(5).to_string())

print("\n=== PCAWG Donor Histology ===")
hist = pd.read_csv(os.path.join(BASE, "pcawg", "pcawg_specimen_histology_August2016_v9_donor.tsv"), sep="\t", low_memory=False)
print("Shape:", hist.shape)
print("Columns:", list(hist.columns))
for col in hist.columns:
    if "hist" in col.lower():
        print(f"Value counts of {col}:")
        print(hist[col].value_counts().head(20))

print("\n=== PCAWG Coding MAF ===")
maf = pd.read_csv(os.path.join(BASE, "pcawg", "October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.tsv"), sep="\t", low_memory=False)
print("Shape:", maf.shape)
print("Columns:", list(maf.columns))
print(maf.head(5).to_string())
print("Unique samples in PCAWG MAF:", maf.iloc[:, 0].nunique())
