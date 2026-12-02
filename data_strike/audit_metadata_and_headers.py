import os
import gzip
import tarfile
import pandas as pd
import numpy as np

GEO_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\geo"

# 1. Full parse of GSE222193 series matrix
print("=== 1. GSE222193 SERIES MATRIX SAMPLES ===")
meta = {}
with gzip.open(os.path.join(GEO_DIR, "GSE222193_series_matrix.txt.gz"), "rt", encoding="utf-8", errors="replace") as f:
    char_idx = 0
    for line in f:
        line = line.rstrip("\r\n")
        if line.startswith("!Sample_title\t"):
            meta["title"] = [x.strip('"') for x in line.split("\t")[1:]]
        elif line.startswith("!Sample_geo_accession\t"):
            meta["gsm"] = [x.strip('"') for x in line.split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1\t"):
            meta[f"char_{char_idx}"] = [x.strip('"') for x in line.split("\t")[1:]]
            char_idx += 1
        elif line.startswith("!Sample_supplementary_file"):
            pass

n = len(meta["gsm"])
print(f"Total GSM samples in GSE222193: {n}")
for i in range(n):
    chars = " | ".join(meta[f"char_{k}"][i] for k in range(char_idx) if meta[f"char_{k}"][i])
    if any(k in meta["title"][i] for k in ["RNA", "ATAC", "ChIP", "CUT", "Rescue", "rescue", "zfh1", "Stat92E"]):
        print(f"  {meta['gsm'][i]} | {meta['title'][i]:<55} | {chars}")

# 2. Audit GSE222193 RNA-seq raw header and white/ph expression
print("\n=== 2. AUDIT GSE222193 RNA-SEQ RAW HEADER & DUPLICATE COLUMNS ===")
rna_path = os.path.join(GEO_DIR, "GSE222193_RNA_Seq_normalized_counts.txt.gz")
with gzip.open(rna_path, "rt") as f:
    raw_hdr = f.readline().rstrip("\r\n").split("\t")
print("Raw header columns:")
for idx, c in enumerate(raw_hdr):
    print(f"  [{idx:2d}] {c!r}")

rna = pd.read_csv(rna_path, sep="\t")
# Check key Drosophila genes:
# ph-p: FBgn0004861, ph-d: FBgn0004860, w (white): FBgn0003996, zfh1: FBgn0004606, Stat92E: FBgn0016917, upd1: FBgn0004956, upd2: FBgn0030904, upd3: FBgn0053542
key_genes = {
    "ph-p": "FBgn0004861",
    "ph-d": "FBgn0004860",
    "white": "FBgn0003996",
    "zfh1": "FBgn0004606",
    "Stat92E": "FBgn0016917",
    "upd1": "FBgn0004956",
    "upd2": "FBgn0030904",
    "upd3": "FBgn0053542",
    "Chinmo": "FBgn0086758",
    "E(z)": "FBgn0000629",
}
print("\nKey marker genes in GSE222193 RNA-seq (mean per condition):")
cond_groups = {
    "no_phKD_1": ["no ph-KD rep1", "no ph-KD rep2", "no ph-KD rep3"],
    "const_phKD": ["constant ph-KD rep1", "constant ph-KD rep2", "constant ph-KD rep3"],
    "trans_phKD_D9": ["transient ph-KD d9 rep1", "transient ph-KD d9 rep2", "transient ph-KD d9 rep3"],
    "trans_phKD_D11": ["transient ph-KD d11 rep1", "transient ph-KD d11 rep2", "transient ph-KD d11 rep3"],
    "no_phKD_2(dup?)": ["no ph-KD rep1.1", "no ph-KD rep2.1", "no ph-KD rep3.1"],
    "const_wKD": ["constant w-KD rep1", "constant w-KD rep2", "constant w-KD rep3"],
    "trans_wKD": ["transient w-KD rep1", "transient w-KD rep2", "transient w-KD rep3"],
}
sub = rna.set_index("FBgn")
for name, fbgn in key_genes.items():
    if fbgn in sub.index:
        vals = {k: sub.loc[fbgn, cols].mean() for k, cols in cond_groups.items()}
        vstr = " | ".join(f"{k}:{v:7.1f}" for k, v in vals.items())
        print(f"  {name:8s} ({fbgn}): {vstr}")
    else:
        print(f"  {name:8s} ({fbgn}): NOT IN TABLE")

# Check Euclidean distance between no_phKD_1 and no_phKD_2 vs w-KD controls
X = np.log2(1.0 + sub.values.astype(float))
col_list = list(sub.columns)
def centroid(cols):
    idxs = [col_list.index(c) for c in cols]
    return X[:, idxs].mean(axis=1)

print("\nPairwise L2 distances between RNA condition centroids (log2(1+count)):")
cdict = {k: centroid(cols) for k, cols in cond_groups.items()}
keys = list(cdict.keys())
for i, k1 in enumerate(keys):
    row = [f"{np.linalg.norm(cdict[k1] - cdict[k2]):6.1f}" for k2 in keys]
    print(f"  {k1:16s}: " + "  ".join(row))

# 3. Audit chromosomes in peak files
print("\n=== 3. PEAK FILES CHROMOSOME AUDIT ===")
for fn in sorted(os.listdir(GEO_DIR)):
    if fn.endswith(".narrowPeak.gz") or fn.endswith(".broadPeak.gz"):
        p = os.path.join(GEO_DIR, fn)
        df = pd.read_csv(p, sep="\t", header=None)
        chroms = df[0].value_counts().to_dict()
        dmel_chroms = [c for c in chroms if c.startswith("chr")]
        non_dmel = {c: n for c, n in chroms.items() if not c.startswith("chr")}
        dmel_df = df[df[0].str.startswith("chr")]
        tot_bp_all = int((df[2] - df[1]).sum())
        tot_bp_dmel = int((dmel_df[2] - dmel_df[1]).sum())
        print(f"  {fn}")
        print(f"    total={len(df)}, dmel(chr*)={len(dmel_df)}, non_chr={sum(non_dmel.values())} ({list(non_dmel.keys())[:5]})")
        print(f"    total_bp_all={tot_bp_all:,}, total_bp_dmel={tot_bp_dmel:,}, median_sig(col6)={dmel_df[6].median():.2f}, mean_sig={dmel_df[6].mean():.2f}")

# 4. Audit GSE124839_EZHIP_deGenes_2x.txt.gz
print("\n=== 4. AUDIT GSE124839_EZHIP_deGenes_2x.txt.gz ===")
ez = pd.read_csv(os.path.join(GEO_DIR, "GSE124839_EZHIP_deGenes_2x.txt.gz"), sep="\t")
print("Index name/head:", ez.index[:10].tolist())
print("Describe:\n", ez.describe().round(2))
print("Sum per column:\n", ez.sum().round(1))
# Check if Eed, Ezh2, Hox genes are in index
for g in ["Eed", "Ezh2", "Suz12", "Hoxa9", "Hoxa10", "Hoxb8", "Hoxc8", "Hoxd10", "Cdkn2a", "Pax6", "Igf2"]:
    matches = [x for x in ez.index if x.lower() == g.lower()]
    if matches:
        print(f"  Gene {matches[0]}: {ez.loc[matches[0]].round(1).to_dict()}")

# 5. Audit GSE89452_RAW.tar peak files
print("\n=== 5. AUDIT GSE89452_RAW.tar PEAK FILES ===")
with tarfile.open(os.path.join(GEO_DIR, "GSE89452_RAW.tar"), "r") as tf:
    for m in tf.getmembers():
        fobj = tf.extractfile(m)
        with gzip.open(fobj, "rt", errors="replace") as gf:
            lines = [gf.readline().rstrip("\r\n") for _ in range(4)]
            rest = sum(1 for _ in gf)
        print(f"  {m.name}: ~{rest+4} lines | L0: {lines[0][:100]} | L1: {lines[1][:100]}")
