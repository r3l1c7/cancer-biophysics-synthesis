import glob, hashlib, json, os, urllib.request
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]
HEADERS = {"User-Agent": "Mozilla/5.0 EmpiricalStrike/1.0", "Content-Type": "application/json", "Accept": "application/json"}

# 1. Fetch exact GRCh37 gene coordinates (with coding exons) from Ensembl GRCh37 REST API
genes = [
    "KDM6A", "KMT2D", "ARID1A", "CDKN1A", "RBM10", "STAG2", "RHOA", "EP300",
    "FOXQ1", "NOTCH2", "CREBBP", "ERCC2", "EEF1A1", "KLF5", "PTEN", "KMT2C",
    "TP53", "PIK3CA", "FGFR3", "RB1", "ELF3", "ZFP36L1", "CDKN2A", "TSC1",
    "RHOB", "FBXW7", "HRAS", "ERBB2", "KRAS", "ERBB3", "ARID2", "KMT2A",
    "FAT1", "FOXA1", "EPHA2", "ATM", "NOTCH1", "GNA13"
]

ens_url = "https://grch37.rest.ensembl.org/lookup/symbol/homo_sapiens"
req = urllib.request.Request(ens_url, data=json.dumps({"symbols": genes}).encode("utf-8"), headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as resp:
    ens_data = json.loads(resp.read().decode("utf-8"))

ens_path = os.path.join(BASE, "ensembl_grch37_bladder_genes.json")
with open(ens_path, "w") as f:
    json.dump(ens_data, f, indent=2)
h = hashlib.sha256(open(ens_path, "rb").read()).hexdigest()
mpath = os.path.join(BASE, "download_manifest.json")
manifest = json.load(open(mpath))
if ens_path not in {m["path"] for m in manifest}:
    manifest.append({"url": ens_url, "path": ens_path, "bytes": os.path.getsize(ens_path), "sha256": h})
    json.dump(manifest, open(mpath, "w"), indent=2)

print(f"Resolved {len(ens_data)}/{len(genes)} genes from Ensembl GRCh37.")

# Map bld_exometgs_subsindels_combined.tsv mutations to gene spans
exotgs = pd.read_csv(os.path.join(LAWSON_ROOT, "bld_exometgs_subsindels_combined.tsv"), sep="\t", low_memory=False)
exotgs["chr"] = exotgs["chr"].astype(str)
exotgs["pd_donor"] = exotgs["sampleID"].str.slice(0, 7)

# Collapse unique mutations per donor (same chr, pos, ref, mut in same donor = 1 clone spanning multiple biopsies!)
exotgs_uniq_donor = exotgs.drop_duplicates(subset=["pd_donor", "chr", "pos", "ref", "mut"]).copy()
print(f"Lawson combined: {len(exotgs):,} raw sample calls -> {len(exotgs_uniq_donor):,} unique (donor, chr, pos, ref, mut) clones across {exotgs['pd_donor'].nunique()} donors and {exotgs['sampleID'].nunique()} microbiopsies.")

# Also load TCGA BLCA (n=410) and PCAWG Bladder-TCC (n=23) for immediate comparison
tcga_dir = os.path.join(BASE, "tcga_cbioportal")
blca_samps = set(json.load(open(os.path.join(tcga_dir, "blca_tcga_pan_can_atlas_2018_sequenced_samples.json")))["sampleIds"])
blca_muts = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "blca_tcga_pan_can_atlas_2018_mutations_panel.json"))))
blca_muts["gene_sym"] = blca_muts["gene"].apply(lambda x: x["hugoGeneSymbol"] if isinstance(x, dict) else x)
blca_ns = blca_muts[blca_muts["mutationType"] != "Silent"]

# PCAWG Bladder-TCC
pcawg_dir = os.path.join(os.path.dirname(BASE), "pcawg")
hist = pd.read_csv(os.path.join(pcawg_dir, "pcawg_specimen_histology_August2016_v9_donor.tsv"), sep="\t", low_memory=False)
maf = pd.read_csv(os.path.join(pcawg_dir, "October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.tsv"), sep="\t", low_memory=False)
# Check how hist links to maf Sample (DO...)
print("\nPCAWG hist sample ID columns check:")
print(hist.head(3).to_string())

# Check Bladder-TCC samples in PCAWG via pcawg_blca_mutation_counts.tsv from Lawson!
pblca_ids = set(pd.read_csv(os.path.join(LAWSON_ROOT, "pcawg_blca_mutation_counts.tsv"), sep="\t")["sample"])
maf_blca = maf[(maf["Sample"].isin(pblca_ids)) & (maf["effect"] != "Silent")]
print(f"PCAWG Bladder-TCC matched in MAF: {maf[maf['Sample'].isin(pblca_ids)]['Sample'].nunique()}/{len(pblca_ids)} tumors")

rows = []
for g in genes:
    if g not in ens_data:
        continue
    info = ens_data[g]
    c = str(info["seq_region_name"])
    s = int(info["start"])
    e = int(info["end"])
    sub_all = exotgs[(exotgs["chr"] == c) & (exotgs["pos"] >= s) & (exotgs["pos"] <= e)]
    sub_u = exotgs_uniq_donor[(exotgs_uniq_donor["chr"] == c) & (exotgs_uniq_donor["pos"] >= s) & (exotgs_uniq_donor["pos"] <= e)]
    n_donors_mut = sub_u["pd_donor"].nunique()
    n_biop_mut = sub_all["sampleID"].nunique()
    n_clones = len(sub_u)
    tcga_n = blca_ns[blca_ns["gene_sym"] == g]["sampleId"].nunique()
    pcawg_n = maf_blca[maf_blca["gene"] == g]["Sample"].nunique()
    rows.append({
        "gene": g,
        "clones_20d": n_clones,
        "donors_of_20": n_donors_mut,
        "donor_freq_20": n_donors_mut / 20.0,
        "biops_of_1756": n_biop_mut,
        "biop_freq": n_biop_mut / exotgs["sampleID"].nunique(),
        "tcga_blca_n": tcga_n,
        "tcga_blca_freq": tcga_n / len(blca_samps),
        "pcawg_blca_n": pcawg_n,
        "pcawg_blca_freq": pcawg_n / len(pblca_ids),
    })

df_b = pd.DataFrame(rows).sort_values("clones_20d", ascending=False)
print("\n=== LAWSON 2020 NORMAL BLADDER (ALL 20 DONORS, GENE SPAN) vs TCGA BLCA (n=410) & PCAWG (n=23) ===")
print(df_b.to_string(index=False))
