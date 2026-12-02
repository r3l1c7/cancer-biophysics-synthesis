import glob, hashlib, json, os, urllib.request
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]
HEADERS = {"User-Agent": "Mozilla/5.0 EmpiricalStrike/1.0", "Content-Type": "application/json", "Accept": "application/json"}

genes = [
    "KDM6A", "KMT2D", "ARID1A", "CDKN1A", "RBM10", "STAG2", "RHOA", "EP300",
    "FOXQ1", "NOTCH2", "CREBBP", "ERCC2", "EEF1A1", "KLF5", "PTEN", "KMT2C",
    "TP53", "PIK3CA", "FGFR3", "RB1", "ELF3", "ZFP36L1", "CDKN2A", "TSC1",
    "RHOB", "FBXW7", "HRAS", "ERBB2", "KRAS", "ERBB3", "ARID2", "KMT2A",
    "FAT1", "FOXA1", "EPHA2", "ATM", "NOTCH1", "GNA13"
]

ens_cds_path = os.path.join(BASE, "ensembl_grch37_bladder_cds.json")
ens_url = "https://grch37.rest.ensembl.org/lookup/symbol/homo_sapiens?expand=1"
if not os.path.exists(ens_cds_path):
    req = urllib.request.Request(ens_url, data=json.dumps({"symbols": genes}).encode("utf-8"), headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        ens_exp = json.loads(resp.read().decode("utf-8"))
    with open(ens_cds_path, "w") as f:
        json.dump(ens_exp, f)
    h = hashlib.sha256(open(ens_cds_path, "rb").read()).hexdigest()
    mpath = os.path.join(BASE, "download_manifest.json")
    manifest = json.load(open(mpath))
    if ens_cds_path not in {m["path"] for m in manifest}:
        manifest.append({"url": ens_url, "path": ens_cds_path, "bytes": os.path.getsize(ens_cds_path), "sha256": h})
        json.dump(manifest, open(mpath, "w"), indent=2)
else:
    ens_exp = json.load(open(ens_cds_path))

# Extract union of coding exon intervals (+ 2bp splice flank) across protein_coding transcripts for each gene
gene_cds = {}
for g, info in ens_exp.items():
    c = str(info["seq_region_name"])
    intervals = []
    for tr in info.get("Transcript", []):
        if tr.get("biotype") != "protein_coding":
            continue
        transl = tr.get("Translation")
        if not transl:
            continue
        t_start, t_end = int(transl["start"]), int(transl["end"])
        for ex in tr.get("Exon", []):
            es, ee = int(ex["start"]), int(ex["end"])
            cs, ce = max(es, t_start), min(ee, t_end)
            if cs <= ce:
                intervals.append((cs - 2, ce + 2))
    # merge overlapping intervals
    intervals.sort()
    merged = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    gene_cds[g] = (c, merged)

# Test against Lawson bld_exometgs_subsindels_combined.tsv and compare with Table 3 counts!
exotgs = pd.read_csv(os.path.join(LAWSON_ROOT, "bld_exometgs_subsindels_combined.tsv"), sep="\t", low_memory=False)
exotgs["chr"] = exotgs["chr"].astype(str)
exotgs["pd_donor"] = exotgs["sampleID"].str.slice(0, 7)
exotgs_u = exotgs.drop_duplicates(subset=["pd_donor", "chr", "pos", "ref", "mut"]).copy()

# Lawson official Table 3 coding totals (all 20 donors: n_syn+n_mis+n_non+n_spl+n_ind)
lawson_t3 = {
    "KMT2D": 136, "KDM6A": 96, "ARID1A": 69, "RBM10": 41, "EP300": 31,
    "STAG2": 28, "NOTCH2": 25, "CDKN1A": 21, "FOXQ1": 18, "CREBBP": 16,
    "RHOA": 15, "EEF1A1": 12, "KLF5": 12, "ERCC2": 8, "PTEN": 4, "KMT2C": 34
}

print(f"{'Gene':8s} {'CDS_clones':>10s} {'Lawson_T3':>10s} {'Donors/20':>10s} {'Biops/1637':>10s} {'BiopFreq':>9s} {'MeanVAF':>8s}")
for g in sorted(gene_cds.keys(), key=lambda x: -lawson_t3.get(x, 0)):
    c, ivs = gene_cds[g]
    sub_c = exotgs[exotgs["chr"] == c]
    sub_cu = exotgs_u[exotgs_u["chr"] == c]
    mask_all = np.zeros(len(sub_c), dtype=bool)
    mask_u = np.zeros(len(sub_cu), dtype=bool)
    pos_all = sub_c["pos"].values
    pos_u = sub_cu["pos"].values
    for a, b in ivs:
        mask_all |= (pos_all >= a) & (pos_all <= b)
        mask_u |= (pos_u >= a) & (pos_u <= b)
    m_all = sub_c[mask_all]
    m_u = sub_cu[mask_u]
    n_cl = len(m_u)
    n_don = m_u["pd_donor"].nunique()
    n_bio = m_all["sampleID"].nunique()
    mv = m_all["vaf"].mean() if len(m_all) > 0 else 0.0
    t3 = lawson_t3.get(g, -1)
    print(f"{g:8s} {n_cl:10d} {t3:10d} {n_don:10d} {n_bio:10d} {n_bio/1637:9.4f} {mv:8.3f}")
