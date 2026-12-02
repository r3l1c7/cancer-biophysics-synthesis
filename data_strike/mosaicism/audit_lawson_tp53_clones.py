import glob, json, os
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]
ens_exp = json.load(open(os.path.join(BASE, "ensembl_grch37_bladder_cds.json")))
exotgs = pd.read_csv(os.path.join(LAWSON_ROOT, "bld_exometgs_subsindels_combined.tsv"), sep="\t", low_memory=False)
exotgs["chr"] = exotgs["chr"].astype(str)
exotgs["pd_donor"] = exotgs["sampleID"].str.slice(0, 7)

def get_cds(g):
    info = ens_exp[g]
    c = str(info["seq_region_name"])
    ivs = []
    for tr in info.get("Transcript", []):
        if tr.get("biotype") != "protein_coding" or not tr.get("Translation"):
            continue
        ts, te = int(tr["Translation"]["start"]), int(tr["Translation"]["end"])
        for ex in tr.get("Exon", []):
            cs, ce = max(int(ex["start"]), ts), min(int(ex["end"]), te)
            if cs <= ce:
                ivs.append((cs - 2, ce + 2))
    return c, ivs

for g in ["TP53", "RB1", "FGFR3", "PIK3CA", "KMT2D", "KDM6A", "RBM10", "NOTCH2", "EEF1A1"]:
    c, ivs = get_cds(g)
    sub = exotgs[exotgs["chr"] == c]
    m = np.zeros(len(sub), dtype=bool)
    p = sub["pos"].values
    for a, b in ivs:
        m |= (p >= a) & (p <= b)
    hits = sub[m]
    print(f"\n=== {g} per-donor hits (total rows={len(hits)}) ===")
    if len(hits) > 0:
        grp = hits.groupby(["pd_donor", "pos", "ref", "mut"]).agg(n_biop=("sampleID", "nunique"), mean_vaf=("vaf", "mean"), max_vaf=("vaf", "max")).reset_index()
        if g in ["TP53", "RB1", "PIK3CA", "EEF1A1"]:
            print(grp.sort_values("n_biop", ascending=False).to_string(index=False))
        else:
            print(grp.groupby("pd_donor").agg(n_clones=("pos", "count"), total_biop_hits=("n_biop", "sum")).sort_values("n_clones", ascending=False).head(10).to_string())
