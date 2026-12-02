import glob, json, os, re
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
MOSAIC = os.path.join(BASE, "mosaicism")

# 1. Check esophagus.csv sumvaf and gene frequencies vs TCGA ESCC (n=95)
esoph = pd.read_csv(os.path.join(MOSAIC, "martincorena2018_esophagus", "esophagus.csv"))
e_don = pd.read_csv(os.path.join(MOSAIC, "martincorena2018_esophagus", "donorinfo.csv"))
e_don_map = e_don.set_index("patient")[["Age2", "Nsamples", "Agecategory"]].to_dict("index")

# Check sumvaf distribution and compare with merged
has_m = esoph[esoph["merged"].notna()].head(5)
print("=== Esophagus merged check ===")
for _, r in has_m.iterrows():
    parts = [float(p.split(",")[1]) for p in str(r["merged"]).split(";") if "," in p]
    print(f"  {r['donor']} {r['gene']} {r['impact']} sumvaf={r['sumvaf']:.5f} vs sum(merged)={sum(parts):.5f} (n_biop={len(parts)})")

# Compute non-synonymous mutations in normal esophagus
nonsyn_impacts = {"Missense", "Nonsense", "Essential_Splice", "no-SNV", "Stop_loss"}
e_ns = esoph[esoph["impact"].isin(nonsyn_impacts)].copy()
e_syn = esoph[esoph["impact"] == "Synonymous"].copy()

# Load TCGA ESCA & separate ESCC (n=95) vs EAC (n=87)
tcga_dir = os.path.join(MOSAIC, "tcga_cbioportal")
esca_samps = set(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_sequenced_samples.json")))["sampleIds"])
esca_clin = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_clinical_sample.json"))))
escc_samps = set(esca_clin[(esca_clin["clinicalAttributeId"] == "CANCER_TYPE_DETAILED") &
                           (esca_clin["value"] == "Esophageal Squamous Cell Carcinoma") &
                           (esca_clin["sampleId"].isin(esca_samps))]["sampleId"])
eac_samps = set(esca_clin[(esca_clin["clinicalAttributeId"] == "CANCER_TYPE_DETAILED") &
                          (esca_clin["value"] == "Esophageal Adenocarcinoma") &
                          (esca_clin["sampleId"].isin(esca_samps))]["sampleId"])
print(f"\nTCGA ESCA split: ESCC n={len(escc_samps)}, EAC n={len(eac_samps)}")

esca_muts = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_mutations_panel.json"))))
esca_muts["gene_sym"] = esca_muts["gene"].apply(lambda x: x["hugoGeneSymbol"] if isinstance(x, dict) else x)
# Exclude Silent if any (cBioPortal usually excludes Silent, verify!)
esca_ns = esca_muts[esca_muts["mutationType"] != "Silent"].copy()

# Compare top mutated genes in Normal Esophagus (all 9 donors, and aged >=44 donors n=6) vs TCGA ESCC (n=95)
aged_donors = e_don[e_don["Age2"] >= 44]["patient"].tolist()  # 6 donors ages 44-75 (571 biopsies = 11.42 cm^2)
all_donors = e_don["patient"].tolist()  # 9 donors ages 20-75 (844 biopsies = 16.88 cm^2)
total_biops_all = e_don["Nsamples"].sum()
total_biops_aged = e_don[e_don["Age2"] >= 44]["Nsamples"].sum()
print(f"Esophagus biopsies: all 9 donors = {total_biops_all}, aged>=44 (6 donors) = {total_biops_aged}")

rows = []
for g in sorted(esoph["gene"].unique()):
    sub_all = e_ns[e_ns["gene"] == g]
    sub_aged = sub_all[sub_all["donor"].isin(aged_donors)]
    n_syn = len(e_syn[e_syn["gene"] == g])
    n_ns = len(sub_all)
    # Donor prevalence (all 9, aged 6)
    d_all = sub_all["donor"].nunique()
    d_aged = sub_aged["donor"].nunique()
    # Mean fraction of normal epithelium cells mutated (diploid: 2 * sum(sumvaf) / Nsamples per donor, capped at 1 per donor)
    frac_cells_donors_all = []
    frac_cells_donors_aged = []
    for d in all_donors:
        nsamp = e_don_map[d]["Nsamples"]
        sv = sub_all[sub_all["donor"] == d]["sumvaf"].sum()
        # Lower bound (assuming diploid het, sum of 2*vaf capped at 1)
        f_cell = min(1.0, 2.0 * sv / nsamp)
        frac_cells_donors_all.append(f_cell)
        if d in aged_donors:
            frac_cells_donors_aged.append(f_cell)
    # Also exact tissue-area-weighted cell fraction across all aged biopsies
    cell_frac_aged_mean = np.mean(frac_cells_donors_aged)
    cell_frac_all_mean = np.mean(frac_cells_donors_all)
    # TCGA ESCC frequency (n=95)
    escc_g = esca_ns[(esca_ns["gene_sym"] == g) & (esca_ns["sampleId"].isin(escc_samps))]["sampleId"].nunique()
    eac_g = esca_ns[(esca_ns["gene_sym"] == g) & (esca_ns["sampleId"].isin(eac_samps))]["sampleId"].nunique()
    rows.append({
        "gene": g, "n_ns_norm": n_ns, "n_syn_norm": n_syn,
        "donors_all_9": d_all, "donors_aged_6": d_aged,
        "cell_frac_all": cell_frac_all_mean, "cell_frac_aged": cell_frac_aged_mean,
        "escc_n": escc_g, "escc_freq": escc_g / len(escc_samps),
        "eac_n": eac_g, "eac_freq": eac_g / len(eac_samps),
    })

df_e = pd.DataFrame(rows).sort_values("n_ns_norm", ascending=False)
print("\n=== TOP 25 GENES IN NORMAL HUMAN ESOPHAGUS vs TCGA ESCC (n=95) ===")
print(df_e.head(25).to_string(index=False))

# 2. Check Lawson 2020 PD -> T01..T15 / C01..C05 mapping
print("\n=== Searching Lawson 2020 files for PD -> T01..T15 mapping ===")
lawson_root = glob.glob(os.path.join(MOSAIC, "lawson2020_bladder", "*"))[0]
for fn in os.listdir(lawson_root):
    fp = os.path.join(lawson_root, fn)
    if fn.endswith((".tsv", ".csv", ".Rmd", ".R")):
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
        if "PD37520" in txt or "PD40842" in txt or "T01_25F" in txt:
            print(f"  Match in {fn}:")
            for i, line in enumerate(txt.splitlines()):
                if any(k in line for k in ["PD37520", "PD40842", "T01_25F", "C01_49M", "PD43376"]):
                    print(f"    L{i+1}: {line[:150]}")
                    if i > 2000:
                        break
