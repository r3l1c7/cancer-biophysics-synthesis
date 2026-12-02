import glob, json, os
import pandas as pd
import numpy as np

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
MOSAIC = os.path.join(BASE, "mosaicism")

print("================ 1. MARTINCOREANA 2018 NORMAL ESOPHAGUS ================")
e_dir = os.path.join(MOSAIC, "martincorena2018_esophagus")
e_don = pd.read_csv(os.path.join(e_dir, "donorinfo.csv"))
print("donorinfo.csv:\n", e_don.to_string())
try:
    e_xl = pd.read_excel(os.path.join(e_dir, "patient_info.xlsx"))
    print("\npatient_info.xlsx:\n", e_xl.to_string())
except Exception as ex:
    print("patient_info.xlsx err:", ex)

esoph = pd.read_csv(os.path.join(e_dir, "esophagus.csv"))
print("\nesophagus.csv shape:", esoph.shape)
print("Unique donors:", sorted(esoph["donor"].unique()))
print("Unique genes:", esoph["gene"].nunique(), sorted(esoph["gene"].dropna().unique())[:25], "...")
print("Impact value counts:\n", esoph["impact"].value_counts(dropna=False))
print("Sum of sumvaf by donor (top 5):")
print(esoph.groupby("donor").agg(n_muts=("pos", "count"), sum_vaf=("sumvaf", "sum")))
# Check biopsy IDs parsed from merged or other?
print("Missingness:\n", esoph.isna().sum())

print("\n================ 2. MARTINCOREANA 2015 NORMAL SKIN ================")
s_dir = os.path.join(MOSAIC, "martincorena2015_skin")
s_don = pd.read_csv(os.path.join(s_dir, "donorinfo.csv"))
print("skin donorinfo.csv:\n", s_don.to_string())
skin = pd.read_csv(os.path.join(s_dir, "skin_mutation.csv"))
print("skin_mutation.csv shape:", skin.shape)
print("Unique patients:", sorted(skin["patient"].unique()))
print("Unique biopsies (sampleID):", skin["sampleID"].nunique())
print("Unique genes:", skin["gene_name"].nunique(), sorted(skin["gene_name"].dropna().unique()))
print("Impact value counts:\n", skin["impact"].value_counts(dropna=False))
print("Per-patient biopsy count & area:")
per_b = skin.groupby(["patient", "sampleID"])["size"].first().reset_index()
print(per_b.groupby("patient").agg(n_biopsies=("sampleID", "count"), total_area_mm2=("size", "sum")))

print("\n================ 3. TCGA ESCA & BLCA CLINICAL & MUTATION AUDIT ================")
tcga_dir = os.path.join(MOSAIC, "tcga_cbioportal")
for study in ["esca_tcga_pan_can_atlas_2018", "blca_tcga_pan_can_atlas_2018"]:
    slist = json.load(open(os.path.join(tcga_dir, f"{study}_sequenced_samples.json")))["sampleIds"]
    s_set = set(slist)
    clin_s = pd.DataFrame(json.load(open(os.path.join(tcga_dir, f"{study}_clinical_sample.json"))))
    clin_p = pd.DataFrame(json.load(open(os.path.join(tcga_dir, f"{study}_clinical_patient.json"))))
    print(f"\n--- {study} (sequenced n={len(slist)}) ---")
    for attr in ["CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SUBTYPE", "HISTOLOGICAL_SUBTYPE"]:
        sub = clin_s[(clin_s["clinicalAttributeId"] == attr) & (clin_s["sampleId"].isin(s_set))]
        if len(sub) > 0:
            print(f"  Sample {attr}:\n", sub["value"].value_counts().to_string())
        sub_p = clin_p[clin_p["clinicalAttributeId"] == attr]
        if len(sub_p) > 0:
            print(f"  Patient {attr}:\n", sub_p["value"].value_counts().to_string())
    muts = pd.DataFrame(json.load(open(os.path.join(tcga_dir, f"{study}_mutations_panel.json"))))
    print(f"  Mutations shape: {muts.shape}, columns: {list(muts.columns)}")
    if "mutationType" in muts.columns:
        print("  mutationType counts:\n", muts["mutationType"].value_counts().head(15).to_string())

print("\n================ 4. LAWSON 2020 BLADDER SAMPLE / DONOR AUDIT ================")
lawson_root = glob.glob(os.path.join(MOSAIC, "lawson2020_bladder", "*"))[0]
meta = pd.read_csv(os.path.join(lawson_root, "Patient_metadata_TableS1.csv"))
exotgs = pd.read_csv(os.path.join(lawson_root, "bld_exometgs_subsindels_combined.tsv"), sep="\t", low_memory=False)
exome = pd.read_csv(os.path.join(lawson_root, "bld_exome_caveman_and_pindel_calls.tsv"), sep="\t", low_memory=False)
exotgs["pd_donor"] = exotgs["sampleID"].str.slice(0, 7)
exome["pd_donor"] = exome["sampleID"].str.slice(0, 7)
g1 = exotgs.groupby("pd_donor").agg(n_samples_combined=("sampleID", "nunique"), n_muts_combined=("pos", "count"))
g2 = exome.groupby("pd_donor").agg(n_samples_exome=("sampleID", "nunique"), n_muts_exome=("pos", "count"))
g = g1.join(g2, how="outer").fillna(0).astype(int)
print("Lawson PD donors (sorted by pd_donor):\n", g.to_string())
print("\nTable S1 Targeted/Exome counts for comparison:")
print(meta[["Donor ID", "Age", "Gender", "Targeted", "Exome", "WGS", "packyears"]].to_string())
