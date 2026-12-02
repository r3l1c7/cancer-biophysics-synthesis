import hashlib
import json
import os
import urllib.request

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    sz = os.path.getsize(dest)
    h = sha256_file(dest)
    print(f"Downloaded: {os.path.basename(dest)} ({sz:,} bytes, sha256={h[:16]}...)")
    return {"url": url, "path": dest, "bytes": sz, "sha256": h}

def fetch_json(url, payload=None, timeout=60):
    hdrs = dict(HEADERS)
    data = None
    if payload is not None:
        hdrs["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

manifest_path = os.path.join(BASE, "download_manifest.json")
manifest = json.load(open(manifest_path))
existing_paths = {m["path"] for m in manifest}

def record(rec):
    if rec["path"] not in existing_paths:
        manifest.append(rec)
        existing_paths.add(rec["path"])

# 1. Martincorena 2018 Esophagus + Martincorena 2015 Skin from marcjwilliams1/dnds-clonesize
raw_base = "https://raw.githubusercontent.com/marcjwilliams1/dnds-clonesize/master/"
gh_files = [
    ("data/oesophagus/esophagus.csv", os.path.join(BASE, "martincorena2018_esophagus", "esophagus.csv")),
    ("data/oesophagus/donorinfo.csv", os.path.join(BASE, "martincorena2018_esophagus", "donorinfo.csv")),
    ("data/oesophagus/patient_info.xlsx", os.path.join(BASE, "martincorena2018_esophagus", "patient_info.xlsx")),
    ("data/skin/skin_mutation.csv", os.path.join(BASE, "martincorena2015_skin", "skin_mutation.csv")),
    ("data/skin/donorinfo.csv", os.path.join(BASE, "martincorena2015_skin", "donorinfo.csv")),
]
for rel, dest in gh_files:
    rec = download_file(raw_base + rel, dest)
    record(rec)

# 2. Fetch TCGA PanCancer Atlas clinical & mutation data from official cBioPortal REST API
# First inspect genes in esophagus.csv and skin_mutation.csv + Lawson bladder genes
import pandas as pd
esoph = pd.read_csv(os.path.join(BASE, "martincorena2018_esophagus", "esophagus.csv"))
skin = pd.read_csv(os.path.join(BASE, "martincorena2015_skin", "skin_mutation.csv"))
print("\nEsophagus shape:", esoph.shape, "cols:", list(esoph.columns))
print(esoph.head(3).to_string())
print("\nSkin shape:", skin.shape, "cols:", list(skin.columns))
print(skin.head(3).to_string())

# Collect union of all canonical genes of interest
esoph_genes = sorted(esoph["gene"].dropna().unique().tolist()) if "gene" in esoph.columns else []
skin_genes = sorted(skin["gene"].dropna().unique().tolist()) if "gene" in skin.columns else []
bladder_genes = [
    "TP53", "PIK3CA", "ARID1A", "RB1", "KMT2D", "KDM6A", "STAG2", "ZFP36L1", "ELF3",
    "CDKN1A", "FGFR3", "TSC1", "EP300", "RHOB", "FBXW7", "CREBBP", "RHOA", "ERCC2",
    "PTEN", "KMT2C", "HRAS", "SPTAN1", "PSIP1", "FOXA1", "FOXQ1", "FAT1", "RXRA",
    "ERBB2", "KMT2A", "RBM10", "KLF5", "CDKN2A", "NOTCH1", "NOTCH2", "NOTCH3",
    "ERBB3", "KRAS", "ATM", "ARID2", "EPHA2", "EEF1A1", "GNA13", "NFE2L2", "PPM1D",
    "CUL3", "AJUBA", "TP63", "CASP8", "KMT2D", "PIK3R1", "CTNNB1", "BRAF", "NRAS"
]
all_genes = sorted(set(esoph_genes + skin_genes + bladder_genes))
print(f"\nTotal unique target genes to query in cBioPortal: {len(all_genes)}")

# Resolve Entrez IDs via cBioPortal /api/genes/fetch
gene_objs = fetch_json("https://www.cbioportal.org/api/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", payload=all_genes)
entrez_ids = [g["entrezGeneId"] for g in gene_objs]
sym_by_entrez = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in gene_objs}
print(f"Resolved {len(entrez_ids)} Entrez IDs from cBioPortal.")

tcga_dir = os.path.join(BASE, "tcga_cbioportal")
os.makedirs(tcga_dir, exist_ok=True)

for study in ["blca_tcga_pan_can_atlas_2018", "esca_tcga_pan_can_atlas_2018"]:
    # 1) Sequenced sample list
    slist_url = f"https://www.cbioportal.org/api/sample-lists/{study}_sequenced"
    slist = fetch_json(slist_url)
    sample_ids = slist["sampleIds"]
    slist_path = os.path.join(tcga_dir, f"{study}_sequenced_samples.json")
    with open(slist_path, "w") as f:
        json.dump(slist, f, indent=2)
    record({"url": slist_url, "path": slist_path, "bytes": os.path.getsize(slist_path), "sha256": sha256_file(slist_path)})
    print(f"Saved {study} sequenced samples: n={len(sample_ids)}")

    # 2) Clinical data (to separate ESCC vs EAC in ESCA, and check histology/stage in BLCA)
    clin_url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY"
    clin = fetch_json(clin_url)
    clin_path = os.path.join(tcga_dir, f"{study}_clinical_sample.json")
    with open(clin_path, "w") as f:
        json.dump(clin, f)
    record({"url": clin_url, "path": clin_path, "bytes": os.path.getsize(clin_path), "sha256": sha256_file(clin_path)})

    clin_p_url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"
    clin_p = fetch_json(clin_p_url)
    clin_p_path = os.path.join(tcga_dir, f"{study}_clinical_patient.json")
    with open(clin_p_path, "w") as f:
        json.dump(clin_p, f)
    record({"url": clin_p_url, "path": clin_p_path, "bytes": os.path.getsize(clin_p_path), "sha256": sha256_file(clin_p_path)})

    # 3) Mutations for our gene panel
    mut_url = f"https://www.cbioportal.org/api/molecular-profiles/{study}_mutations/mutations/fetch?projection=DETAILED"
    muts = fetch_json(mut_url, payload={"sampleListId": f"{study}_sequenced", "entrezGeneIds": entrez_ids})
    mut_path = os.path.join(tcga_dir, f"{study}_mutations_panel.json")
    with open(mut_path, "w") as f:
        json.dump(muts, f)
    record({"url": mut_url, "path": mut_path, "bytes": os.path.getsize(mut_path), "sha256": sha256_file(mut_path)})
    print(f"Saved {study} panel mutations: {len(muts):,} calls")

with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifest updated: {len(manifest)} verified real files.")
