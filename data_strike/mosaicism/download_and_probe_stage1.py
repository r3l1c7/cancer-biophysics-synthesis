import hashlib
import json
import os
import urllib.request
import urllib.error
import zipfile

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
MOSAIC = os.path.join(BASE, "mosaicism")
PCAWG = os.path.join(BASE, "pcawg")
os.makedirs(MOSAIC, exist_ok=True)
os.makedirs(PCAWG, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    sz = os.path.getsize(dest)
    h = sha256_file(dest)
    print(f"Downloaded: {dest} ({sz:,} bytes, sha256={h[:16]}...)")
    return {"url": url, "path": dest, "bytes": sz, "sha256": h}

manifest = []

# 1. Lawson et al. 2020 (Zenodo 3966023)
lawson_url = "https://zenodo.org/api/records/3966023/files/im3sanger/Lawson_etal_2020_somatic_mutations_bladder-v1.0.0.zip/content"
lawson_zip = os.path.join(MOSAIC, "Lawson_etal_2020_somatic_mutations_bladder-v1.0.0.zip")
if not os.path.exists(lawson_zip):
    manifest.append(download_file(lawson_url, lawson_zip))
else:
    manifest.append({"url": lawson_url, "path": lawson_zip, "bytes": os.path.getsize(lawson_zip), "sha256": sha256_file(lawson_zip)})

lawson_dir = os.path.join(MOSAIC, "lawson2020_bladder")
os.makedirs(lawson_dir, exist_ok=True)
with zipfile.ZipFile(lawson_zip, "r") as zf:
    zf.extractall(lawson_dir)
    print(f"Extracted {len(zf.namelist())} files from Lawson 2020 zip")

# 2. PCAWG Xena coding MAF + donor histology
pcawg_files = [
    ("https://pcawg.xenahubs.net/download/pcawg_specimen_histology_August2016_v9_donor",
     os.path.join(PCAWG, "pcawg_specimen_histology_August2016_v9_donor.tsv")),
    ("https://pcawg.xenahubs.net/download/October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena",
     os.path.join(PCAWG, "October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.tsv")),
]
for url, dest in pcawg_files:
    try:
        if not os.path.exists(dest) or os.path.getsize(dest) == 0:
            manifest.append(download_file(url, dest))
        else:
            manifest.append({"url": url, "path": dest, "bytes": os.path.getsize(dest), "sha256": sha256_file(dest)})
    except Exception as e:
        print(f"PCAWG download error for {url}: {e}")

# 3. Probe Europe PMC supplementary files for Martincorena 2018 (PMC6298579), Moore 2020, Lee-Six 2019, Brunner 2019
print("\n=== Probing Europe PMC for Sanger normal-organ papers ===")
pmc_queries = [
    ("Martincorena 2018 Esophagus", "PMC6298579"),
    ("Moore 2020 Endometrium", "TITLE:\"The mutational landscape of normal human endometrial epithelium\""),
    ("Lee-Six 2019 Colon", "TITLE:\"The landscape of somatic mutation in normal colorectal epithelial cells\""),
    ("Brunner 2019 Liver", "TITLE:\"Somatic mutations and clonal dynamics in healthy and cirrhotic human liver\""),
    ("Martincorena 2015 Skin", "TITLE:\"High burden and pervasive positive selection of somatic mutations in normal human skin\""),
]
for label, q in pmc_queries:
    try:
        import urllib.parse
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={urllib.parse.quote(q)}&format=json&resultType=core"
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hits = data.get("resultList", {}).get("result", [])
        if hits:
            h = hits[0]
            pmcid = h.get("pmcid")
            pmid = h.get("pmid")
            doi = h.get("doi")
            has_supp = h.get("hasSuppl")
            print(f"  {label}: PMCID={pmcid}, PMID={pmid}, DOI={doi}, hasSuppl={has_supp}")
            if pmcid:
                supp_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
                try:
                    req2 = urllib.request.Request(supp_url, headers=HEADERS, method="HEAD")
                    with urllib.request.urlopen(req2, timeout=20) as r2:
                        print(f"    EuropePMC supp HEAD: {r2.status}, len={r2.headers.get('Content-Length')}, type={r2.headers.get('Content-Type')}")
                except Exception as e2:
                    print(f"    EuropePMC supp HEAD err: {e2}")
    except Exception as e:
        print(f"  {label} err: {e}")

# 4. Probe Mendeley Data API for Lee-Six 2019 (zv6xrjxftw)
print("\n=== Probing Mendeley Data (Lee-Six 2019 Colon) ===")
for murl in [
    "https://data.mendeley.com/public-api/datasets/zv6xrjxftw?version=1",
    "https://data.mendeley.com/public-api/datasets/zv6xrjxftw/files?folder_id=root&version=1",
]:
    try:
        req = urllib.request.Request(murl, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as resp:
            txt = resp.read().decode("utf-8")
            print(f"  {murl} -> {len(txt)} chars: {txt[:400]}")
    except Exception as e:
        print(f"  {murl} -> {e}")

with open(os.path.join(MOSAIC, "download_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print("\nSaved initial manifest.")
