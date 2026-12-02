import os
import json
import hashlib
import urllib.request
import urllib.error
import pandas as pd
import openpyxl

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
os.makedirs(DATA_DIR, exist_ok=True)

URLS = {
    "rep1_cells": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz",
    "rep1_cell_boundaries": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_boundaries.csv.gz",
    "rep1_nucleus_boundaries": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_nucleus_boundaries.csv.gz",
    "annotations_xlsx": "https://cdn.10xgenomics.com/raw/upload/v1695234604/Xenium%20Preview%20Data/Cell_Barcode_Type_Matrices.xlsx",
    "rep2_cells": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep2/Xenium_FFPE_Human_Breast_Cancer_Rep2_cells.csv.gz",
    "rep2_cell_boundaries": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep2/Xenium_FFPE_Human_Breast_Cancer_Rep2_cell_boundaries.csv.gz",
    "rep2_nucleus_boundaries": "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep2/Xenium_FFPE_Human_Breast_Cancer_Rep2_nucleus_boundaries.csv.gz",
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {"files": {}}

for key, url in URLS.items():
    fname = os.path.basename(url).replace("%20", "_")
    fpath = os.path.join(DATA_DIR, fname)
    print(f"[{key}] Probing {url} ...")
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            clen = resp.headers.get("Content-Length")
            print(f"  HTTP {status}, Content-Length={clen}")
    except urllib.error.HTTPError as e:
        print(f"  HTTP Error {e.code}: {e.reason}")
        manifest["files"][key] = {"url": url, "status": e.code, "downloaded": False}
        continue
    except Exception as e:
        print(f"  Error: {e}")
        manifest["files"][key] = {"url": url, "status": str(e), "downloaded": False}
        continue

    if not os.path.exists(fpath) or (clen and os.path.getsize(fpath) != int(clen)):
        print(f"  Downloading -> {fpath}")
        req_get = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_get, timeout=180) as r, open(fpath, "wb") as out:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
    else:
        print(f"  Already present with exact size: {fpath}")

    size_bytes = os.path.getsize(fpath)
    h = sha256_file(fpath)
    print(f"  Done: {size_bytes:,} bytes | SHA-256: {h}")
    manifest["files"][key] = {
        "url": url,
        "local_path": fpath,
        "status": status,
        "downloaded": True,
        "size_bytes": size_bytes,
        "sha256": h,
    }

# Inspect Excel sheets and CSV headers
xlsx_path = manifest["files"]["annotations_xlsx"].get("local_path")
if xlsx_path and os.path.exists(xlsx_path):
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    print("\nExcel sheets in Cell_Barcode_Type_Matrices.xlsx:", wb.sheetnames)
    manifest["excel_sheets"] = {}
    for s in wb.sheetnames:
        df_head = pd.read_excel(xlsx_path, sheet_name=s, nrows=5)
        print(f"  Sheet '{s}': columns={list(df_head.columns)}")
        print(df_head.head(3).to_string(index=False))
        manifest["excel_sheets"][s] = {"columns": list(df_head.columns)}
    wb.close()

for k in ["rep1_cells", "rep1_cell_boundaries", "rep1_nucleus_boundaries", "rep2_cells", "rep2_cell_boundaries"]:
    if manifest["files"].get(k, {}).get("downloaded"):
        p = manifest["files"][k]["local_path"]
        df_h = pd.read_csv(p, nrows=5)
        print(f"\nHeader of {k}: {list(df_h.columns)}")
        print(df_h.head(3).to_string(index=False))

with open(os.path.join(DATA_DIR, "download_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print("\nSaved initial download_manifest.json")
