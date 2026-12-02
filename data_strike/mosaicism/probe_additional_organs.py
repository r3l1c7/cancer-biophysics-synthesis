import json
import os
import re
import urllib.request
import urllib.parse

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")

# 1. Check PMC6298579 (Martincorena 2018 Esophagus) and find PMCIDs for Moore 2020, Martincorena 2015
print("=== 1. NCBI ID Converter for Sanger Papers ===")
dois = [
    ("Martincorena2018_Esophagus", "10.1126/science.aau3879"),
    ("Martincorena2015_Skin", "10.1126/science.aaa6806"),
    ("Moore2020_Endometrium", "10.1038/s41586-020-2214-z"),
    ("LeeSix2019_Colon", "10.1038/s41586-019-1672-7"),
    ("Brunner2019_Liver", "10.1038/s41586-019-1670-9"),
    ("Colom2020_Esophagus", "10.1038/s41588-020-0624-3"),
]
pmcids = {}
for name, doi in dois:
    try:
        u = f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/?ids={urllib.parse.quote(doi)}&format=json"
        data = json.loads(fetch_text(u))
        rec = data.get("records", [{}])[0]
        pmcid = rec.get("pmcid")
        pmcids[name] = pmcid
        print(f"  {name}: PMID={rec.get('pmid')}, PMCID={pmcid}")
    except Exception as e:
        print(f"  {name}: err={e}")

# 2. Check PMC article HTML for direct supplementary download links
print("\n=== 2. PMC Supplementary Links ===")
for name, pmcid in pmcids.items():
    if not pmcid:
        continue
    try:
        html = fetch_text(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")
        # find links to xlsx, xls, tsv, csv, txt, zip
        links = sorted(set(re.findall(r'href="([^"]+(?:\.xlsx|\.xls|\.tsv|\.csv|\.zip|\.txt|\.gz))"', html, re.I)))
        print(f"  {name} ({pmcid}): found {len(links)} supp links")
        for l in links[:12]:
            print(f"    {l}")
    except Exception as e:
        print(f"  {name} ({pmcid}) err: {e}")

# 3. Check Mendeley zv6xrjxftw dataset JSON for file list
print("\n=== 3. Mendeley zv6xrjxftw (Lee-Six 2019 Colon) ===")
try:
    j = json.loads(fetch_text("https://data.mendeley.com/public-api/datasets/zv6xrjxftw?version=1"))
    print("  keys:", list(j.keys()))
    for f in j.get("files", [])[:15]:
        print("   file:", f.get("filename"), f.get("size"), f.get("content_details", {}).get("download_url"))
except Exception as e:
    print("  Mendeley err:", e)

# 4. Check Nature article supplementary files for Moore 2020 Endometrium & Lee-Six 2019 Colon
print("\n=== 4. Nature static-content Supplementary Links ===")
for name, url in [
    ("Moore2020_Endometrium", "https://www.nature.com/articles/s41586-020-2214-z"),
    ("LeeSix2019_Colon", "https://www.nature.com/articles/s41586-019-1672-7"),
    ("Brunner2019_Liver", "https://www.nature.com/articles/s41586-019-1670-9"),
]:
    try:
        html = fetch_text(url)
        links = sorted(set(re.findall(r'https://static-content\.springer\.com/esm/[^"\s<>]+', html)))
        print(f"  {name}: {len(links)} Nature ESM links")
        for l in links[:10]:
            print(f"    {l}")
    except Exception as e:
        print(f"  {name} Nature err: {e}")
