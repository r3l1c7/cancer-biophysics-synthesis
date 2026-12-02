import json
import re
import urllib.request

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")

print("=== 1. NCBI PMC OA Service & efetch supp filenames ===")
for name, pmcid in [
    ("Martincorena2018_Esophagus", "PMC6298579"),
    ("Martincorena2015_Skin", "PMC4471149"),
    ("Brunner2019_Liver", "PMC6837891"),
    ("Colom2020_Esophagus", "PMC7116672"),
]:
    try:
        oa = fetch_text(f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}")
        print(f"  {name} OA:", oa.strip()[:300].replace("\n", " "))
    except Exception as e:
        print(f"  {name} OA err: {e}")
    try:
        xml = fetch_text(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}")
        hrefs = sorted(set(re.findall(r'xlink:href="([^"]+)"', xml)))
        supps = [h for h in hrefs if any(ext in h.lower() for ext in [".xls", ".csv", ".tsv", ".txt", ".zip", ".pdf", "table", "ems", "data"])]
        print(f"  {name} XML supp hrefs ({len(supps)}): {supps[:10]}")
    except Exception as e:
        print(f"  {name} XML err: {e}")

print("\n=== 2. Mendeley zv6xrjxftw (Lee-Six 2019 Colon) ===")
try:
    f2 = json.loads(fetch_text("https://data.mendeley.com/public-api/datasets/zv6xrjxftw/files?version=1"))
    print("  Mendeley response:", str(f2)[:1000])
except Exception as e:
    print("  Mendeley err:", e)

print("\n=== 3. Search GitHub/Zenodo for Moore 2020 Endometrium & Martincorena 2018 Esophagus ===")
# Check Zenodo for esophagus / endometrium / colon mutation tables
for q in ["Martincorena", "aau3879", "Lawson_etal_2020", "s41586-020-2214-z", "Moore_etal"]:
    try:
        j = json.loads(fetch_text(f"https://zenodo.org/api/records?q={q}&size=5"))
        print(f"  Zenodo '{q}': {j.get('hits',{}).get('total')} hits")
        for h in j.get("hits",{}).get("hits",[]):
            print(f"    [{h['id']}] {h['metadata'].get('title')} | files={[(f['key'], f['size']) for f in h.get('files',[])[:3]]}")
    except Exception as e:
        print(f"  Zenodo '{q}' err: {e}")
