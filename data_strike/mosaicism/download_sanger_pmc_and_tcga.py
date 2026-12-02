import hashlib
import json
import os
import re
import urllib.request
import urllib.error

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download_file(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp:
        final_url = resp.geturl()
        with open(dest, "wb") as out:
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                out.write(chunk)
    sz = os.path.getsize(dest)
    h = sha256_file(dest)
    print(f"Downloaded: {os.path.basename(dest)} ({sz:,} bytes, sha256={h[:16]}...) from {final_url}")
    return {"url": url, "final_url": final_url, "path": dest, "bytes": sz, "sha256": h}

# Load existing manifest
manifest_path = os.path.join(BASE, "download_manifest.json")
with open(manifest_path, "r") as f:
    manifest = json.load(f)
existing_paths = {m["path"] for m in manifest}

# 1. Martincorena 2018 Esophagus (PMC6298579) + Martincorena 2015 Skin (PMC4471149)
pmc_downloads = [
    ("PMC6298579", "NIHMS80426-supplement-Supplementary_Table_1.xlsx", "martincorena2018_esophagus_TableS1.xlsx"),
    ("PMC6298579", "NIHMS80426-supplement-Supplementary_Table_2.xlsx", "martincorena2018_esophagus_TableS2.xlsx"),
    ("PMC6298579", "NIHMS80426-supplement-Supplementary_Table_3.xlsx", "martincorena2018_esophagus_TableS3.xlsx"),
    ("PMC6298579", "NIHMS80426-supplement-Supplementary_Table_4.xlsx", "martincorena2018_esophagus_TableS4.xlsx"),
    ("PMC4471149", "NIHMS63718-supplement-2.xlsx", "martincorena2015_skin_TableS2.xlsx"),
]

os.makedirs(os.path.join(BASE, "sanger_pmc"), exist_ok=True)
for pmcid, fname, localname in pmc_downloads:
    dest = os.path.join(BASE, "sanger_pmc", localname)
    num_id = pmcid.replace("PMC", "")
    urls_to_try = [
        f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/bin/{fname}",
        f"https://pmc.ncbi.nlm.nih.gov/articles/instance/{num_id}/bin/{fname}",
    ]
    success = False
    for u in urls_to_try:
        try:
            rec = download_file(u, dest)
            # verify it's actually an xlsx (PK zip header) and not HTML error
            with open(dest, "rb") as f:
                magic = f.read(4)
            if magic[:2] == b"PK":
                if dest not in existing_paths:
                    manifest.append(rec)
                    existing_paths.add(dest)
                success = True
                break
            else:
                print(f"  WARNING: {localname} magic={magic} from {u}, trying next")
                os.remove(dest)
        except Exception as e:
            print(f"  Try failed {u}: {e}")
    if not success:
        print(f"  FAILED to download {localname}")

# 2. Check Brunner 2019 Liver (PMC6837891) & Colom 2020 (PMC7116672) for any xlsx/csv/tsv in full XML
for name, pmcid in [("Brunner2019_Liver", "PMC6837891"), ("Colom2020_Esophagus", "PMC7116672")]:
    try:
        req = urllib.request.Request(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            xml = resp.read().decode("utf-8", errors="ignore")
        hrefs = sorted(set(re.findall(r'xlink:href="([^"]+)"', xml)))
        data_hrefs = [h for h in hrefs if not h.endswith(".jpg") and not h.endswith(".pdf")]
        print(f"{name} ({pmcid}) non-jpg/pdf hrefs: {data_hrefs}")
    except Exception as e:
        print(f"{name} err: {e}")

# 3. Also download Lee-Six 2019 Colon GitHub small key/biopsy files? Let's check if drivers table is in HLee-Six repo or skip if only crypt fission
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print("Updated download_manifest.json with", len(manifest), "entries.")
