import json
import urllib.request
import urllib.parse
import urllib.error

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def head_url(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Length"), resp.headers.get("Content-Type")
    except Exception as e:
        return str(e), None, None

print("=== 1. ZENODO 3964531 (Lawson 2020 Bladder) ===")
try:
    rec = fetch_json("https://zenodo.org/api/records/3964531")
    print("Title:", rec.get("metadata", {}).get("title"))
    for f in rec.get("files", []):
        print("  File:", f.get("key"), "size:", f.get("size"), "url:", f.get("links", {}).get("self"))
except Exception as e:
    print("Error:", e)

print("\n=== 2. GITHUB im3sanger REPOS ===")
try:
    repos = fetch_json("https://api.github.com/users/im3sanger/repos?per_page=100")
    for r in repos:
        print(f"  {r['name']} | size={r['size']}KB | branch={r['default_branch']} | desc={r['description']}")
except Exception as e:
    print("Error:", e)

print("\n=== 3. ZENODO SEARCH (Sanger normal organs) ===")
try:
    q = urllib.parse.quote("Martincorena OR im3sanger normal esophagus endometrium colon skin bladder")
    res = fetch_json(f"https://zenodo.org/api/records?q={q}&size=25")
    for hit in res.get("hits", {}).get("hits", []):
        rid = hit.get("id")
        title = hit.get("metadata", {}).get("title")
        files = [(f.get("key"), f.get("size")) for f in hit.get("files", [])]
        print(f"  [{rid}] {title} | files={files[:3]}")
except Exception as e:
    print("Error:", e)

print("\n=== 4. PCAWG XENA PROBE ===")
pcawg_urls = [
    "https://pcawg.xenahubs.net/download/October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena",
    "https://pcawg.xenahubs.net/download/October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.gz",
    "https://pcawg.xenahubs.net/download/pcawg_specimen_histology_August2016_v9_donor",
    "https://pcawg.xenahubs.net/download/pcawg_specimen_histology_August2016_v9_donor.gz",
    "https://pcawg.xenahubs.net/download/sp_donor_histology",
]
for u in pcawg_urls:
    print(" ", u, "->", head_url(u))

print("\n=== 5. CBIOPORTAL PROBE ===")
for study in ["blca_tcga_pan_can_atlas_2018", "esca_tcga_pan_can_atlas_2018", "ucec_tcga_pan_can_atlas_2018", "coadread_tcga_pan_can_atlas_2018"]:
    try:
        info = fetch_json(f"https://www.cbioportal.org/api/studies/{study}")
        print(f"  {study}: name={info.get('name')} | samples={info.get('allSampleCount')} | sequenced={info.get('sequencedSampleCount')}")
    except Exception as e:
        print(f"  {study}: error={e}")
