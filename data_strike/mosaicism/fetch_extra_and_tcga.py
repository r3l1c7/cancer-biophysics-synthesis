import hashlib
import json
import os
import urllib.request
import urllib.parse

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_json(url, data=None, timeout=30):
    hdrs = dict(HEADERS)
    if data is not None:
        hdrs["Content-Type"] = "application/json"
        data = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

print("=== 1. Check sfbrunner/liver-pub-repo ===")
try:
    tree = fetch_json("https://api.github.com/repos/sfbrunner/liver-pub-repo/git/trees/master?recursive=1")
    for it in tree.get("tree", []):
        if it["type"] == "blob":
            print(f"  {it['path']} ({it.get('size',0)/1e3:.1f} KB)")
except Exception as e:
    print("  err:", e)

print("\n=== 2. Check Figshare 22404312 (Normal Endometrium Mutant Clones) ===")
try:
    j = fetch_json("https://api.figshare.com/v2/articles/22404312")
    print("  Title:", j.get("title"))
    for f in j.get("files", []):
        print("  File:", f.get("name"), f.get("size"), f.get("download_url"))
except Exception as e:
    print("  err:", e)

print("\n=== 3. Check Zenodo for Martincorena 2018 Esophagus / NOTCH1 normal esophagus ===")
for q in ["NOTCH1 normal esophagus", "somatic mutant clones esophagus", "Martincorena 2018"]:
    try:
        j = fetch_json(f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&size=5")
        print(f"  Zenodo '{q}': {j.get('hits',{}).get('total')} hits")
        for h in j.get("hits",{}).get("hits",[]):
            print(f"    [{h['id']}] {h['metadata'].get('title')} | files={[(f['key'], f['size']) for f in h.get('files',[])[:3]]}")
    except Exception as e:
        print(f"  err '{q}':", e)

print("\n=== 4. Check cBioPortal molecular profiles for TCGA BLCA, ESCA, UCEC, COADREAD, LIHC ===")
for study in ["blca_tcga_pan_can_atlas_2018", "esca_tcga_pan_can_atlas_2018", "ucec_tcga_pan_can_atlas_2018", "coadread_tcga_pan_can_atlas_2018", "lihc_tcga_pan_can_atlas_2018"]:
    try:
        profs = fetch_json(f"https://www.cbioportal.org/api/studies/{study}/molecular-profiles")
        mut_profs = [p["molecularProfileId"] for p in profs if p.get("molecularAlterationType") == "MUTATION_EXTENDED"]
        slists = fetch_json(f"https://www.cbioportal.org/api/studies/{study}/sample-lists")
        seq_lists = [(s["sampleListId"], s.get("sampleCount")) for s in slists if "sequenced" in s["sampleListId"]]
        print(f"  {study}: mut_profs={mut_profs}, seq_lists={seq_lists}")
    except Exception as e:
        print(f"  {study} err: {e}")
