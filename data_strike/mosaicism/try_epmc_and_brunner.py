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

manifest_path = os.path.join(BASE, "download_manifest.json")
with open(manifest_path, "r") as f:
    manifest = json.load(f)
existing_paths = {m["path"] for m in manifest}

# 1. Try Europe PMC /supplementaryFiles ZIP for PMC6298579 (Martincorena 2018 Esophagus), PMC4471149 (Skin), PMC7116672 (Colom 2020)
epmc_targets = [
    ("PMC6298579", "martincorena2018_esophagus_supp.zip"),
    ("PMC4471149", "martincorena2015_skin_supp.zip"),
    ("PMC7116672", "colom2020_esophagus_supp.zip"),
]
os.makedirs(os.path.join(BASE, "sanger_pmc"), exist_ok=True)
for pmcid, outname in epmc_targets:
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"
    dest = os.path.join(BASE, "sanger_pmc", outname)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        print(f"EPMC {pmcid}: got {len(data):,} bytes, magic={data[:4]}")
        if data[:2] == b"PK":
            with open(dest, "wb") as f:
                f.write(data)
            rec = {"url": url, "path": dest, "bytes": len(data), "sha256": sha256_file(dest)}
            if dest not in existing_paths:
                manifest.append(rec)
                existing_paths.add(dest)
    except Exception as e:
        print(f"EPMC {pmcid} err: {e}")

# 2. Check sfbrunner/liver-pub-repo on GitHub
print("\n=== sfbrunner/liver-pub-repo ===")
try:
    req = urllib.request.Request("https://api.github.com/repos/sfbrunner/liver-pub-repo/git/trees/master?recursive=1", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        tree = json.loads(resp.read().decode("utf-8"))
    for it in tree.get("tree", [])[:40]:
        if it["type"] == "blob":
            print(f"  {it['path']} ({it.get('size',0)/1e3:.1f} KB)")
except Exception as e:
    print("  sfbrunner err:", e)

with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
print("Manifest entries:", len(manifest))
