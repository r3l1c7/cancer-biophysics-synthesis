import json
import urllib.request
import urllib.parse

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

print("=== Zenodo targeted searches ===")
queries = [
    "Martincorena esophagus",
    "normal human oesophagus somatic mutations",
    "normal human endometrium somatic mutations",
    "normal human colon crypt somatic mutations",
    "normal human liver somatic mutations",
    "Somatic mutant clones colonize the human esophagus",
    "im3sanger",
]
seen = set()
for q in queries:
    try:
        res = fetch_json(f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&size=8")
        for hit in res.get("hits", {}).get("hits", []):
            rid = hit.get("id")
            if rid in seen:
                continue
            seen.add(rid)
            title = hit.get("metadata", {}).get("title")
            files = [(f.get("key"), f.get("size")) for f in hit.get("files", [])]
            total_mb = sum((f.get("size") or 0) for f in hit.get("files", [])) / 1e6
            if any(k in (title or "").lower() for k in ["somatic", "mutation", "oesophag", "esophag", "bladder", "endometri", "colon", "liver", "skin", "dndscv", "martincorena", "lawson", "moore", "brunner", "lee-six", "colom"]):
                print(f"  [{rid}] ({total_mb:.1f} MB) {title}")
                for fn, sz in files[:5]:
                    print(f"      - {fn} ({(sz or 0)/1e6:.2f} MB)")
    except Exception as e:
        print(f"  Query '{q}' error: {e}")

print("\n=== GitHub search for Sanger normal tissue repos ===")
gh_queries = [
    "Martincorena esophagus",
    "somatic mutations normal oesophagus",
    "normal endometrium somatic mutations",
    "Lawson bladder somatic",
    "normal colon crypts somatic mutations",
]
gh_seen = set()
for q in gh_queries:
    try:
        res = fetch_json(f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=5")
        for r in res.get("items", []):
            fn = r["full_name"]
            if fn in gh_seen:
                continue
            gh_seen.add(fn)
            print(f"  {fn} | {r['size']}KB | branch={r['default_branch']} | {r['description']}")
    except Exception as e:
        print(f"  GH '{q}' error: {e}")

print("\n=== im3sanger/Lawson_etal_2020_somatic_mutations_bladder file tree ===")
try:
    tree = fetch_json("https://api.github.com/repos/im3sanger/Lawson_etal_2020_somatic_mutations_bladder/git/trees/master?recursive=1")
    for item in tree.get("tree", []):
        if item["type"] == "blob":
            print(f"  {item['path']} ({item.get('size', 0)/1e3:.1f} KB)")
except Exception as e:
    print("  Tree error:", e)
