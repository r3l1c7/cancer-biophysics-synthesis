import json
import urllib.request
import urllib.parse

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}

def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

print("=== im3sanger/dndscv_data file tree ===")
try:
    tree = fetch_json("https://api.github.com/repos/im3sanger/dndscv_data/git/trees/master?recursive=1")
    for item in tree.get("tree", []):
        if item["type"] == "blob":
            print(f"  {item['path']} ({item.get('size', 0)/1e3:.1f} KB)")
except Exception as e:
    print("  Error:", e)

print("\n=== GitHub search for Sanger/Martincorena/Campbell normal tissue repos ===")
for q in ["normal_oesophagus", "normal_esophagus", "normal_endometrium", "normal_colon", "normal_liver", "Martincorena", "somatic_mutations_normal"]:
    try:
        res = fetch_json(f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=8")
        print(f"Query: {q} (total={res.get('total_count')})")
        for r in res.get("items", []):
            print(f"  {r['full_name']} | {r['size']}KB | {r['description']}")
    except Exception as e:
        print(f"  Error {q}: {e}")

print("\n=== Figshare search for Martincorena / normal esophagus / normal endometrium / normal colon ===")
for q in ["Martincorena esophagus", "normal endometrium somatic", "normal colon somatic crypts"]:
    try:
        req = urllib.request.Request(
            "https://api.figshare.com/v2/articles/search",
            data=json.dumps({"search_for": q, "page_size": 5}).encode("utf-8"),
            headers={**HEADERS, "Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        print(f"Figshare '{q}':")
        for it in items:
            print(f"  [{it.get('id')}] {it.get('title')} | {it.get('url_public_html')}")
    except Exception as e:
        print(f"  Figshare error {q}: {e}")
