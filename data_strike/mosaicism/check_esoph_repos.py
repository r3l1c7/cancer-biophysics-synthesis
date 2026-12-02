import json, urllib.request

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EmpiricalStrike/1.0"}
def fetch_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))

for repo in ["marcjwilliams1/dnds-clonesize", "Cannataro-Lab/ESCC_step_epistasis"]:
    print(f"=== {repo} ===")
    try:
        info = fetch_json(f"https://api.github.com/repos/{repo}")
        br = info["default_branch"]
        tree = fetch_json(f"https://api.github.com/repos/{repo}/git/trees/{br}?recursive=1")
        for it in tree.get("tree", []):
            if it["type"] == "blob":
                print(f"  {it['path']} ({it.get('size',0)/1e3:.1f} KB)")
    except Exception as e:
        print("  err:", e)
