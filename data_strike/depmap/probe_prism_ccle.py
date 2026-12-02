import urllib.request
import json

def fetch_json(url, data=None):
    headers = {'User-Agent': 'Mozilla/5.0'}
    if data is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(data).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

for aid, label in [(25917643, "PRISM Repurposing Public 24Q2"), (9393293, "PRISM Repurposing 19Q4"), (20564034, "PRISM 20Q2")]:
    print(f"\n=== {label} ({aid}) ===")
    try:
        files = fetch_json(f'https://api.figshare.com/v2/articles/{aid}/files?page_size=100')
        for f in files:
            print(f"  {f['id']} | {f['name']} | {f['size']/1e6:.2f} MB | {f['computed_md5']} | {f['download_url']}")
    except Exception as e:
        print("  ERR:", e)

# Also search Figshare for CCLE 2019 or metabolomics
for q in ["CCLE 2019", "metabolomics cancer cell line", "Broad DepMap 19Q2", "DepMap Public 19Q2"]:
    print(f"\n=== Search: {q} ===")
    try:
        res = fetch_json('https://api.figshare.com/v2/articles/search', {'search_for': q, 'page_size': 10})
        for a in res[:6]:
            print(f"  {a['id']} | {a['title'][:95]}")
    except Exception as e:
        print("  ERR:", e)
