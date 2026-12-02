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

print("=== DepMap 24Q4 (Article 27993248) ===")
try:
    files = fetch_json('https://api.figshare.com/v2/articles/27993248/files?page_size=100')
    for f in files:
        if any(k in f['name'] for k in ['Model.csv', 'CRISPRGeneEffect.csv', 'OmicsExpression', 'Screen', 'Metabol', 'PRISM']):
            print(f"{f['id']} | {f['name']} | {f['size']/1e6:.2f} MB | {f['computed_md5']} | {f['download_url']}")
except Exception as e:
    print("Error fetching 27993248:", e)

queries = [
    "CCLE_metabolomics",
    "Li 2019 metabolomics CCLE",
    "PRISM Repurposing primary screen",
    "DepMap PRISM 19Q4",
    "PRISM Repurposing 24Q2",
]
for q in queries:
    print(f"\n=== Figshare Search: {q} ===")
    try:
        res = fetch_json('https://api.figshare.com/v2/articles/search', {'search_for': q, 'page_size': 10})
        for a in res[:8]:
            print(f"{a['id']} | {a['title'][:95]} | {a.get('published_date','')[:10]}")
    except Exception as e:
        print("Error:", e)
