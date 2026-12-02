import json
import re
import urllib.request

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"}

def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")

print("=== PMC blob / supp links ===")
for name, pmcid in [
    ("Martincorena2018_Esophagus", "PMC6298579"),
    ("Martincorena2015_Skin", "PMC4471149"),
    ("Brunner2019_Liver", "PMC6837891"),
    ("Colom2020_Esophagus", "PMC7116672"),
]:
    try:
        html = fetch_text(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")
        blobs = sorted(set(re.findall(r'https?://[^"\s<>]*blobs/[^"\s<>]+', html)))
        supps = sorted(set(re.findall(r'href="([^"]*(?:bin/|blobs/|suppl|Table|EMS|MOESM)[^"]*)"', html, re.I)))
        print(f"  {name} ({pmcid}): blobs={len(blobs)}, supps={len(supps)}")
        for x in (blobs + supps)[:12]:
            print(f"    {x}")
    except Exception as e:
        print(f"  {name} err: {e}")

print("\n=== Mendeley zv6xrjxftw links & files ===")
try:
    j = json.loads(fetch_text("https://data.mendeley.com/public-api/datasets/zv6xrjxftw?version=1"))
    print("  size:", j.get("size"), "links:", j.get("links"))
    # try files without folder_id
    f2 = fetch_text("https://data.mendeley.com/public-api/datasets/zv6xrjxftw/files?version=1")
    jf = json.loads(f2)
    print(f"  Mendeley files ({len(jf)}):")
    for it in jf[:20]:
        print("   ", it.get("filename"), it.get("size"), it.get("content_details", {}).get("download_url"))
except Exception as e:
    print("  Mendeley err:", e)

print("\n=== Nature static-content links (broad regex) ===")
for name, url in [
    ("Moore2020_Endometrium", "https://www.nature.com/articles/s41586-020-2214-z"),
    ("LeeSix2019_Colon", "https://www.nature.com/articles/s41586-019-1672-7"),
]:
    try:
        html = fetch_text(url)
        links = sorted(set(re.findall(r'https://static-content\.springer\.com/[^"\s<>]+', html)))
        print(f"  {name}: {len(links)} springer static links")
        for l in links[:12]:
            print(f"    {l}")
    except Exception as e:
        print(f"  {name} err: {e}")

print("\n=== GitHub HLee-Six/colon_microbiopsies ===")
try:
    tree = json.loads(fetch_text("https://api.github.com/repos/HLee-Six/colon_microbiopsies/git/trees/master?recursive=1"))
    for it in tree.get("tree", [])[:30]:
        if it["type"] == "blob":
            print(f"  {it['path']} ({it.get('size',0)/1e3:.1f} KB)")
except Exception as e:
    print("  HLee-Six err:", e)
