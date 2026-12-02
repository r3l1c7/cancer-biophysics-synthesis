import hashlib
import json
import os
import subprocess
import urllib.request
from datetime import datetime, timezone

OUT_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\lumiere"
os.makedirs(OUT_DIR, exist_ok=True)

ARTICLES = {
    "21195559": "Demographics & Pathology (IDH1, MGMT, OS)",
    "21195556": "Expert RANO Ratings",
    "21187033": "Pyradiomics features (DeepBraTumIA)",
    "21187030": "Pyradiomics features (HD-GLIO-AUTO)",
}

MAX_SIZE_MB = 150.0

manifest = {
    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    "articles": {},
}

# Step 1: Query metadata for all articles
all_items = []
for aid, desc in ARTICLES.items():
    api_url = f"https://api.figshare.com/v2/articles/{aid}/files"
    req = urllib.request.Request(api_url, headers={"User-Agent": "python-urllib/3.10"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        files = json.loads(resp.read().decode("utf-8"))
    print(f"\n=== Article {aid}: {desc} ({len(files)} files) ===")
    for f in files:
        size_mb = int(f["size"]) / 1e6
        print(f"  id={f['id']} | name={f['name']} | {size_mb:.3f} MB | md5={f.get('computed_md5')} | url={f['download_url']}")
    all_items.append((aid, desc, api_url, files))

# Step 2: Download via official Figshare API v2 file download endpoint / ndownloader with requests or curl
for aid, desc, api_url, files in all_items:
    art_entries = []
    for f in files:
        fid = f["id"]
        fname = f["name"]
        size_bytes = int(f["size"])
        size_mb = size_bytes / 1e6
        dl_url = f["download_url"]
        api_dl_url = f"https://api.figshare.com/v2/file/download/{fid}"
        expected_md5 = f.get("computed_md5", "")

        entry = {
            "id": fid,
            "name": fname,
            "size_bytes": size_bytes,
            "size_mb": round(size_mb, 4),
            "expected_md5": expected_md5,
            "download_url": dl_url,
            "api_download_url": api_dl_url,
            "api_url": api_url,
            "downloaded": False,
        }

        if size_mb <= MAX_SIZE_MB and fname.lower().endswith((".csv", ".tsv", ".txt", ".json", ".xlsx")):
            dest_path = os.path.join(OUT_DIR, f"{aid}_{fname}")
            if os.path.exists(dest_path) and os.path.getsize(dest_path) == size_bytes:
                print(f"  [CACHED] {dest_path}")
            else:
                ok = False
                for try_url in [api_dl_url, dl_url]:
                    print(f"  [DL] {fname} from {try_url} ...")
                    cmd = ["curl.exe", "-fL", "--silent", "--show-error", "-o", dest_path, try_url]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode == 0 and os.path.exists(dest_path) and os.path.getsize(dest_path) == size_bytes:
                        ok = True
                        entry["used_url"] = try_url
                        break
                    else:
                        print(f"    failed ({res.returncode}): {res.stderr.strip()}")
                        if os.path.exists(dest_path):
                            os.remove(dest_path)
                if not ok:
                    print(f"  [ERROR] Could not download {fname}")
                    art_entries.append(entry)
                    continue

            h_md5 = hashlib.md5()
            h_sha256 = hashlib.sha256()
            with open(dest_path, "rb") as chk_f:
                for chunk in iter(lambda: chk_f.read(1024 * 1024), b""):
                    h_md5.update(chunk)
                    h_sha256.update(chunk)
            actual_md5 = h_md5.hexdigest()
            actual_sha256 = h_sha256.hexdigest()
            md5_match = (actual_md5 == expected_md5) if expected_md5 else None
            print(f"    -> OK ({os.path.getsize(dest_path)} B) | MD5 match: {md5_match} ({actual_md5}) | SHA256: {actual_sha256[:16]}...")

            entry.update({
                "downloaded": True,
                "local_path": dest_path,
                "actual_size_bytes": os.path.getsize(dest_path),
                "actual_md5": actual_md5,
                "md5_match": md5_match,
                "sha256": actual_sha256,
            })
        else:
            print(f"  [SKIP] {fname} ({size_mb:.2f} MB)")

        art_entries.append(entry)

    manifest["articles"][aid] = {
        "description": desc,
        "api_url": api_url,
        "files": art_entries,
    }

manifest_path = os.path.join(OUT_DIR, "download_manifest.json")
with open(manifest_path, "w", encoding="utf-8") as mf:
    json.dump(manifest, mf, indent=2)
print(f"\nSaved manifest to {manifest_path}")
