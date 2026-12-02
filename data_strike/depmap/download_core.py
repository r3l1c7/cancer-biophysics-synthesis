import urllib.request
import hashlib
import os
import time

OUT_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"
os.makedirs(OUT_DIR, exist_ok=True)

def download_file(url, fname):
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[SKIP] {fname} already exists ({os.path.getsize(path)/1e6:.2f} MB)")
        return path
    t0 = time.time()
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    h = hashlib.md5()
    total = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        cl = r.headers.get('Content-Length')
        print(f"[DL] {fname} from {url} (Content-Length: {cl})")
        with open(path, 'wb') as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                total += len(chunk)
    dt = time.time() - t0
    print(f"[DONE] {fname}: {total/1e6:.2f} MB in {dt:.1f}s ({total/1e6/max(dt,0.01):.1f} MB/s) | MD5={h.hexdigest()}")
    return path

# 1. Model.csv (DepMap 24Q4)
download_file("https://ndownloader.figshare.com/files/51065297", "Model.csv")

# 2. CCLE Metabolomics 2019 (Li et al. Nature Medicine 2019)
try:
    download_file("https://data.broadinstitute.org/ccle/CCLE_metabolomics_20190502.csv", "CCLE_metabolomics_20190502.csv")
except Exception as e:
    print("CCLE Broad URL failed:", e)

# 3. CRISPRGeneEffect.csv (DepMap 24Q4, 428.68 MB)
download_file("https://ndownloader.figshare.com/files/51064667", "CRISPRGeneEffect.csv")
