import urllib.request
import hashlib
import os
import time
import pandas as pd

OUT_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"
os.makedirs(OUT_DIR, exist_ok=True)

def download_file(url, fname):
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[SKIP] {fname} ({os.path.getsize(path)/1e6:.2f} MB)")
        return path
    t0 = time.time()
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    h = hashlib.md5()
    total = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        with open(path, 'wb') as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                total += len(chunk)
    dt = time.time() - t0
    print(f"[DONE] {fname}: {total/1e6:.2f} MB in {dt:.1f}s | MD5={h.hexdigest()}")
    return path

# PRISM 24Q2 metadata & primary matrix (72 MB)
p_comp = download_file("https://ndownloader.figshare.com/files/46630981", "Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv")
p_cell = download_file("https://ndownloader.figshare.com/files/46630978", "Repurposing_Public_24Q2_Cell_Line_Meta_Data.csv")
p_trt  = download_file("https://ndownloader.figshare.com/files/46631146", "Repurposing_Public_24Q2_Treatment_Meta_Data.csv")

# Inspect for DHODH inhibitors (brequinar, leflunomide, teriflunomide, vidofludimus, etc.)
comp = pd.read_csv(p_comp)
print("\nPRISM 24Q2 Compound List shape:", comp.shape)
print("Columns:", list(comp.columns))
mask = comp.apply(lambda col: col.astype(str).str.contains('brequinar|dhodh|leflunomide|teriflunomide|vidofludimus|bay-2402234|bay2402234|atovaquone|antimycin|oligomycin|rotenone|thenoyltrifluoroacetone|ttfa|atpenin', case=False, na=False)).any(axis=1)
hits = comp[mask]
print(f"Found {len(hits)} target compound rows:")
print(hits.to_string())

if len(hits) > 0:
    download_file("https://ndownloader.figshare.com/files/46630984", "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv")
