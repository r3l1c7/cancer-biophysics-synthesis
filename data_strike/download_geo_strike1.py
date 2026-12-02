import os
import re
import json
import hashlib
import urllib.request

BASE_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
GEO_DIR = os.path.join(BASE_DIR, "geo")
os.makedirs(GEO_DIR, exist_ok=True)


def list_geo(gse):
    prefix = gse[:-3] + "nnn"
    found = {"suppl": [], "matrix": []}
    for sub in ["suppl", "matrix"]:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/{sub}/"
        print(f"\n=== {gse} [{sub}] ({url}) ===")
        try:
            html = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", "ignore")
            for line in html.splitlines():
                m = re.search(r'href="([^"]+)"[^>]*>([^<]+)</a>\s+\S+\s+\S+\s+(\S+)', line)
                if m and not m.group(1).startswith("/") and not m.group(1).startswith("?"):
                    fname, size = m.group(1), m.group(3)
                    found[sub].append((fname, size, url + fname))
                    print(f"  {fname}  [{size}]")
        except Exception as e:
            print("  ERR:", e)
    return found


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"  [CACHED] {os.path.basename(dest_path)} ({os.path.getsize(dest_path):,} bytes)")
    else:
        print(f"  [DOWNLOAD] {url} -> {os.path.basename(dest_path)}")
        urllib.request.urlretrieve(url, dest_path)
        print(f"             Done: {os.path.getsize(dest_path):,} bytes")
    return {
        "url": url,
        "local_path": dest_path,
        "bytes": os.path.getsize(dest_path),
        "sha256": sha256_file(dest_path),
    }


def main():
    listings = {}
    for g in ["GSE222193", "GSE124839", "GSE118954", "GSE89452"]:
        listings[g] = list_geo(g)

    targets = [
        # GSE222193 RNA/ATAC normalized counts + rescue
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_RNA_Seq_normalized_counts.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_ATAC_Seq_normalized_counts.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_RNA_Seq_rescue_normalized_counts.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_ATAC_Seq_rescue_normalized_counts.txt.gz",
        # GSE222193 ChIP_PH peaks
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_ChIP_PH_Control_no_ph-KD_confident_peaks.narrowPeak.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_ChIP_PH_Transient_ph-KD_D11_AEL_confident_peaks.narrowPeak.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/suppl/GSE222193_ChIP_PH_Constant_ph-KD_confident_peaks.narrowPeak.gz",
        # GSE222193 series matrix
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222193/matrix/GSE222193_series_matrix.txt.gz",
        # GSE124839
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE124nnn/GSE124839/suppl/GSE124839_EZHIP_deGenes_2x.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE124nnn/GSE124839/matrix/GSE124839_series_matrix.txt.gz",
    ]

    # Auto-add matching CUTandRUN H3K27me3 and H2AK118Ub confident_peaks.broadPeak.gz from GSE222193
    for fname, size, url in listings["GSE222193"]["suppl"]:
        if ("H3K27me3" in fname or "H2AK118Ub" in fname) and "confident_peaks" in fname:
            if url not in targets:
                targets.append(url)

    # Also auto-add matrix files and small (<10MB) text/csv/tsv/xlsx/txt.gz tables from GSE118954 and GSE89452
    def parse_size_mb(s):
        s = s.strip().upper()
        try:
            if s.endswith("K"):
                return float(s[:-1]) / 1024.0
            elif s.endswith("M"):
                return float(s[:-1])
            elif s.endswith("G"):
                return float(s[:-1]) * 1024.0
            else:
                return float(s) / (1024.0 * 1024.0)
        except Exception:
            return 9999.0

    for g in ["GSE118954", "GSE89452"]:
        for fname, size, url in listings[g]["matrix"]:
            if fname.endswith(".txt.gz") and url not in targets:
                targets.append(url)
        for fname, size, url in listings[g]["suppl"]:
            mb = parse_size_mb(size)
            if mb < 10.0 and not fname.endswith(".tar") and url not in targets:
                targets.append(url)

    print(f"\n=== DOWNLOADING {len(targets)} FILES ===")
    manifest = {}
    for url in targets:
        fname = os.path.basename(url)
        dest = os.path.join(GEO_DIR, fname)
        try:
            info = download_file(url, dest)
            manifest[fname] = info
        except Exception as e:
            print(f"  [ERROR] {url}: {e}")
            manifest[fname] = {"url": url, "error": str(e)}

    manifest_path = os.path.join(GEO_DIR, "download_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
