import os, glob, re
import pandas as pd
from io import StringIO

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\mosaicism"
LAWSON_ROOT = glob.glob(os.path.join(BASE, "lawson2020_bladder", "*"))[0]

for fname in ["Supplementary_code_driver_analyses.html", "Supplementary_code_clonal_analyses.html"]:
    p = os.path.join(LAWSON_ROOT, fname)
    html = open(p, "r", encoding="utf-8", errors="ignore").read()
    # Find all <table> blocks with captions
    tables = re.findall(r'<table.*?</table>', html, re.S)
    print(f"\n================ {fname}: {len(tables)} HTML tables ================")
    for i, t in enumerate(tables):
        cap = re.search(r'<caption[^>]*>(.*?)</caption>', t, re.S)
        cap_txt = re.sub(r'<[^>]+>', '', cap.group(1)).strip() if cap else "(no caption)"
        try:
            df = pd.read_html(StringIO(t))[0]
            print(f"\n--- Table {i+1}: {cap_txt} | shape={df.shape} ---")
            print(df.head(35).to_string())
        except Exception as e:
            print(f"--- Table {i+1}: {cap_txt} parse err: {e} ---")

    # Also check for printed R console outputs mentioning PD37/PD38/T01
    pres = re.findall(r'<pre><code>(.*?)</code></pre>', html, re.S)
    print(f"\n  [{fname}] {len(pres)} <pre><code> blocks")
    for idx, pr in enumerate(pres):
        if any(k in pr for k in ["T01_", "PD37520", "patientfreq", "dndsout", "clon", "n_syn", "wmis", "donor"]):
            clean = re.sub(r'<[^>]+>', '', pr)
            if len(clean) < 2500:
                print(f"  -- pre[{idx}] --\n{clean[:1200]}")
