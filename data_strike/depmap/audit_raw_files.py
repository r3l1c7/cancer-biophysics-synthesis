import os, hashlib
import pandas as pd

D = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

for fn in sorted(os.listdir(D)):
    if fn.endswith('.csv'):
        p = os.path.join(D, fn)
        print(f"{fn:62s} | {os.path.getsize(p)/1e6:7.2f} MB | MD5={md5(p)}")

print("\n=== Model.csv ===")
m = pd.read_csv(os.path.join(D, "Model.csv"))
print("Shape:", m.shape)
print("Cols:", list(m.columns)[:15])
print("OncotreeLineage value counts (top 15):")
print(m['OncotreeLineage'].value_counts().head(15))

print("\n=== CCLE_metabolomics_20190502.csv ===")
met = pd.read_csv(os.path.join(D, "CCLE_metabolomics_20190502.csv"))
print("Shape:", met.shape)
print("First 10 cols:", list(met.columns)[:10])
target_mets = [c for c in met.columns if any(k in c.lower() for k in [
    'succin', 'fumar', 'kynuren', 'orot', 'dihydroorot', 'uridin', 'cytidin', 'utp', 'ctp',
    'aspart', 'glutam', 'glutamin', 'citrat', 'malat', 'oxoglutar', 'ketoglutar', 'hydroxyglutar',
    'tryptophan', 'anthranil', 'nad', 'lactat', 'pyruvat', 'atp', 'amp', 'adp', 'ump', 'cmp', 'udp', 'cdp',
    'carba', '2-hydroxy', 'alpha-keto'
])]
print("Relevant metabolites found:", target_mets)

print("\n=== PRISM 24Q2 Compound List ===")
comp = pd.read_csv(os.path.join(D, "Repurposing_Public_24Q2_Extended_Primary_Compound_List.csv"))
print("Shape:", comp.shape)
print("Cols:", list(comp.columns))
mask = comp.apply(lambda col: col.astype(str).str.contains(
    'brequinar|dhodh|leflunomide|teriflunomide|vidofludimus|bay-2402234|atovaquone|antimycin|oligomycin|rotenone|dipyridamole|pyrazo|palbociclib|tazemetostat|pinometostat|decitabine|azacitidine',
    case=False, na=False)).any(axis=1)
hits = comp[mask]
print(f"Target compounds ({len(hits)}):")
print(hits[['IDs', 'Drug.Name', 'MOA', 'repurposing_target', 'screen']].to_string() if set(['IDs','Drug.Name','MOA','repurposing_target','screen']).issubset(comp.columns) else hits.head(20).to_string())

print("\n=== PRISM 24Q2 Data Matrix Header ===")
with open(os.path.join(D, "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv")) as f:
    hdr = f.readline().strip().split(',')
    row1 = f.readline().strip().split(',')
print(f"Matrix header cols: {len(hdr)}, first 8: {hdr[:8]}")
print(f"Row 1 first 8: {row1[:8]}")
