import os
import csv
import pandas as pd
import numpy as np

D = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"

TARGET_GENES = [
    # Pyrimidine / ETC / RQ axis
    'DHODH', 'CAD', 'UMPS', 'UCK2', 'UCK1', 'UPP1', 'CDA', 'CMPK1',
    'SDHA', 'SDHB', 'SDHC', 'SDHD', 'SDHAF2',
    'KYNU', 'KMO', 'HAAO', 'IDO1', 'TDO2', 'QPRT', 'ACMSD',
    'COQ2', 'COQ4', 'COQ7', 'COQ8A', 'COQ8B', 'COQ9', 'PDSS1', 'PDSS2',
    'CYC1', 'UQCRC1', 'UQCRC2', 'UQCRB', 'UQCRFS1',
    'COX4I1', 'COX5A', 'NDUFS1', 'NDUFV1', 'ATP5F1A',
    'FH', 'MDH2', 'OGDH', 'IDH1', 'IDH2', 'GOT1', 'GOT2', 'SLC1A3', 'SLC29A1', 'SLC29A2',
    # Three-Gate Organelle & Vesicle axis
    'RHOT1', 'RHOT2', 'TRAK1', 'TRAK2', 'TLN2', 'TLN1', 'TNFAIP2',
    'KIF5B', 'MYO19', 'MYO10', 'GJA1',
    'IMMT', 'DNM1L', 'OMA1', 'OPA1', 'MFN1', 'MFN2', 'FAM3C',
    # Chromatin / Morphostasis / Bioelectric axis
    'EZH2', 'SUZ12', 'EED', 'RING1', 'RNF2',
    'KDM6A', 'KDM6B', 'KDM4A', 'TET1', 'TET2', 'TET3', 'DNMT1', 'DNMT3A',
    'YAP1', 'WWTR1', 'PTK2', 'NOTCH1', 'SLC12A2', 'HIF1A', 'VHL', 'EPAS1',
]
TARGET_SET = set(TARGET_GENES)

def extract_gene_matrix(csv_path, prefix):
    with open(csv_path, 'r', encoding='utf-8') as f:
        header = next(csv.reader([f.readline()]))
    col_indices = [0]
    col_names = ['ModelID']
    found_syms = set()
    for idx, col in enumerate(header[1:], start=1):
        sym = col.split(' ')[0].strip()
        if sym in TARGET_SET:
            col_indices.append(idx)
            col_names.append(f"{prefix}_{sym}")
            found_syms.add(sym)
    missing = sorted(TARGET_SET - found_syms)
    print(f"[{prefix}] Total cols in file: {len(header)-1}, matched target genes: {len(found_syms)}/{len(TARGET_SET)}")
    if missing:
        print(f"  Missing in {prefix}: {missing}")
    df = pd.read_csv(csv_path, usecols=col_indices)
    for k, idx in enumerate(col_indices[1:], start=1):
        assert df.columns[k] == header[idx], f"Column mismatch: {df.columns[k]} vs {header[idx]}"
    df.columns = col_names
    print(f"  Loaded shape: {df.shape}, unique ModelIDs: {df['ModelID'].nunique()}")
    return df

crispr = extract_gene_matrix(os.path.join(D, "CRISPRGeneEffect.csv"), "CRISPR")
expr   = extract_gene_matrix(os.path.join(D, "OmicsExpressionProteinCodingGenesTPMLogp1.csv"), "EXPR")

# Model metadata
model = pd.read_csv(os.path.join(D, "Model.csv"))
keep_model = ['ModelID', 'CellLineName', 'StrippedCellLineName', 'DepmapModelType',
              'OncotreeLineage', 'OncotreePrimaryDisease', 'OncotreeSubtype',
              'PrimaryOrMetastasis', 'GrowthPattern', 'Sex', 'Age']
keep_model = [c for c in keep_model if c in model.columns]
model = model[keep_model].copy()
print(f"[Model] shape: {model.shape}")

# CCLE Metabolomics
met = pd.read_csv(os.path.join(D, "CCLE_metabolomics_20190502.csv"))
print(f"[Metabolomics] raw shape: {met.shape}, unique DepMap_ID: {met['DepMap_ID'].nunique()}, null DepMap_ID: {met['DepMap_ID'].isna().sum()}")
met_cols_keep = [
    'DepMap_ID',
    'succinate/methylmalonate', 'fumarate/maleate/alpha-ketoisovalerate',
    'alpha-ketoglutarate', '2-hydroxyglutarate', 'malate', 'citrate', 'isocitrate',
    'kynurenine', 'tryptophan', 'anthranilic acid', 'kynurenic acid',
    'uridine', 'UMP', 'CMP', 'cytidine', 'UDP-galactose/UDP-glucose',
    'aspartate', 'glutamate', 'glutamine', 'NAD', 'NADP', 'AMP', 'lactate',
    'N-carbamoyl-beta-alanine', 'adenine', 'hypoxanthine', 'xanthine', 'inosine',
]
met_cols_keep = [c for c in met_cols_keep if c in met.columns]
met_sub = met[met_cols_keep].dropna(subset=['DepMap_ID']).drop_duplicates(subset=['DepMap_ID']).copy()
met_rename = {c: f"MET_{c}" for c in met_cols_keep if c != 'DepMap_ID'}
met_sub = met_sub.rename(columns={'DepMap_ID': 'ModelID', **met_rename})

# Inspect scale of CCLE metabolomics (is it log10?)
for c in ['MET_succinate/methylmalonate', 'MET_fumarate/maleate/alpha-ketoisovalerate', 'MET_kynurenine', 'MET_uridine']:
    if c in met_sub.columns:
        s = met_sub[c].dropna()
        print(f"  {c}: n={len(s)}, min={s.min():.3f}, median={s.median():.3f}, max={s.max():.3f}, std={s.std():.3f}")

# PRISM 24Q2 target drugs
prism_ids = {
    'BRD:BRD-K96123349-236-02-8': 'PRISM_BREQUINAR',
    'BRD:BRD-K22379844-001-04-9': 'PRISM_BAY2402234',
    'BRD:BRD-A42699921-001-02-8': 'PRISM_TERIFLUNOMIDE_1',
    'BRD:BRD-A42699921-001-03-6': 'PRISM_TERIFLUNOMIDE_2',
    'BRD:BRD-K78692225-001-24-5': 'PRISM_LEFLUNOMIDE',
    'BRD:BRD-A19795905-001-08-0': 'PRISM_ATOVAQUONE',
    'BRD:BRD-A81541225-001-06-8': 'PRISM_OLIGOMYCIN_A',
    'BRD:BRD-K86301799-001-34-8': 'PRISM_DIPYRIDAMOLE',
    'BRD:BRD-K11215326-001-03-7': 'PRISM_TAZEMETOSTAT',
    'BRD:BRD-K79254416-001-22-6': 'PRISM_DECITABINE',
    'BRD:BRD-K03406345-001-27-8': 'PRISM_AZACITIDINE',
}
prism_rows = {}
with open(os.path.join(D, "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv"), 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    p_header = next(reader)
    cell_ids = p_header[1:]
    for row in reader:
        if row[0] in prism_ids:
            vals = [float(x) if x not in ('', 'NA', 'NaN', 'nan') else np.nan for x in row[1:]]
            prism_rows[prism_ids[row[0]]] = vals
prism_df = pd.DataFrame(prism_rows, index=cell_ids).reset_index().rename(columns={'index': 'ModelID'})
print(f"[PRISM 24Q2] extracted shape: {prism_df.shape}")
for c in prism_df.columns[1:]:
    s = prism_df[c].dropna()
    print(f"  {c:24s}: n={len(s):3d}, min={s.min():6.2f}, med={s.median():6.2f}, max={s.max():6.2f}")

# Merge everything anchored on CRISPR (plus outer check)
panel = model.merge(crispr, on='ModelID', how='inner')
print(f"\n[Merged Model + CRISPR] shape: {panel.shape}")
panel = panel.merge(expr, on='ModelID', how='left')
panel = panel.merge(met_sub, on='ModelID', how='left')
panel = panel.merge(prism_df, on='ModelID', how='left')
print(f"[Full Compact Panel] shape: {panel.shape}")
print(f"  With EXPR: {panel['EXPR_DHODH'].notna().sum()}")
print(f"  With CCLE MET: {panel['MET_succinate/methylmalonate'].notna().sum()}")
print(f"  With PRISM BREQUINAR: {panel['PRISM_BREQUINAR'].notna().sum()}")
print(f"  With PRISM BAY-2402234: {panel['PRISM_BAY2402234'].notna().sum()}")

out_csv = os.path.join(D, "depmap_target_panel.csv")
panel.to_csv(out_csv, index=False)
print(f"Saved compact panel: {out_csv} ({os.path.getsize(out_csv)/1e6:.2f} MB)")
