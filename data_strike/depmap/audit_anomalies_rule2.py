import os
import numpy as np
import pandas as pd
from scipy import stats

D = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"
df = pd.read_csv(os.path.join(D, "depmap_target_panel.csv"))
HEME = {'Myeloid', 'Lymphoid'}
df['BroadGroup'] = np.where(df['OncotreeLineage'].isin(HEME), 'Hematologic', 'Solid')
df['MET_log10_Succ_Fum'] = df['MET_succinate/methylmalonate'] - df['MET_fumarate/maleate/alpha-ketoisovalerate']
df['MET_log10_Succ_aKG'] = df['MET_succinate/methylmalonate'] - df['MET_alpha-ketoglutarate']
df['MET_log10_Kyn_Trp']  = df['MET_kynurenine'] - df['MET_tryptophan']

solid = df[df['BroadGroup'] == 'Solid']
heme  = df[df['BroadGroup'] == 'Hematologic']
adh_solid = solid[solid['GrowthPattern'] == 'Adherent']

print("=" * 80)
print("RULE 2 AUDIT A: ESSENTIALITY & VARIANCE OF CRISTAE / TNT / ETC / RQ GENES")
print("=" * 80)
check_genes = [
    'DHODH', 'CAD', 'UMPS', 'SDHA', 'SDHB', 'SDHC', 'SDHD', 'FH',
    'UQCRC1', 'UQCRC2', 'CYC1', 'COX4I1', 'NDUFS1', 'COQ2',
    'KYNU', 'IDO1', 'TDO2', 'SLC29A1', 'UCK2',
    'IMMT', 'OPA1', 'OMA1', 'DNM1L', 'MFN1', 'MFN2',
    'RHOT1', 'RHOT2', 'TLN1', 'TLN2', 'TNFAIP2', 'KIF5B', 'MYO10', 'FAM3C',
    'EZH2', 'EED', 'SUZ12', 'KDM6A', 'TET2', 'YAP1', 'WWTR1', 'PTK2'
]
print(f"{'Gene':9s} | {'Mean':>7s} {'SD':>6s} {'Min':>7s} {'Max':>7s} | {'r(DHODH)':>8s} {'r(SDHB)':>8s} {'r(UQCRC1)':>9s} {'r(NDUFS1)':>9s}")
for g in check_genes:
    s = df[f'CRISPR_{g}']
    r_d = stats.pearsonr(s, df['CRISPR_DHODH'])[0]
    r_s = stats.pearsonr(s, df['CRISPR_SDHB'])[0]
    r_u = stats.pearsonr(s, df['CRISPR_UQCRC1'])[0]
    r_n = stats.pearsonr(s, df['CRISPR_NDUFS1'])[0]
    print(f"{g:9s} | {s.mean():+7.3f} {s.std():6.3f} {s.min():+7.3f} {s.max():+7.3f} | {r_d:+8.3f} {r_s:+8.3f} {r_u:+9.3f} {r_n:+9.3f}")

print("\n" + "=" * 80)
print("RULE 2 AUDIT B: LINEAGE & GROWTH-PATTERN CONFOUNDING FOR PRC2, YAP/TLN1, SLC29A1")
print("=" * 80)
pairs = [
    ('CRISPR_DHODH', 'CRISPR_EZH2'),
    ('CRISPR_DHODH', 'CRISPR_EED'),
    ('CRISPR_DHODH', 'CRISPR_SUZ12'),
    ('CRISPR_DHODH', 'CRISPR_TLN1'),
    ('CRISPR_DHODH', 'CRISPR_PTK2'),
    ('CRISPR_DHODH', 'CRISPR_WWTR1'),
    ('CRISPR_DHODH', 'CRISPR_YAP1'),
    ('CRISPR_DHODH', 'EXPR_SLC29A1'),
    ('CRISPR_DHODH', 'EXPR_UCK2'),
    ('CRISPR_DHODH', 'EXPR_WWTR1'),
    ('CRISPR_DHODH', 'EXPR_GJA1'),
    ('CRISPR_DHODH', 'EXPR_TLN2'),
    ('CRISPR_DHODH', 'EXPR_TNFAIP2'),
    ('CRISPR_DHODH', 'EXPR_FAM3C'),
    ('CRISPR_DHODH', 'EXPR_KYNU'),
    ('PRISM_BAY2402234', 'EXPR_SLC29A1'),
    ('PRISM_BAY2402234', 'EXPR_UCK2'),
    ('PRISM_BAY2402234', 'EXPR_KYNU'),
    ('PRISM_BAY2402234', 'EXPR_IDO1'),
    ('PRISM_BAY2402234', 'CRISPR_DHODH'),
    ('PRISM_BREQUINAR',  'CRISPR_DHODH'),
    ('PRISM_BREQUINAR',  'EXPR_SLC29A1'),
]
print(f"{'Y':17s} vs {'X':15s} | {'All r (p)':>20s} | {'Solid r (p)':>20s} | {'AdhSolid r (p)':>20s} | {'Heme r (p)':>20s}")
for yc, xc in pairs:
    out = []
    for sub_df in [df, solid, adh_solid, heme]:
        sub = sub_df[[yc, xc]].dropna()
        if len(sub) < 10:
            out.append(f"n={len(sub):<3d} (skip)        ")
        else:
            r, p = stats.pearsonr(sub[yc], sub[xc])
            out.append(f"{r:+.3f} ({p:.1e}) n={len(sub):<4d}"[:20])
    print(f"{yc:17s} vs {xc:15s} | {out[0]:20s} | {out[1]:20s} | {out[2]:20s} | {out[3]:20s}")

print("\n" + "=" * 80)
print("RULE 2 AUDIT C: PRISM 24Q2 COMPOSITION (WHY HEME/SOLID DIFFERS FROM CRISPR!)")
print("=" * 80)
for dcol in ['PRISM_BAY2402234', 'PRISM_BREQUINAR']:
    sub = df[df[dcol].notna()]
    print(f"{dcol}: total={len(sub)}, BroadGroup={sub['BroadGroup'].value_counts().to_dict()}, GrowthPattern={sub['GrowthPattern'].value_counts(dropna=False).to_dict()}")
    for bg, g in sub.groupby('BroadGroup'):
        print(f"  {bg:12s}: n={len(g):3d}, med={g[dcol].median():+.3f}, mean={g[dcol].mean():+.3f}, IQR={g[dcol].quantile(0.75)-g[dcol].quantile(0.25):.3f}")
    # Also check Myeloid specifically!
    mye = sub[sub['OncotreeLineage'] == 'Myeloid']
    lym = sub[sub['OncotreeLineage'] == 'Lymphoid']
    print(f"  Myeloid     : n={len(mye):3d}, med={mye[dcol].median() if len(mye) else np.nan:+.3f}")
    print(f"  Lymphoid    : n={len(lym):3d}, med={lym[dcol].median() if len(lym) else np.nan:+.3f}")

# Check PRISM cell lines NOT in CRISPR (remember BAY-2402234 has 892 total vs 716 in CRISPR!)
print("\nCheck full PRISM 24Q2 cell-line overlap with Model.csv (all 892 BAY-2402234 lines):")
model = pd.read_csv(os.path.join(D, "Model.csv"))
import csv
with open(os.path.join(D, "Repurposing_Public_24Q2_Extended_Primary_Data_Matrix.csv")) as f:
    rd = csv.reader(f)
    hdr = next(rd)[1:]
    bay_row = breq_row = None
    for row in rd:
        if row[0] == 'BRD:BRD-K22379844-001-04-9':
            bay_row = [float(x) if x not in ('','NA','NaN','nan') else np.nan for x in row[1:]]
        elif row[0] == 'BRD:BRD-K96123349-236-02-8':
            breq_row = [float(x) if x not in ('','NA','NaN','nan') else np.nan for x in row[1:]]
pfull = pd.DataFrame({'ModelID': hdr, 'BAY': bay_row, 'BREQ': breq_row}).merge(model[['ModelID','OncotreeLineage','OncotreePrimaryDisease','GrowthPattern']], on='ModelID', how='left')
pfull['BroadGroup'] = np.where(pfull['OncotreeLineage'].isin(HEME), 'Hematologic', 'Solid')
for col in ['BAY', 'BREQ']:
    s = pfull.dropna(subset=[col])
    print(f"Full PRISM {col} (n={len(s)}): BroadGroup={s['BroadGroup'].value_counts().to_dict()}")
    for bg, g in s.groupby('BroadGroup'):
        print(f"  {bg:12s}: n={len(g):3d}, med={g[col].median():+.3f}, q25={g[col].quantile(0.25):+.3f}, q75={g[col].quantile(0.75):+.3f}")
    h = s[s['BroadGroup']=='Hematologic'][col]
    sol = s[s['BroadGroup']=='Solid'][col]
    if len(h) >= 5:
        u, p = stats.mannwhitneyu(h, sol)
        print(f"  MWU Heme vs Solid: p={p:.3e}, Cliff d={2*u/(len(h)*len(sol))-1:+.3f}")

print("\n" + "=" * 80)
print("RULE 2 AUDIT D: KYNU HIGH-EXPRESSING SUBSET & SDHB-IMPAIRED INTERACTION TEST")
print("=" * 80)
# Test whether KYNU dependency or expression correlates with DHODH even in top quartile of KYNU expression or top quartile of Succinate/Fumarate!
q75_kyn = df['EXPR_KYNU'].quantile(0.75)
sub_hk = df[df['EXPR_KYNU'] >= q75_kyn]
r1, p1 = stats.pearsonr(sub_hk['CRISPR_KYNU'], sub_hk['CRISPR_DHODH'])
print(f"Top-quartile EXPR_KYNU (n={len(sub_hk)}, >={q75_kyn:.2f}): CRISPR_KYNU vs CRISPR_DHODH r={r1:+.4f} (p={p1:.3e})")
sub_sf = df.dropna(subset=['MET_log10_Succ_Fum'])
q75_sf = sub_sf['MET_log10_Succ_Fum'].quantile(0.75)
sub_hsf = sub_sf[sub_sf['MET_log10_Succ_Fum'] >= q75_sf]
r2, p2 = stats.pearsonr(sub_hsf['CRISPR_KYNU'], sub_hsf['CRISPR_DHODH'])
print(f"Top-quartile log10(Succ/Fum) (n={len(sub_hsf)}): CRISPR_KYNU vs CRISPR_DHODH r={r2:+.4f} (p={p2:.3e})")
# Also check KYNU expression vs CCLE kynurenine & anthranilic acid (positive biochemical control!)
sub_kmet = df.dropna(subset=['EXPR_KYNU', 'MET_kynurenine', 'MET_anthranilic acid', 'MET_tryptophan', 'EXPR_IDO1', 'EXPR_TDO2'])
for g in ['EXPR_IDO1', 'EXPR_TDO2', 'EXPR_KYNU', 'EXPR_KMO', 'EXPR_HAAO']:
    rk, pk = stats.pearsonr(sub_kmet[g], sub_kmet['MET_log10_Kyn_Trp'])
    ra, pa = stats.pearsonr(sub_kmet[g], sub_kmet['MET_anthranilic acid'])
    print(f"  {g:10s} -> log10(Kyn/Trp): r={rk:+.4f} (p={pk:.2e}) | anthranilic acid: r={ra:+.4f} (p={pa:.2e})")
