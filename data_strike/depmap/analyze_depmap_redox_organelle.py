import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

warnings.filterwarnings('ignore')

D = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"
df = pd.read_csv(os.path.join(D, "depmap_target_panel.csv"))

print("=" * 80)
print("DATA STRIKE #3: DEPMAP 24Q4 + CCLE METABOLOMICS + PRISM 24Q2 EMPIRICAL AUDIT")
print("=" * 80)
print(f"Total DepMap 24Q4 CRISPR cell lines: n = {len(df)}")
print(f"With mRNA expression (24Q4 TPM log2p1): n = {df['EXPR_DHODH'].notna().sum()}")
print(f"With CCLE Metabolomics (Li et al. 2019): n = {df['MET_succinate/methylmalonate'].notna().sum()}")
print(f"With PRISM 24Q2 BAY-2402234 (DHODHi):   n = {df['PRISM_BAY2402234'].notna().sum()}")
print(f"With PRISM 24Q2 Brequinar (DHODHi):     n = {df['PRISM_BREQUINAR'].notna().sum()}")

# Define Hematologic vs Solid
HEME_LINEAGES = {'Myeloid', 'Lymphoid'}
df['BroadGroup'] = np.where(df['OncotreeLineage'].isin(HEME_LINEAGES), 'Hematologic', 'Solid')
print("\nBroadGroup counts:")
print(df['BroadGroup'].value_counts())
print("\nMyeloid / AML subtypes:")
print(df[df['OncotreeLineage'] == 'Myeloid']['OncotreePrimaryDisease'].value_counts().head(8))

# Derived CCLE metabolite log10-ratios (CCLE values are log10-transformed peak areas)
df['MET_log10_Succ_Fum'] = df['MET_succinate/methylmalonate'] - df['MET_fumarate/maleate/alpha-ketoisovalerate']
df['MET_log10_Succ_aKG'] = df['MET_succinate/methylmalonate'] - df['MET_alpha-ketoglutarate']
df['MET_log10_Fum_aKG']  = df['MET_fumarate/maleate/alpha-ketoisovalerate'] - df['MET_alpha-ketoglutarate']
df['MET_log10_Kyn_Trp']  = df['MET_kynurenine'] - df['MET_tryptophan']
df['MET_log10_2HG_aKG']  = df['MET_2-hydroxyglutarate'] - df['MET_alpha-ketoglutarate']

# Check missingness in key CRISPR genes
PROMPT_AXES = {
    'Pyrimidine_ETC_RQ': [
        'DHODH', 'CAD', 'UMPS', 'UCK2', 'SDHA', 'SDHB', 'SDHC', 'SDHD',
        'KYNU', 'KMO', 'HAAO', 'COQ2', 'COQ8A', 'COQ8B', 'IDO1', 'TDO2',
        'CYC1', 'UQCRC1', 'UQCRC2', 'COX4I1', 'NDUFS1', 'FH', 'GOT1', 'GOT2',
        'SLC1A3', 'SLC29A1'
    ],
    'ThreeGate_Organelle': [
        'RHOT1', 'RHOT2', 'TLN2', 'TLN1', 'TNFAIP2', 'KIF5B', 'MYO19', 'MYO10',
        'IMMT', 'DNM1L', 'OMA1', 'OPA1', 'MFN1', 'MFN2', 'FAM3C', 'GJA1'
    ],
    'Chromatin_Bioelectric': [
        'EZH2', 'SUZ12', 'EED', 'RING1', 'RNF2', 'KDM6A', 'KDM6B', 'TET2',
        'YAP1', 'WWTR1', 'PTK2', 'NOTCH1', 'SLC12A2'
    ]
}
ALL_PROMPT_GENES = sum(PROMPT_AXES.values(), [])

missing_crispr = {g: int(df[f'CRISPR_{g}'].isna().sum()) for g in ALL_PROMPT_GENES if df[f'CRISPR_{g}'].isna().sum() > 0}
print("\nMissing values in CRISPR target panel:", missing_crispr if missing_crispr else "NONE (0 missing across 1,178 lines!)")

# Helper: BH FDR
def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out

def pairwise_audit(target_col, feature_cols, data=df):
    rows = []
    for fc in feature_cols:
        if fc == target_col or fc not in data.columns:
            continue
        sub = data[[target_col, fc]].dropna()
        n = len(sub)
        if n < 10:
            continue
        x = sub[fc].values
        y = sub[target_col].values
        r, pr = stats.pearsonr(x, y)
        rho, prho = stats.spearmanr(x, y)
        rows.append({'feature': fc, 'n': n, 'pearson_r': r, 'pearson_p': pr, 'spearman_rho': rho, 'spearman_p': prho})
    res = pd.DataFrame(rows)
    res['pearson_q'] = bh_fdr(res['pearson_p'].values)
    res['spearman_q'] = bh_fdr(res['spearman_p'].values)
    return res.sort_values('pearson_r', ascending=False)

# =====================================================================
# 1. PHARMACOLOGICAL-GENETIC CONCORDANCE
# =====================================================================
print("\n" + "=" * 80)
print("1. GENETIC-PHARMACOLOGICAL CONCORDANCE (CRISPR DHODH vs PRISM 24Q2 DHODHi)")
print("=" * 80)
for dcol in ['PRISM_BAY2402234', 'PRISM_BREQUINAR', 'PRISM_TERIFLUNOMIDE_1', 'PRISM_LEFLUNOMIDE', 'PRISM_ATOVAQUONE']:
    sub = df[['CRISPR_DHODH', dcol]].dropna()
    r, p = stats.pearsonr(sub['CRISPR_DHODH'], sub[dcol])
    rho, pr = stats.spearmanr(sub['CRISPR_DHODH'], sub[dcol])
    print(f"  CRISPR_DHODH vs {dcol:22s}: n={len(sub):4d} | r={r:+.4f} (p={p:.2e}) | rho={rho:+.4f} (p={pr:.2e})")

sub_drugs = df[['PRISM_BAY2402234', 'PRISM_BREQUINAR']].dropna()
r_bb, p_bb = stats.pearsonr(sub_drugs['PRISM_BAY2402234'], sub_drugs['PRISM_BREQUINAR'])
rho_bb, pr_bb = stats.spearmanr(sub_drugs['PRISM_BAY2402234'], sub_drugs['PRISM_BREQUINAR'])
print(f"  PRISM_BAY2402234 vs PRISM_BREQUINAR  : n={len(sub_drugs):4d} | r={r_bb:+.4f} (p={p_bb:.2e}) | rho={rho_bb:+.4f} (p={pr_bb:.2e})")

# =====================================================================
# 2. CRISPR CO-DEPENDENCY AUDIT FOR DHODH & PRISM DHODHi
# =====================================================================
print("\n" + "=" * 80)
print("2. CRISPR CO-DEPENDENCIES WITH DHODH (n=1,178, FDR across all 54 prompt genes)")
print("=" * 80)
crispr_cols = [f'CRISPR_{g}' for g in ALL_PROMPT_GENES]
axis_lookup = {f'CRISPR_{g}': ax for ax, gs in PROMPT_AXES.items() for g in gs}
res_dhodh_crispr = pairwise_audit('CRISPR_DHODH', crispr_cols)
res_dhodh_crispr['axis'] = res_dhodh_crispr['feature'].map(axis_lookup)
print(res_dhodh_crispr.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# Also check solid-only vs hematologic-only to audit lineage confounding!
print("\n--- Lineage-stratified CRISPR_DHODH correlations (Solid n=1052 vs Heme n=126) ---")
df_solid = df[df['BroadGroup'] == 'Solid']
df_heme  = df[df['BroadGroup'] == 'Hematologic']
key_genes_check = ['CAD', 'UMPS', 'UCK2', 'UQCRC1', 'UQCRC2', 'CYC1', 'COX4I1', 'NDUFS1', 'COQ2',
                   'SDHA', 'SDHB', 'SDHC', 'SDHD', 'KYNU', 'IDO1', 'TDO2', 'SLC29A1',
                   'IMMT', 'OPA1', 'OMA1', 'DNM1L', 'MFN1', 'MFN2', 'RHOT1', 'RHOT2', 'TLN1', 'TLN2', 'TNFAIP2', 'MYO10', 'FAM3C']
print(f"{'Gene':10s} | {'All r':>8s} {'All q':>9s} | {'Solid r':>8s} {'Solid p':>9s} | {'Heme r':>8s} {'Heme p':>9s}")
for g in key_genes_check:
    c = f'CRISPR_{g}'
    r_all, p_all = stats.pearsonr(df['CRISPR_DHODH'], df[c])
    q_all = res_dhodh_crispr.loc[res_dhodh_crispr['feature'] == c, 'pearson_q'].values[0]
    r_s, p_s = stats.pearsonr(df_solid['CRISPR_DHODH'], df_solid[c])
    r_h, p_h = stats.pearsonr(df_heme['CRISPR_DHODH'], df_heme[c])
    print(f"{g:10s} | {r_all:+8.4f} {q_all:9.2e} | {r_s:+8.4f} {p_s:9.2e} | {r_h:+8.4f} {p_h:9.2e}")

print("\n" + "=" * 80)
print("3. mRNA EXPRESSION PREDICTORS OF DHODH CRISPR, BAY-2402234, AND BREQUINAR")
print("=" * 80)
expr_cols = [f'EXPR_{g}' for g in ALL_PROMPT_GENES]
for target in ['CRISPR_DHODH', 'PRISM_BAY2402234', 'PRISM_BREQUINAR']:
    res_e = pairwise_audit(target, expr_cols)
    print(f"\nTop 10 positive & Top 10 negative EXPR correlates of {target}:")
    top_e = pd.concat([res_e.head(10), res_e.tail(10)]).drop_duplicates()
    print(top_e.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # Always print KYNU, IDO1, TDO2, SLC29A1, UCK2, SDHB, IMMT, OPA1, RHOT1, TLN2, FAM3C explicitly
    focus = [f'EXPR_{g}' for g in ['KYNU', 'KMO', 'HAAO', 'IDO1', 'TDO2', 'SLC29A1', 'UCK2', 'DHODH', 'SDHB', 'IMMT', 'OPA1', 'RHOT1', 'TLN2', 'TNFAIP2', 'FAM3C']]
    print(f"  [Focus EXPR -> {target}]:")
    print(res_e[res_e['feature'].isin(focus)].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

print("\n" + "=" * 80)
print("4. CRISPR CO-DEPENDENCIES WITH PRISM BAY-2402234 (n=716) & BREQUINAR (n=466)")
print("=" * 80)
for target in ['PRISM_BAY2402234', 'PRISM_BREQUINAR']:
    res_c = pairwise_audit(target, crispr_cols)
    print(f"\nTop 12 positive & bottom 6 CRISPR correlates of {target}:")
    print(pd.concat([res_c.head(12), res_c.tail(6)]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# =====================================================================
# 5. SQUARED-EUCLIDEAN RBF KERNEL RIDGE vs LINEAR RIDGE (10-FOLD NESTED CV)
#    STRICTLY EUCLIDEAN L2 DISTANCES — ZERO COSINE SIMILARITY!
# =====================================================================
print("\n" + "=" * 80)
print("5. SQUARED-EUCLIDEAN RBF KRR vs LINEAR RIDGE (10-FOLD NESTED CV, ZERO COSINE)")
print("=" * 80)

def rbf_kernel_euclidean(X1, X2, gamma):
    """Exact squared-Euclidean RBF kernel: exp(-gamma * ||x_i - x_j||_2^2). Zero cosine!"""
    sq_dists = cdist(X1, X2, metric='sqeuclidean')
    return np.exp(-gamma * sq_dists)

def nested_cv_eval(X_df, y_s, seed=42, n_splits=10):
    mask = X_df.notna().all(axis=1) & y_s.notna()
    X = X_df[mask].values.astype(float)
    y = y_s[mask].values.astype(float)
    n, p = X.shape
    kf_outer = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_dummy = np.zeros(n)
    oof_lin   = np.zeros(n)
    oof_rbf   = np.zeros(n)
    fold_rmse_lin, fold_rmse_rbf, fold_rmse_dum = [], [], []

    alphas_lin = [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]
    alphas_rbf = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
    gamma_mults = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]  # relative to 1/median_sq_dist

    for tr_idx, te_idx in kf_outer.split(X):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Dummy mean
        pred_dum = np.full_like(y_te, y_tr.mean())
        oof_dummy[te_idx] = pred_dum
        fold_rmse_dum.append(np.sqrt(np.mean((y_te - pred_dum) ** 2)))

        # Inner 5-fold CV for Linear Ridge
        kf_in = KFold(n_splits=5, shuffle=True, random_state=seed)
        best_a_lin, best_mse_lin = None, np.inf
        for a in alphas_lin:
            mses = []
            for itr, iva in kf_in.split(X_tr_s):
                m = Ridge(alpha=a).fit(X_tr_s[itr], y_tr[itr])
                mses.append(np.mean((y_tr[iva] - m.predict(X_tr_s[iva])) ** 2))
            if np.mean(mses) < best_mse_lin:
                best_mse_lin, best_a_lin = np.mean(mses), a
        pred_lin = Ridge(alpha=best_a_lin).fit(X_tr_s, y_tr).predict(X_te_s)
        oof_lin[te_idx] = pred_lin
        fold_rmse_lin.append(np.sqrt(np.mean((y_te - pred_lin) ** 2)))

        # Inner exact Leave-One-Out CV for Squared-Euclidean RBF KRR via eigendecomposition
        # K(x, y) = exp(-gamma * ||x - y||_2^2); strictly Euclidean L2, zero cosine!
        sq_tr = cdist(X_tr_s, X_tr_s, metric='sqeuclidean')
        med_sq = np.median(sq_tr[np.triu_indices_from(sq_tr, k=1)])
        base_gamma = 1.0 / max(med_sq, 1e-6)
        y_mean = y_tr.mean()
        y_c = y_tr - y_mean
        best_pair, best_loo_mse = None, np.inf
        for gm in gamma_mults:
            g = base_gamma * gm
            K_tr = np.exp(-g * sq_tr)
            eigvals, V = np.linalg.eigh(K_tr)
            eigvals = np.maximum(eigvals, 0.0)
            Vt_y = V.T @ y_c
            V2 = V ** 2
            for a in alphas_rbf:
                inv_d = 1.0 / (eigvals + a)
                c_vec = V @ (inv_d * Vt_y)
                diag_inv = V2 @ inv_d
                loo_err = c_vec / diag_inv
                loo_mse = float(np.mean(loo_err ** 2))
                if loo_mse < best_loo_mse:
                    best_loo_mse, best_pair = loo_mse, (g, a)
        g_opt, a_opt = best_pair
        K_tr = rbf_kernel_euclidean(X_tr_s, X_tr_s, g_opt)
        K_te = rbf_kernel_euclidean(X_te_s, X_tr_s, g_opt)
        dual = np.linalg.solve(K_tr + a_opt * np.eye(len(y_tr)), y_c)
        pred_rbf = K_te @ dual + y_mean
        oof_rbf[te_idx] = pred_rbf
        fold_rmse_rbf.append(np.sqrt(np.mean((y_te - pred_rbf) ** 2)))

    y_norm = np.linalg.norm(y - y.mean())
    def metrics(pred):
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        rel_l2 = float(np.linalg.norm(y - pred) / np.linalg.norm(y))
        r2 = float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
        r, _ = stats.pearsonr(y, pred)
        return rmse, rel_l2, r2, float(r)

    d_rmse, d_rel, d_r2, _ = metrics(oof_dummy)
    l_rmse, l_rel, l_r2, l_r = metrics(oof_lin)
    k_rmse, k_rel, k_r2, k_r = metrics(oof_rbf)
    w_stat, w_p = stats.wilcoxon(fold_rmse_lin, fold_rmse_rbf)
    return {
        'n': n, 'p': p,
        'dummy_rmse': d_rmse,
        'lin_rmse': l_rmse, 'lin_rel_l2': l_rel, 'lin_r2': l_r2, 'lin_r': l_r,
        'rbf_rmse': k_rmse, 'rbf_rel_l2': k_rel, 'rbf_r2': k_r2, 'rbf_r': k_r,
        'wilcoxon_p_lin_vs_rbf': float(w_p),
        'fold_rmse_lin': fold_rmse_lin, 'fold_rmse_rbf': fold_rmse_rbf,
    }

BLOCKS = {
    'ETC_CII_CoQ (CRISPR)': [f'CRISPR_{g}' for g in ['SDHA','SDHB','SDHC','SDHD','UQCRC1','UQCRC2','CYC1','COX4I1','NDUFS1','COQ2','COQ8A','COQ8B','FH','GOT1','GOT2']],
    'RQ_Kyn_Salvage (CRISPR)': [f'CRISPR_{g}' for g in ['KYNU','KMO','HAAO','IDO1','TDO2','SLC29A1','UCK2','SLC1A3']],
    'RQ_Kyn_Salvage (EXPR)': [f'EXPR_{g}' for g in ['KYNU','KMO','HAAO','IDO1','TDO2','SLC29A1','UCK2','SLC1A3']],
    'ThreeGate_Organelle (CRISPR)': [f'CRISPR_{g}' for g in ['IMMT','OPA1','OMA1','DNM1L','MFN1','MFN2','RHOT1','RHOT2','TLN1','TLN2','TNFAIP2','KIF5B','MYO19','MYO10','FAM3C']],
    'Cristae_Only (IMMT/OPA1/OMA1/DRP1/MFN)': [f'CRISPR_{g}' for g in ['IMMT','OPA1','OMA1','DNM1L','MFN1','MFN2']],
    'TNT_Trafficking_Only (RHOT/TLN/M-Sec/MYO/FAM3C)': [f'CRISPR_{g}' for g in ['RHOT1','RHOT2','TLN1','TLN2','TNFAIP2','KIF5B','MYO19','MYO10','FAM3C']],
    'Combined_CRISPR (ETC+RQ+ThreeGate)': [f'CRISPR_{g}' for g in ['SDHA','SDHB','SDHC','SDHD','UQCRC1','UQCRC2','CYC1','COX4I1','NDUFS1','COQ2','COQ8A','COQ8B','FH','GOT1','GOT2','KYNU','IDO1','TDO2','SLC29A1','UCK2','IMMT','OPA1','OMA1','DNM1L','MFN1','MFN2','RHOT1','RHOT2','TLN1','TLN2','TNFAIP2','KIF5B','MYO19','MYO10','FAM3C']],
    'Combined_CRISPR+EXPR_Salvage': [f'CRISPR_{g}' for g in ['SDHA','SDHB','UQCRC1','UQCRC2','CYC1','COX4I1','NDUFS1','COQ2','IMMT','OPA1','OMA1','DNM1L','RHOT1','TLN2','FAM3C','CAD','UMPS']] + [f'EXPR_{g}' for g in ['DHODH','SLC29A1','UCK2','KYNU','IDO1','TDO2','SDHB']],
}

cv_summary = []
for target in ['CRISPR_DHODH', 'PRISM_BAY2402234', 'PRISM_BREQUINAR']:
    print(f"\n--- Target: {target} ---")
    print(f"{'Feature Block':48s} | {'n':>4s} {'p':>2s} | {'DumRMSE':>7s} | {'LinRMSE':>7s} {'LinR2':>6s} | {'RBFRMSE':>7s} {'RBFR2':>6s} {'RBFrelL2':>8s} | {'p(LvsR)':>8s}")
    for bname, cols in BLOCKS.items():
        m = nested_cv_eval(df[cols], df[target])
        cv_summary.append({'target': target, 'block': bname, **{k: v for k, v in m.items() if not k.startswith('fold_')}})
        print(f"{bname:48s} | {m['n']:4d} {m['p']:2d} | {m['dummy_rmse']:7.4f} | {m['lin_rmse']:7.4f} {m['lin_r2']:+6.3f} | {m['rbf_rmse']:7.4f} {m['rbf_r2']:+6.3f} {m['rbf_rel_l2']:8.4f} | {m['wilcoxon_p_lin_vs_rbf']:8.4f}")

# =====================================================================
# 6. CCLE METABOLOMICS AUDIT (SUCCINATE/FUMARATE, KYNURENINE, URIDINE)
# =====================================================================
print("\n" + "=" * 80)
print("6. CCLE METABOLOMICS AUDIT (n=649 CRISPR-matched cell lines)")
print("=" * 80)
met_features = [
    'MET_succinate/methylmalonate', 'MET_fumarate/maleate/alpha-ketoisovalerate',
    'MET_log10_Succ_Fum', 'MET_log10_Succ_aKG', 'MET_log10_Fum_aKG',
    'MET_alpha-ketoglutarate', 'MET_2-hydroxyglutarate', 'MET_log10_2HG_aKG',
    'MET_kynurenine', 'MET_tryptophan', 'MET_log10_Kyn_Trp', 'MET_anthranilic acid',
    'MET_uridine', 'MET_UMP', 'MET_CMP', 'MET_cytidine', 'MET_aspartate', 'MET_glutamine', 'MET_NAD', 'MET_lactate'
]

# Test key metabolite ratios against Redox, Complex II, and Chromatin/TET/JmjC dependencies
met_targets = [
    'CRISPR_DHODH', 'PRISM_BAY2402234', 'PRISM_BREQUINAR',
    'CRISPR_SDHA', 'CRISPR_SDHB', 'CRISPR_FH', 'CRISPR_UQCRC1', 'CRISPR_IMMT',
    'CRISPR_EZH2', 'CRISPR_SUZ12', 'CRISPR_EED', 'CRISPR_KDM6A', 'CRISPR_KDM6B',
    'CRISPR_TET2', 'CRISPR_TET1', 'CRISPR_TET3', 'PRISM_TAZEMETOSTAT',
    'EXPR_KYNU', 'EXPR_IDO1', 'EXPR_TDO2', 'EXPR_SLC29A1'
]

met_rows = []
for mf in ['MET_log10_Succ_Fum', 'MET_log10_Succ_aKG', 'MET_succinate/methylmalonate',
           'MET_fumarate/maleate/alpha-ketoisovalerate', 'MET_log10_Kyn_Trp', 'MET_kynurenine', 'MET_uridine', 'MET_UMP', 'MET_aspartate']:
    for mt in met_targets:
        sub = df[[mf, mt]].dropna()
        if len(sub) < 30:
            continue
        r, pr = stats.pearsonr(sub[mf], sub[mt])
        rho, prho = stats.spearmanr(sub[mf], sub[mt])
        met_rows.append({'metabolite': mf, 'target': mt, 'n': len(sub), 'r': r, 'p': pr, 'rho': rho, 'rho_p': prho})
met_df = pd.DataFrame(met_rows)
met_df['q'] = bh_fdr(met_df['p'].values)
met_df['rho_q'] = bh_fdr(met_df['rho_p'].values)

print("\nSignificant CCLE Metabolite <-> Functional/Chromatin hits (FDR q < 0.10):")
sig_met = met_df[(met_df['q'] < 0.10) | (met_df['rho_q'] < 0.10)].sort_values('p')
print(sig_met.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

print("\nExplicit Succinate/Fumarate & Succinate/aKG audit against DHODH, SDHB, EZH2, KDM6A/B, TET2:")
focus_met = met_df[
    (met_df['metabolite'].isin(['MET_log10_Succ_Fum', 'MET_log10_Succ_aKG', 'MET_uridine', 'MET_log10_Kyn_Trp'])) &
    (met_df['target'].isin(['CRISPR_DHODH', 'PRISM_BAY2402234', 'PRISM_BREQUINAR', 'CRISPR_SDHA', 'CRISPR_SDHB', 'CRISPR_FH', 'CRISPR_EZH2', 'CRISPR_SUZ12', 'CRISPR_KDM6A', 'CRISPR_KDM6B', 'CRISPR_TET2', 'EXPR_KYNU', 'EXPR_IDO1', 'EXPR_TDO2']))
].sort_values(['metabolite', 'p'])
print(focus_met.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# Also check solid-only vs all for the top metabolomic hits (lineage confounding audit!)
print("\nLineage-confounding check for top metabolomic pairs (Solid-only vs All):")
for _, row in sig_met.head(15).iterrows():
    mf, mt = row['metabolite'], row['target']
    sub_s = df_solid[[mf, mt]].dropna()
    rs, ps = stats.pearsonr(sub_s[mf], sub_s[mt])
    rhos, prhos = stats.spearmanr(sub_s[mf], sub_s[mt])
    print(f"  {mf:42s} vs {mt:18s} | All r={row['r']:+.3f} (q={row['q']:.2e}) | Solid(n={len(sub_s):3d}) r={rs:+.3f} (p={ps:.2e}), rho={rhos:+.3f}")

# =====================================================================
# 7. LINEAGE STRATIFICATION: HEMATOLOGIC (AML/MYELOID & LYMPHOID) vs SOLID
# =====================================================================
print("\n" + "=" * 80)
print("7. LINEAGE STRATIFICATION: HEMATOLOGIC (MYELOID/LYMPHOID) vs SOLID TUMORS")
print("=" * 80)

def cliffs_delta(x, y):
    # Exact rank-biserial / Cliff's delta via Mann-Whitney U
    u, p = stats.mannwhitneyu(x, y, alternative='two-sided')
    delta = 2.0 * u / (len(x) * len(y)) - 1.0
    return u, p, delta

strat_vars = [
    'CRISPR_DHODH', 'PRISM_BAY2402234', 'PRISM_BREQUINAR',
    'CRISPR_CAD', 'CRISPR_UMPS', 'CRISPR_UCK2', 'CRISPR_SDHB', 'CRISPR_UQCRC1',
    'CRISPR_IMMT', 'CRISPR_OPA1', 'CRISPR_KYNU', 'CRISPR_RHOT1', 'CRISPR_TLN2', 'CRISPR_FAM3C',
    'EXPR_DHODH', 'EXPR_SLC29A1', 'EXPR_UCK2', 'EXPR_KYNU', 'EXPR_IDO1', 'EXPR_TDO2',
    'MET_uridine', 'MET_UMP', 'MET_log10_Succ_Fum', 'MET_kynurenine'
]
print(f"{'Feature':22s} | {'Heme med (n)':>15s} | {'Solid med (n)':>15s} | {'Myeloid med (n)':>16s} | {'MW p (H vs S)':>11s} | {'Cliff d':>8s}")
for v in strat_vars:
    h = df[df['BroadGroup'] == 'Hematologic'][v].dropna()
    s = df[df['BroadGroup'] == 'Solid'][v].dropna()
    m = df[df['OncotreeLineage'] == 'Myeloid'][v].dropna()
    if len(h) < 5 or len(s) < 5:
        continue
    _, p, d = cliffs_delta(h.values, s.values)
    print(f"{v:22s} | {h.median():+7.3f} ({len(h):3d})  | {s.median():+7.3f} ({len(s):4d}) | {m.median():+7.3f} ({len(m):3d})   | {p:11.2e} | {d:+8.3f}")

# Top lineages ranked by median CRISPR_DHODH & PRISM_BAY2402234
print("\nLineage breakdown (lineages with n >= 15 in CRISPR):")
lin_stats = []
for lin, grp in df.groupby('OncotreeLineage'):
    if len(grp) < 15:
        continue
    lin_stats.append({
        'Lineage': lin,
        'n_CRISPR': len(grp),
        'med_DHODH': grp['CRISPR_DHODH'].median(),
        'iqr_DHODH': grp['CRISPR_DHODH'].quantile(0.75) - grp['CRISPR_DHODH'].quantile(0.25),
        'n_BAY': int(grp['PRISM_BAY2402234'].notna().sum()),
        'med_BAY': grp['PRISM_BAY2402234'].median(),
        'n_BREQ': int(grp['PRISM_BREQUINAR'].notna().sum()),
        'med_BREQ': grp['PRISM_BREQUINAR'].median(),
        'med_EXPR_SLC29A1': grp['EXPR_SLC29A1'].median(),
        'med_EXPR_UCK2': grp['EXPR_UCK2'].median(),
        'med_EXPR_KYNU': grp['EXPR_KYNU'].median(),
    })
lin_df = pd.DataFrame(lin_stats).sort_values('med_DHODH')
print(lin_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Check GrowthPattern confounder (Adherent vs Suspension) within Solid and overall
print("\nGrowthPattern check (CRISPR_DHODH & PRISM_BAY2402234):")
for gp, grp in df.groupby('GrowthPattern'):
    print(f"  {str(gp):14s}: n={len(grp):4d} | Heme={int((grp['BroadGroup']=='Hematologic').sum()):3d} | med CRISPR_DHODH={grp['CRISPR_DHODH'].median():+.3f} | med BAY={grp['PRISM_BAY2402234'].median():+.3f}")

# Save structured JSON summary for figure script & reporting
out_summary = {
    'crispr_dhodh_top': res_dhodh_crispr.to_dict(orient='records'),
    'cv_summary': cv_summary,
    'lineage_table': lin_df.to_dict(orient='records'),
    'met_audit': met_df.to_dict(orient='records'),
}
with open(os.path.join(D, 'audit_results_summary.json'), 'w') as f:
    json.dump(out_summary, f, indent=2)
print("\nSaved audit_results_summary.json successfully.")
