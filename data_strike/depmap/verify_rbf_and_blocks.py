import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# 1. Rule 2 Unit Test: Verify closed-form eigendecomp LOO matches brute-force LOO to < 1e-10
rng = np.random.default_rng(0)
X_t = rng.normal(size=(35, 5))
y_t = rng.normal(size=35)
y_c = y_t - y_t.mean()
gamma, alpha = 0.15, 0.3
K = np.exp(-gamma * cdist(X_t, X_t, metric='sqeuclidean'))
eigvals, V = np.linalg.eigh(K)
inv_d = 1.0 / (np.maximum(eigvals, 0.0) + alpha)
c_vec = V @ (inv_d * (V.T @ y_c))
diag_inv = (V ** 2) @ inv_d
loo_fast = c_vec / diag_inv

loo_brute = np.zeros(len(y_t))
for i in range(len(y_t)):
    idx = [j for j in range(len(y_t)) if j != i]
    K_ii = K[np.ix_(idx, idx)]
    dual = np.linalg.solve(K_ii + alpha * np.eye(len(idx)), y_c[idx])
    pred_i = K[i, idx] @ dual
    loo_brute[i] = y_c[i] - pred_i
max_diff = np.max(np.abs(loo_fast - loo_brute))
assert max_diff < 1e-10, f"LOO mismatch: {max_diff}"
print(f"[UNIT TEST PASS] Closed-form KRR LOO vs brute-force LOO max_abs_diff = {max_diff:.3e}")

# 2. Load compact panel
D = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\depmap"
df = pd.read_csv(os.path.join(D, "depmap_target_panel.csv"))

# 3. Check ALL 87 EXPR & CRISPR genes against PRISM_BAY2402234 & PRISM_BREQUINAR
for target in ['PRISM_BAY2402234', 'PRISM_BREQUINAR']:
    print(f"\n=== Top 8 EXPR correlates (across all 87 extracted genes) for {target} ===")
    rows = []
    for col in [c for c in df.columns if c.startswith('EXPR_')]:
        sub = df[[target, col]].dropna()
        r, p = stats.pearsonr(sub[col], sub[target])
        rho, pr = stats.spearmanr(sub[col], sub[target])
        rows.append((col, len(sub), r, p, rho))
    rows.sort(key=lambda t: abs(t[2]), reverse=True)
    for col, n, r, p, rho in rows[:10]:
        print(f"  {col:16s}: n={n:3d} | r={r:+.4f} (p={p:.2e}) | rho={rho:+.4f}")

# 4. Ablation: TNT_NoTLN1 vs TLN1/Adhesion, and quadratic/nonlinear test on SDHB -> DHODH
def fast_nested_cv(X_df, y_s, seed=42):
    mask = X_df.notna().all(axis=1) & y_s.notna()
    X, y = X_df[mask].values.astype(float), y_s[mask].values.astype(float)
    n, p = X.shape
    kf = KFold(n_splits=10, shuffle=True, random_state=seed)
    oof_lin, oof_rbf = np.zeros(n), np.zeros(n)
    fl, fr = [], []
    for tr, te in kf.split(X):
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        ytr, yte = y[tr], y[te]
        # Linear Ridge
        kfin = KFold(n_splits=5, shuffle=True, random_state=seed)
        best_a, best_m = 10.0, np.inf
        for a in [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]:
            ms = [np.mean((ytr[va] - Ridge(alpha=a).fit(Xtr[itr], ytr[itr]).predict(Xtr[va]))**2) for itr, va in kfin.split(Xtr)]
            if np.mean(ms) < best_m:
                best_m, best_a = np.mean(ms), a
        pl = Ridge(alpha=best_a).fit(Xtr, ytr).predict(Xte)
        oof_lin[te] = pl
        fl.append(np.sqrt(np.mean((yte - pl)**2)))
        # Squared-Euclidean RBF KRR
        sq = cdist(Xtr, Xtr, metric='sqeuclidean')
        bg = 1.0 / max(np.median(sq[np.triu_indices_from(sq, k=1)]), 1e-6)
        ym = ytr.mean(); yc = ytr - ym
        best_pair, best_l = None, np.inf
        for gm in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
            g = bg * gm
            ev, V = np.linalg.eigh(np.exp(-g * sq))
            ev = np.maximum(ev, 0.0); Vty = V.T @ yc; V2 = V**2
            for a in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
                invd = 1.0 / (ev + a)
                mse = float(np.mean(((V @ (invd * Vty)) / (V2 @ invd))**2))
                if mse < best_l:
                    best_l, best_pair = mse, (g, a)
        go, ao = best_pair
        Ktr = np.exp(-go * sq)
        Kte = np.exp(-go * cdist(Xte, Xtr, metric='sqeuclidean'))
        pr = Kte @ np.linalg.solve(Ktr + ao * np.eye(len(ytr)), yc) + ym
        oof_rbf[te] = pr
        fr.append(np.sqrt(np.mean((yte - pr)**2)))
    def m(pred):
        rmse = float(np.sqrt(np.mean((y - pred)**2)))
        r2 = float(1.0 - np.sum((y - pred)**2) / np.sum((y - y.mean())**2))
        rel = float(np.linalg.norm(y - pred) / np.linalg.norm(y))
        return rmse, r2, rel
    lr, lr2, lrel = m(oof_lin)
    kr, kr2, krel = m(oof_rbf)
    _, wp = stats.wilcoxon(fl, fr)
    return n, p, lr, lr2, lrel, kr, kr2, krel, wp

print("\n=== Rule 2 Ablation: True TNT (No TLN1) vs Focal Adhesion vs ETC ===")
extra_blocks = {
    'TNT_Only_NoTLN1 (8 genes)': [f'CRISPR_{g}' for g in ['RHOT1','RHOT2','TLN2','TNFAIP2','KIF5B','MYO19','MYO10','FAM3C']],
    'Adhesion_YAP_TAZ (TLN1/PTK2/WWTR1/YAP1)': [f'CRISPR_{g}' for g in ['TLN1','PTK2','WWTR1','YAP1']],
    'ComplexII_Only (SDHA/B/C/D + FH)': [f'CRISPR_{g}' for g in ['SDHA','SDHB','SDHC','SDHD','FH']],
    'ETC_CIII_CIV_CI_CoQ (No CII)': [f'CRISPR_{g}' for g in ['UQCRC1','UQCRC2','CYC1','COX4I1','NDUFS1','COQ2','COQ8A','COQ8B']],
    'PRC2_Only (EZH2/EED/SUZ12)': [f'CRISPR_{g}' for g in ['EZH2','EED','SUZ12']],
}
for name, cols in extra_blocks.items():
    n, p, lr, lr2, lrel, kr, kr2, krel, wp = fast_nested_cv(df[cols], df['CRISPR_DHODH'])
    print(f"  {name:42s} | n={n:4d} p={p:2d} | Lin RMSE={lr:.4f} (R2={lr2:+.3f}) | RBF RMSE={kr:.4f} (R2={kr2:+.3f}, relL2={krel:.4f}) | p={wp:.4f}")

# Check nonlinearity of SDHB -> DHODH (linear vs quadratic BIC!)
x = df['CRISPR_SDHB'].values
y = df['CRISPR_DHODH'].values
n = len(x)
c1 = np.polyfit(x, y, 1)
c2 = np.polyfit(x, y, 2)
rss1 = np.sum((y - np.polyval(c1, x))**2)
rss2 = np.sum((y - np.polyval(c2, x))**2)
bic1 = n * np.log(rss1 / n) + 2 * np.log(n)
bic2 = n * np.log(rss2 / n) + 3 * np.log(n)
print(f"\nNonlinearity test (SDHB -> DHODH, n={n}):")
print(f"  Linear fit:    y = {c1[0]:+.4f}*x + {c1[1]:+.4f} | R2 = {1 - rss1/np.sum((y-y.mean())**2):.4f} | BIC = {bic1:.1f}")
print(f"  Quadratic fit: y = {c2[0]:+.4f}*x^2 + {c2[1]:+.4f}*x + {c2[2]:+.4f} | R2 = {1 - rss2/np.sum((y-y.mean())**2):.4f} | BIC = {bic2:.1f} | dBIC = {bic1 - bic2:+.1f}")
