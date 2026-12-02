import os
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import mannwhitneyu, spearmanr
from scipy.optimize import curve_fit

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
XLSX = os.path.join(DATA_DIR, "Cell_Barcode_Type_Matrices.xlsx")

# Quick check of unsupervised sheet names
unsup = pd.read_excel(XLSX, sheet_name="Xenium R1 Fig 3 (unsupervised)")
print("Xenium R1 Fig 3 (unsupervised) value counts:")
print(unsup["ident"].value_counts().head(25).to_string())

def cliffs_delta(x, y):
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    return 2.0 * u / (len(x) * len(y)) - 1.0, p

def area_matched_comparison(df_a, df_b, col="p0_vor", area_col="vor_area", n_bins=20, seed=42):
    """Stratified quantile-matched comparison controlling strictly for Voronoi area."""
    rng = np.random.default_rng(seed)
    lo = max(df_a[area_col].quantile(0.02), df_b[area_col].quantile(0.02))
    hi = min(df_a[area_col].quantile(0.98), df_b[area_col].quantile(0.98))
    edges = np.linspace(lo, hi, n_bins + 1)
    idx_a, idx_b = [], []
    for i in range(n_bins):
        ba = df_a[(df_a[area_col] >= edges[i]) & (df_a[area_col] < edges[i + 1])].index.to_numpy()
        bb = df_b[(df_b[area_col] >= edges[i]) & (df_b[area_col] < edges[i + 1])].index.to_numpy()
        k = min(len(ba), len(bb))
        if k > 0:
            idx_a.append(rng.choice(ba, size=k, replace=False))
            idx_b.append(rng.choice(bb, size=k, replace=False))
    ia = np.concatenate(idx_a)
    ib = np.concatenate(idx_b)
    xa = df_a.loc[ia, col].to_numpy()
    xb = df_b.loc[ib, col].to_numpy()
    d, p = cliffs_delta(xa, xb)
    return {
        "n_matched": len(xa),
        "med_a": float(np.median(xa)),
        "med_b": float(np.median(xb)),
        "delta_med": float(np.median(xa) - np.median(xb)),
        "f_a": float(np.mean(xa > 3.812)),
        "f_b": float(np.mean(xb > 3.812)),
        "cliffs_d": float(d),
        "p": float(p),
        "area_med_a": float(df_a.loc[ia, area_col].median()),
        "area_med_b": float(df_b.loc[ib, area_col].median()),
    }

def spatial_autocorr(coords, vals, r_edges, max_pairs_per_seed=None, max_seeds=12000, seed=42):
    """Exact Euclidean L2 radial spatial autocorrelation C(r) = <dv(0) dv(r)> / Var(v)."""
    rng = np.random.default_rng(seed)
    n = len(coords)
    dv = vals - np.mean(vals)
    var = np.var(vals)
    if var <= 1e-12:
        return None
    tree = cKDTree(coords)
    if n > max_seeds:
        seeds = rng.choice(n, size=max_seeds, replace=False)
    else:
        seeds = np.arange(n)
    r_max = r_edges[-1]
    nb_lists = tree.query_ball_point(coords[seeds], r=r_max)

    n_bins = len(r_edges) - 1
    sum_prod = np.zeros(n_bins, dtype=np.float64)
    sum_prod2 = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    for idx_s, s in enumerate(seeds):
        nbs = np.asarray(nb_lists[idx_s], dtype=np.int64)
        nbs = nbs[nbs != s]
        if len(nbs) == 0:
            continue
        dx = coords[nbs, 0] - coords[s, 0]
        dy = coords[nbs, 1] - coords[s, 1]
        dist = np.hypot(dx, dy)
        b = np.searchsorted(r_edges, dist) - 1
        valid = (b >= 0) & (b < n_bins)
        if not np.any(valid):
            continue
        bv = b[valid]
        prod = dv[s] * dv[nbs[valid]]
        np.add.at(sum_prod, bv, prod)
        np.add.at(sum_prod2, bv, prod * prod)
        np.add.at(counts, bv, 1)

    c_r = np.where(counts > 0, (sum_prod / np.maximum(counts, 1)) / var, np.nan)
    se_r = np.where(counts > 1, np.sqrt(np.maximum(sum_prod2 / np.maximum(counts, 1) - (sum_prod / np.maximum(counts, 1))**2, 0.0) / np.maximum(counts, 1)) / var, np.nan)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    return pd.DataFrame({"r_mid": r_mid, "C_r": c_r, "SE": se_r, "n_pairs": counts})

def compute_voronoi_and_psi6(coords):
    n = len(coords)
    vor = Voronoi(coords)
    verts = vor.vertices
    regions = vor.regions
    pr = vor.point_region
    rp = vor.ridge_points
    rdist = np.hypot(coords[rp[:, 0], 0] - coords[rp[:, 1], 0],
                     coords[rp[:, 0], 1] - coords[rp[:, 1], 1])
    max_nb = np.zeros(n)
    np.maximum.at(max_nb, rp[:, 0], rdist)
    np.maximum.at(max_nb, rp[:, 1], rdist)

    # Exact hexatic order |psi_6| over Voronoi neighbors
    ang01 = np.arctan2(coords[rp[:, 1], 1] - coords[rp[:, 0], 1], coords[rp[:, 1], 0] - coords[rp[:, 0], 0])
    ang10 = np.arctan2(coords[rp[:, 0], 1] - coords[rp[:, 1], 1], coords[rp[:, 0], 0] - coords[rp[:, 1], 0])
    re = np.zeros(n)
    im = np.zeros(n)
    deg = np.zeros(n, dtype=np.int32)
    np.add.at(re, rp[:, 0], np.cos(6.0 * ang01))
    np.add.at(im, rp[:, 0], np.sin(6.0 * ang01))
    np.add.at(deg, rp[:, 0], 1)
    np.add.at(re, rp[:, 1], np.cos(6.0 * ang10))
    np.add.at(im, rp[:, 1], np.sin(6.0 * ang10))
    np.add.at(deg, rp[:, 1], 1)
    psi6 = np.hypot(re, im) / np.maximum(deg, 1)

    area = np.full(n, np.nan)
    p0 = np.full(n, np.nan)
    for i in range(n):
        reg = regions[pr[i]]
        if not reg or (-1 in reg) or len(reg) < 3:
            continue
        pts = verts[reg]
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        pts = pts[np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))]
        x, y = pts[:, 0], pts[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        a = 0.5 * abs(np.dot(x, yn) - np.dot(xn, y))
        p = np.sum(np.hypot(xn - x, yn - y))
        area[i] = a
        if a > 1e-12:
            p0[i] = p / np.sqrt(a)
    return pd.DataFrame({"vor_area": area, "p0_vor": p0, "vor_max_nb": max_nb, "psi6": psi6}), rp

for rep, sheet, intact_lbl, trans_lbl in [
    ("Rep1", "Xenium R1 Fig1-5 (supervised)", "DCIS_1", "DCIS_2"),
    ("Rep2", "Xenium R2 Fig1-5 (supervised)", "DCIS_2", "DCIS_1"),
]:
    print(f"\n==================== {rep} (Intact={intact_lbl}, Trans={trans_lbl}) ====================")
    cells = pd.read_csv(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cells.csv.gz"))
    annot = pd.read_excel(XLSX, sheet_name=sheet).rename(columns={"Barcode": "cell_id"})
    df = cells.merge(annot, on="cell_id")
    coords = df[["x_centroid", "y_centroid"]].to_numpy()
    vor_df, rp = compute_voronoi_and_psi6(coords)
    df = pd.concat([df, vor_df], axis=1)

    epi_set = {"DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor"}
    is_epi = df["Cluster"].isin(epi_set).to_numpy()
    non_epi_nb = np.zeros(len(df), dtype=np.int32)
    tot_nb = np.zeros(len(df), dtype=np.int32)
    np.add.at(tot_nb, rp[:, 0], 1)
    np.add.at(tot_nb, rp[:, 1], 1)
    np.add.at(non_epi_nb, rp[:, 0], (~is_epi[rp[:, 1]]).astype(np.int32))
    np.add.at(non_epi_nb, rp[:, 1], (~is_epi[rp[:, 0]]).astype(np.int32))
    df["pure_epi_core"] = (non_epi_nb == 0) & (tot_nb >= 3)

    interior = (df["p0_vor"].notna()) & (df["vor_area"] < 600.0) & (df["vor_max_nb"] < 30.0)
    df_int = df[interior]

    # 1. Area-matched comparisons!
    d_intact = df_int[df_int["Cluster"] == intact_lbl]
    d_trans = df_int[df_int["Cluster"] == trans_lbl]
    d_inv = df_int[df_int["Cluster"] == "Invasive_Tumor"]
    d_prolif = df_int[df_int["Cluster"] == "Prolif_Invasive_Tumor"]

    print("--- AREA-MATCHED p0_vor COMPARISONS ---")
    for name, a, b in [
        ("Invasive vs DCIS_intact", d_inv, d_intact),
        ("Invasive vs DCIS_trans", d_inv, d_trans),
        ("DCIS_trans vs DCIS_intact", d_trans, d_intact),
        ("Invasive vs Prolif_Invasive", d_inv, d_prolif),
        ("DCIS_intact INTERFACE vs CORE", d_intact[~d_intact["pure_epi_core"]], d_intact[d_intact["pure_epi_core"]]),
        ("Invasive INTERFACE vs CORE", d_inv[~d_inv["pure_epi_core"]], d_inv[d_inv["pure_epi_core"]]),
        ("Invasive INTERFACE vs DCIS_intact INTERFACE", d_inv[~d_inv["pure_epi_core"]], d_intact[~d_intact["pure_epi_core"]]),
    ]:
        res = area_matched_comparison(a, b, col="p0_vor", area_col="vor_area")
        print(f"  {name:44s}: n={res['n_matched']:5d} | med={res['med_a']:.4f} vs {res['med_b']:.4f} (d={res['delta_med']:+.4f}) | f>3.812={res['f_a']:.3f} vs {res['f_b']:.3f} | Cliff_d={res['cliffs_d']:+.4f} (p={res['p']:.2e})")

    # 2. Hexatic order |psi_6| and Voronoi area CV across compartments
    print("\n--- CONDENSED-MATTER ORDER PARAMETERS (interior) ---")
    for lbl, sub in [("DCIS_intact", d_intact), ("DCIS_trans", d_trans), ("Invasive_Tumor", d_inv), ("Prolif_Invasive", d_prolif)]:
        cv_a = sub["vor_area"].std() / sub["vor_area"].mean()
        iqr_a = (sub["vor_area"].quantile(0.75) - sub["vor_area"].quantile(0.25)) / sub["vor_area"].median()
        print(f"  {lbl:18s}: med_p0={sub['p0_vor'].median():.4f} | mean_p0={sub['p0_vor'].mean():.4f} | med_psi6={sub['psi6'].median():.4f} | area_CV={cv_a:.4f} | area_IQR/med={iqr_a:.4f}")

    # 3. Spatial autocorrelation C(r) of p0_vor!
    r_edges = np.array([0, 12, 20, 28, 36, 45, 55, 70, 90, 120, 160, 220], dtype=np.float64)
    print("\n--- SPATIAL CORRELATION C(r) OF p0_vor (um) ---")
    for lbl, sub in [("All_Epi_Tumor", df_int[df_int["Cluster"].isin(["DCIS_1", "DCIS_2", "Invasive_Tumor"])]),
                     ("DCIS_intact", d_intact),
                     ("Invasive_Tumor", d_inv)]:
        cr = spatial_autocorr(sub[["x_centroid", "y_centroid"]].to_numpy(), sub["p0_vor"].to_numpy(), r_edges)
        # Fit C(r) = A * exp(-r / xi) over bins with r_mid >= 15 um and positive C_r
        fit_df = cr[(cr["r_mid"] >= 15) & (cr["C_r"] > 0) & (cr["n_pairs"] > 1000)]
        try:
            popt, _ = curve_fit(lambda r, A, xi: A * np.exp(-r / xi), fit_df["r_mid"], fit_df["C_r"], p0=[0.1, 30.0], bounds=([0, 2], [1, 500]))
            xi_fit = popt[1]
            A_fit = popt[0]
        except Exception:
            xi_fit, A_fit = np.nan, np.nan
        # Also compute 1/e crossing or positive integral length
        print(f"  {lbl:16s} (A={A_fit:.4f}, xi_fit={xi_fit:.1f} um):")
        vals_str = " | ".join([f"{row.r_mid:4.0f}um:{row.C_r:+.4f}" for row in cr.itertuples() if row.r_mid >= 8])
        print(f"    {vals_str}")
