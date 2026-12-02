import os
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import mannwhitneyu, spearmanr

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
XLSX = os.path.join(DATA_DIR, "Cell_Barcode_Type_Matrices.xlsx")

def cliffs_delta_fast(x, y):
    # Exact Cliff's delta via Mann-Whitney U: delta = 2*U/(n1*n2) - 1
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    delta = 2.0 * u / (len(x) * len(y)) - 1.0
    return delta, p

def compute_voronoi_fast(coords):
    n = len(coords)
    vor = Voronoi(coords)
    verts = vor.vertices
    regions = vor.regions
    pr = vor.point_region
    rp = vor.ridge_points
    rdist = np.hypot(coords[rp[:, 0], 0] - coords[rp[:, 1], 0],
                     coords[rp[:, 0], 1] - coords[rp[:, 1], 1])
    max_nb = np.zeros(n)
    min_nb = np.full(n, np.inf)
    np.maximum.at(max_nb, rp[:, 0], rdist)
    np.maximum.at(max_nb, rp[:, 1], rdist)
    np.minimum.at(min_nb, rp[:, 0], rdist)
    np.minimum.at(min_nb, rp[:, 1], rdist)

    area = np.full(n, np.nan)
    perim = np.full(n, np.nan)
    p0 = np.full(n, np.nan)
    nedges = np.zeros(n, dtype=np.int32)

    for i in range(n):
        reg = regions[pr[i]]
        if not reg or (-1 in reg) or len(reg) < 3:
            continue
        pts = verts[reg]
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        order = np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
        pts = pts[order]
        x, y = pts[:, 0], pts[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        a = 0.5 * abs(np.dot(x, yn) - np.dot(xn, y))
        p = np.sum(np.hypot(xn - x, yn - y))
        area[i] = a
        perim[i] = p
        if a > 1e-12:
            p0[i] = p / np.sqrt(a)
        nedges[i] = len(reg)

    return pd.DataFrame({
        "vor_area": area, "vor_perim": perim, "p0_vor": p0,
        "vor_edges": nedges, "vor_max_nb": max_nb, "vor_min_nb": min_nb
    }), rp

# Compute exact 2D Poisson reference constant (using 50,000 points on a torus/square, interior only)
rng = np.random.default_rng(42)
pts_pois = rng.uniform(0, 1000, size=(50000, 2))
v_pois, _ = compute_voronoi_fast(pts_pois)
# Keep interior away from borders (50..950)
in_box = (pts_pois[:, 0] > 50) & (pts_pois[:, 0] < 950) & (pts_pois[:, 1] > 50) & (pts_pois[:, 1] < 950)
p0_pois = v_pois.loc[in_box, "p0_vor"].dropna()
print(f"2D Poisson Voronoi reference (N={len(p0_pois)}): median={p0_pois.median():.4f}, mean={p0_pois.mean():.4f}, f>3.812={(p0_pois>3.812).mean():.4f}")

# Check Rep1 vs Rep2 spatial centroids of DCIS_1 and DCIS_2!
for rep, sheet in [("Rep1", "Xenium R1 Fig1-5 (supervised)"), ("Rep2", "Xenium R2 Fig1-5 (supervised)")]:
    print(f"\n==================== {rep} DEEP PHYSICS ====================")
    cells = pd.read_csv(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cells.csv.gz"))
    annot = pd.read_excel(XLSX, sheet_name=sheet).rename(columns={"Barcode": "cell_id"})
    df = cells.merge(annot, on="cell_id")

    coords = df[["x_centroid", "y_centroid"]].to_numpy()
    vor_df, rp = compute_voronoi_fast(coords)
    df = pd.concat([df, vor_df], axis=1)

    for cl in ["DCIS_1", "DCIS_2", "Invasive_Tumor", "Myoepi_KRT15+", "Myoepi_ACTA2+"]:
        s = df[df["Cluster"] == cl]
        print(f"  Spatial bbox/med {cl:18s}: x_med={s['x_centroid'].median():7.1f} [{s['x_centroid'].quantile(0.1):6.0f},{s['x_centroid'].quantile(0.9):6.0f}], "
              f"y_med={s['y_centroid'].median():7.1f} [{s['y_centroid'].quantile(0.1):6.0f},{s['y_centroid'].quantile(0.9):6.0f}]")

    # Compute cKDTree spatial microenvironment fields (physical um)
    tree_all = cKDTree(coords)
    myo_mask = df["Cluster"].isin(["Myoepi_ACTA2+", "Myoepi_KRT15+"])
    myo_krt_mask = df["Cluster"] == "Myoepi_KRT15+"
    myo_act_mask = df["Cluster"] == "Myoepi_ACTA2+"
    stroma_mask = df["Cluster"].isin(["Stromal", "Macrophages_1", "Macrophages_2"])
    epi_mask = df["Cluster"].isin(["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor"])

    tree_myo = cKDTree(coords[myo_mask])
    tree_krt = cKDTree(coords[myo_krt_mask])
    tree_act = cKDTree(coords[myo_act_mask])
    tree_str = cKDTree(coords[stroma_mask])

    df["d_myo"] = tree_myo.query(coords, k=1)[0]
    df["d_myo_krt15"] = tree_krt.query(coords, k=1)[0]
    df["d_myo_acta2"] = tree_act.query(coords, k=1)[0]
    df["n_myo_30um"] = tree_myo.query_ball_point(coords, r=30.0, return_length=True)
    df["n_myo_50um"] = tree_myo.query_ball_point(coords, r=50.0, return_length=True)
    df["n_str_30um"] = tree_str.query_ball_point(coords, r=30.0, return_length=True)
    df["n_all_30um"] = tree_all.query_ball_point(coords, r=30.0, return_length=True) - 1  # exclude self

    # Pure epithelial neighborhood check via Voronoi ridges
    is_epi = epi_mask.to_numpy()
    non_epi_nb = np.zeros(len(df), dtype=np.int32)
    tot_nb = np.zeros(len(df), dtype=np.int32)
    np.add.at(tot_nb, rp[:, 0], 1)
    np.add.at(tot_nb, rp[:, 1], 1)
    np.add.at(non_epi_nb, rp[:, 0], (~is_epi[rp[:, 1]]).astype(np.int32))
    np.add.at(non_epi_nb, rp[:, 1], (~is_epi[rp[:, 0]]).astype(np.int32))
    df["pure_epi_nb"] = (non_epi_nb == 0) & (tot_nb >= 3)
    df["epi_nb_frac"] = 1.0 - non_epi_nb / np.maximum(tot_nb, 1)

    interior = (df["p0_vor"].notna()) & (df["vor_area"] < 600.0) & (df["vor_max_nb"] < 30.0)
    df["interior"] = interior

    print("\n--- EPITHELIAL COMPARTMENTS: ALL INTERIOR vs PURE-EPITHELIAL-CORE vs INTERFACE ---")
    for cl in ["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor"]:
        s_int = df[(df["Cluster"] == cl) & interior]
        s_core = s_int[s_int["pure_epi_nb"]]
        s_if = s_int[~s_int["pure_epi_nb"]]
        print(f"  {cl:22s}: ALL_INT(n={len(s_int):5d}) p0={s_int['p0_vor'].median():.4f} (f>3.812={(s_int['p0_vor']>3.812).mean():.3f}) | "
              f"PURE_CORE(n={len(s_core):5d}) p0={s_core['p0_vor'].median():.4f} (f={(s_core['p0_vor']>3.812).mean():.3f}) | "
              f"INTERFACE(n={len(s_if):5d}) p0={s_if['p0_vor'].median():.4f} (f={(s_if['p0_vor']>3.812).mean():.3f}) | "
              f"d_myo={s_int['d_myo'].median():5.1f}um | d_krt15={s_int['d_myo_krt15'].median():5.1f}um | str30={s_int['n_str_30um'].median():4.1f}")

    # Check pairwise Cliff's delta on interior and pure-core cells
    s_d1 = df[(df["Cluster"] == "DCIS_1") & interior]["p0_vor"].to_numpy()
    s_d2 = df[(df["Cluster"] == "DCIS_2") & interior]["p0_vor"].to_numpy()
    s_inv = df[(df["Cluster"] == "Invasive_Tumor") & interior]["p0_vor"].to_numpy()
    s_pr = df[(df["Cluster"] == "Prolif_Invasive_Tumor") & interior]["p0_vor"].to_numpy()
    for name, a, b in [
        ("Invasive vs DCIS_1 (int)", s_inv, s_d1),
        ("Invasive vs DCIS_2 (int)", s_inv, s_d2),
        ("DCIS_2 vs DCIS_1 (int)", s_d2, s_d1),
        ("Invasive vs Prolif (int)", s_inv, s_pr),
    ]:
        d, p = cliffs_delta_fast(a, b)
        print(f"  MWU {name:28s}: Cliff_d={d:+.4f}, p={p:.2e}")

    # Check d_myo binned behavior across ALL epithelial tumor cells (DCIS_1 + DCIS_2 + Invasive)
    epi_int = df[df["Cluster"].isin(["DCIS_1", "DCIS_2", "Invasive_Tumor"]) & interior].copy()
    rho_dmyo, p_dmyo = spearmanr(epi_int["d_myo"], epi_int["p0_vor"])
    rho_myo30, p_myo30 = spearmanr(epi_int["n_myo_30um"], epi_int["p0_vor"])
    rho_str30, p_str30 = spearmanr(epi_int["n_str_30um"], epi_int["p0_vor"])
    rho_area, p_area = spearmanr(epi_int["vor_area"], epi_int["p0_vor"])
    rho_dens, p_dens = spearmanr(epi_int["n_all_30um"], epi_int["p0_vor"])
    print(f"\n  Spearman with p0_vor (epi interior, N={len(epi_int)}):")
    print(f"    d_myo      : rho={rho_dmyo:+.4f} (p={p_dmyo:.2e})")
    print(f"    n_myo_30um : rho={rho_myo30:+.4f} (p={p_myo30:.2e})")
    print(f"    n_str_30um : rho={rho_str30:+.4f} (p={p_str30:.2e})")
    print(f"    vor_area   : rho={rho_area:+.4f} (p={p_area:.2e})")
    print(f"    n_all_30um : rho={rho_dens:+.4f} (p={p_dens:.2e})")

    # Check binned d_myo profile!
    bins = [0, 15, 30, 50, 80, 120, 200, 400, 2000]
    epi_int["d_myo_bin"] = pd.cut(epi_int["d_myo"], bins=bins)
    print("\n  Binned d_myo profile (DCIS_1 + DCIS_2 + Invasive, interior):")
    for b, g in epi_int.groupby("d_myo_bin", observed=False):
        if len(g) < 20: continue
        inv_frac = (g["Cluster"] == "Invasive_Tumor").mean()
        print(f"    {str(b):14s} | N={len(g):5d} | inv_frac={inv_frac:.3f} | med_p0Vor={g['p0_vor'].median():.4f} | f>3.812={(g['p0_vor']>3.812).mean():.4f} | med_vorA={g['vor_area'].median():5.1f} | pure_core_p0={g[g['pure_epi_nb']]['p0_vor'].median():.4f}")

    # ALSO check within PURE EPITHELIAL CORE ONLY (eliminates boundary-geometry confound of myoepi neighbors!)
    epi_core = epi_int[epi_int["pure_epi_nb"]]
    print("\n  Binned d_myo profile (PURE EPITHELIAL CORE ONLY, N=%d):" % len(epi_core))
    for b, g in epi_core.groupby("d_myo_bin", observed=False):
        if len(g) < 20: continue
        inv_frac = (g["Cluster"] == "Invasive_Tumor").mean()
        print(f"    {str(b):14s} | N={len(g):5d} | inv_frac={inv_frac:.3f} | med_p0Vor={g['p0_vor'].median():.4f} | f>3.812={(g['p0_vor']>3.812).mean():.4f} | med_vorA={g['vor_area'].median():5.1f}")
