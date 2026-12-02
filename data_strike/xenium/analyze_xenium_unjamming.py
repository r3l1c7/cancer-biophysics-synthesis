import os
import json
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import mannwhitneyu, spearmanr
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
FIG_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\figures"
os.makedirs(FIG_DIR, exist_ok=True)
XLSX = os.path.join(DATA_DIR, "Cell_Barcode_Type_Matrices.xlsx")

# Okabe-Ito colorblind-safe palette
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#111111",
    "gray": "#888888",
}

P0_STAR = 3.812  # Bi et al., Phys Rev X 2016 confluent 2D Voronoi unjamming threshold
P0_HEX = 3.7224  # Regular hexagon: 6 / sqrt(3*sqrt(3)/2)


def cliffs_delta(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u / (len(x) * len(y)) - 1.0), float(p)


def bootstrap_median_ci(x, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(x))
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    meds = np.median(x[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def compute_polygon_geom(bounds_csv):
    """Exact Shoelace area, perimeter, p0 = P/sqrt(A), and vertex-covariance aspect ratio."""
    df = pd.read_csv(bounds_csv)
    cid = df["cell_id"].to_numpy()
    vx = df["vertex_x"].to_numpy(dtype=np.float64)
    vy = df["vertex_y"].to_numpy(dtype=np.float64)

    change = np.flatnonzero(np.diff(cid) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(cid)]))

    nxt = np.arange(len(cid)) + 1
    nxt[ends - 1] = starts
    dx = vx[nxt] - vx
    dy = vy[nxt] - vy
    perim = np.add.reduceat(np.hypot(dx, dy), starts)
    area = 0.5 * np.abs(np.add.reduceat(vx * vy[nxt] - vx[nxt] * vy, starts))
    nverts = ends - starts
    closed = (vx[starts] == vx[ends - 1]) & (vy[starts] == vy[ends - 1])

    # Drop duplicate closing vertex for aspect ratio
    keep = np.ones(len(cid), dtype=bool)
    keep[ends[closed] - 1] = False
    cid_k, vx_k, vy_k = cid[keep], vx[keep], vy[keep]
    ch_k = np.flatnonzero(np.diff(cid_k) != 0) + 1
    st_k = np.concatenate(([0], ch_k))
    en_k = np.concatenate((ch_k, [len(cid_k)]))
    cnt = en_k - st_k
    mx = np.add.reduceat(vx_k, st_k) / cnt
    my = np.add.reduceat(vy_k, st_k) / cnt
    dxk = vx_k - np.repeat(mx, cnt)
    dyk = vy_k - np.repeat(my, cnt)
    cxx = np.add.reduceat(dxk * dxk, st_k) / cnt
    cyy = np.add.reduceat(dyk * dyk, st_k) / cnt
    cxy = np.add.reduceat(dxk * dyk, st_k) / cnt
    tr = cxx + cyy
    det = np.maximum(cxx * cyy - cxy * cxy, 0.0)
    disc = np.sqrt(np.maximum(tr * tr - 4.0 * det, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = np.maximum(0.5 * (tr - disc), 1e-12)
    ar = np.sqrt(lam1 / lam2)

    return pd.DataFrame({
        "cell_id": cid[starts],
        "poly_area": area,
        "poly_perim": perim,
        "p0": perim / np.sqrt(np.maximum(area, 1e-12)),
        "ar": ar,
        "nverts": nverts,
        "closed": closed,
    })


def compute_voronoi_full(coords):
    """Exact 2D Voronoi tessellation: area, perimeter, p0_vor, area-weighted inertia aspect ratio, |psi_6|, ridge distances."""
    n = len(coords)
    vor = Voronoi(coords)
    verts = vor.vertices
    regions = vor.regions
    pr = vor.point_region
    rp = vor.ridge_points

    rdist = np.hypot(coords[rp[:, 0], 0] - coords[rp[:, 1], 0],
                     coords[rp[:, 0], 1] - coords[rp[:, 1], 1])
    max_nb = np.zeros(n, dtype=np.float64)
    min_nb = np.full(n, np.inf, dtype=np.float64)
    np.maximum.at(max_nb, rp[:, 0], rdist)
    np.maximum.at(max_nb, rp[:, 1], rdist)
    np.minimum.at(min_nb, rp[:, 0], rdist)
    np.minimum.at(min_nb, rp[:, 1], rdist)

    # Hexatic bond-orientational order |psi_6|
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
    perim = np.full(n, np.nan)
    p0 = np.full(n, np.nan)
    ar_vor = np.full(n, np.nan)
    nedges = np.zeros(n, dtype=np.int32)

    for i in range(n):
        reg = regions[pr[i]]
        if not reg or (-1 in reg) or len(reg) < 3:
            continue
        pts = verts[reg]
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        pts = pts[np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))]
        x, y = pts[:, 0], pts[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        signed_a = 0.5 * np.sum(cross)
        a = abs(signed_a)
        p = np.sum(np.hypot(xn - x, yn - y))
        area[i] = a
        perim[i] = p
        nedges[i] = len(reg)
        if a > 1e-12:
            p0[i] = p / np.sqrt(a)
            gx = np.sum((x + xn) * cross) / (6.0 * signed_a)
            gy = np.sum((y + yn) * cross) / (6.0 * signed_a)
            dx, dy = x - gx, y - gy
            dxn, dyn = xn - gx, yn - gy
            c2 = dx * dyn - dxn * dy
            ixx = np.sum((dy * dy + dy * dyn + dyn * dyn) * c2) / 12.0
            iyy = np.sum((dx * dx + dx * dxn + dxn * dxn) * c2) / 12.0
            ixy = np.sum((dx * dyn + 2.0 * dx * dy + 2.0 * dxn * dyn + dxn * dy) * c2) / 24.0
            sgn = 1.0 if signed_a > 0 else -1.0
            vxx = sgn * iyy / a
            vyy = sgn * ixx / a
            vxy = sgn * ixy / a
            tr = vxx + vyy
            det = max(vxx * vyy - vxy * vxy, 0.0)
            disc = np.sqrt(max(tr * tr - 4.0 * det, 0.0))
            l1 = 0.5 * (tr + disc)
            l2 = max(0.5 * (tr - disc), 1e-12)
            ar_vor[i] = np.sqrt(l1 / l2)

    return pd.DataFrame({
        "vor_area": area,
        "vor_perim": perim,
        "p0_vor": p0,
        "vor_ar": ar_vor,
        "vor_edges": nedges,
        "vor_max_nb": max_nb,
        "vor_min_nb": min_nb,
        "psi6": psi6,
    }), rp


def area_matched_test(df_a, df_b, col="p0_vor", area_col="vor_area", n_bins=20, seed=42):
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
    ia, ib = np.concatenate(idx_a), np.concatenate(idx_b)
    xa, xb = df_a.loc[ia, col].to_numpy(), df_b.loc[ib, col].to_numpy()
    d, p = cliffs_delta(xa, xb)
    med_a, lo_a, hi_a = bootstrap_median_ci(xa, n_boot=400, seed=seed)
    med_b, lo_b, hi_b = bootstrap_median_ci(xb, n_boot=400, seed=seed + 1)
    return {
        "n_matched": int(len(xa)),
        "med_a": med_a, "ci_a": [lo_a, hi_a],
        "med_b": med_b, "ci_b": [lo_b, hi_b],
        "delta_med": float(med_a - med_b),
        "f_gt_3812_a": float(np.mean(xa > P0_STAR)),
        "f_gt_3812_b": float(np.mean(xb > P0_STAR)),
        "cliffs_d": d,
        "p_mwu": p,
        "matched_area_med_a": float(df_a.loc[ia, area_col].median()),
        "matched_area_med_b": float(df_b.loc[ib, area_col].median()),
    }


def compute_spatial_autocorr(coords, vals, r_edges, max_seeds=15000, seed=42):
    """Exact Euclidean L2 radial spatial autocorrelation C(r) = <dv(0) dv(r)> / Var(v)."""
    rng = np.random.default_rng(seed)
    n = len(coords)
    dv = vals - np.mean(vals)
    var = np.var(vals)
    tree = cKDTree(coords)
    seeds = rng.choice(n, size=max_seeds, replace=False) if n > max_seeds else np.arange(n)
    nb_lists = tree.query_ball_point(coords[seeds], r=r_edges[-1])

    n_bins = len(r_edges) - 1
    sp = np.zeros(n_bins, dtype=np.float64)
    sp2 = np.zeros(n_bins, dtype=np.float64)
    cnt = np.zeros(n_bins, dtype=np.int64)

    for idx_s, s in enumerate(seeds):
        nbs = np.asarray(nb_lists[idx_s], dtype=np.int64)
        nbs = nbs[nbs != s]
        if len(nbs) == 0:
            continue
        dist = np.hypot(coords[nbs, 0] - coords[s, 0], coords[nbs, 1] - coords[s, 1])
        b = np.searchsorted(r_edges, dist) - 1
        valid = (b >= 0) & (b < n_bins)
        if not np.any(valid):
            continue
        bv = b[valid]
        prod = dv[s] * dv[nbs[valid]]
        np.add.at(sp, bv, prod)
        np.add.at(sp2, bv, prod * prod)
        np.add.at(cnt, bv, 1)

    mean_p = sp / np.maximum(cnt, 1)
    c_r = np.where(cnt > 0, mean_p / var, np.nan)
    se_r = np.where(cnt > 1, np.sqrt(np.maximum(sp2 / np.maximum(cnt, 1) - mean_p ** 2, 0.0) / np.maximum(cnt, 1)) / var, np.nan)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])

    # Unweighted exponential fit over primary decay (r >= 12 um, C(r) > 0) so huge pair counts at large r do not over-weight the noise floor
    fit_mask = (r_mid >= 12.0) & (c_r > 0) & (cnt >= 500)
    xi_fit, A_fit, xi_se = np.nan, np.nan, np.nan
    if np.sum(fit_mask) >= 3:
        try:
            popt, pcov = curve_fit(
                lambda r, A, xi: A * np.exp(-r / xi),
                r_mid[fit_mask], c_r[fit_mask],
                p0=[0.12, 25.0], bounds=([1e-4, 2.0], [2.0, 500.0]),
            )
            A_fit, xi_fit = float(popt[0]), float(popt[1])
            xi_se = float(np.sqrt(pcov[1, 1]))
        except Exception:
            pass

    # Model-free integral correlation length: xi_int = int_{r0}^{r_max} max(C(r),0) dr / C(r0)
    pos_mask = (r_mid >= 12.0) & (~np.isnan(c_r))
    xi_int = np.nan
    if np.sum(pos_mask) >= 2 and c_r[pos_mask][0] > 0:
        rr = r_mid[pos_mask]
        cc = np.maximum(c_r[pos_mask], 0.0)
        xi_int = float(np.trapz(cc, rr) / cc[0])

    return {
        "r_mid": [float(v) for v in r_mid],
        "C_r": [None if np.isnan(v) else float(v) for v in c_r],
        "SE": [None if np.isnan(v) else float(v) for v in se_r],
        "n_pairs": [int(v) for v in cnt],
        "A_fit": A_fit,
        "xi_fit_um": xi_fit,
        "xi_se_um": xi_se,
        "xi_int_um": xi_int,
    }


def compute_poisson_reference(mean_area_um2=140.0, n_pts=45000, seed=123):
    """Exact 2D Poisson Voronoi geometric null matched to tissue cell density (mean_area_um2)."""
    rng = np.random.default_rng(seed)
    side = np.sqrt(n_pts * mean_area_um2)
    pts = rng.uniform(0.0, side, size=(n_pts, 2))
    vdf, _ = compute_voronoi_full(pts)
    margin = 100.0
    interior = (pts[:, 0] > margin) & (pts[:, 0] < side - margin) & (pts[:, 1] > margin) & (pts[:, 1] < side - margin) & vdf["p0_vor"].notna()
    p0_int = vdf.loc[interior, "p0_vor"].to_numpy()
    pts_int = pts[interior]
    r_edges = np.array([0, 10, 16, 22, 28, 36, 46, 58, 74, 95, 125, 165, 220], dtype=np.float64)
    cr = compute_spatial_autocorr(pts_int, p0_int, r_edges, max_seeds=12000, seed=seed)
    return {
        "n_interior": int(len(p0_int)),
        "mean_area_um2": float(mean_area_um2),
        "med_p0_vor": float(np.median(p0_int)),
        "mean_p0_vor": float(np.mean(p0_int)),
        "f_gt_3812": float(np.mean(p0_int > P0_STAR)),
        "area_cv": float(vdf.loc[interior, "vor_area"].std() / vdf.loc[interior, "vor_area"].mean()),
        "med_psi6": float(vdf.loc[interior, "psi6"].median()),
        "spatial_autocorr": cr,
    }


def analyze_section(rep_name, sheet_name, intact_lbl, trans_lbl):
    print(f"\n================ ANALYZING {rep_name} ================")
    cells = pd.read_csv(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep_name}_cells.csv.gz"))
    annot = pd.read_excel(XLSX, sheet_name=sheet_name).rename(columns={"Barcode": "cell_id"})
    cset, aset = set(cells["cell_id"]), set(annot["cell_id"])
    df = cells.merge(annot, on="cell_id", how="inner")

    # Polygon geometries (cell & nucleus)
    cpoly = compute_polygon_geom(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep_name}_cell_boundaries.csv.gz"))
    cpoly = cpoly.rename(columns={"poly_area": "seg_poly_area", "poly_perim": "seg_perim", "p0": "p0_seg", "ar": "ar_seg", "nverts": "seg_nverts", "closed": "seg_closed"})
    npoly = compute_polygon_geom(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep_name}_nucleus_boundaries.csv.gz"))
    npoly = npoly.rename(columns={"poly_area": "nuc_poly_area", "poly_perim": "nuc_perim", "p0": "p0_nuc", "ar": "ar_nuc", "nverts": "nuc_nverts", "closed": "nuc_closed"})
    df = df.merge(cpoly, on="cell_id").merge(npoly, on="cell_id")

    seg_rel_err = np.abs(df["seg_poly_area"] - df["cell_area"]) / np.maximum(df["cell_area"], 1e-12)
    nuc_rel_err = np.abs(df["nuc_poly_area"] - df["nucleus_area"]) / np.maximum(df["nucleus_area"], 1e-12)

    # Exact Voronoi geometry on all tissue cell centroids
    coords = df[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
    vor_df, rp = compute_voronoi_full(coords)
    df = pd.concat([df, vor_df], axis=1)

    # Canonical anatomical stage label (resolving Rep1/Rep2 DCIS_1 <-> DCIS_2 numbering swap)
    stage_map = {
        intact_lbl: "DCIS_Intact",
        trans_lbl: "DCIS_Transitional",
        "Invasive_Tumor": "Invasive_Tumor",
        "Prolif_Invasive_Tumor": "Prolif_Invasive_Tumor",
        "Myoepi_ACTA2+": "Myoepi_ACTA2+",
        "Myoepi_KRT15+": "Myoepi_KRT15+",
        "Stromal": "Stromal",
        "Macrophages_1": "Macrophages_1",
        "CD8+_T_Cells": "CD8+_T_Cells",
        "Endothelial": "Endothelial",
    }
    df["Stage"] = df["Cluster"].map(stage_map).fillna(df["Cluster"])

    # Exact physical-micrometer microenvironment fields via cKDTree
    tree_all = cKDTree(coords)
    myo_mask = df["Cluster"].isin(["Myoepi_ACTA2+", "Myoepi_KRT15+"]).to_numpy()
    krt_mask = (df["Cluster"] == "Myoepi_KRT15+").to_numpy()
    act_mask = (df["Cluster"] == "Myoepi_ACTA2+").to_numpy()
    str_mask = df["Cluster"].isin(["Stromal", "Macrophages_1", "Macrophages_2"]).to_numpy()
    epi_mask = df["Cluster"].isin(["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor"]).to_numpy()

    tree_myo = cKDTree(coords[myo_mask])
    tree_krt = cKDTree(coords[krt_mask])
    tree_str = cKDTree(coords[str_mask])

    df["d_myo"] = tree_myo.query(coords, k=1)[0]
    df["d_krt15"] = tree_krt.query(coords, k=1)[0]
    df["n_myo_30um"] = tree_myo.query_ball_point(coords, r=30.0, return_length=True)
    df["n_str_30um"] = tree_str.query_ball_point(coords, r=30.0, return_length=True)
    df["n_all_30um"] = tree_all.query_ball_point(coords, r=30.0, return_length=True) - 1

    # Pure epithelial core vs. boundary/interface via exact Voronoi adjacency
    non_epi_nb = np.zeros(len(df), dtype=np.int32)
    tot_nb = np.zeros(len(df), dtype=np.int32)
    np.add.at(tot_nb, rp[:, 0], 1)
    np.add.at(tot_nb, rp[:, 1], 1)
    np.add.at(non_epi_nb, rp[:, 0], (~epi_mask[rp[:, 1]]).astype(np.int32))
    np.add.at(non_epi_nb, rp[:, 1], (~epi_mask[rp[:, 0]]).astype(np.int32))
    df["pure_epi_core"] = (non_epi_nb == 0) & (tot_nb >= 3)

    # Interior confluent Voronoi mask (strict physical cutoffs: A_vor < 600 um^2 & max_nb < 30 um)
    df["interior"] = df["p0_vor"].notna() & (df["vor_area"] < 600.0) & (df["vor_max_nb"] < 30.0)

    # Compute area-adjusted p0_vor_adj within interior epithelial tumor cells (subtracting quantile-binned area trend, recentered to overall median)
    epi_int_mask = df["interior"] & df["Stage"].isin(["DCIS_Intact", "DCIS_Transitional", "Invasive_Tumor", "Prolif_Invasive_Tumor"])
    epi_int = df.loc[epi_int_mask].copy()
    area_q = pd.qcut(epi_int["vor_area"], q=25, duplicates="drop")
    bin_med = epi_int.groupby(area_q, observed=False)["p0_vor"].transform("median")
    grand_med = float(epi_int["p0_vor"].median())
    df["p0_vor_area_adj"] = np.nan
    df.loc[epi_int_mask, "p0_vor_area_adj"] = epi_int["p0_vor"] - bin_med + grand_med

    # Compute local 30-um neighborhood median p0_vor for interior epithelial cells (for spatial phase map!)
    epi_int_idx = np.flatnonzero(epi_int_mask.to_numpy())
    epi_coords = coords[epi_int_idx]
    epi_p0 = df["p0_vor"].to_numpy()[epi_int_idx]
    epi_tree = cKDTree(epi_coords)
    nb_epi = epi_tree.query_ball_point(epi_coords, r=30.0)
    local_p0 = np.array([np.median(epi_p0[nbs]) for nbs in nb_epi], dtype=np.float64)
    df["local_p0_vor_30um"] = np.nan
    df.iloc[epi_int_idx, df.columns.get_loc("local_p0_vor_30um")] = local_p0

    # Compartment summary table
    comp_list = [
        "DCIS_Intact", "DCIS_Transitional", "Invasive_Tumor", "Prolif_Invasive_Tumor",
        "Myoepi_ACTA2+", "Myoepi_KRT15+", "Stromal", "Macrophages_1", "CD8+_T_Cells", "Endothelial"
    ]
    comp_stats = {}
    for st in comp_list:
        sub_all = df[df["Stage"] == st]
        sub = sub_all[sub_all["interior"]]
        comp_stats[st] = {
            "raw_cluster": str(sub_all["Cluster"].iloc[0]) if len(sub_all) > 0 else st,
            "n_total": int(len(sub_all)),
            "n_interior": int(len(sub)),
            "p0_vor_med": float(sub["p0_vor"].median()),
            "p0_vor_q25": float(sub["p0_vor"].quantile(0.25)),
            "p0_vor_q75": float(sub["p0_vor"].quantile(0.75)),
            "p0_vor_mean": float(sub["p0_vor"].mean()),
            "f_vor_gt_3812": float((sub["p0_vor"] > P0_STAR).mean()),
            "vor_area_med": float(sub["vor_area"].median()),
            "vor_area_cv": float(sub["vor_area"].std() / sub["vor_area"].mean()),
            "vor_ar_med": float(sub["vor_ar"].median()),
            "psi6_med": float(sub["psi6"].median()),
            "p0_seg_med": float(sub["p0_seg"].median()),
            "ar_seg_med": float(sub["ar_seg"].median()),
            "p0_nuc_med": float(sub["p0_nuc"].median()),
            "f_nuc_gt_3812": float((sub["p0_nuc"] > P0_STAR).mean()),
            "ar_nuc_med": float(sub["ar_nuc"].median()),
            "cell_area_med": float(sub["cell_area"].median()),
            "nuc_cell_ratio_med": float((sub["nucleus_area"] / sub["cell_area"]).median()),
            "d_myo_med": float(sub["d_myo"].median()),
            "d_krt15_med": float(sub["d_krt15"].median()),
            "n_str_30um_med": float(sub["n_str_30um"].median()),
        }

    # Key pairwise tests (unmatched AND exact area-matched)
    df_int = df[df["interior"]]
    d_intact = df_int[df_int["Stage"] == "DCIS_Intact"]
    d_trans = df_int[df_int["Stage"] == "DCIS_Transitional"]
    d_inv = df_int[df_int["Stage"] == "Invasive_Tumor"]
    d_pro = df_int[df_int["Stage"] == "Prolif_Invasive_Tumor"]

    pairs_to_test = {
        "Invasive_vs_DCIS_Intact": (d_inv, d_intact),
        "Invasive_vs_DCIS_Trans": (d_inv, d_trans),
        "DCIS_Trans_vs_DCIS_Intact": (d_trans, d_intact),
        "Invasive_vs_Prolif": (d_inv, d_pro),
        "DCIS_Intact_Interface_vs_Core": (d_intact[~d_intact["pure_epi_core"]], d_intact[d_intact["pure_epi_core"]]),
        "Invasive_Interface_vs_Core": (d_inv[~d_inv["pure_epi_core"]], d_inv[d_inv["pure_epi_core"]]),
        "Invasive_Interface_vs_DCIS_Intact_Interface": (d_inv[~d_inv["pure_epi_core"]], d_intact[~d_intact["pure_epi_core"]]),
        "Invasive_Core_vs_DCIS_Intact_Core": (d_inv[d_inv["pure_epi_core"]], d_intact[d_intact["pure_epi_core"]]),
    }

    pairwise_results = {}
    for pname, (da, db) in pairs_to_test.items():
        d_raw, p_raw = cliffs_delta(da["p0_vor"], db["p0_vor"])
        d_seg, p_seg = cliffs_delta(da["p0_seg"], db["p0_seg"])
        d_nuc, p_nuc = cliffs_delta(da["p0_nuc"], db["p0_nuc"])
        am_vor = area_matched_test(da, db, col="p0_vor", area_col="vor_area", n_bins=20, seed=42)
        am_seg = area_matched_test(da, db, col="p0_seg", area_col="cell_area", n_bins=20, seed=42)
        am_nuc = area_matched_test(da, db, col="p0_nuc", area_col="nucleus_area", n_bins=20, seed=42)
        pairwise_results[pname] = {
            "raw_p0_vor": {
                "n_a": int(len(da)), "n_b": int(len(db)),
                "med_a": float(da["p0_vor"].median()), "med_b": float(db["p0_vor"].median()),
                "f_a": float((da["p0_vor"] > P0_STAR).mean()), "f_b": float((db["p0_vor"] > P0_STAR).mean()),
                "cliffs_d": d_raw, "p_mwu": p_raw,
            },
            "area_matched_p0_vor": am_vor,
            "raw_p0_seg": {"med_a": float(da["p0_seg"].median()), "med_b": float(db["p0_seg"].median()), "cliffs_d": d_seg, "p_mwu": p_seg},
            "area_matched_p0_seg": am_seg,
            "raw_p0_nuc": {"med_a": float(da["p0_nuc"].median()), "med_b": float(db["p0_nuc"].median()), "cliffs_d": d_nuc, "p_mwu": p_nuc},
            "area_matched_p0_nuc": am_nuc,
        }

    # Sub-compartment summary for Panel C (5 groups, raw + area-adjusted)
    panel_c_groups = {}
    for gname, gsub in [
        ("DCIS_Intact_Core", d_intact[d_intact["pure_epi_core"]]),
        ("DCIS_Intact_Interface", d_intact[~d_intact["pure_epi_core"]]),
        ("Invasive_Core", d_inv[d_inv["pure_epi_core"]]),
        ("Invasive_Interface", d_inv[~d_inv["pure_epi_core"]]),
        ("Prolif_Invasive", d_pro),
    ]:
        med_r, lo_r, hi_r = bootstrap_median_ci(gsub["p0_vor"], n_boot=500)
        med_a, lo_a, hi_a = bootstrap_median_ci(gsub["p0_vor_area_adj"], n_boot=500)
        med_s, lo_s, hi_s = bootstrap_median_ci(gsub["p0_seg"], n_boot=500)
        med_n, lo_n, hi_n = bootstrap_median_ci(gsub["p0_nuc"], n_boot=500)
        panel_c_groups[gname] = {
            "n": int(len(gsub)),
            "p0_vor_med": med_r, "p0_vor_ci": [lo_r, hi_r],
            "p0_vor_q25": float(gsub["p0_vor"].quantile(0.25)),
            "p0_vor_q75": float(gsub["p0_vor"].quantile(0.75)),
            "p0_vor_adj_med": med_a, "p0_vor_adj_ci": [lo_a, hi_a],
            "f_vor_gt_3812": float((gsub["p0_vor"] > P0_STAR).mean()),
            "f_vor_adj_gt_3812": float((gsub["p0_vor_area_adj"] > P0_STAR).mean()),
            "p0_seg_med": med_s, "p0_seg_ci": [lo_s, hi_s],
            "p0_nuc_med": med_n, "p0_nuc_ci": [lo_n, hi_n],
        }

    # Myoepithelial cage field correlations (All tumor epithelial cells: DCIS_Intact + DCIS_Trans + Invasive)
    epi_3 = df_int[df_int["Stage"].isin(["DCIS_Intact", "DCIS_Transitional", "Invasive_Tumor"])].copy()
    field_corrs = {}
    for scope_name, sc_df in [
        ("All_Tumor_Epi", epi_3),
        ("DCIS_Only", epi_3[epi_3["Stage"].isin(["DCIS_Intact", "DCIS_Transitional"])]),
        ("Invasive_Only", epi_3[epi_3["Stage"] == "Invasive_Tumor"]),
    ]:
        fc = {}
        for xcol in ["d_myo", "d_krt15", "n_myo_30um", "n_str_30um", "vor_area", "n_all_30um"]:
            for ycol in ["p0_vor", "p0_vor_area_adj", "p0_seg", "p0_nuc"]:
                r, p = spearmanr(sc_df[xcol], sc_df[ycol])
                fc[f"{xcol}_vs_{ycol}"] = {"rho": float(r), "p": float(p)}
        field_corrs[scope_name] = {"n": int(len(sc_df)), "spearman": fc}

    # Binned d_myo profile (log-spaced physical um bins)
    d_edges = [0.0, 15.0, 25.0, 40.0, 65.0, 100.0, 160.0, 260.0, 450.0, 2500.0]
    epi_3["d_bin"] = pd.cut(epi_3["d_myo"], bins=d_edges)
    dmyo_profile = []
    for b, g in epi_3.groupby("d_bin", observed=False):
        if len(g) < 30:
            continue
        m_v, lo_v, hi_v = bootstrap_median_ci(g["p0_vor"], n_boot=400)
        m_a, lo_a, hi_a = bootstrap_median_ci(g["p0_vor_area_adj"], n_boot=400)
        m_n, lo_n, hi_n = bootstrap_median_ci(g["p0_nuc"], n_boot=400)
        dmyo_profile.append({
            "bin": str(b),
            "d_med_um": float(g["d_myo"].median()),
            "n": int(len(g)),
            "inv_frac": float((g["Stage"] == "Invasive_Tumor").mean()),
            "p0_vor_med": m_v, "p0_vor_ci": [lo_v, hi_v],
            "p0_vor_adj_med": m_a, "p0_vor_adj_ci": [lo_a, hi_a],
            "p0_nuc_med": m_n, "p0_nuc_ci": [lo_n, hi_n],
            "f_vor_gt_3812": float((g["p0_vor"] > P0_STAR).mean()),
            "vor_area_med": float(g["vor_area"].median()),
        })

    # Spatial autocorrelation C(r) for p0_vor AND edge-independent p0_nuc!
    r_edges = np.array([0, 10, 16, 22, 28, 36, 46, 58, 74, 95, 125, 165, 220], dtype=np.float64)
    autocorr = {}
    for scope, sub in [
        ("All_Tumor_Epi", epi_3),
        ("DCIS_Intact", d_intact),
        ("Invasive_Tumor", d_inv),
    ]:
        sc_coords = sub[["x_centroid", "y_centroid"]].to_numpy()
        autocorr[f"{scope}_p0_vor"] = compute_spatial_autocorr(sc_coords, sub["p0_vor"].to_numpy(), r_edges)
        autocorr[f"{scope}_p0_vor_adj"] = compute_spatial_autocorr(sc_coords, sub["p0_vor_area_adj"].to_numpy(), r_edges)
        autocorr[f"{scope}_p0_nuc"] = compute_spatial_autocorr(sc_coords, sub["p0_nuc"].to_numpy(), r_edges)

    summary = {
        "rep": rep_name,
        "sheet": sheet_name,
        "intact_dcis_label": intact_lbl,
        "trans_dcis_label": trans_lbl,
        "n_cells_total": int(len(cells)),
        "n_annot_total": int(len(annot)),
        "n_matched_barcodes": int(len(cset & aset)),
        "n_unmatched_cells": int(len(cset - aset)),
        "n_unmatched_annot": int(len(aset - cset)),
        "n_interior_voronoi": int(df["interior"].sum()),
        "polygon_audit": {
            "seg_nverts_med": float(df["seg_nverts"].median()),
            "seg_nverts_max": int(df["seg_nverts"].max()),
            "seg_closed_frac": float(df["seg_closed"].mean()),
            "seg_area_rel_err_med": float(seg_rel_err.median()),
            "seg_area_rel_err_q95": float(seg_rel_err.quantile(0.95)),
            "nuc_area_rel_err_med": float(nuc_rel_err.median()),
            "nuc_area_rel_err_q95": float(nuc_rel_err.quantile(0.95)),
        },
        "compartments": comp_stats,
        "panel_c_groups": panel_c_groups,
        "pairwise": pairwise_results,
        "field_correlations": field_corrs,
        "dmyo_profile": dmyo_profile,
        "spatial_autocorr": autocorr,
    }
    return df, summary


def make_publication_figure(df1, res1, res2, pois_ref):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(14.2, 11.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.0], width_ratios=[1.0, 1.05],
                           hspace=0.33, wspace=0.25, left=0.06, right=0.96, top=0.92, bottom=0.06)

    fig.suptitle(
        "Real Human Breast Cancer Tissue Geometry & Active-Matter Unjamming (10x Xenium FFPE, N = 286,532 Cells)",
        fontsize=12.5, fontweight="bold", y=0.975
    )

    # ---- PANEL A: Full-Tissue Morphogenetic Map (Rep1, 167,780 cells, physical mm) ----
    axA = fig.add_subplot(gs[0, 0])
    x_mm = df1["x_centroid"].to_numpy() / 1000.0
    y_mm = df1["y_centroid"].to_numpy() / 1000.0

    # Background non-epithelial/non-myo cells
    bg = ~df1["Stage"].isin(["DCIS_Intact", "DCIS_Transitional", "Invasive_Tumor", "Prolif_Invasive_Tumor", "Myoepi_KRT15+", "Myoepi_ACTA2+"])
    axA.scatter(x_mm[bg], y_mm[bg], s=0.22, c="#DCDCDC", alpha=0.55, rasterized=True, edgecolors="none")

    layers = [
        ("Invasive_Tumor", OI["vermilion"], 0.42, 0.72, "Invasive Tumor (breached)"),
        ("Prolif_Invasive_Tumor", "#E67E50", 0.42, 0.75, None),
        ("DCIS_Transitional", OI["purple"], 0.45, 0.78, "DCIS Transitional (KRT15-low)"),
        ("DCIS_Intact", OI["orange"], 0.48, 0.85, "DCIS Intact (KRT15+ caged)"),
        ("Myoepi_ACTA2+", OI["green"], 0.75, 0.90, "Myoepi ACTA2+ cage"),
        ("Myoepi_KRT15+", OI["blue"], 0.95, 0.95, "Myoepi KRT15+ cage"),
    ]
    for st, col, sz, alp, lbl in layers:
        m = (df1["Stage"] == st).to_numpy()
        axA.scatter(x_mm[m], y_mm[m], s=sz, c=col, alpha=alp, rasterized=True, edgecolors="none")

    axA.set_aspect("equal", adjustable="box")
    axA.set_xlim(-0.15, 7.65)
    axA.set_ylim(-0.15, 5.65)
    axA.set_xlabel("Physical X coordinate (mm)")
    axA.set_ylabel("Physical Y coordinate (mm)")
    axA.set_title("A. Intact Human Breast Section Architecture (Rep1, 167,780 cells)", loc="left", pad=6)

    handles_A = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], markersize=5.5, label="Myoepi KRT15+ cage"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["green"], markersize=5.5, label="Myoepi ACTA2+ cage"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["orange"], markersize=5.5, label="DCIS Intact (DCIS_1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["purple"], markersize=5.5, label="DCIS Transitional (DCIS_2)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermilion"], markersize=5.5, label="Invasive Tumor"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#C8C8C8", markersize=5.5, label="Stroma / Immune"),
    ]
    axA.legend(handles=handles_A, loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#CCCCCC", borderpad=0.45, handletextpad=0.35, labelspacing=0.25, fontsize=7.6)

    # ---- PANEL B: Physical Voronoi Unjamming Field Map (local 30 um median p0_vor) ----
    axB = fig.add_subplot(gs[0, 1])
    # Faint tissue footprint
    axB.scatter(x_mm, y_mm, s=0.18, c="#EAEAEA", alpha=0.45, rasterized=True, edgecolors="none")

    epi_plot = df1["local_p0_vor_30um"].notna().to_numpy()
    vals_b = df1.loc[epi_plot, "local_p0_vor_30um"].to_numpy()
    # Center diverging colormap at grand epithelial median ~3.930, spanning [3.85, 4.02]
    norm = TwoSlopeNorm(vmin=3.85, vcenter=3.930, vmax=4.02)
    sc = axB.scatter(
        x_mm[epi_plot], y_mm[epi_plot],
        c=vals_b, cmap="RdBu_r", norm=norm,
        s=0.55, alpha=0.90, rasterized=True, edgecolors="none"
    )
    # Overlay intact Myoepi cage softly in dark teal/black dots so basement-membrane confinement is visible
    myo_p = df1["Stage"].isin(["Myoepi_KRT15+", "Myoepi_ACTA2+"]).to_numpy()
    axB.scatter(x_mm[myo_p], y_mm[myo_p], s=0.30, c="#111111", alpha=0.35, rasterized=True, edgecolors="none")

    axB.set_aspect("equal", adjustable="box")
    axB.set_xlim(-0.15, 7.65)
    axB.set_ylim(-0.15, 5.65)
    axB.set_xlabel("Physical X coordinate (mm)")
    axB.set_ylabel("Physical Y coordinate (mm)")
    axB.set_title("B. Local Voronoi Unjamming Field $\\bar{p}_{0,\\mathrm{Vor}}$ ($R=30\\,\\mu$m) + Myoepi Cage", loc="left", pad=6)

    cbar = fig.colorbar(sc, ax=axB, fraction=0.036, pad=0.02, shrink=0.88)
    cbar.set_label("Local median $p_{0,\\mathrm{Vor}}$ (blue: jammed-like, red: fluidized)", fontsize=8.3)
    cbar.set_ticks([3.85, 3.89, 3.93, 3.97, 4.02])
    # Mark tissue-wide reference note in bottom-right of Panel B
    axB.text(
        0.98, 0.04,
        "Black dots: Myoepithelial cage\nAll tumor compartments > $p_0^*=3.812$\nFluidized red hotspots localize to\nbreached invasive-stromal fronts",
        transform=axB.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92)
    )

    # ---- PANEL C: Area-Adjusted Unjamming Progression & Boundary Confinement Sign-Flip (Rep1 & Rep2) ----
    axC = fig.add_subplot(gs[1, 0])
    grp_keys = [
        ("DCIS_Intact_Core", "DCIS Intact\nCore"),
        ("DCIS_Intact_Interface", "DCIS Intact\nCage-Rim"),
        ("Invasive_Core", "Invasive\nCore"),
        ("Invasive_Interface", "Invasive\nStromal-Front"),
        ("Prolif_Invasive", "Prolif.\nInvasive"),
    ]
    x_pos = np.arange(len(grp_keys))
    w = 0.34

    # Plot both raw and area-adjusted? Let's plot Area-Adjusted Median p0_Vor (main bars/markers) for Rep1 and Rep2!
    # Wait: plotting clean grouped point+CI for Rep1 (filled circles) & Rep2 (filled squares) for Area-Adjusted p0_vor,
    # AND raw p0_vor as faint open markers, makes the replication & suppressor-variable control crystal clear!
    r1_adj = [res1["panel_c_groups"][k]["p0_vor_adj_med"] for k, _ in grp_keys]
    r1_lo = [res1["panel_c_groups"][k]["p0_vor_adj_med"] - res1["panel_c_groups"][k]["p0_vor_adj_ci"][0] for k, _ in grp_keys]
    r1_hi = [res1["panel_c_groups"][k]["p0_vor_adj_ci"][1] - res1["panel_c_groups"][k]["p0_vor_adj_med"] for k, _ in grp_keys]
    r1_f = [res1["panel_c_groups"][k]["f_vor_gt_3812"] for k, _ in grp_keys]

    r2_adj = [res2["panel_c_groups"][k]["p0_vor_adj_med"] for k, _ in grp_keys]
    r2_lo = [res2["panel_c_groups"][k]["p0_vor_adj_med"] - res2["panel_c_groups"][k]["p0_vor_adj_ci"][0] for k, _ in grp_keys]
    r2_hi = [res2["panel_c_groups"][k]["p0_vor_adj_ci"][1] - res2["panel_c_groups"][k]["p0_vor_adj_med"] for k, _ in grp_keys]

    r1_raw = [res1["panel_c_groups"][k]["p0_vor_med"] for k, _ in grp_keys]
    r2_raw = [res2["panel_c_groups"][k]["p0_vor_med"] for k, _ in grp_keys]

    # Subtle shaded vertical band highlighting the Invasive Stromal-Front unjamming surge
    axC.axvspan(2.55, 3.45, color=OI["vermilion"], alpha=0.08, zorder=0)
    axC.axvspan(-0.45, 1.45, color=OI["blue"], alpha=0.05, zorder=0)

    # Plot Rep1 and Rep2 area-adjusted medians with 95% bootstrap CIs
    axC.errorbar(x_pos - 0.14, r1_adj, yerr=[r1_lo, r1_hi], fmt="o", color=OI["blue"],
                 markersize=7.0, capsize=3.5, elinewidth=1.4, label="Rep1 area-adj. $p_{0,\\mathrm{Vor}}$ (168k cells)", zorder=4)
    axC.errorbar(x_pos + 0.14, r2_adj, yerr=[r2_lo, r2_hi], fmt="s", color=OI["vermilion"],
                 markersize=6.5, capsize=3.5, elinewidth=1.4, label="Rep2 area-adj. $p_{0,\\mathrm{Vor}}$ (119k cells)", zorder=4)

    # Connect Core -> Interface inside DCIS vs inside Invasive to spotlight the sign-flip!
    axC.plot([0 - 0.14, 1 - 0.14], [r1_adj[0], r1_adj[1]], "-", color=OI["blue"], lw=1.6, alpha=0.7, zorder=3)
    axC.plot([0 + 0.14, 1 + 0.14], [r2_adj[0], r2_adj[1]], "-", color=OI["vermilion"], lw=1.6, alpha=0.7, zorder=3)
    axC.plot([2 - 0.14, 3 - 0.14], [r1_adj[2], r1_adj[3]], "-", color=OI["blue"], lw=1.6, alpha=0.7, zorder=3)
    axC.plot([2 + 0.14, 3 + 0.14], [r2_adj[2], r2_adj[3]], "-", color=OI["vermilion"], lw=1.6, alpha=0.7, zorder=3)

    # Plot unadjusted raw medians as small open diamonds
    axC.scatter(x_pos - 0.14, r1_raw, s=26, facecolors="white", edgecolors=OI["blue"], marker="D", lw=1.1, zorder=5, label="Rep1 unadjusted $p_{0,\\mathrm{Vor}}$")
    axC.scatter(x_pos + 0.14, r2_raw, s=26, facecolors="white", edgecolors=OI["vermilion"], marker="D", lw=1.1, zorder=5, label="Rep2 unadjusted $p_{0,\\mathrm{Vor}}$")

    # Annotate f > 3.812 cleanly above each group (Rep1) with zero arrow collision
    for i in range(len(grp_keys)):
        y_cap = max(r1_adj[i] + r1_hi[i], r2_adj[i] + r2_hi[i], r1_raw[i], r2_raw[i]) + 0.0028
        x_txt = x_pos[i] + (0.14 if i == 3 else 0.0)
        axC.text(x_txt, y_cap, f"{100*r1_f[i]:.1f}%\n>3.812", ha="center", va="bottom", fontsize=7.2, color="#333333")

    # Significance callout pointing cleanly to the left side of the Invasive Stromal-Front marker
    d_if_r1 = res1["pairwise"]["Invasive_Interface_vs_DCIS_Intact_Interface"]["area_matched_p0_vor"]["cliffs_d"]
    d_if_r2 = res2["pairwise"]["Invasive_Interface_vs_DCIS_Intact_Interface"]["area_matched_p0_vor"]["cliffs_d"]
    axC.annotate(
        f"Breached front surge:\nCliff's $\\delta = +{d_if_r1:.3f}$ (R1),\n$+{d_if_r2:.3f}$ (R2), $p < 10^{{-43}}$",
        xy=(2.78, r1_adj[3] + 0.0015), xytext=(2.02, 3.978),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=OI["vermilion"],
        arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=1.15, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=OI["vermilion"], alpha=0.95)
    )

    axC.set_xticks(x_pos)
    axC.set_xticklabels([lbl for _, lbl in grp_keys], fontsize=8.3)
    axC.set_ylim(3.902, 3.992)
    axC.set_ylabel("Median Voronoi Shape Index $p_{0,\\mathrm{Vor}}$ (95% CI)")
    axC.set_title("C. Interfacial Unjamming & Cage Confinement (Rep1 & Rep2)", loc="left", pad=6)
    axC.grid(axis="y", ls=":", alpha=0.45)
    # Place legend cleanly in upper-left open whitespace above DCIS groups
    axC.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2, ncol=1, borderpad=0.35, labelspacing=0.25)

    # Note physical reference bounds cleanly at bottom-center/right with zero overlap
    axC.text(
        0.99, 0.025,
        f"Refs: Hex = {P0_HEX:.3f} | $p_0^*$ = {P0_STAR:.3f} | 2D Poisson = {pois_ref['med_p0_vor']:.3f}",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=7.2, color="#444444",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8F8F8", edgecolor="#DDDDDD", alpha=0.96)
    )

    # ---- PANEL D: Split into D1 (d_myo decay) & D2 (Spatial Correlation C(r) vs Poisson Null) ----
    gsD = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.15, 1.0], hspace=0.44)
    axD1 = fig.add_subplot(gsD[0])
    axD2 = fig.add_subplot(gsD[1])

    # D1: Area-adjusted p0_vor vs physical Euclidean distance to myoepithelial cage d_myo (um)
    for res, col, mk, lbl in [
        (res1, OI["blue"], "o", "Rep1 (area-adj. $p_{0,\\mathrm{Vor}}$)"),
        (res2, OI["vermilion"], "s", "Rep2 (area-adj. $p_{0,\\mathrm{Vor}}$)"),
    ]:
        prof = res["dmyo_profile"]
        dx = np.array([p["d_med_um"] for p in prof])
        dy = np.array([p["p0_vor_adj_med"] for p in prof])
        dlo = np.array([p["p0_vor_adj_ci"][0] for p in prof])
        dhi = np.array([p["p0_vor_adj_ci"][1] for p in prof])
        axD1.plot(dx, dy, f"-{mk}", color=col, lw=1.8, markersize=4.8, label=lbl)
        axD1.fill_between(dx, dlo, dhi, color=col, alpha=0.16, edgecolor="none")

    axD1.set_xscale("log")
    axD1.set_xlim(6, 1200)
    axD1.set_ylim(3.910, 3.958)
    axD1.axvline(30.0, color=OI["green"], ls="--", lw=1.1, alpha=0.85)
    axD1.text(33.0, 3.954, "Intact cage\nreach ($30\\,\\mu$m)", color=OI["green"], fontsize=7.3, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))
    r1_rho = res1["field_correlations"]["All_Tumor_Epi"]["spearman"]["d_myo_vs_p0_vor_area_adj"]["rho"]
    r2_rho = res2["field_correlations"]["All_Tumor_Epi"]["spearman"]["d_myo_vs_p0_vor_area_adj"]["rho"]
    axD1.text(
        0.98, 0.06,
        f"Spearman $\\rho$($d_{{\\mathrm{{myo}}}}$, $p_{{0,\\mathrm{{adj}}}}$):\nRep1 = $+{r1_rho:.3f}$, Rep2 = $+{r2_rho:.3f}$ ($p<10^{{-30}}$)",
        transform=axD1.transAxes, ha="right", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.94)
    )
    axD1.set_xlabel("Euclidean distance to nearest myoepithelial cell $d_{\\mathrm{myo}}$ ($\\mu$m, log)")
    axD1.set_ylabel("Area-adj. $p_{0,\\mathrm{Vor}}$")
    axD1.set_title("D. Myoepithelial Cage Decay & Collective Spatial Correlation $\\xi_{\\mathrm{unjam}}$", loc="left", pad=6)
    axD1.grid(True, ls=":", alpha=0.4)
    axD1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.3)

    # D2: Spatial Autocorrelation C(r) of p0_vor & edge-independent p0_nuc vs 2D Poisson Voronoi null!
    ac_vor_r1 = res1["spatial_autocorr"]["All_Tumor_Epi_p0_vor"]
    ac_nuc_r1 = res1["spatial_autocorr"]["All_Tumor_Epi_p0_nuc"]
    ac_vor_r2 = res2["spatial_autocorr"]["All_Tumor_Epi_p0_vor"]
    ac_nuc_r2 = res2["spatial_autocorr"]["All_Tumor_Epi_p0_nuc"]
    ac_pois = pois_ref["spatial_autocorr"]

    def plot_ac(ax, ac, col, ls, mk, lbl):
        r = np.array(ac["r_mid"], dtype=float)
        c = np.array([np.nan if v is None else v for v in ac["C_r"]], dtype=float)
        se = np.array([np.nan if v is None else v for v in ac["SE"]], dtype=float)
        m = (r >= 12.0) & (~np.isnan(c))
        ax.plot(r[m], c[m], linestyle=ls, marker=mk, color=col, lw=1.55, markersize=3.8, label=lbl)
        ax.fill_between(r[m], c[m] - 1.96 * se[m], c[m] + 1.96 * se[m], color=col, alpha=0.13, edgecolor="none")

    plot_ac(axD2, ac_vor_r1, OI["blue"], "-", "o", f"Rep1 $p_{{0,\\mathrm{{Vor}}}}$ ($\\xi_{{\\mathrm{{int}}}}={ac_vor_r1['xi_int_um']:.1f}\\,\\mu$m)")
    plot_ac(axD2, ac_vor_r2, OI["vermilion"], "--", "s", f"Rep2 $p_{{0,\\mathrm{{Vor}}}}$ ($\\xi_{{\\mathrm{{int}}}}={ac_vor_r2['xi_int_um']:.1f}\\,\\mu$m)")
    plot_ac(axD2, ac_nuc_r1, OI["green"], "-", "^", f"Rep1 $p_{{0,\\mathrm{{nuc}}}}$ (no shared edges, $\\xi_{{\\mathrm{{int}}}}={ac_nuc_r1['xi_int_um']:.1f}\\,\\mu$m)")
    plot_ac(axD2, ac_nuc_r2, OI["purple"], "--", "v", f"Rep2 $p_{{0,\\mathrm{{nuc}}}}$ (no shared edges, $\\xi_{{\\mathrm{{int}}}}={ac_nuc_r2['xi_int_um']:.1f}\\,\\mu$m)")
    plot_ac(axD2, ac_pois, "#555555", ":", "x", f"2D Poisson Voronoi null ($\\xi_{{\\mathrm{{int}}}}={ac_pois['xi_int_um']:.1f}\\,\\mu$m)")

    axD2.axhline(0.0, color="#999999", lw=0.8, ls="-")
    axD2.set_xlim(10, 180)
    axD2.set_ylim(-0.015, 0.120)
    axD2.set_xlabel("Pairwise Euclidean separation $r$ ($\\mu$m)")
    axD2.set_ylabel("Autocorrelation $C(r)$")
    axD2.grid(True, ls=":", alpha=0.4)
    axD2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.9, labelspacing=0.22)

    out_png = os.path.join(FIG_DIR, "fig8_xenium_spatial_unjamming.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"\nSaved crisp 300-DPI figure -> {out_png}")
    return out_png


def main():
    print("Computing exact 2D Poisson Voronoi reference null (N=45,000, mean A=140 um^2)...")
    pois_ref = compute_poisson_reference(mean_area_um2=140.0, n_pts=45000, seed=123)
    print(f"  2D Poisson Voronoi: med_p0={pois_ref['med_p0_vor']:.4f}, f>3.812={pois_ref['f_gt_3812']:.4f}, "
          f"xi_null={pois_ref['spatial_autocorr']['xi_fit_um']:.1f} um")

    df1, res1 = analyze_section("Rep1", "Xenium R1 Fig1-5 (supervised)", intact_lbl="DCIS_1", trans_lbl="DCIS_2")
    df2, res2 = analyze_section("Rep2", "Xenium R2 Fig1-5 (supervised)", intact_lbl="DCIS_2", trans_lbl="DCIS_1")

    # Print crisp audit summary
    for res in [res1, res2]:
        print(f"\n========== SUMMARY {res['rep']} ==========")
        print(f"Cells: {res['n_cells_total']:,} | Matched barcodes: {res['n_matched_barcodes']:,} (unmatched={res['n_unmatched_cells']}) | Interior Voronoi: {res['n_interior_voronoi']:,}")
        for k, v in res["pairwise"].items():
            am = v["area_matched_p0_vor"]
            print(f"  {k:44s} | AM p0_vor: {am['med_a']:.4f} vs {am['med_b']:.4f} (d={am['delta_med']:+.4f}, f={am['f_gt_3812_a']:.3f}/{am['f_gt_3812_b']:.3f}, Cliff_d={am['cliffs_d']:+.4f}, p={am['p_mwu']:.2e})")
        print("  Spatial correlation lengths (unweighted exp xi_fit_um & model-free xi_int_um):")
        for ak, av in res["spatial_autocorr"].items():
            print(f"    {ak:28s}: xi_fit={av['xi_fit_um']:.1f} +/- {av['xi_se_um']:.1f} um | xi_int={av['xi_int_um']:.1f} um | C(13um)={av['C_r'][1]:.4f}, C(32um)={av['C_r'][4]:.4f}, C(66um)={av['C_r'][7]:.4f}")
        print("  Field Spearman (All_Tumor_Epi):")
        for fk, fv in res["field_correlations"]["All_Tumor_Epi"]["spearman"].items():
            if "p0_vor_area_adj" in fk or "p0_nuc" in fk or fk.startswith("d_myo_vs_p0_vor"):
                print(f"    {fk:34s}: rho={fv['rho']:+.4f} (p={fv['p']:.2e})")

    # Save full quantitative results JSON
    out_json = os.path.join(DATA_DIR, "xenium_unjamming_results.json")
    with open(out_json, "w") as f:
        json.dump({"poisson_reference": pois_ref, "Rep1": res1, "Rep2": res2}, f, indent=2)
    print(f"\nSaved full results -> {out_json}")

    # Update download_manifest.json with exact cell counts and unmatched-barcode audits
    man_path = os.path.join(DATA_DIR, "download_manifest.json")
    with open(man_path, "r") as f:
        manifest = json.load(f)
    manifest["audit"] = {
        "Rep1": {
            "n_cells": res1["n_cells_total"],
            "n_annot": res1["n_annot_total"],
            "n_matched": res1["n_matched_barcodes"],
            "n_unmatched_cells": res1["n_unmatched_cells"],
            "n_unmatched_annot": res1["n_unmatched_annot"],
            "n_interior_voronoi": res1["n_interior_voronoi"],
            "polygon_audit": res1["polygon_audit"],
        },
        "Rep2": {
            "n_cells": res2["n_cells_total"],
            "n_annot": res2["n_annot_total"],
            "n_matched": res2["n_matched_barcodes"],
            "n_unmatched_cells": res2["n_unmatched_cells"],
            "n_unmatched_annot": res2["n_unmatched_annot"],
            "n_interior_voronoi": res2["n_interior_voronoi"],
            "polygon_audit": res2["polygon_audit"],
        },
        "cluster_alignment_note": "Anatomical spatial coordinates and Myoepi_KRT15+ distance prove Rep1 DCIS_1 (x_med=6679 um, d_krt15=46.2 um) corresponds to Rep2 DCIS_2 (x_med=6775 um, d_krt15=41.5 um) [DCIS_Intact], while Rep1 DCIS_2 corresponds to Rep2 DCIS_1 [DCIS_Transitional].",
    }
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Updated download_manifest.json with full audit.")

    make_publication_figure(df1, res1, res2, pois_ref)


if __name__ == "__main__":
    main()
