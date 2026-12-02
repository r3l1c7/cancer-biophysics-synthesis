import os
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
XLSX = os.path.join(DATA_DIR, "Cell_Barcode_Type_Matrices.xlsx")

def polygon_metrics(bounds_csv):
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
    # Polygon aspect ratio via 2nd central moment of vertices (drop duplicate last vertex if closed)
    # Use vectorized vertex covariance
    # Drop last vertex of each closed polygon
    keep = np.ones(len(cid), dtype=bool)
    closed = (vx[starts] == vx[ends - 1]) & (vy[starts] == vy[ends - 1])
    keep[ends[closed] - 1] = False
    cid_k = cid[keep]
    vx_k = vx[keep]
    vy_k = vy[keep]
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
    })

def compute_voronoi_metrics(coords):
    """Exact 2D Voronoi polygon area, perimeter, p0_Vor, n_edges, max_vdist (um), max_neighbor_dist (um)."""
    n = len(coords)
    vor = Voronoi(coords)
    verts = vor.vertices
    regions = vor.regions
    point_region = vor.point_region

    # Build max ridge neighbor distance per point from ridge_points
    rp = vor.ridge_points
    rdist = np.hypot(coords[rp[:, 0], 0] - coords[rp[:, 1], 0],
                     coords[rp[:, 0], 1] - coords[rp[:, 1], 1])
    max_nb_dist = np.zeros(n, dtype=np.float64)
    min_nb_dist = np.full(n, np.inf, dtype=np.float64)
    np.maximum.at(max_nb_dist, rp[:, 0], rdist)
    np.maximum.at(max_nb_dist, rp[:, 1], rdist)
    np.minimum.at(min_nb_dist, rp[:, 0], rdist)
    np.minimum.at(min_nb_dist, rp[:, 1], rdist)

    area = np.full(n, np.nan)
    perim = np.full(n, np.nan)
    p0 = np.full(n, np.nan)
    n_edges = np.zeros(n, dtype=np.int32)
    max_vdist = np.full(n, np.nan)
    ar_vor = np.full(n, np.nan)

    for i in range(n):
        reg = regions[point_region[i]]
        if not reg or (-1 in reg) or len(reg) < 3:
            continue
        pts = verts[reg]
        # Order vertices counterclockwise around centroid of vertices (Voronoi regions are convex!)
        cx = pts[:, 0].mean()
        cy = pts[:, 1].mean()
        ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        order = np.argsort(ang)
        pts = pts[order]

        x = pts[:, 0]
        y = pts[:, 1]
        xn = np.roll(x, -1)
        yn = np.roll(y, -1)
        a = 0.5 * abs(np.dot(x, yn) - np.dot(xn, y))
        p = np.sum(np.hypot(xn - x, yn - y))
        area[i] = a
        perim[i] = p
        if a > 1e-12:
            p0[i] = p / np.sqrt(a)
        n_edges[i] = len(reg)
        max_vdist[i] = np.max(np.hypot(x - coords[i, 0], y - coords[i, 1]))

        # Exact polygon inertia tensor (area-weighted) for Voronoi polygon aspect ratio
        # Using centroid of polygon
        cross = x * yn - xn * y
        signed_a = 0.5 * np.sum(cross)
        if abs(signed_a) > 1e-12:
            gx = np.sum((x + xn) * cross) / (6.0 * signed_a)
            gy = np.sum((y + yn) * cross) / (6.0 * signed_a)
            dx = x - gx
            dy = y - gy
            dxn = xn - gx
            dyn = yn - gy
            c2 = dx * dyn - dxn * dy
            ixx = np.sum((dy * dy + dy * dyn + dyn * dyn) * c2) / 12.0
            iyy = np.sum((dx * dx + dx * dxn + dxn * dxn) * c2) / 12.0
            ixy = np.sum((dx * dyn + 2.0 * dx * dy + 2.0 * dxn * dyn + dxn * dy) * c2) / 24.0
            # Note: variance matrix Cov_xx = Iyy / A, Cov_yy = Ixx / A, Cov_xy = Ixy / A
            sgn = 1.0 if signed_a > 0 else -1.0
            vxx = sgn * iyy / abs(signed_a)
            vyy = sgn * ixx / abs(signed_a)
            vxy = sgn * ixy / abs(signed_a)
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
        "vor_edges": n_edges,
        "vor_max_vdist": max_vdist,
        "vor_max_nb_dist": max_nb_dist,
        "vor_min_nb_dist": min_nb_dist,
        "vor_ar": ar_vor,
    })

for rep, sheet in [("Rep1", "Xenium R1 Fig1-5 (supervised)"), ("Rep2", "Xenium R2 Fig1-5 (supervised)")]:
    print(f"\n================ {rep} DIAGNOSTIC ================")
    cells = pd.read_csv(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cells.csv.gz"))
    annot = pd.read_excel(XLSX, sheet_name=sheet).rename(columns={"Barcode": "cell_id"})
    df = cells.merge(annot, on="cell_id", how="inner")

    cpoly = polygon_metrics(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cell_boundaries.csv.gz"))
    cpoly = cpoly.rename(columns={"poly_area": "seg_poly_area", "poly_perim": "seg_perim", "p0": "p0_seg", "ar": "ar_seg"})
    npoly = polygon_metrics(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_nucleus_boundaries.csv.gz"))
    npoly = npoly.rename(columns={"poly_area": "nuc_poly_area", "poly_perim": "nuc_perim", "p0": "p0_nuc", "ar": "ar_nuc"})
    df = df.merge(cpoly, on="cell_id").merge(npoly, on="cell_id")

    # Audit top 5 area discrepancy cells
    rel_err = np.abs(df["seg_poly_area"] - df["cell_area"]) / np.maximum(df["cell_area"], 1e-12)
    print(f"Seg area rel_err quantiles: q50={rel_err.quantile(0.5):.4f}, q95={rel_err.quantile(0.95):.4f}, q99={rel_err.quantile(0.99):.4f}, max={rel_err.max():.4f}")
    worst = df.loc[rel_err.nlargest(5).index, ["cell_id", "Cluster", "cell_area", "seg_poly_area", "p0_seg"]]
    print("Top 5 area discrepancy cells:\n", worst.to_string(index=False))

    vor_df = compute_voronoi_metrics(df[["x_centroid", "y_centroid"]].to_numpy())
    df = pd.concat([df, vor_df], axis=1)

    # Filter interior confluent cells: finite Voronoi, vor_area < 600 um^2, vor_max_nb_dist < 30 um
    mask_strict = (df["p0_vor"].notna()) & (df["vor_area"] < 600.0) & (df["vor_max_nb_dist"] < 30.0)
    mask_mid = (df["p0_vor"].notna()) & (df["vor_area"] < 600.0) & (df["vor_max_vdist"] < 25.0)
    mask_loose = (df["p0_vor"].notna()) & (df["vor_area"] < 1000.0) & (df["vor_max_nb_dist"] < 40.0)
    print(f"Interior mask counts: strict(A<600,nb<30)={mask_strict.sum()}/{len(df)} ({100*mask_strict.mean():.1f}%), "
          f"mid(A<600,v<25)={mask_mid.sum()} ({100*mask_mid.mean():.1f}%), loose={mask_loose.sum()} ({100*mask_loose.mean():.1f}%)")

    clusters = ["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Stromal", "Macrophages_1", "CD8+_T_Cells", "Endothelial"]
    print("\n--- STRICT INTERIOR (vor_area<600, max_nb<30 um) ---")
    hdr = f"{'Cluster':22s} | {'N_tot':6s} | {'N_int':6s} | {'med_p0Vor':9s} | {'f>3.812':7s} | {'med_vorA':8s} | {'med_vorAR':9s} | {'med_p0Seg':9s} | {'med_p0Nuc':9s} | {'med_cellA':9s}"
    print(hdr)
    print("-" * len(hdr))
    for cl in clusters:
        sub_all = df[df["Cluster"] == cl]
        sub = sub_all[mask_strict.loc[sub_all.index]]
        if len(sub) == 0:
            continue
        print(f"{cl:22s} | {len(sub_all):6d} | {len(sub):6d} | {sub['p0_vor'].median():9.4f} | {(sub['p0_vor']>3.812).mean():7.4f} | {sub['vor_area'].median():8.1f} | {sub['vor_ar'].median():9.4f} | {sub['p0_seg'].median():9.4f} | {sub['p0_nuc'].median():9.4f} | {sub['cell_area'].median():9.1f}")

    print("\n--- LOOSE INTERIOR (vor_area<1000, max_nb<40 um) ---")
    for cl in ["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Stromal"]:
        sub_all = df[df["Cluster"] == cl]
        sub = sub_all[mask_loose.loc[sub_all.index]]
        print(f"{cl:22s} | {len(sub_all):6d} | {len(sub):6d} | med_p0Vor={sub['p0_vor'].median():.4f} | f>3.812={(sub['p0_vor']>3.812).mean():.4f} | med_vorA={sub['vor_area'].median():.1f}")

    print("\n--- ALL CELLS (unfiltered p0_seg, p0_nuc, cell_area, nuc/cell) ---")
    for cl in ["DCIS_1", "DCIS_2", "Invasive_Tumor", "Prolif_Invasive_Tumor", "Myoepi_ACTA2+", "Myoepi_KRT15+", "Stromal"]:
        sub = df[df["Cluster"] == cl]
        nc_ratio = (sub["nucleus_area"] / sub["cell_area"]).median()
        print(f"{cl:22s} | N={len(sub):6d} | p0_seg={sub['p0_seg'].median():.4f} | ar_seg={sub['ar_seg'].median():.4f} | p0_nuc={sub['p0_nuc'].median():.4f} | ar_nuc={sub['ar_nuc'].median():.4f} | nuc/cell={nc_ratio:.3f}")
