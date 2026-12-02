import os
import json
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\xenium"
XLSX = os.path.join(DATA_DIR, "Cell_Barcode_Type_Matrices.xlsx")

def compute_polygon_geom(bounds_csv):
    df = pd.read_csv(bounds_csv)
    # Check ordering and grouping
    cid = df["cell_id"].to_numpy()
    vx = df["vertex_x"].to_numpy(dtype=np.float64)
    vy = df["vertex_y"].to_numpy(dtype=np.float64)

    # Verify contiguous cell_id blocks
    change = np.flatnonzero(np.diff(cid) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(cid)]))
    block_cids = cid[starts]
    n_unique = len(np.unique(cid))
    is_contiguous = (len(block_cids) == n_unique)

    # Check closure
    x0, y0 = vx[starts], vy[starts]
    x1, y1 = vx[ends - 1], vy[ends - 1]
    closed_mask = (x0 == x1) & (y0 == y1)
    n_closed = int(np.sum(closed_mask))
    n_blocks = len(starts)

    # Vectorized Shoelace and perimeter
    # Next vertex within each polygon: shift by -1, but at end-1 wrap to start
    nxt_idx = np.arange(len(cid)) + 1
    nxt_idx[ends - 1] = starts

    dx = vx[nxt_idx] - vx
    dy = vy[nxt_idx] - vy
    seg_len = np.hypot(dx, dy)
    cross = vx * vy[nxt_idx] - vx[nxt_idx] * vy

    # Sum per block using add.reduceat
    perim = np.add.reduceat(seg_len, starts)
    area = 0.5 * np.abs(np.add.reduceat(cross, starts))
    n_verts = ends - starts

    # Also compute exact 2D inertia tensor / aspect ratio from polygon vertices (excluding duplicate closing vertex)
    # and bounding box / convex hull check later
    out = pd.DataFrame({
        "cell_id": block_cids,
        "poly_area": area,
        "poly_perim": perim,
        "poly_nverts": n_verts,
        "poly_closed": closed_mask,
    })
    return out, is_contiguous, n_blocks, n_unique, n_closed

for rep, sheet in [("Rep1", "Xenium R1 Fig1-5 (supervised)"), ("Rep2", "Xenium R2 Fig1-5 (supervised)")]:
    print(f"\n==================== {rep} ====================")
    cells = pd.read_csv(os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cells.csv.gz"))
    annot = pd.read_excel(XLSX, sheet_name=sheet)
    print(f"cells shape: {cells.shape} | cell_id min={cells['cell_id'].min()}, max={cells['cell_id'].max()}, nunique={cells['cell_id'].nunique()}")
    print(f"annot shape: {annot.shape} | Barcode min={annot['Barcode'].min()}, max={annot['Barcode'].max()}, nunique={annot['Barcode'].nunique()}")
    print(f"cells x range: [{cells['x_centroid'].min():.2f}, {cells['x_centroid'].max():.2f}] um")
    print(f"cells y range: [{cells['y_centroid'].min():.2f}, {cells['y_centroid'].max():.2f}] um")
    print(f"cells missing values:\n{cells.isna().sum().to_dict()}")

    cset = set(cells["cell_id"])
    aset = set(annot["Barcode"])
    print(f"Barcode audit: in_both={len(cset & aset)}, in_cells_only={len(cset - aset)}, in_annot_only={len(aset - cset)}")

    print("Cluster counts:")
    vc = annot["Cluster"].value_counts(dropna=False)
    for k, v in vc.items():
        print(f"  {k:30s}: {v:7d}")

    cpoly, is_c, nb, nu, nc = compute_polygon_geom(
        os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cell_boundaries.csv.gz")
    )
    print(f"Cell boundaries: contiguous={is_c}, n_blocks={nb}, n_unique={nu}, closed={nc}/{nb}")
    m = cells[["cell_id", "cell_area", "nucleus_area"]].merge(cpoly, on="cell_id", how="left")
    rel_err = np.abs(m["poly_area"] - m["cell_area"]) / np.maximum(m["cell_area"], 1e-12)
    abs_err = np.abs(m["poly_area"] - m["cell_area"])
    print(f"Cell area match: max_abs_err={abs_err.max():.6f} um^2, median_rel_err={np.nanmedian(rel_err):.2e}, max_rel_err={np.nanmax(rel_err):.2e}, n_missing={m['poly_area'].isna().sum()}")
    p0_seg = m["poly_perim"] / np.sqrt(m["poly_area"])
    print(f"p0_seg summary: min={p0_seg.min():.4f}, q05={p0_seg.quantile(0.05):.4f}, med={p0_seg.median():.4f}, q95={p0_seg.quantile(0.95):.4f}, max={p0_seg.max():.4f}")
    print(f"poly_nverts summary: min={m['poly_nverts'].min()}, med={m['poly_nverts'].median():.1f}, max={m['poly_nverts'].max()}")

    npoly, nis_c, nnb, nnu, nnc = compute_polygon_geom(
        os.path.join(DATA_DIR, f"Xenium_FFPE_Human_Breast_Cancer_{rep}_nucleus_boundaries.csv.gz")
    )
    print(f"Nucleus boundaries: contiguous={nis_c}, n_blocks={nnb}, n_unique={nnu}, closed={nnc}/{nnb}")
    mn = cells[["cell_id", "nucleus_area"]].merge(npoly, on="cell_id", how="left")
    n_abs_err = np.abs(mn["poly_area"] - mn["nucleus_area"])
    n_rel_err = n_abs_err / np.maximum(mn["nucleus_area"], 1e-12)
    print(f"Nucleus area match: max_abs_err={n_abs_err.max():.6f} um^2, median_rel_err={np.nanmedian(n_rel_err):.2e}, max_rel_err={np.nanmax(n_rel_err):.2e}, n_missing={mn['poly_area'].isna().sum()}")
    p0_nuc = mn["poly_perim"] / np.sqrt(mn["poly_area"])
    print(f"p0_nuc summary: min={p0_nuc.min():.4f}, q05={p0_nuc.quantile(0.05):.4f}, med={p0_nuc.median():.4f}, q95={p0_nuc.quantile(0.95):.4f}, max={p0_nuc.max():.4f}")
