"""
Referee Statistical & Spatial Rigor Re-Audit (PCAWG + Xenium).
Strictly uses amplitude-preserving Euclidean L2 / squared-Euclidean RBF metrics.
Computes:
1. PCAWG histology-stratified Cox Schoenfeld proportional-hazards test,
   BH-FDR across within-histology Cox models, and sensitivity across driver definitions
   (zero_coding, quiet_genome, ultra_quiet_genome).
2. PCAWG 42-gene CNMAT transcriptional Euclidean L2 centroid distance bootstrap 95% CIs
   (zero-coding vs driver-positive, and tumor vs matched normal) + 5-fold CV AUROC.
3. Xenium spatial block-level inference (150 um x 150 um decorrelated blocks > 2*xi_int)
   on observed Voronoi cell shape index q_vor = P_vor/sqrt(A_vor) and nuclear shape index
   q_nuc = P_nuc/sqrt(A_nuc) across Rep1 and Rep2 (2 serial FFPE sections from 1 specimen),
   plus empirical epithelial Voronoi coordination number <z> for site-percolation audit.
"""
import json
import pathlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import Voronoi
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike")
OUT_JSON = ROOT / "referee_stats_audit.json"
rng = np.random.default_rng(42)

def cliffs_delta(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))

def bh_fdr(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out

results = {}

# =====================================================================
# 1. PCAWG STATISTICAL RIGOR AUDIT
# =====================================================================
print("=== 1. PCAWG STATISTICAL RIGOR AUDIT ===")
df = pd.read_csv(ROOT / "pcawg" / "pcawg_master_2583.csv")
df_mal = df[(~df["is_benign"].astype(bool)) & (df["valid_surv"].astype(bool)) & (df["purity"] >= 0.40)].copy()
df_mal["log_sv"] = np.log1p(df_mal["n_unique_sv"].fillna(0.0))
df_mal["age_std"] = (df_mal["donor_age_at_diagnosis"].fillna(df_mal["donor_age_at_diagnosis"].median()) - 60.0) / 10.0
df_mal["wgd_int"] = df_mal["is_wgd"].fillna(False).astype(int)
df_mal["zero_int"] = df_mal["zero_coding"].astype(int)
df_mal["quiet_int"] = df_mal["quiet_genome"].astype(int)
df_mal["uquiet_int"] = df_mal["ultra_quiet_genome"].astype(int)

pcawg_res = {}
for col, label in [("zero_int", "zero_annotated_coding_driver"),
                   ("quiet_int", "structurally_quiet"),
                   ("uquiet_int", "ultra_quiet")]:
    sub = df_mal[["OS_years", "OS", "histology_abbreviation", col, "purity", "age_std", "wgd_int", "log_sv"]].dropna().copy()
    cph = CoxPHFitter(penalizer=1e-4)
    cph.fit(sub, duration_col="OS_years", event_col="OS", strata=["histology_abbreviation"])
    hr = float(np.exp(cph.params_[col]))
    ci_lo = float(np.exp(cph.confidence_intervals_.loc[col].iloc[0]))
    ci_hi = float(np.exp(cph.confidence_intervals_.loc[col].iloc[1]))
    pval = float(cph.summary.loc[col, "p"])
    # Schoenfeld proportional hazards test
    ph_test = proportional_hazard_test(cph, sub, time_transform="rank")
    ph_p_col = float(ph_test.summary.loc[col, "p"]) if col in ph_test.summary.index else float("nan")
    ph_p_min = float(ph_test.summary["p"].min())
    pcawg_res[label] = {
        "n": int(len(sub)),
        "events": int(sub["OS"].sum()),
        "n_exposed": int(sub[col].sum()),
        "HR": round(hr, 4),
        "CI95_lo": round(ci_lo, 4),
        "CI95_hi": round(ci_hi, 4),
        "p": round(pval, 5),
        "schoenfeld_p_exposure": round(ph_p_col, 4),
        "schoenfeld_p_min_all_covs": round(ph_p_min, 4),
        "equiv_within_080_125": bool(ci_lo >= 0.80 and ci_hi <= 1.25),
    }
    print(f"  {label}: N={len(sub)}, events={int(sub['OS'].sum())}, HR={hr:.3f} [{ci_lo:.3f}, {ci_hi:.3f}], p={pval:.4f}, PH_p={ph_p_col:.4f}")

# Within-histology Cox + BH-FDR
within_rows = []
for hist, grp in df_mal.groupby("histology_abbreviation"):
    if grp["zero_int"].sum() >= 5 and (grp["zero_int"] == 0).sum() >= 5 and grp["OS"].sum() >= 10:
        sub = grp[["OS_years", "OS", "zero_int", "purity", "age_std"]].dropna().copy()
        if sub["zero_int"].nunique() < 2 or sub["OS"].sum() < 10:
            continue
        try:
            cph = CoxPHFitter(penalizer=0.05)
            cph.fit(sub, duration_col="OS_years", event_col="OS")
            hr = float(np.exp(cph.params_["zero_int"]))
            ci_lo = float(np.exp(cph.confidence_intervals_.loc["zero_int"].iloc[0]))
            ci_hi = float(np.exp(cph.confidence_intervals_.loc["zero_int"].iloc[1]))
            p = float(cph.summary.loc["zero_int", "p"])
            within_rows.append({"histology": hist, "n": int(len(sub)), "n_zero": int(sub["zero_int"].sum()),
                                "events": int(sub["OS"].sum()), "HR": round(hr, 3),
                                "CI95_lo": round(ci_lo, 3), "CI95_hi": round(ci_hi, 3), "p": p})
        except Exception as e:
            pass
if within_rows:
    wdf = pd.DataFrame(within_rows)
    wdf["q_fdr"] = bh_fdr(wdf["p"].values)
    wdf = wdf.sort_values("p")
    pcawg_res["within_histology_bh_fdr"] = wdf.to_dict(orient="records")
    print("  Within-histology Cox (top 5 by raw p, with BH-FDR):")
    for _, r in wdf.head(5).iterrows():
        print(f"    {r['histology']}: n={r['n']} (zero={r['n_zero']}), HR={r['HR']} [{r['CI95_lo']}, {r['CI95_hi']}], p={r['p']:.4f}, q_FDR={r['q_fdr']:.4f}")

# 42-gene CNMAT transcriptional Euclidean L2 centroid bootstrap CI & 5-fold CV AUROC
rn_tum = pd.read_csv(ROOT / "pcawg" / "pcawg_rnaseq_cnmat_donor.tsv", sep="\t")
rn_norm = pd.read_csv(ROOT / "pcawg" / "pcawg_cnmat_rnaseq_normal.csv")
# Load exact 42 gene matrix if available; check columns
print("  rn_tum shape:", rn_tum.shape, "cols[:5]:", list(rn_tum.columns[:5]))
print("  rn_norm shape:", rn_norm.shape, "cols[:5]:", list(rn_norm.columns[:5]))

# Align rn_tum with master (purity >= 0.40, non-benign)
rn_id_col = rn_tum.columns[0]
# Check if genes are rows or columns
if rn_tum.shape[0] < 100 and rn_tum.shape[1] > 500:
    # genes x donors -> transpose
    rn_t = rn_tum.set_index(rn_id_col).T.reset_index().rename(columns={"index": "icgc_donor_id"})
else:
    rn_t = rn_tum.rename(columns={rn_id_col: "icgc_donor_id"})

gene_cols = [c for c in rn_t.columns if c != "icgc_donor_id"]
merged_rn = df_mal[["icgc_donor_id", "histology_abbreviation", "zero_coding", "purity"]].merge(rn_t, on="icgc_donor_id", how="inner")
print(f"  Merged RNA-seq tumors (purity>=0.40): {len(merged_rn)}, genes={len(gene_cols)}")

if len(merged_rn) > 100 and len(gene_cols) >= 20:
    X_raw = merged_rn[gene_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    y_zero = merged_rn["zero_coding"].astype(int).values
    # Standardize per gene (dimensionless z-score Euclidean L2 metric)
    scaler = StandardScaler()
    X_z = scaler.fit_transform(X_raw)
    # Within-histology residualized z-scores (to remove organ-of-origin confounding)
    X_res = X_z.copy()
    for hist, idx in merged_rn.groupby("histology_abbreviation").groups.items():
        pos = merged_rn.index.get_indexer(idx)
        X_res[pos] -= X_res[pos].mean(axis=0, keepdims=True)
    # Observed Euclidean L2 centroid distance (per-gene RMS L2 and total L2)
    c0 = X_res[y_zero == 1].mean(axis=0)
    c1 = X_res[y_zero == 0].mean(axis=0)
    obs_l2 = float(np.linalg.norm(c0 - c1))
    obs_rms = float(obs_l2 / np.sqrt(X_res.shape[1]))
    # Bootstrap 95% CI (2000 resamples)
    idx0 = np.where(y_zero == 1)[0]
    idx1 = np.where(y_zero == 0)[0]
    boot_l2 = np.empty(2000)
    for b in range(2000):
        b0 = rng.choice(idx0, size=len(idx0), replace=True)
        b1 = rng.choice(idx1, size=len(idx1), replace=True)
        boot_l2[b] = np.linalg.norm(X_res[b0].mean(axis=0) - X_res[b1].mean(axis=0))
    # Permutation null (within-histology label shuffle, 2000 perms)
    perm_l2 = np.empty(2000)
    hist_groups = [merged_rn.index.get_indexer(idx) for _, idx in merged_rn.groupby("histology_abbreviation").groups.items()]
    for b in range(2000):
        yp = y_zero.copy()
        for g in hist_groups:
            yp[g] = rng.permutation(yp[g])
        perm_l2[b] = np.linalg.norm(X_res[yp == 1].mean(axis=0) - X_res[yp == 0].mean(axis=0))
    perm_p = float((np.sum(perm_l2 >= obs_l2) + 1) / (len(perm_l2) + 1))

    # Held-out 5-fold CV: nearest Euclidean centroid & squared-Euclidean RBF kernel classifier
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_l2_score = np.zeros(len(y_zero))
    oof_rbf_score = np.zeros(len(y_zero))
    gamma = 1.0 / X_res.shape[1]
    for tr, va in skf.split(X_res, y_zero):
        Xtr, ytr = X_res[tr], y_zero[tr]
        Xva = X_res[va]
        m0 = Xtr[ytr == 1].mean(axis=0)
        m1 = Xtr[ytr == 0].mean(axis=0)
        # Positive score => closer to zero-coding centroid
        d0 = np.sum((Xva - m0) ** 2, axis=1)
        d1 = np.sum((Xva - m1) ** 2, axis=1)
        oof_l2_score[va] = d1 - d0
        # Squared-Euclidean RBF mean affinity difference
        K0 = np.exp(-gamma * np.sum((Xva[:, None, :] - Xtr[ytr == 1][None, :, :]) ** 2, axis=2)).mean(axis=1)
        K1 = np.exp(-gamma * np.sum((Xva[:, None, :] - Xtr[ytr == 0][None, :, :]) ** 2, axis=2)).mean(axis=1)
        oof_rbf_score[va] = K0 - K1
    auc_l2 = float(roc_auc_score(y_zero, oof_l2_score))
    auc_rbf = float(roc_auc_score(y_zero, oof_rbf_score))

    pcawg_res["rnaseq_42gene_audit"] = {
        "n_tumors": int(len(merged_rn)),
        "n_zero_coding": int(y_zero.sum()),
        "n_genes": int(X_res.shape[1]),
        "obs_centroid_L2_hist_resid": round(obs_l2, 4),
        "obs_centroid_RMS_L2": round(obs_rms, 4),
        "boot95_L2": [round(float(np.percentile(boot_l2, 2.5)), 4), round(float(np.percentile(boot_l2, 97.5)), 4)],
        "perm_null_median_L2": round(float(np.median(perm_l2)), 4),
        "perm_p_within_hist": round(perm_p, 4),
        "cv5_auroc_euclidean_centroid": round(auc_l2, 4),
        "cv5_auroc_rbf_kernel": round(auc_rbf, 4),
    }
    print(f"  42-gene resid L2 centroid dist = {obs_l2:.3f} (boot 95% CI [{np.percentile(boot_l2,2.5):.3f}, {np.percentile(boot_l2,97.5):.3f}], perm null med={np.median(perm_l2):.3f}, p={perm_p:.4f})")
    print(f"  5-fold CV AUROC (zero-coding vs driver+): Euclidean={auc_l2:.3f}, RBF={auc_rbf:.3f}")

results["pcawg"] = pcawg_res

# =====================================================================
# 2. XENIUM SPATIAL BLOCK-LEVEL INFERENCE (150 um x 150 um)
# =====================================================================
print("\n=== 2. XENIUM SPATIAL BLOCK-LEVEL INFERENCE ===")
xdir = ROOT / "xenium"
xls = pd.ExcelFile(xdir / "Cell_Barcode_Type_Matrices.xlsx")
print("  Excel sheets:", xls.sheet_names)

def poly_area_perim(df_bnd):
    # Vectorized shoelace area and perimeter per cell_id
    # Assumes vertices are ordered around polygon for each cell_id
    x = df_bnd["vertex_x"].values
    y = df_bnd["vertex_y"].values
    cid = df_bnd["cell_id"].values
    # Find boundaries between cells
    chg = np.flatnonzero(cid[1:] != cid[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(cid)]))
    # Next vertex index wrapping within each polygon
    nxt = np.arange(len(cid)) + 1
    nxt[ends - 1] = starts
    dx = x[nxt] - x
    dy = y[nxt] - y
    seg = np.hypot(dx, dy)
    cross = x * y[nxt] - x[nxt] * y
    perim = np.add.reduceat(seg, starts)
    area = 0.5 * np.abs(np.add.reduceat(cross, starts))
    ids = cid[starts]
    return pd.DataFrame({"cell_id": ids, "area": area, "perim": perim})

xenium_res = {}
for rep, sheet in [("Rep1", "Xenium R1 Fig1-5 (supervised)"), ("Rep2", "Xenium R2 Fig1-5 (supervised)")]:
    print(f"  Processing {rep}...")
    cells = pd.read_csv(xdir / f"Xenium_FFPE_Human_Breast_Cancer_{rep}_cells.csv.gz")
    anno = pd.read_excel(xls, sheet_name=sheet)
    anno_id_col = anno.columns[0]
    anno_cl_col = anno.columns[1]
    anno = anno[[anno_id_col, anno_cl_col]].rename(columns={anno_id_col: "cell_id", anno_cl_col: "cluster"})
    df_c = cells[["cell_id", "x_centroid", "y_centroid", "cell_area", "nucleus_area"]].merge(anno, on="cell_id", how="inner")

    # Compute nuclear perimeter -> q_nuc = P_nuc / sqrt(A_nuc)
    nuc_b = pd.read_csv(xdir / f"Xenium_FFPE_Human_Breast_Cancer_{rep}_nucleus_boundaries.csv.gz")
    nuc_m = poly_area_perim(nuc_b)
    nuc_m["q_nuc"] = nuc_m["perim"] / np.sqrt(np.maximum(nuc_m["area"], 1e-6))
    df_c = df_c.merge(nuc_m[["cell_id", "q_nuc"]], on="cell_id", how="inner")

    # Compute Voronoi tessellation on all cells -> observed cell shape index q_vor = P_vor / sqrt(A_vor)
    pts = df_c[["x_centroid", "y_centroid"]].values
    vor = Voronoi(pts)
    n_pts = len(pts)
    q_vor = np.full(n_pts, np.nan)
    n_nbrs = np.full(n_pts, np.nan)
    vor_area = np.full(n_pts, np.nan)
    verts = vor.vertices
    for i, reg_idx in enumerate(vor.point_region):
        reg = vor.regions[reg_idx]
        if not reg or -1 in reg:
            continue
        v = verts[reg]
        # polygon area & perimeter
        vn = np.roll(v, -1, axis=0)
        a = 0.5 * abs(np.sum(v[:, 0] * vn[:, 1] - vn[:, 0] * v[:, 1]))
        p = float(np.sum(np.hypot(vn[:, 0] - v[:, 0], vn[:, 1] - v[:, 1])))
        if 10.0 <= a <= 2500.0:  # exclude outer tissue boundary artifacts
            vor_area[i] = a
            q_vor[i] = p / np.sqrt(a)
            n_nbrs[i] = len(reg)
    df_c["q_vor"] = q_vor
    df_c["vor_area"] = vor_area
    df_c["n_nbrs"] = n_nbrs

    # Map Rep1 DCIS swap (verified in prior audit: in Rep1 DCIS_1 is breached/high-q, DCIS_2 is intact; check myoepithelial proximity directly!)
    # Check both DCIS_1 and DCIS_2 and Invasive_Tumor directly by name, and identify intact vs invasive transparently
    dcis_clusters = [c for c in df_c["cluster"].unique() if "DCIS" in str(c)]
    inv_clusters = [c for c in df_c["cluster"].unique() if "Invasive" in str(c)]
    myo_clusters = [c for c in df_c["cluster"].unique() if "Myoepi" in str(c)]

    # Verify which DCIS cluster is intact (higher fraction of myoepithelial neighbors within 20 um -> intact cage)
    from scipy.spatial import cKDTree
    myo_pts = df_c.loc[df_c["cluster"].isin(myo_clusters), ["x_centroid", "y_centroid"]].values
    myo_tree = cKDTree(myo_pts)
    dcis_info = {}
    for dc in dcis_clusters:
        sub_d = df_c[df_c["cluster"] == dc]
        dists, _ = myo_tree.query(sub_d[["x_centroid", "y_centroid"]].values, k=1)
        dcis_info[dc] = {
            "n_cells": int(len(sub_d)),
            "frac_within_25um_myo": float(np.mean(dists <= 25.0)),
            "median_q_vor": float(np.nanmedian(sub_d["q_vor"])),
            "median_q_nuc": float(np.nanmedian(sub_d["q_nuc"])),
        }
    # Intact DCIS = cluster with higher myoepithelial encirclement fraction
    intact_dcis = max(dcis_info.keys(), key=lambda k: dcis_info[k]["frac_within_25um_myo"])
    print(f"    {rep} DCIS audit: {dcis_info} -> Intact DCIS = {intact_dcis}")

    # Spatial block aggregation: 150 um x 150 um non-overlapping blocks (> 2.2 * xi_int)
    block_size = 150.0
    df_c["bx"] = np.floor(df_c["x_centroid"] / block_size).astype(int)
    df_c["by"] = np.floor(df_c["y_centroid"] / block_size).astype(int)
    df_c["block_id"] = df_c["bx"].astype(str) + "_" + df_c["by"].astype(str)

    sub_intact = df_c[(df_c["cluster"] == intact_dcis) & df_c["q_vor"].notna()].copy()
    sub_inv = df_c[(df_c["cluster"].isin(inv_clusters)) & df_c["q_vor"].notna()].copy()

    blk_intact = sub_intact.groupby("block_id").agg(
        n_cells=("cell_id", "count"),
        med_q_vor=("q_vor", "median"),
        med_q_nuc=("q_nuc", "median"),
        med_area=("vor_area", "median"),
    )
    blk_intact = blk_intact[blk_intact["n_cells"] >= 10]

    blk_inv = sub_inv.groupby("block_id").agg(
        n_cells=("cell_id", "count"),
        med_q_vor=("q_vor", "median"),
        med_q_nuc=("q_nuc", "median"),
        med_area=("vor_area", "median"),
    )
    blk_inv = blk_inv[blk_inv["n_cells"] >= 10]

    # Block-level Mann-Whitney U, Cliff's delta, and block-bootstrap 95% CI on median difference
    u_vor, p_vor = stats.mannwhitneyu(blk_inv["med_q_vor"], blk_intact["med_q_vor"], alternative="two-sided")
    d_vor = cliffs_delta(blk_inv["med_q_vor"], blk_intact["med_q_vor"])
    u_nuc, p_nuc = stats.mannwhitneyu(blk_inv["med_q_nuc"], blk_intact["med_q_nuc"], alternative="two-sided")
    d_nuc = cliffs_delta(blk_inv["med_q_nuc"], blk_intact["med_q_nuc"])

    b_diff_vor = np.empty(2000)
    b_diff_nuc = np.empty(2000)
    v_inv = blk_inv["med_q_vor"].values
    v_int = blk_intact["med_q_vor"].values
    n_inv = blk_inv["med_q_nuc"].values
    n_int = blk_intact["med_q_nuc"].values
    for b in range(2000):
        b_diff_vor[b] = np.median(rng.choice(v_inv, len(v_inv), True)) - np.median(rng.choice(v_int, len(v_int), True))
        b_diff_nuc[b] = np.median(rng.choice(n_inv, len(n_inv), True)) - np.median(rng.choice(n_int, len(n_int), True))

    # Empirical Voronoi coordination number <z> across epithelial cells
    epi = df_c[df_c["cluster"].isin(dcis_clusters + inv_clusters) & df_c["n_nbrs"].notna()]
    mean_z = float(epi["n_nbrs"].mean())
    frac_z6 = float((epi["n_nbrs"] == 6).mean())

    xenium_res[rep] = {
        "intact_dcis_label": intact_dcis,
        "dcis_info": dcis_info,
        "block_size_um": block_size,
        "n_blocks_intact": int(len(blk_intact)),
        "n_blocks_invasive": int(len(blk_inv)),
        "block_med_q_vor_intact": round(float(np.median(v_int)), 4),
        "block_med_q_vor_invasive": round(float(np.median(v_inv)), 4),
        "block_delta_q_vor": round(float(np.median(v_inv) - np.median(v_int)), 4),
        "block_boot95_delta_q_vor": [round(float(np.percentile(b_diff_vor, 2.5)), 4), round(float(np.percentile(b_diff_vor, 97.5)), 4)],
        "block_cliffs_d_q_vor": round(d_vor, 4),
        "block_mwu_p_q_vor": float(p_vor),
        "block_med_q_nuc_intact": round(float(np.median(n_int)), 4),
        "block_med_q_nuc_invasive": round(float(np.median(n_inv)), 4),
        "block_delta_q_nuc": round(float(np.median(n_inv) - np.median(n_int)), 4),
        "block_boot95_delta_q_nuc": [round(float(np.percentile(b_diff_nuc, 2.5)), 4), round(float(np.percentile(b_diff_nuc, 97.5)), 4)],
        "block_cliffs_d_q_nuc": round(d_nuc, 4),
        "block_mwu_p_q_nuc": float(p_nuc),
        "epithelial_voronoi_mean_z": round(mean_z, 3),
        "epithelial_voronoi_frac_z6": round(frac_z6, 3),
    }
    print(f"    {rep} 150um Blocks (Intact={len(blk_intact)}, Inv={len(blk_inv)}):")
    print(f"      q_vor: Intact={np.median(v_int):.4f} -> Inv={np.median(v_inv):.4f} (Cliff d={d_vor:+.3f}, p={p_vor:.2e}, boot95={xenium_res[rep]['block_boot95_delta_q_vor']})")
    print(f"      q_nuc: Intact={np.median(n_int):.4f} -> Inv={np.median(n_inv):.4f} (Cliff d={d_nuc:+.3f}, p={p_nuc:.2e}, boot95={xenium_res[rep]['block_boot95_delta_q_nuc']})")
    print(f"      Epithelial Voronoi mean coordination <z> = {mean_z:.3f} (planar triangular/Voronoi p_c ~ 0.50 vs square lattice 0.593)")

results["xenium_block_audit"] = xenium_res
OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nSaved referee audit JSON to: {OUT_JSON}")
