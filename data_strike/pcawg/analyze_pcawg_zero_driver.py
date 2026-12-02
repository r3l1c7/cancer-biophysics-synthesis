import os
import re
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

warnings.filterwarnings("ignore")

DATA_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\pcawg"
OUT_JSON = os.path.join(DATA_DIR, "pcawg_zero_driver_results.json")
OUT_MASTER = os.path.join(DATA_DIR, "pcawg_master_2583.csv")

CNMAT_MODULES = {
    "ECM_Stiffening": [
        "COL1A1", "COL1A2", "COL3A1", "FN1", "LOX", "LOXL2",
        "POSTN", "ACTA2", "YAP1", "WWTR1", "PTK2", "ITGB1",
    ],
    "Bioelectric_Ion": [
        "SLC12A2", "SCN5A", "KCNJ2", "KCNJ10", "GJA1", "CLIC1", "ATP1A1", "SLC5A8",
    ],
    "Chromatin_PRC2_EMT": [
        "EZH2", "EED", "SUZ12", "CXorf67", "KDM6A", "KDM6B",
        "TET2", "ZEB1", "SNAI1", "SNAI2", "VIM", "CDH1",
    ],
    "Hypoxia_Redox_Org": [
        "HIF1A", "VEGFA", "LDHA", "SLC2A1", "SDHB",
        "KYNU", "DHODH", "TLN2", "RHOT1", "FAM3C",
    ],
}
ALL_CNMAT_GENES = [g for genes in CNMAT_MODULES.values() for g in genes]


def parse_canonical_sv_counts(sv_path, wl_ids):
    """Deduplicate paired BND breakpoints and multi-gene overlaps into exact unique SVs per donor."""
    sv = pd.read_csv(sv_path, sep="\t", low_memory=False)
    sv = sv[sv["sample"].isin(wl_ids)].copy()
    mate_re = re.compile(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]")

    def canonical_pair(row):
        c1 = str(row["chr"]).replace("chr", "")
        p1 = int(row["start"])
        m = mate_re.search(str(row["alt"]))
        if m:
            c2 = m.group(1).replace("chr", "")
            p2 = int(m.group(2))
            pair = tuple(sorted([(c1, p1), (c2, p2)]))
        else:
            pair = ((c1, p1), (str(row["alt"]), 0))
        return pair

    # Fast vectorized extraction
    c1_s = sv["chr"].astype(str).str.replace("chr", "", regex=False)
    p1_s = sv["start"].astype(int)
    extracted = sv["alt"].astype(str).str.extract(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]")
    c2_s = extracted[0].fillna("NA").astype(str).str.replace("chr", "", regex=False)
    p2_s = pd.to_numeric(extracted[1], errors="coerce").fillna(0).astype(int)

    # Canonical ordering of (c1, p1) vs (c2, p2)
    swap = (c2_s < c1_s) | ((c2_s == c1_s) & (p2_s < p1_s))
    a_chr = np.where(swap, c2_s, c1_s)
    a_pos = np.where(swap, p2_s, p1_s)
    b_chr = np.where(swap, c1_s, c2_s)
    b_pos = np.where(swap, p1_s, p2_s)

    sv["sv_key"] = (
        pd.Series(a_chr, index=sv.index) + ":" + pd.Series(a_pos, index=sv.index).astype(str)
        + "|" + pd.Series(b_chr, index=sv.index) + ":" + pd.Series(b_pos, index=sv.index).astype(str)
    )

    n_sv_rows = sv.groupby("sample").size().rename("n_sv_rows")
    n_unique_sv = sv.groupby("sample")["sv_key"].nunique().rename("n_unique_sv")

    # Flag classic SV-driven fusions/rearrangements (BRAF/KIAA1549, ERG/TMPRSS2, MYC, TERT, ALK, RET, NTRK)
    key_sv_genes = {"BRAF", "KIAA1549", "TMPRSS2", "ERG", "MYC", "TERT", "ALK", "RET", "ETV1", "ETV4", "BCL2", "CCND1", "IGH"}
    gene_hit = sv["gene"].isin(key_sv_genes) | sv["altGene"].isin(key_sv_genes)
    has_canonical_sv_driver = sv.loc[gene_hit].groupby("sample")["sv_key"].nunique().rename("n_canonical_sv_hits")

    out = pd.concat([n_sv_rows, n_unique_sv, has_canonical_sv_driver], axis=1).fillna(0)
    return out.astype(int)


def compute_fga(cn_path, pur_df, wl_ids):
    """Compute exact autosomal Fraction of Genome Altered (CN deviation and CN+LOH) per donor."""
    cn = pd.read_csv(cn_path, sep="\t", low_memory=False)
    cn = cn[cn["sampleID"].isin(wl_ids)].copy()
    autosomes = {str(i) for i in range(1, 23)}
    cn = cn[cn["chr"].astype(str).isin(autosomes)].copy()
    cn["seg_len"] = (cn["end"] - cn["start"]).clip(lower=0)

    ploidy_map = pur_df.set_index("icgc_donor_id")["ploidy"].round().clip(lower=2).to_dict()
    cn["base_cn"] = cn["sampleID"].map(ploidy_map).fillna(2)

    valid_cn = cn["total_cn"].notna()
    cn_v = cn[valid_cn].copy()
    cn_v["is_cn_alt"] = (cn_v["total_cn"] != cn_v["base_cn"])
    cn_v["is_loh_or_cn_alt"] = cn_v["is_cn_alt"] | (
        cn_v["major_cn"].notna() & cn_v["minor_cn"].notna() & (cn_v["major_cn"] != cn_v["minor_cn"])
    )
    cn_v["is_homdel"] = (cn_v["total_cn"] == 0) & (cn_v["seg_len"] >= 1000)
    cn_v["is_highamp"] = (cn_v["total_cn"] >= 2 * cn_v["base_cn"] + 2) & (cn_v["seg_len"] >= 1000)

    cn_v["len_cn_alt"] = np.where(cn_v["is_cn_alt"], cn_v["seg_len"], 0)
    cn_v["len_any_alt"] = np.where(cn_v["is_loh_or_cn_alt"], cn_v["seg_len"], 0)

    grp = cn_v.groupby("sampleID").agg(
        total_bp=("seg_len", "sum"),
        cn_alt_bp=("len_cn_alt", "sum"),
        any_alt_bp=("len_any_alt", "sum"),
        n_homdel_segs=("is_homdel", "sum"),
        n_highamp_segs=("is_highamp", "sum"),
    )
    grp["fga_cn_only"] = grp["cn_alt_bp"] / grp["total_bp"].replace(0, np.nan)
    grp["fga_cn_loh"] = grp["any_alt_bp"] / grp["total_bp"].replace(0, np.nan)
    return grp[["fga_cn_only", "fga_cn_loh", "n_homdel_segs", "n_highamp_segs"]]


def build_master_table():
    wl = pd.read_csv(os.path.join(DATA_DIR, "donor_wgs_exclusion_white_gray"), sep="\t")
    wl = wl[wl["donor_wgs_exclusion_white_gray"] == "Whitelist"].copy()
    wl_ids = set(wl["icgc_donor_id"])
    assert len(wl_ids) == 2583, f"Expected 2583 Whitelist donors, got {len(wl_ids)}"

    clin = pd.read_csv(os.path.join(DATA_DIR, "pcawg_donor_clinical_August2016_v9"), sep="\t")
    surv = pd.read_csv(os.path.join(DATA_DIR, "survival_donor"), sep="\t")
    hist = pd.read_csv(os.path.join(DATA_DIR, "pcawg_specimen_histology_August2016_v9_donor"), sep="\t")
    hist = hist.rename(columns={"icgc_specimen_id": "icgc_donor_id"})
    pur = pd.read_csv(os.path.join(DATA_DIR, "consensus.20170217.purity.ploidy_donor"), sep="\t")
    pur = pur.rename(columns={"samplename": "icgc_donor_id"})

    # Coding drivers
    drv = pd.read_csv(os.path.join(DATA_DIR, "pcawg_whitelist_coding_drivers_v1_sep302016.donor.xena"), sep="\t")
    drv = drv[drv["sample"].isin(wl_ids)].drop_duplicates(["sample", "chr", "start", "reference", "alt"])
    n_drv_muts = drv.groupby("sample").size().rename("n_coding_drivers")
    n_drv_genes = drv.groupby("sample")["gene"].nunique().rename("n_coding_driver_genes")

    # SVs
    sv_df = parse_canonical_sv_counts(
        os.path.join(DATA_DIR, "pcawg_consensus_1.6.161116.somatic_svs.xena.donor"), wl_ids
    )

    # Copy number FGA
    fga_df = compute_fga(
        os.path.join(DATA_DIR, "20170119_final_consensus_copynumber_donor"), pur, wl_ids
    )

    # RNA-seq fusions
    fus = pd.read_csv(os.path.join(DATA_DIR, "pcawg3_fusions_PKU_EBI.gene_centric.donor.xena"), sep="\t", index_col=0)
    fus_wl_cols = [c for c in fus.columns if c in wl_ids]
    n_fus_genes = (fus[fus_wl_cols] > 0).sum(axis=0).rename("n_fusion_genes")

    # Merge master
    df = wl[["icgc_donor_id", "donor_wgs_exclusion_white_gray"]].merge(
        clin[["icgc_donor_id", "donor_sex", "donor_age_at_diagnosis", "first_therapy_type"]],
        on="icgc_donor_id", how="left"
    ).merge(
        surv[["icgc_donor_id", "_EVENT", "_TIME_TO_EVENT", "donor_survival_time", "donor_interval_of_last_followup"]],
        on="icgc_donor_id", how="left"
    ).merge(
        hist[["icgc_donor_id", "organ_system", "histology_abbreviation", "histology_tier1", "tumour_stage", "tumour_grade"]],
        on="icgc_donor_id", how="left"
    ).merge(
        pur[["icgc_donor_id", "purity", "ploidy", "purity_conf_mad", "wgd_status", "wgd_uncertain"]],
        on="icgc_donor_id", how="left"
    )

    df = df.set_index("icgc_donor_id")
    df = df.join(n_drv_muts).join(n_drv_genes).join(sv_df).join(fga_df).join(n_fus_genes)
    df["n_coding_drivers"] = df["n_coding_drivers"].fillna(0).astype(int)
    df["n_coding_driver_genes"] = df["n_coding_driver_genes"].fillna(0).astype(int)
    df["n_sv_rows"] = df["n_sv_rows"].fillna(0).astype(int)
    df["n_unique_sv"] = df["n_unique_sv"].fillna(0).astype(int)
    df["n_canonical_sv_hits"] = df["n_canonical_sv_hits"].fillna(0).astype(int)
    df["has_fusion_data"] = df["n_fusion_genes"].notna()

    # Exact survival encoding
    event_map = {"deceased": 1.0, "alive": 0.0}
    df["OS"] = df["_EVENT"].map(event_map)
    df["OS_days"] = pd.to_numeric(df["_TIME_TO_EVENT"], errors="coerce")
    df["OS_years"] = df["OS_days"] / 365.25
    df["valid_surv"] = df["OS"].notna() & (df["OS_days"] > 0)

    # WGD & genomic quietness flags
    df["is_wgd"] = df["wgd_status"].isin(["wgd", "no_wgd,wgd"])
    df["is_benign"] = df["histology_abbreviation"] == "Bone-Benign"

    df["driver_group"] = np.where(
        df["n_coding_drivers"] == 0, "0",
        np.where(df["n_coding_drivers"] <= 2, "1-2", ">=3")
    )
    df["zero_coding"] = df["n_coding_drivers"] == 0
    df["quiet_genome"] = (df["n_coding_drivers"] == 0) & (df["n_unique_sv"] < 10) & (~df["is_wgd"])
    df["ultra_quiet_genome"] = df["quiet_genome"] & (df["fga_cn_only"] < 0.10)

    df = df.reset_index()
    df.to_csv(OUT_MASTER, index=False)
    return df


def audit_purity_and_confounders(df):
    print("\n" + "=" * 80)
    print("SECTION 1: RULE 2 PURITY, SV, WGD, FGA & FUSION CONFOUNDER AUDIT")
    print("=" * 80)
    mal = df[~df["is_benign"]].copy()
    ben = df[df["is_benign"]].copy()
    print(f"Total Whitelist WGS donors: {len(df)} (Malignant: {len(mal)}, Bone-Benign: {len(ben)})")
    print(f"Bone-Benign zero-coding-driver count: {ben['zero_coding'].sum()}/{len(ben)} (excluded from malignancy stats!)")

    res = {"n_whitelist_total": int(len(df)), "n_malignant": int(len(mal)), "n_bone_benign": int(len(ben))}

    # Purity across driver groups
    purity_by_grp = {}
    for g in ["0", "1-2", ">=3"]:
        sub = mal[mal["driver_group"] == g]
        purity_by_grp[g] = {
            "n": int(len(sub)),
            "median_purity": float(sub["purity"].median()),
            "iqr_25": float(sub["purity"].quantile(0.25)),
            "iqr_75": float(sub["purity"].quantile(0.75)),
            "frac_low_purity_lt040": float((sub["purity"] < 0.40).mean()),
            "median_unique_sv": float(sub["n_unique_sv"].median()),
            "frac_wgd": float(sub["is_wgd"].mean()),
            "median_fga_cn": float(sub["fga_cn_only"].median()),
        }
        print(
            f"  Drivers={g:3s}: N={len(sub):4d} | purity med={sub['purity'].median():.3f} "
            f"(IQR {sub['purity'].quantile(0.25):.3f}-{sub['purity'].quantile(0.75):.3f}) | "
            f"purity<0.40: {(sub['purity']<0.40).mean()*100:.1f}% | "
            f"med SV={sub['n_unique_sv'].median():.0f} | WGD={sub['is_wgd'].mean()*100:.1f}% | "
            f"med FGA={sub['fga_cn_only'].median()*100:.1f}%"
        )

    u_stat, p_pur = stats.mannwhitneyu(
        mal.loc[mal["driver_group"] == "0", "purity"],
        mal.loc[mal["driver_group"] != "0", "purity"],
    )
    rho_pur, p_rho = stats.spearmanr(mal["purity"], mal["n_coding_drivers"])
    print(f"  Purity (0 vs >=1 drivers) Mann-Whitney p={p_pur:.3e} | Spearman(purity, n_drivers) rho={rho_pur:.4f}, p={p_rho:.3e}")

    # Zero-driver rate by purity stratum
    strata_rates = {}
    for label, mask in [
        ("purity < 0.40", mal["purity"] < 0.40),
        ("0.40 <= purity < 0.60", (mal["purity"] >= 0.40) & (mal["purity"] < 0.60)),
        ("purity >= 0.60", mal["purity"] >= 0.60),
    ]:
        s = mal[mask]
        strata_rates[label] = {
            "n": int(len(s)),
            "n_0drv": int(s["zero_coding"].sum()),
            "frac_0drv": float(s["zero_coding"].mean()),
            "n_quiet": int(s["quiet_genome"].sum()),
            "frac_quiet": float(s["quiet_genome"].mean()),
        }
        print(
            f"  Stratum {label:22s}: N={len(s):4d} | 0-drv={s['zero_coding'].sum():3d} ({s['zero_coding'].mean()*100:5.2f}%) "
            f"| quiet={s['quiet_genome'].sum():3d} ({s['quiet_genome'].mean()*100:5.2f}%)"
        )

    # Within-histology purity check: does purity differ between 0-drv and >=1-drv within the same histology?
    mod_pur = smf.ols("purity ~ C(zero_coding) + C(histology_abbreviation)", data=mal).fit()
    pur_within_beta = float(mod_pur.params["C(zero_coding)[T.True]"])
    pur_within_p = float(mod_pur.pvalues["C(zero_coding)[T.True]"])
    print(f"  Within-histology OLS purity shift (0-drv vs >=1-drv): beta={pur_within_beta:+.4f}, p={pur_within_p:.3e}")

    # Fusion audit in 0-driver malignant tumors at purity >= 0.40
    hp = mal[mal["purity"] >= 0.40]
    hp0 = hp[hp["zero_coding"]]
    hp0_f = hp0[hp0["has_fusion_data"]]
    hp0_q = hp[hp["quiet_genome"]]
    hp0_qf = hp0_q[hp0_q["has_fusion_data"]]
    print(f"\n  [Purity >= 0.40] Malignant N={len(hp)} | 0-drv N={len(hp0)} ({len(hp0)/len(hp)*100:.2f}%) | "
          f"Quiet N={len(hp0_q)} ({len(hp0_q)/len(hp)*100:.2f}%) | "
          f"Ultra-quiet (FGA<10%) N={hp['ultra_quiet_genome'].sum()} ({hp['ultra_quiet_genome'].mean()*100:.2f}%)")
    print(f"  [Purity >= 0.40] 0-drv with fusion RNA-seq: N={len(hp0_f)} | with >=1 fusion gene: "
          f"{(hp0_f['n_fusion_genes']>0).sum()} ({(hp0_f['n_fusion_genes']>0).mean()*100:.1f}%) | "
          f"with 0 fusions: {(hp0_f['n_fusion_genes']==0).sum()} ({(hp0_f['n_fusion_genes']==0).mean()*100:.1f}%)")
    print(f"  [Purity >= 0.40] Quiet-genome with fusion RNA-seq: N={len(hp0_qf)} | with 0 fusions: "
          f"{(hp0_qf['n_fusion_genes']==0).sum()}/{len(hp0_qf)} ({(hp0_qf['n_fusion_genes']==0).mean()*100:.1f}%)")
    print(f"  [Purity >= 0.40] 0-drv with canonical SV driver hit (BRAF/ERG/MYC/TERT/etc.): "
          f"{(hp0['n_canonical_sv_hits']>0).sum()}/{len(hp0)} ({(hp0['n_canonical_sv_hits']>0).mean()*100:.1f}%)")

    # Confirmed deaths across three nested cohorts
    cohort_summary = {}
    for cname, mask in [
        ("all_malignant", pd.Series(True, index=mal.index)),
        ("purity_ge_040", mal["purity"] >= 0.40),
        ("purity_ge_060", mal["purity"] >= 0.60),
    ]:
        s = mal[mask]
        s0 = s[s["zero_coding"]]
        sq = s[s["quiet_genome"]]
        suq = s[s["ultra_quiet_genome"]]
        cohort_summary[cname] = {
            "n_total": int(len(s)),
            "n_deaths_total": int((s["OS"] == 1).sum()),
            "n_0drv": int(len(s0)),
            "frac_0drv": float(len(s0) / len(s)),
            "n_0drv_deaths": int((s0["OS"] == 1).sum()),
            "n_0drv_valid_surv": int(s0["valid_surv"].sum()),
            "n_0drv_valid_deaths": int(((s0["OS"] == 1) & s0["valid_surv"]).sum()),
            "n_quiet": int(len(sq)),
            "frac_quiet": float(len(sq) / len(s)),
            "n_quiet_deaths": int((sq["OS"] == 1).sum()),
            "n_ultra_quiet": int(len(suq)),
            "n_ultra_quiet_deaths": int((suq["OS"] == 1).sum()),
        }
        print(
            f"  COHORT {cname:14s}: N={len(s):4d} | 0-drv={len(s0):3d} ({len(s0)/len(s)*100:5.2f}%), "
            f"deaths={(s0['OS']==1).sum():3d} | quiet={len(sq):3d} ({len(sq)/len(s)*100:5.2f}%), "
            f"deaths={(sq['OS']==1).sum():2d} | ultra_quiet={len(suq):3d}, deaths={(suq['OS']==1).sum():2d}"
        )

    res["purity_by_driver_group"] = purity_by_grp
    res["purity_mannwhitney_0_vs_pos_p"] = float(p_pur)
    res["purity_spearman_rho"] = float(rho_pur)
    res["purity_spearman_p"] = float(p_rho)
    res["purity_within_histology_beta"] = pur_within_beta
    res["purity_within_histology_p"] = pur_within_p
    res["purity_strata_rates"] = strata_rates
    res["nested_cohorts"] = cohort_summary
    return res


def histology_prevalence_table(df):
    print("\n" + "=" * 80)
    print("SECTION 2: PER-HISTOLOGY PREVALENCE OF ZERO-DRIVER & QUIET-GENOME TUMORS")
    print("=" * 80)
    mal = df[~df["is_benign"]].copy()
    hp = mal[mal["purity"] >= 0.40].copy()
    uhp = mal[mal["purity"] >= 0.60].copy()

    rows = []
    for h, g_all in mal.groupby("histology_abbreviation"):
        g40 = hp[hp["histology_abbreviation"] == h]
        g60 = uhp[uhp["histology_abbreviation"] == h]
        if len(g40) == 0:
            continue
        g40_0 = g40[g40["zero_coding"]]
        g40_q = g40[g40["quiet_genome"]]
        g40_uq = g40[g40["ultra_quiet_genome"]]
        g40_0f = g40_0[g40_0["has_fusion_data"]]
        rows.append({
            "histology": h,
            "n_all": int(len(g_all)),
            "n_p40": int(len(g40)),
            "n_0drv_p40": int(len(g40_0)),
            "frac_0drv_p40": float(len(g40_0) / len(g40)),
            "deaths_total_p40": int((g40["OS"] == 1).sum()),
            "deaths_0drv_p40": int((g40_0["OS"] == 1).sum()),
            "n_quiet_p40": int(len(g40_q)),
            "frac_quiet_p40": float(len(g40_q) / len(g40)),
            "deaths_quiet_p40": int((g40_q["OS"] == 1).sum()),
            "n_uquiet_p40": int(len(g40_uq)),
            "deaths_uquiet_p40": int((g40_uq["OS"] == 1).sum()),
            "n_p60": int(len(g60)),
            "n_0drv_p60": int(g60["zero_coding"].sum()),
            "frac_0drv_p60": float(g60["zero_coding"].mean()) if len(g60) > 0 else np.nan,
            "deaths_0drv_p60": int(((g60["zero_coding"]) & (g60["OS"] == 1)).sum()),
            "med_pur_0drv_p40": float(g40_0["purity"].median()) if len(g40_0) > 0 else np.nan,
            "med_sv_0drv_p40": float(g40_0["n_unique_sv"].median()) if len(g40_0) > 0 else np.nan,
            "frac_wgd_0drv_p40": float(g40_0["is_wgd"].mean()) if len(g40_0) > 0 else np.nan,
            "n_0drv_fus_tested": int(len(g40_0f)),
            "n_0drv_fus_pos": int((g40_0f["n_fusion_genes"] > 0).sum()),
            "mortality_rate_p40": float((g40["OS"] == 1).sum() / g40["OS"].notna().sum()) if g40["OS"].notna().sum() > 0 else np.nan,
        })

    tab = pd.DataFrame(rows).sort_values(["frac_0drv_p40", "n_0drv_p40"], ascending=False)
    print(
        tab[["histology", "n_p40", "n_0drv_p40", "frac_0drv_p40", "deaths_0drv_p40",
             "n_quiet_p40", "deaths_quiet_p40", "n_0drv_p60", "deaths_0drv_p60",
             "med_sv_0drv_p40"]].to_string(index=False)
    )
    tab.to_csv(os.path.join(DATA_DIR, "pcawg_histology_zero_driver_summary.csv"), index=False)
    return tab


def run_cox_model(df_sub, formula_cols, strata_col=None, label=""):
    cols = ["OS_days", "OS"] + formula_cols + ([strata_col] if strata_col else [])
    d = df_sub[cols].dropna().copy()
    if len(d) < 30 or d["OS"].sum() < 10:
        return None
    cph = CoxPHFitter(penalizer=0.01)
    if strata_col:
        # Keep only strata with at least 1 event
        ev_by_s = d.groupby(strata_col)["OS"].sum()
        keep_s = ev_by_s[ev_by_s >= 1].index
        d = d[d[strata_col].isin(keep_s)].copy()
        cph.fit(d, duration_col="OS_days", event_col="OS", strata=[strata_col])
    else:
        cph.fit(d, duration_col="OS_days", event_col="OS")
    out = {
        "label": label,
        "n": int(len(d)),
        "events": int(d["OS"].sum()),
        "concordance": float(cph.concordance_index_),
        "terms": {},
    }
    for term in cph.summary.index:
        r = cph.summary.loc[term]
        out["terms"][term] = {
            "HR": float(r["exp(coef)"]),
            "CI_low": float(r["exp(coef) lower 95%"]),
            "CI_high": float(r["exp(coef) upper 95%"]),
            "p": float(r["p"]),
            "coef": float(r["coef"]),
        }
    return out


def survival_analysis(df, hist_tab):
    print("\n" + "=" * 80)
    print("SECTION 3: HISTOLOGY-STRATIFIED SURVIVAL & SIMPSON'S PARADOX AUDIT")
    print("=" * 80)
    mal = df[(~df["is_benign"]) & (df["valid_surv"])].copy()
    mal["drv_1_2"] = (mal["driver_group"] == "1-2").astype(int)
    mal["drv_ge3"] = (mal["driver_group"] == ">=3").astype(int)
    mal["drv_pos"] = (mal["n_coding_drivers"] >= 1).astype(int)
    mal["is_zero"] = (mal["n_coding_drivers"] == 0).astype(int)
    mal["is_quiet"] = mal["quiet_genome"].astype(int)
    mal["is_wgd_int"] = mal["is_wgd"].astype(int)
    mal["log_sv"] = np.log1p(mal["n_unique_sv"])
    mal["age_decade"] = mal["donor_age_at_diagnosis"] / 10.0

    # Define lethal histologies objectively (>=25% mortality among OS-known at purity>=0.40 and >=10 donors)
    lethal_hists = set(
        hist_tab.loc[(hist_tab["mortality_rate_p40"] >= 0.25) & (hist_tab["n_p40"] >= 10), "histology"]
    )
    print(f"Lethal histologies (>=25% mortality, N>=10): {sorted(lethal_hists)}")

    surv_results = {"lethal_histologies": sorted(lethal_hists), "models": {}, "within_histology": []}

    # 3A. Demonstrate Simpson's Paradox: Naive unstratified vs Histology-Stratified on purity >= 0.40
    hp = mal[mal["purity"] >= 0.40].copy()
    m_naive = run_cox_model(hp, ["drv_1_2", "drv_ge3"], strata_col=None, label="Naive_Unstratified_p40")
    m_strat = run_cox_model(hp, ["drv_1_2", "drv_ge3"], strata_col="histology_abbreviation", label="Stratified_p40")
    surv_results["models"]["naive_unstratified_p40"] = m_naive
    surv_results["models"]["stratified_p40"] = m_strat
    print("\n  [SIMPSON'S PARADOX CHECK at purity >= 0.40]:")
    for m in [m_naive, m_strat]:
        t1 = m["terms"]["drv_1_2"]
        t2 = m["terms"]["drv_ge3"]
        print(
            f"    {m['label']:26s} (N={m['n']}, ev={m['events']}): "
            f"1-2 vs 0 HR={t1['HR']:.3f} [{t1['CI_low']:.3f}-{t1['CI_high']:.3f}] p={t1['p']:.3e} | "
            f">=3 vs 0 HR={t2['HR']:.3f} [{t2['CI_low']:.3f}-{t2['CI_high']:.3f}] p={t2['p']:.3e}"
        )

    # 3B. Nested cohorts: All, purity>=0.40, purity>=0.60, Lethal-Only purity>=0.40, Lethal-Only purity>=0.60
    cohorts = {
        "all_malignant": mal,
        "purity_ge_040": mal[mal["purity"] >= 0.40],
        "purity_ge_060": mal[mal["purity"] >= 0.60],
        "lethal_p40": mal[(mal["purity"] >= 0.40) & (mal["histology_abbreviation"].isin(lethal_hists))],
        "lethal_p60": mal[(mal["purity"] >= 0.60) & (mal["histology_abbreviation"].isin(lethal_hists))],
    }

    print("\n  [NESTED HISTOLOGY-STRATIFIED COX MODELS]:")
    for cname, sub in cohorts.items():
        # Unadjusted stratified (0 vs 1-2 vs >=3)
        m1 = run_cox_model(sub, ["drv_1_2", "drv_ge3"], "histology_abbreviation", f"{cname}_strat_3grp")
        # Full adjusted stratified (+ purity + age + WGD + log_sv)
        m2 = run_cox_model(
            sub, ["drv_1_2", "drv_ge3", "purity", "age_decade", "is_wgd_int", "log_sv"],
            "histology_abbreviation", f"{cname}_strat_3grp_adj"
        )
        # Binary 0 vs >=1 adjusted
        m3 = run_cox_model(
            sub, ["is_zero", "purity", "age_decade", "is_wgd_int", "log_sv"],
            "histology_abbreviation", f"{cname}_strat_0vsPos_adj"
        )
        # Quiet genome vs driver-positive (>=1 coding driver) adjusted for purity + age
        sub_qv = sub[(sub["quiet_genome"]) | (sub["n_coding_drivers"] >= 1)].copy()
        m4 = run_cox_model(
            sub_qv, ["is_quiet", "purity", "age_decade"],
            "histology_abbreviation", f"{cname}_strat_QuietVsPos_adj"
        )
        # Continuous coding driver count
        m5 = run_cox_model(
            sub, ["n_coding_drivers", "purity", "age_decade", "is_wgd_int", "log_sv"],
            "histology_abbreviation", f"{cname}_strat_linear_adj"
        )
        for key, mod in [
            (f"{cname}_3grp", m1),
            (f"{cname}_3grp_adj", m2),
            (f"{cname}_0vsPos_adj", m3),
            (f"{cname}_QuietVsPos_adj", m4),
            (f"{cname}_linear_adj", m5),
        ]:
            surv_results["models"][key] = mod

        if m2 and m3 and m4:
            t1 = m2["terms"]["drv_1_2"]
            t2 = m2["terms"]["drv_ge3"]
            tz = m3["terms"]["is_zero"]
            tq = m4["terms"]["is_quiet"]
            print(f"    Cohort={cname:14s} (N={m2['n']}, ev={m2['events']}):")
            print(f"      Adj 1-2 vs 0  : HR={t1['HR']:.3f} [{t1['CI_low']:.3f}-{t1['CI_high']:.3f}] p={t1['p']:.4f}")
            print(f"      Adj >=3 vs 0  : HR={t2['HR']:.3f} [{t2['CI_low']:.3f}-{t2['CI_high']:.3f}] p={t2['p']:.4f}")
            print(f"      Adj 0 vs >=1  : HR={tz['HR']:.3f} [{tz['CI_low']:.3f}-{tz['CI_high']:.3f}] p={tz['p']:.4f}")
            print(f"      Adj Quiet vs+ : HR={tq['HR']:.3f} [{tq['CI_low']:.3f}-{tq['CI_high']:.3f}] p={tq['p']:.4f} (N={m4['n']}, ev={m4['events']})")

    # Sensitivity check: include deceased at day 0 as 0.5 days
    mal_day0 = df[(~df["is_benign"]) & (df["OS"].notna()) & ((df["OS_days"] > 0) | ((df["OS_days"] == 0) & (df["OS"] == 1)))].copy()
    mal_day0["OS_days"] = mal_day0["OS_days"].replace(0.0, 0.5)
    mal_day0["is_zero"] = (mal_day0["n_coding_drivers"] == 0).astype(int)
    mal_day0["is_wgd_int"] = mal_day0["is_wgd"].astype(int)
    mal_day0["log_sv"] = np.log1p(mal_day0["n_unique_sv"])
    mal_day0["age_decade"] = mal_day0["donor_age_at_diagnosis"] / 10.0
    m_sens = run_cox_model(
        mal_day0[mal_day0["purity"] >= 0.40],
        ["is_zero", "purity", "age_decade", "is_wgd_int", "log_sv"],
        "histology_abbreviation", "sens_day0_p40"
    )
    surv_results["models"]["sens_day0_p40"] = m_sens
    tzs = m_sens["terms"]["is_zero"]
    print(f"\n  [SENSITIVITY DAY-0 DEATHS INCLUDED, p>=0.40]: 0 vs >=1 HR={tzs['HR']:.3f} [{tzs['CI_low']:.3f}-{tzs['CI_high']:.3f}] p={tzs['p']:.4f}")

    # 3C. Within-Histology Log-Rank & Cox tests (every histology with >=5 zero-driver surv cases & >=2 zero-driver deaths, at purity >= 0.40)
    print("\n  [WITHIN-HISTOLOGY SURVIVAL TESTS (purity >= 0.40, >=5 0-drv cases & >=2 0-drv deaths)]:")
    for h, g in hp.groupby("histology_abbreviation"):
        g0 = g[g["zero_coding"]]
        gp = g[~g["zero_coding"]]
        if len(g0) >= 5 and g0["OS"].sum() >= 2 and len(gp) >= 10 and gp["OS"].sum() >= 3:
            lr = logrank_test(g0["OS_days"], gp["OS_days"], event_observed_A=g0["OS"], event_observed_B=gp["OS"])
            # Cox within histology (0 vs >=1)
            mc = run_cox_model(g, ["is_zero", "purity"], strata_col=None, label=f"within_{h}")
            hr = mc["terms"]["is_zero"]["HR"] if mc else np.nan
            ci_l = mc["terms"]["is_zero"]["CI_low"] if mc else np.nan
            ci_h = mc["terms"]["is_zero"]["CI_high"] if mc else np.nan
            p_cox = mc["terms"]["is_zero"]["p"] if mc else np.nan

            km0 = KaplanMeierFitter().fit(g0["OS_years"], g0["OS"])
            kmp = KaplanMeierFitter().fit(gp["OS_years"], gp["OS"])
            row = {
                "histology": h,
                "n_0drv": int(len(g0)),
                "deaths_0drv": int(g0["OS"].sum()),
                "n_pos": int(len(gp)),
                "deaths_pos": int(gp["OS"].sum()),
                "med_os_0drv_yr": float(km0.median_survival_time_) if np.isfinite(km0.median_survival_time_) else None,
                "med_os_pos_yr": float(kmp.median_survival_time_) if np.isfinite(kmp.median_survival_time_) else None,
                "logrank_p": float(lr.p_value),
                "cox_HR_0vsPos_purAdj": float(hr),
                "cox_CI_low": float(ci_l),
                "cox_CI_high": float(ci_h),
                "cox_p": float(p_cox),
            }
            surv_results["within_histology"].append(row)
            print(
                f"    {h:20s} | 0-drv: {len(g0):2d} ({int(g0['OS'].sum()):2d} deaths) vs >=1: {len(gp):3d} ({int(gp['OS'].sum()):3d} deaths) "
                f"| LR p={lr.p_value:.4f} | pur-adj HR={hr:.2f} [{ci_l:.2f}-{ci_h:.2f}] p={p_cox:.4f}"
            )

    return surv_results


def rnaseq_cnmat_euclidean_audit(df):
    print("\n" + "=" * 80)
    print("SECTION 4: MATCHED PCAWG RNA-SEQ CNMAT 4-FIELD EUCLIDEAN L2 AUDIT (ZERO COSINE)")
    print("=" * 80)

    # Load donor RNA-seq
    rna = pd.read_csv(os.path.join(DATA_DIR, "pcawg_rnaseq_cnmat_donor.tsv"), sep="\t")
    rna_g = rna.set_index("gene_symbol").drop(columns=["ensembl_id"]).T
    rna_g.index.name = "icgc_donor_id"
    rna_g = rna_g.apply(pd.to_numeric, errors="coerce")

    # Load specimen RNA-seq to extract matched Normal solid tissues
    rna_sp = pd.read_csv(os.path.join(DATA_DIR, "pcawg_rnaseq_cnmat_specimen.tsv"), sep="\t")
    rna_sp_g = rna_sp.set_index("gene_symbol").drop(columns=["ensembl_id"]).T
    rna_sp_g.index.name = "icgc_specimen_id"
    rna_sp_g = rna_sp_g.apply(pd.to_numeric, errors="coerce")

    sp_type = pd.read_csv(os.path.join(DATA_DIR, "sp_specimen_type"), sep="\t").drop_duplicates("icgc_specimen_id")
    normal_types = {"Normal - solid tissue", "Normal - tissue adjacent to primary"}
    norm_sp_ids = set(sp_type.loc[sp_type["dcc_specimen_type"].isin(normal_types), "icgc_specimen_id"])
    norm_rna = rna_sp_g.loc[rna_sp_g.index.isin(norm_sp_ids)].copy()
    print(f"Loaded donor RNA-seq: {rna_g.shape} | Normal solid-tissue RNA-seq specimens: {norm_rna.shape}")

    # Merge with malignant high-purity (purity >= 0.40) Whitelist cohort
    mal = df[~df["is_benign"]].set_index("icgc_donor_id")
    m_all = mal.join(rna_g, how="inner")
    m40 = m_all[m_all["purity"] >= 0.40].copy()
    m60 = m_all[m_all["purity"] >= 0.60].copy()
    print(
        f"Matched Whitelist Malignant RNA-seq: All={len(m_all)} (0-drv={m_all['zero_coding'].sum()}) | "
        f"purity>=0.40: N={len(m40)} (0-drv={m40['zero_coding'].sum()}, quiet={m40['quiet_genome'].sum()}) | "
        f"purity>=0.60: N={len(m60)} (0-drv={m60['zero_coding'].sum()})"
    )

    # Standardize all 42 CNMAT genes using combined Tumor(p>=0.40) + Normal mean/std (pure Euclidean z-space!)
    genes_present = [g for g in ALL_CNMAT_GENES if g in m40.columns]
    assert len(genes_present) == len(ALL_CNMAT_GENES), f"Missing CNMAT genes: {set(ALL_CNMAT_GENES)-set(genes_present)}"

    comb_mat = pd.concat([m40[genes_present], norm_rna[genes_present]], axis=0)
    mu = comb_mat.mean(axis=0)
    sd = comb_mat.std(axis=0).replace(0, 1.0)

    Z_tum = (m40[genes_present] - mu) / sd
    Z_norm = (norm_rna[genes_present] - mu) / sd

    # Compute 4 module scores (signed mean z-score AND Euclidean L2 magnitude of module subvector)
    for mod_name, glist in CNMAT_MODULES.items():
        m40[f"mod_{mod_name}"] = Z_tum[glist].mean(axis=1)
        m40[f"l2_{mod_name}"] = np.linalg.norm(Z_tum[glist].values, axis=1)
        norm_rna[f"mod_{mod_name}"] = Z_norm[glist].mean(axis=1)
        norm_rna[f"l2_{mod_name}"] = np.linalg.norm(Z_norm[glist].values, axis=1)

    # Also compute proliferation / immune / CAF control markers
    for ctrl in ["MKI67", "TOP2A", "FAP", "PTPRC", "CD3D"]:
        m40[f"z_{ctrl}"] = (m40[ctrl] - m40[ctrl].mean()) / m40[ctrl].std()

    # Select histologies with BOTH >=3 zero-driver AND >=5 driver-positive RNA-seq tumors at purity >= 0.40
    h_counts = m40.groupby("histology_abbreviation")["zero_coding"].agg(n="size", n0="sum")
    h_counts["npos"] = h_counts["n"] - h_counts["n0"]
    shared_hists = sorted(h_counts[(h_counts["n0"] >= 3) & (h_counts["npos"] >= 5)].index)
    print(f"\nHistologies with >=3 0-drv AND >=5 >=1-drv matched RNA-seq (purity >= 0.40): {len(shared_hists)}")
    print(h_counts.loc[shared_hists].to_string())

    m40_sh = m40[m40["histology_abbreviation"].isin(shared_hists)].copy()
    Z_sh = Z_tum.loc[m40_sh.index]

    # TEST 4A: Full 42-gene CNMAT Euclidean L2 Manifold Convergence Test (within-histology!)
    # Compare:
    #  (1) Euclidean L2 distance between 0-drv centroid and >=1-drv centroid WITHIN each histology
    #  (2) Euclidean L2 distance between Tumor centroid (0-drv and >=1-drv) and Normal solid tissue centroid
    #  (3) Exact within-histology permutation test (2,000 permutations) of mean within-histology Euclidean L2 centroid shift!
    #  (4) Squared-distance RBF kernel similarity exp(-gamma * ||x - y||_2^2) (gamma = 1/(2*median_sq_dist))
    norm_centroid = Z_norm.values.mean(axis=0)

    within_hist_l2 = []
    obs_weighted_shift = 0.0
    total_w = 0.0
    d_tum0_to_norm_list = []
    d_tump_to_norm_list = []
    d_tum0_to_tump_c_list = []
    d_tump_to_tump_c_list = []

    for h in shared_hists:
        idx_h = m40_sh.index[m40_sh["histology_abbreviation"] == h]
        z_h = Z_sh.loc[idx_h].values
        is0 = m40_sh.loc[idx_h, "zero_coding"].values
        c0 = z_h[is0].mean(axis=0)
        cp = z_h[~is0].mean(axis=0)
        shift_l2 = float(np.linalg.norm(c0 - cp))
        # Individual sample Euclidean L2 distance to histology's multi-driver centroid (leave-one-out for >=1-drv!)
        d0_to_cp = np.linalg.norm(z_h[is0] - cp, axis=1)
        # Leave-one-out centroid for positive tumors so there is zero self-inclusion bias!
        n_pos = (~is0).sum()
        z_pos = z_h[~is0]
        cp_loo = (z_pos.sum(axis=0, keepdims=True) - z_pos) / (n_pos - 1)
        dp_to_cp = np.linalg.norm(z_pos - cp_loo, axis=1)

        # Distance to Normal solid tissue centroid
        d0_norm = np.linalg.norm(z_h[is0] - norm_centroid, axis=1)
        dp_norm = np.linalg.norm(z_pos - norm_centroid, axis=1)

        d_tum0_to_norm_list.extend(d0_norm.tolist())
        d_tump_to_norm_list.extend(dp_norm.tolist())
        d_tum0_to_tump_c_list.extend(d0_to_cp.tolist())
        d_tump_to_tump_c_list.extend(dp_to_cp.tolist())

        # Pairwise squared Euclidean distances & RBF kernel
        sq_0p = cdist(z_h[is0], z_pos, metric="sqeuclidean")
        sq_pp = cdist(z_pos, z_pos, metric="sqeuclidean")
        med_sq = float(np.median(sq_pp[np.triu_indices(n_pos, k=1)]))
        gamma = 1.0 / (2.0 * max(med_sq, 1e-6))
        rbf_0p = float(np.exp(-gamma * sq_0p).mean())
        rbf_pp = float(np.exp(-gamma * sq_pp[np.triu_indices(n_pos, k=1)]).mean())

        within_hist_l2.append({
            "histology": h,
            "n_0drv": int(is0.sum()),
            "n_pos": int(n_pos),
            "centroid_shift_L2": shift_l2,
            "mean_L2_0drv_to_posCentroid": float(d0_to_cp.mean()),
            "mean_L2_pos_to_posCentroid_LOO": float(dp_to_cp.mean()),
            "mean_L2_0drv_to_NormalCentroid": float(d0_norm.mean()),
            "mean_L2_pos_to_NormalCentroid": float(dp_norm.mean()),
            "rbf_kernel_0_to_pos": rbf_0p,
            "rbf_kernel_pos_to_pos": rbf_pp,
            "rbf_ratio": float(rbf_0p / rbf_pp),
        })
        w = float(is0.sum())
        obs_weighted_shift += w * shift_l2
        total_w += w

    obs_weighted_shift /= total_w

    # Within-histology permutation test (2000 perms) for observed centroid shift
    rng = np.random.default_rng(42)
    n_perm = 2000
    perm_shifts = np.zeros(n_perm)
    hist_arrays = []
    for h in shared_hists:
        idx_h = m40_sh.index[m40_sh["histology_abbreviation"] == h]
        hist_arrays.append((Z_sh.loc[idx_h].values, int(m40_sh.loc[idx_h, "zero_coding"].sum())))

    for b in range(n_perm):
        acc = 0.0
        for z_h, n0 in hist_arrays:
            perm_idx = rng.permutation(len(z_h))
            c0 = z_h[perm_idx[:n0]].mean(axis=0)
            cp = z_h[perm_idx[n0:]].mean(axis=0)
            acc += n0 * np.linalg.norm(c0 - cp)
        perm_shifts[b] = acc / total_w

    perm_p = float((np.sum(perm_shifts >= obs_weighted_shift) + 1) / (n_perm + 1))
    u_d, p_d_to_pos = stats.mannwhitneyu(d_tum0_to_tump_c_list, d_tump_to_tump_c_list)
    u_n, p_d_to_norm = stats.mannwhitneyu(d_tum0_to_norm_list, d_tump_to_norm_list)
    # Normal-to-Normal LOO distance for reference
    zn = Z_norm.values
    zn_loo = (zn.sum(axis=0, keepdims=True) - zn) / (len(zn) - 1)
    d_norm_to_norm = np.linalg.norm(zn - zn_loo, axis=1)

    print("\n  [42-GENE CNMAT EUCLIDEAN L2 MANIFOLD CONVERGENCE (within shared histologies, p>=0.40)]:")
    print(f"    Weighted within-histology centroid shift (0-drv vs >=1-drv) L2 = {obs_weighted_shift:.3f} "
          f"(null perm mean={perm_shifts.mean():.3f} +/- {perm_shifts.std():.3f}, perm p={perm_p:.4f})")
    print(f"    Sample Euclidean L2 to histology's >=1-drv centroid (LOO):")
    print(f"      0-driver tumors : mean={np.mean(d_tum0_to_tump_c_list):.3f}, med={np.median(d_tum0_to_tump_c_list):.3f}")
    print(f"      >=1-driver tumor: mean={np.mean(d_tump_to_tump_c_list):.3f}, med={np.median(d_tump_to_tump_c_list):.3f} (MW p={p_d_to_pos:.4e})")
    print(f"    Sample Euclidean L2 to Normal solid-tissue centroid:")
    print(f"      Normal tissues (LOO): mean={d_norm_to_norm.mean():.3f}, med={np.median(d_norm_to_norm):.3f}")
    print(f"      0-driver tumors     : mean={np.mean(d_tum0_to_norm_list):.3f}, med={np.median(d_tum0_to_norm_list):.3f}")
    print(f"      >=1-driver tumors   : mean={np.mean(d_tump_to_norm_list):.3f}, med={np.median(d_tump_to_norm_list):.3f} (0 vs >=1 MW p={p_d_to_norm:.4e})")
    print(pd.DataFrame(within_hist_l2)[["histology", "n_0drv", "n_pos", "centroid_shift_L2",
                                         "mean_L2_0drv_to_posCentroid", "mean_L2_pos_to_posCentroid_LOO",
                                         "rbf_ratio"]].to_string(index=False))

    # TEST 4B: Module-Level OLS controlling for Histology + Purity (ALL p>=0.40 matched RNA-seq AND shared histologies AND p>=0.60!)
    print("\n  [CNMAT 4-FIELD MODULE COMPARISONS: OLS ~ zero_coding + purity + C(histology_abbreviation)]:")
    module_ols = {}
    for mod_name in CNMAT_MODULES.keys():
        col = f"mod_{mod_name}"
        l2col = f"l2_{mod_name}"
        # Fit on all p>=0.40 matched RNA-seq
        fit_z = smf.ols(f"{col} ~ C(zero_coding) + purity + C(histology_abbreviation)", data=m40).fit()
        fit_l2 = smf.ols(f"{l2col} ~ C(zero_coding) + purity + C(histology_abbreviation)", data=m40).fit()
        # Also purity >= 0.60
        m60_sub = m40[m40["purity"] >= 0.60]
        fit_z60 = smf.ols(f"{col} ~ C(zero_coding) + purity + C(histology_abbreviation)", data=m60_sub).fit()
        # Also compare Tumor (0-drv) vs Normal tissue
        u_tn0, p_tn0 = stats.mannwhitneyu(m40.loc[m40["zero_coding"], col], norm_rna[col])
        u_tnp, p_tnp = stats.mannwhitneyu(m40.loc[~m40["zero_coding"], col], norm_rna[col])

        module_ols[mod_name] = {
            "p40_z_beta_0vsPos": float(fit_z.params["C(zero_coding)[T.True]"]),
            "p40_z_se": float(fit_z.bse["C(zero_coding)[T.True]"]),
            "p40_z_p": float(fit_z.pvalues["C(zero_coding)[T.True]"]),
            "p40_l2_beta_0vsPos": float(fit_l2.params["C(zero_coding)[T.True]"]),
            "p40_l2_p": float(fit_l2.pvalues["C(zero_coding)[T.True]"]),
            "p60_z_beta_0vsPos": float(fit_z60.params["C(zero_coding)[T.True]"]),
            "p60_z_p": float(fit_z60.pvalues["C(zero_coding)[T.True]"]),
            "mean_normal": float(norm_rna[col].mean()),
            "mean_0drv_p40": float(m40.loc[m40["zero_coding"], col].mean()),
            "mean_pos_p40": float(m40.loc[~m40["zero_coding"], col].mean()),
            "mw_0drv_vs_normal_p": float(p_tn0),
            "mw_pos_vs_normal_p": float(p_tnp),
            "mean_l2_normal": float(norm_rna[l2col].mean()),
            "mean_l2_0drv_p40": float(m40.loc[m40["zero_coding"], l2col].mean()),
            "mean_l2_pos_p40": float(m40.loc[~m40["zero_coding"], l2col].mean()),
        }
        r = module_ols[mod_name]
        print(
            f"    {mod_name:20s}: Normal={r['mean_normal']:+.3f} | 0-drv={r['mean_0drv_p40']:+.3f} | >=1-drv={r['mean_pos_p40']:+.3f} | "
            f"within-hist beta={r['p40_z_beta_0vsPos']:+.3f} (p={r['p40_z_p']:.4f}) | "
            f"L2 beta={r['p40_l2_beta_0vsPos']:+.3f} (p={r['p40_l2_p']:.4f}) | "
            f"p>=0.60 beta={r['p60_z_beta_0vsPos']:+.3f} (p={r['p60_z_p']:.4f})"
        )

    # Also check proliferation & immune/CAF control markers within-histology!
    ctrl_ols = {}
    print("\n  [CONTROL MARKERS (Proliferation / Stroma / Immune) within-histology + purity]:")
    for ctrl in ["MKI67", "TOP2A", "FAP", "PTPRC", "CD3D"]:
        fit_c = smf.ols(f"z_{ctrl} ~ C(zero_coding) + purity + C(histology_abbreviation)", data=m40).fit()
        ctrl_ols[ctrl] = {
            "beta_0vsPos": float(fit_c.params["C(zero_coding)[T.True]"]),
            "p": float(fit_c.pvalues["C(zero_coding)[T.True]"]),
        }
        print(f"    {ctrl:8s}: within-hist+purity beta(0 vs >=1) = {ctrl_ols[ctrl]['beta_0vsPos']:+.3f}, p={ctrl_ols[ctrl]['p']:.4e}")

    # TEST 4C: Gene-Level Audit across all 42 CNMAT genes (OLS controlling for histology + purity, BH-FDR!)
    gene_rows = []
    for mod_name, glist in CNMAT_MODULES.items():
        for g in glist:
            tmp = m40[["zero_coding", "purity", "histology_abbreviation"]].copy()
            tmp["val"] = Z_tum[g]
            fit = smf.ols("val ~ C(zero_coding) + purity + C(histology_abbreviation)", data=tmp).fit()
            gene_rows.append({
                "module": mod_name,
                "gene": g,
                "beta_0vsPos": float(fit.params["C(zero_coding)[T.True]"]),
                "se": float(fit.bse["C(zero_coding)[T.True]"]),
                "p": float(fit.pvalues["C(zero_coding)[T.True]"]),
                "normal_z": float(Z_norm[g].mean()),
                "tum0_z": float(Z_tum.loc[m40["zero_coding"], g].mean()),
                "tump_z": float(Z_tum.loc[~m40["zero_coding"], g].mean()),
            })
    gdf = pd.DataFrame(gene_rows)
    gdf["q_fdr"] = multipletests(gdf["p"], method="fdr_bh")[1]
    gdf = gdf.sort_values("p")
    print("\n  [TOP DIFFERENTIAL CNMAT GENES (0-drv vs >=1-drv, histology+purity adjusted, BH-FDR)]:")
    print(gdf.head(15).to_string(index=False))
    gdf.to_csv(os.path.join(DATA_DIR, "pcawg_cnmat_gene_ols.csv"), index=False)

    # Save tumor+normal module table for plotting
    m40_save = m40[
        ["histology_abbreviation", "purity", "n_coding_drivers", "driver_group", "zero_coding", "quiet_genome"]
        + [f"mod_{m}" for m in CNMAT_MODULES.keys()]
        + [f"l2_{m}" for m in CNMAT_MODULES.keys()]
    ].copy()
    # Add Euclidean L2 distance to normal centroid for every sample
    m40_save["L2_to_normal_centroid"] = np.linalg.norm(Z_tum.values - norm_centroid, axis=1)
    m40_save.to_csv(os.path.join(DATA_DIR, "pcawg_cnmat_rnaseq_p40.csv"))

    norm_save = norm_rna[
        [f"mod_{m}" for m in CNMAT_MODULES.keys()]
        + [f"l2_{m}" for m in CNMAT_MODULES.keys()]
    ].copy()
    norm_save["L2_to_normal_centroid"] = d_norm_to_norm
    norm_save.to_csv(os.path.join(DATA_DIR, "pcawg_cnmat_rnaseq_normal.csv"))

    return {
        "n_matched_all": int(len(m_all)),
        "n_matched_p40": int(len(m40)),
        "n_matched_p40_0drv": int(m40["zero_coding"].sum()),
        "n_matched_p40_quiet": int(m40["quiet_genome"].sum()),
        "n_matched_p60": int(len(m60)),
        "n_matched_p60_0drv": int(m60["zero_coding"].sum()),
        "n_normal_specimens": int(len(norm_rna)),
        "shared_histologies": shared_hists,
        "within_hist_l2": within_hist_l2,
        "weighted_centroid_shift_L2": float(obs_weighted_shift),
        "perm_null_mean_L2": float(perm_shifts.mean()),
        "perm_null_std_L2": float(perm_shifts.std()),
        "perm_p": perm_p,
        "mean_L2_0drv_to_posCentroid": float(np.mean(d_tum0_to_tump_c_list)),
        "mean_L2_pos_to_posCentroid_LOO": float(np.mean(d_tump_to_tump_c_list)),
        "mw_L2_to_posCentroid_p": float(p_d_to_pos),
        "mean_L2_normal_to_normalCentroid_LOO": float(d_norm_to_norm.mean()),
        "mean_L2_0drv_to_NormalCentroid": float(np.mean(d_tum0_to_norm_list)),
        "mean_L2_pos_to_NormalCentroid": float(np.mean(d_tump_to_norm_list)),
        "mw_L2_to_NormalCentroid_0vsPos_p": float(p_d_to_norm),
        "module_ols": module_ols,
        "control_ols": ctrl_ols,
        "top_genes_fdr_lt_010": gdf[gdf["q_fdr"] < 0.10].to_dict(orient="records"),
    }


def main():
    df = build_master_table()
    r1 = audit_purity_and_confounders(df)
    hist_tab = histology_prevalence_table(df)
    r3 = survival_analysis(df, hist_tab)
    r4 = rnaseq_cnmat_euclidean_audit(df)

    all_res = {
        "purity_and_confounders": r1,
        "survival": r3,
        "rnaseq_cnmat": r4,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved complete JSON results to {OUT_JSON}")


if __name__ == "__main__":
    main()
