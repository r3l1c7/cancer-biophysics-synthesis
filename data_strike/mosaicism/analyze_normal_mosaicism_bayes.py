"""
ANTI-EINSTELLUNG EMPIRICAL HIT #3:
The Normal-Organ Somatic Mosaicism Bayesian Collapse

Real raw public datasets analyzed (ZERO synthetic/simulated data):
  1. Martincorena et al., Science 2018 — Normal Human Esophagus (9 cancer-free donors, ages 20-75, 844 biopsies = 16.88 cm^2, 6,935 calls)
  2. Lawson et al., Science 2020 — Normal Human Bladder Urothelium (Zenodo 3966023 + im3sanger GitHub: 15 cancer-free transplant donors + 5 cystectomy patients, 1,637 biopsies, 42,330 calls + official dNdScv tables)
  3. Martincorena et al., Science 2015 — Normal Sun-Exposed Human Eyelid Skin (4 cancer-free donors, ages 55-73, 234 biopsies = 4.63 cm^2, 3,514 calls)
  4. TCGA PanCancer Atlas via cBioPortal REST API — Matched Human Carcinomas:
       - ESCC (Esophageal Squamous Cell Carcinoma, n=95) & EAC (n=87)
       - BLCA (Bladder Urothelial Carcinoma, n=410)
  5. PCAWG Whole-Genome Consortium (Xena) — Cross-validation across Bladder-TCC (n=23), Eso-AdenoCA (n=97), Head-SCC (n=56), Lung-SCC (n=47), Skin-Melanoma (n=107)

STRICT GEOMETRIC GUARDRAIL: ZERO cosine similarity anywhere.
All spectrum distances use exact Euclidean L2 norm ||p_cancer - p_normal||_2 and squared-L2 decomposition.
"""

import glob
import json
import math
import os
import re
from io import StringIO

import numpy as np
import pandas as pd
from scipy import stats

BASE = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike"
MOSAIC = os.path.join(BASE, "mosaicism")
PCAWG = os.path.join(BASE, "pcawg")
LAWSON_ROOT = glob.glob(os.path.join(MOSAIC, "lawson2020_bladder", "*"))[0]


def katz_lr_ci(k_c, n_c, k_n, n_n, alpha=0.05):
    """
    Exact empirical Bayes Likelihood Ratio LR = P(mut | Cancer) / P(mut | Normal)
    with Katz log-scale 95% CI (Haldane-Anscombe +0.5 continuity correction ONLY when a count is 0)
    plus exact two-sided Fisher exact p-value and Odds Ratio.
    """
    p_c = k_c / n_c
    p_n = k_n / n_n
    # Continuity-adjusted counts for CI/LR when 0 occurs
    kc_a = k_c + 0.5 if (k_c == 0 or k_n == 0) else k_c
    kn_a = k_n + 0.5 if (k_c == 0 or k_n == 0) else k_n
    nc_a = n_c + 1.0 if (k_c == 0 or k_n == 0) else n_c
    nn_a = n_n + 1.0 if (k_c == 0 or k_n == 0) else n_n

    lr = (kc_a / nc_a) / (kn_a / nn_a)
    se_log = math.sqrt((1.0 / kc_a) - (1.0 / nc_a) + (1.0 / kn_a) - (1.0 / nn_a))
    z = stats.norm.ppf(1 - alpha / 2)
    ci_lo = math.exp(math.log(lr) - z * se_log)
    ci_hi = math.exp(math.log(lr) + z * se_log)

    # Fisher exact test on integer-rounded counts
    kc_i = int(round(k_c))
    nc_i = int(round(n_c))
    kn_i = int(round(k_n))
    nn_i = int(round(n_n))
    table = [[kc_i, max(0, nc_i - kc_i)], [kn_i, max(0, nn_i - kn_i)]]
    or_val, p_fisher = stats.fisher_exact(table)

    return {
        "p_cancer": float(p_c),
        "p_normal": float(p_n),
        "lr": float(lr),
        "log2_lr": float(math.log2(lr)),
        "lr_ci_lo": float(ci_lo),
        "lr_ci_hi": float(ci_hi),
        "log2_ci_lo": float(math.log2(ci_lo)),
        "log2_ci_hi": float(math.log2(ci_hi)),
        "odds_ratio": float(or_val) if np.isfinite(or_val) else None,
        "fisher_p": float(p_fisher),
        "zero_corrected": bool(k_c == 0 or k_n == 0),
    }


def main():
    results = {}

    # =========================================================================
    # 1. NORMAL HUMAN ESOPHAGUS (Martincorena 2018) vs TCGA ESCC (n=95)
    # =========================================================================
    e_dir = os.path.join(MOSAIC, "martincorena2018_esophagus")
    esoph = pd.read_csv(os.path.join(e_dir, "esophagus.csv"))
    e_don = pd.read_csv(os.path.join(e_dir, "donorinfo.csv")).sort_values("Age2").reset_index(drop=True)
    e_don["area_cm2"] = e_don["Nsamples"] * 0.02  # each biopsy is 2 mm^2 = 0.02 cm^2

    nonsyn_e = {"Missense", "Nonsense", "Essential_Splice", "no-SNV", "Stop_loss"}
    e_ns = esoph[esoph["impact"].isin(nonsyn_e)].copy()
    e_syn = esoph[esoph["impact"] == "Synonymous"].copy()

    # Load TCGA ESCA -> isolate histological match ESCC (n=95) + EAC (n=87)
    tcga_dir = os.path.join(MOSAIC, "tcga_cbioportal")
    esca_samps = set(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_sequenced_samples.json")))["sampleIds"])
    esca_clin = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_clinical_sample.json"))))
    escc_samps = set(esca_clin[(esca_clin["clinicalAttributeId"] == "CANCER_TYPE_DETAILED") &
                               (esca_clin["value"] == "Esophageal Squamous Cell Carcinoma") &
                               (esca_clin["sampleId"].isin(esca_samps))]["sampleId"])
    eac_samps = set(esca_clin[(esca_clin["clinicalAttributeId"] == "CANCER_TYPE_DETAILED") &
                              (esca_clin["value"] == "Esophageal Adenocarcinoma") &
                              (esca_clin["sampleId"].isin(esca_samps))]["sampleId"])
    esca_muts = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "esca_tcga_pan_can_atlas_2018_mutations_panel.json"))))
    esca_muts["gene_sym"] = esca_muts["gene"].apply(lambda x: x["hugoGeneSymbol"] if isinstance(x, dict) else x)
    esca_ns = esca_muts[esca_muts["mutationType"] != "Silent"].copy()

    # Load PCAWG Eso-AdenoCA (n=97) + Bladder-TCC (n=23) + Head-SCC (n=56) + Lung-SCC (n=47)
    hist = pd.read_csv(os.path.join(PCAWG, "pcawg_specimen_histology_August2016_v9_donor.tsv"), sep="\t", low_memory=False)
    maf = pd.read_csv(os.path.join(PCAWG, "October_2016_whitelist_2583.snv_mnv_indel.maf.coding.xena.tsv"), sep="\t", low_memory=False)
    maf_samples = set(maf["Sample"].unique())
    hist_m = hist[hist["icgc_specimen_id"].isin(maf_samples)].drop_duplicates("icgc_specimen_id")
    pcawg_eso_ids = set(hist_m[hist_m["histology_abbreviation"] == "Eso-AdenoCA"]["icgc_specimen_id"])
    pcawg_blca_ids = set(hist_m[hist_m["histology_abbreviation"] == "Bladder-TCC"]["icgc_specimen_id"])
    maf_ns = maf[maf["effect"] != "Silent"].copy()

    aged_donors = e_don[e_don["Age2"] >= 44]["patient"].tolist()  # 6 donors ages 44-75 (571 biopsies = 11.42 cm^2)
    all_donors = e_don["patient"].tolist()  # 9 donors ages 20-75 (844 biopsies = 16.88 cm^2)
    n_biops_aged = int(e_don[e_don["Age2"] >= 44]["Nsamples"].sum())
    area_aged_cm2 = n_biops_aged * 0.02
    n_biops_all = int(e_don["Nsamples"].sum())
    area_all_cm2 = n_biops_all * 0.02
    n_escc = len(escc_samps)
    n_eac = len(eac_samps)

    # Donor-level age scaling table
    donor_rows = []
    for _, dr in e_don.iterrows():
        pid = dr["patient"]
        nsamp = int(dr["Nsamples"])
        area = nsamp * 0.02
        sub = e_ns[e_ns["donor"] == pid]
        sub_s = e_syn[e_syn["donor"] == pid]
        n1_sv = sub[sub["gene"] == "NOTCH1"]["sumvaf"].sum()
        tp_sv = sub[sub["gene"] == "TP53"]["sumvaf"].sum()
        n2_sv = sub[sub["gene"] == "NOTCH2"]["sumvaf"].sum()
        f1_sv = sub[sub["gene"] == "FAT1"]["sumvaf"].sum()
        n3_sv = sub[sub["gene"] == "NOTCH3"]["sumvaf"].sum()
        donor_rows.append({
            "donor": pid,
            "age_range": dr["Age"],
            "age_mid": float(dr["Age2"]),
            "age_cat": dr["Agecategory"],
            "sex": dr["Sez"],
            "n_biopsies": nsamp,
            "area_cm2": area,
            "n_ns_clones": int(len(sub)),
            "n_syn_clones": int(len(sub_s)),
            "ns_clones_per_cm2": float(len(sub) / area),
            "notch1_clones": int(len(sub[sub["gene"] == "NOTCH1"])),
            "tp53_clones": int(len(sub[sub["gene"] == "TP53"])),
            "notch1_frac_1x": float(min(1.0, n1_sv / nsamp)),
            "notch1_frac_2x": float(min(1.0, 2.0 * n1_sv / nsamp)),
            "tp53_frac_1x": float(min(1.0, tp_sv / nsamp)),
            "tp53_frac_2x": float(min(1.0, 2.0 * tp_sv / nsamp)),
            "notch2_frac_2x": float(min(1.0, 2.0 * n2_sv / nsamp)),
            "fat1_frac_2x": float(min(1.0, 2.0 * f1_sv / nsamp)),
            "notch3_frac_2x": float(min(1.0, 2.0 * n3_sv / nsamp)),
        })
    df_e_donors = pd.DataFrame(donor_rows)

    # Exact age-scaling statistics (OLS, Pearson r, Spearman rho)
    age_stats = {}
    for col in ["ns_clones_per_cm2", "notch1_frac_2x", "notch1_frac_1x", "tp53_frac_2x", "tp53_frac_1x"]:
        x = df_e_donors["age_mid"].values
        y = df_e_donors[col].values
        r_p, p_p = stats.pearsonr(x, y)
        r_s, p_s = stats.spearmanr(x, y)
        reg = stats.linregress(x, y)
        age_stats[col] = {
            "ols_slope_per_year": float(reg.slope),
            "ols_intercept": float(reg.intercept),
            "ols_r2": float(reg.rvalue ** 2),
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "spearman_rho": float(r_s),
            "spearman_p": float(p_s),
        }

    # Gene-level Bayes LR across ALL 74 panel genes in Normal Esophagus vs TCGA ESCC
    esoph_panel_genes = sorted(esoph["gene"].unique())
    e_don_nsamp = e_don.set_index("patient")["Nsamples"].to_dict()
    ESOPH_SURFACE_CM2 = 120.0  # Standard human adult esophageal mucosal surface area (~25 cm x 4.8 cm)
    LIFETIME_EC_RISK = 0.005   # US SEER lifetime risk ~0.5% (upper bound for ESCC; Western ESCC ~0.18%)

    esoph_gene_rows = []
    for g in esoph_panel_genes:
        sub_all = e_ns[e_ns["gene"] == g]
        sub_aged = sub_all[sub_all["donor"].isin(aged_donors)]
        n_syn_all = int(len(e_syn[e_syn["gene"] == g]))
        n_ns_all = int(len(sub_all))
        n_ns_aged = int(len(sub_aged))

        # Per-donor cell fraction (1x biallelic lower bound and 2x diploid het)
        f1_aged_list, f2_aged_list = [], []
        f1_all_list, f2_all_list = [], []
        for d in all_donors:
            ns = e_don_nsamp[d]
            sv = sub_all[sub_all["donor"] == d]["sumvaf"].sum()
            f1 = min(1.0, sv / ns)
            f2 = min(1.0, 2.0 * sv / ns)
            f1_all_list.append(f1)
            f2_all_list.append(f2)
            if d in aged_donors:
                f1_aged_list.append(f1)
                f2_aged_list.append(f2)

        # Area-weighted (pooled across all 571 aged biopsies)
        sv_aged_tot = sub_aged["sumvaf"].sum()
        p_aged_1x = float(np.mean(f1_aged_list))
        p_aged_2x = float(np.mean(f2_aged_list))
        p_all_2x = float(np.mean(f2_all_list))

        # Effective mutated biopsies among 571 aged biopsies for exact Katz 95% CI & Fisher test
        k_norm_2x = p_aged_2x * n_biops_aged
        k_norm_1x = p_aged_1x * n_biops_aged

        k_escc = int(esca_ns[(esca_ns["gene_sym"] == g) & (esca_ns["sampleId"].isin(escc_samps))]["sampleId"].nunique())
        k_eac = int(esca_ns[(esca_ns["gene_sym"] == g) & (esca_ns["sampleId"].isin(eac_samps))]["sampleId"].nunique())
        k_pcawg_eac = int(maf_ns[(maf_ns["gene"] == g) & (maf_ns["Sample"].isin(pcawg_eso_ids))]["Sample"].nunique())

        bayes_2x = katz_lr_ci(k_escc, n_escc, k_norm_2x, n_biops_aged)
        bayes_1x = katz_lr_ci(k_escc, n_escc, k_norm_1x, n_biops_aged)

        # Clone density & per-clone PPV upper bound in aged human esophagus
        clones_per_cm2_aged = n_ns_aged / area_aged_cm2
        clones_per_organ_aged = clones_per_cm2_aged * ESOPH_SURFACE_CM2
        if clones_per_organ_aged > 0 and k_escc > 0:
            ppv_clone_upper = (LIFETIME_EC_RISK * (k_escc / n_escc)) / clones_per_organ_aged
        else:
            ppv_clone_upper = None

        esoph_gene_rows.append({
            "gene": g,
            "n_ns_all9": n_ns_all,
            "n_syn_all9": n_syn_all,
            "ns_ratio_raw": float(n_ns_all / n_syn_all) if n_syn_all > 0 else float("inf"),
            "n_ns_aged6": n_ns_aged,
            "donors_all9": int(sub_all["donor"].nunique()),
            "donors_aged6": int(sub_aged["donor"].nunique()),
            "p_norm_aged_2x": p_aged_2x,
            "p_norm_aged_1x": p_aged_1x,
            "p_norm_all_2x": p_all_2x,
            "k_escc": k_escc,
            "p_escc": float(k_escc / n_escc),
            "k_eac": k_eac,
            "p_eac": float(k_eac / n_eac),
            "k_pcawg_eac": k_pcawg_eac,
            "p_pcawg_eac": float(k_pcawg_eac / len(pcawg_eso_ids)),
            "lr_2x": bayes_2x["lr"],
            "log2_lr_2x": bayes_2x["log2_lr"],
            "lr_2x_ci_lo": bayes_2x["lr_ci_lo"],
            "lr_2x_ci_hi": bayes_2x["lr_ci_hi"],
            "fisher_p_2x": bayes_2x["fisher_p"],
            "lr_1x": bayes_1x["lr"],
            "log2_lr_1x": bayes_1x["log2_lr"],
            "lr_1x_ci_lo": bayes_1x["lr_ci_lo"],
            "lr_1x_ci_hi": bayes_1x["lr_ci_hi"],
            "fisher_p_1x": bayes_1x["fisher_p"],
            "clones_per_cm2_aged": float(clones_per_cm2_aged),
            "clones_per_organ_aged": float(clones_per_organ_aged),
            "ppv_clone_upper": float(ppv_clone_upper) if ppv_clone_upper is not None else None,
        })

    df_esoph_genes = pd.DataFrame(esoph_gene_rows).sort_values("n_ns_aged6", ascending=False).reset_index(drop=True)

    # Exact Euclidean L2 distance between Normal Aged Esophagus vs TCGA ESCC driver vectors
    # Use the canonical Martincorena-selected esophageal drivers + key ESCC drivers strictly inside the 74-gene panel
    canon_esoph_candidates = [
        "NOTCH1", "TP53", "NOTCH2", "FAT1", "NOTCH3", "ARID1A", "KMT2D",
        "PIK3CA", "CREBBP", "CUL3", "AJUBA", "NFE2L2", "CDKN2A", "KMT2C", "RB1", "FBXW7", "TP63", "CASP8"
    ]
    canon_esoph_drivers = [g for g in canon_esoph_candidates if g in set(esoph_panel_genes)]
    sub_e = df_esoph_genes[df_esoph_genes["gene"].isin(canon_esoph_drivers)].set_index("gene").loc[canon_esoph_drivers]
    p_c_vec = sub_e["p_escc"].values
    p_n2_vec = sub_e["p_norm_aged_2x"].values
    p_n1_vec = sub_e["p_norm_aged_1x"].values

    diff_2x = p_c_vec - p_n2_vec
    l2_dist_2x = float(np.linalg.norm(diff_2x, ord=2))
    l2_sq_total_2x = float(np.sum(diff_2x ** 2))
    l2_sq_above_2x = float(np.sum(diff_2x[diff_2x > 0] ** 2))  # Cancer > Normal
    l2_sq_below_2x = float(np.sum(diff_2x[diff_2x < 0] ** 2))  # Normal > Cancer!
    notch1_sq_share_2x = float((diff_2x[0] ** 2) / l2_sq_total_2x)

    diff_1x = p_c_vec - p_n1_vec
    l2_dist_1x = float(np.linalg.norm(diff_1x, ord=2))
    l2_sq_total_1x = float(np.sum(diff_1x ** 2))
    l2_sq_below_1x = float(np.sum(diff_1x[diff_1x < 0] ** 2))

    # =========================================================================
    # 2. NORMAL HUMAN BLADDER (Lawson 2020) vs TCGA BLCA (n=410) & PCAWG (n=23)
    # =========================================================================
    # (A) Extract official Lawson 2020 Sanger dNdScv tables directly from Zenodo HTML
    html = open(os.path.join(LAWSON_ROOT, "Supplementary_code_driver_analyses.html"), encoding="utf-8", errors="ignore").read()
    tables_html = re.findall(r'<table.*?</table>', html, re.S)
    lawson_t1_transplant = pd.read_html(StringIO(tables_html[0]))[0]  # 15 cancer-free transplant donors
    lawson_t3_all20 = pd.read_html(StringIO(tables_html[2]))[0]       # All 20 donors
    lawson_t6_tcga = pd.read_html(StringIO(tables_html[5]))[0]        # TCGA BLCA n=411

    # Merge Table 1 (15 healthy transplant donors) with Table 6 (TCGA BLCA n=411) on gene_name
    dnds_cmp = pd.merge(
        lawson_t1_transplant[["gene_name", "n_syn", "n_mis", "n_non", "n_spl", "n_ind", "wmis_cv", "wnon_cv", "wind_cv", "qglobal_cv"]],
        lawson_t6_tcga[["gene_name", "wmis_cv", "wnon_cv", "wind_cv", "qglobal_cv", "patientfreq"]],
        on="gene_name", how="left", suffixes=("_normal15", "_tcgablca")
    )
    dnds_cmp["wnon_ratio_norm_to_cancer"] = dnds_cmp["wnon_cv_normal15"] / dnds_cmp["wnon_cv_tcgablca"]
    dnds_cmp["wmis_ratio_norm_to_cancer"] = dnds_cmp["wmis_cv_normal15"] / dnds_cmp["wmis_cv_tcgablca"]

    # (B) Raw CDS-annotated biopsy-level & donor-level prevalence from bld_exometgs_subsindels_combined.tsv
    ens_exp = json.load(open(os.path.join(MOSAIC, "ensembl_grch37_bladder_cds.json")))
    exotgs = pd.read_csv(os.path.join(LAWSON_ROOT, "bld_exometgs_subsindels_combined.tsv"), sep="\t", low_memory=False)
    exotgs["chr"] = exotgs["chr"].astype(str)
    exotgs["pd_donor"] = exotgs["sampleID"].str.slice(0, 7)
    n_biops_bld = int(exotgs["sampleID"].nunique())  # 1,637
    n_donors_bld = int(exotgs["pd_donor"].nunique())  # 20
    exotgs_u = exotgs.drop_duplicates(subset=["pd_donor", "chr", "pos", "ref", "mut"]).copy()

    # Load TCGA BLCA (n=410 sequenced from cBioPortal)
    blca_samps = set(json.load(open(os.path.join(tcga_dir, "blca_tcga_pan_can_atlas_2018_sequenced_samples.json")))["sampleIds"])
    blca_muts = pd.DataFrame(json.load(open(os.path.join(tcga_dir, "blca_tcga_pan_can_atlas_2018_mutations_panel.json"))))
    blca_muts["gene_sym"] = blca_muts["gene"].apply(lambda x: x["hugoGeneSymbol"] if isinstance(x, dict) else x)
    blca_ns = blca_muts[blca_muts["mutationType"] != "Silent"].copy()
    n_blca = len(blca_samps)
    n_pcawg_blca = len(pcawg_blca_ids)

    # Rule-2 sensitivity check: identify the 3 donors with massive CIS/tumor-like TP53/RB1 VAF>0.5 clones (PD38778, PD38779, PD40845)
    # Report BOTH full 20-donor dataset (1,637 biopsies) AND sensitivity excluding those 3 high-VAF TP53/RB1 field-cancerization donors!
    suspect_cis_donors = {"PD38778", "PD38779", "PD40845"}
    exotgs_clean = exotgs[~exotgs["pd_donor"].isin(suspect_cis_donors)].copy()
    n_biops_bld_clean = int(exotgs_clean["sampleID"].nunique())

    bld_rows = []
    for g, info in ens_exp.items():
        c = str(info["seq_region_name"])
        ivs = []
        for tr in info.get("Transcript", []):
            if tr.get("biotype") != "protein_coding" or not tr.get("Translation"):
                continue
            ts, te = int(tr["Translation"]["start"]), int(tr["Translation"]["end"])
            for ex in tr.get("Exon", []):
                cs, ce = max(int(ex["start"]), ts), min(int(ex["end"]), te)
                if cs <= ce:
                    ivs.append((cs - 2, ce + 2))
        ivs.sort()
        merged = []
        for a, b in ivs:
            if merged and a <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))

        sub_c = exotgs[exotgs["chr"] == c]
        sub_cu = exotgs_u[exotgs_u["chr"] == c]
        m_all = np.zeros(len(sub_c), dtype=bool)
        m_u = np.zeros(len(sub_cu), dtype=bool)
        pa, pu = sub_c["pos"].values, sub_cu["pos"].values
        for a, b in merged:
            m_all |= (pa >= a) & (pa <= b)
            m_u |= (pu >= a) & (pu <= b)
        hits_all = sub_c[m_all]
        hits_u = sub_cu[m_u]
        hits_clean = hits_all[~hits_all["pd_donor"].isin(suspect_cis_donors)]

        k_biop = int(hits_all["sampleID"].nunique())
        k_biop_clean = int(hits_clean["sampleID"].nunique())
        k_don = int(hits_u["pd_donor"].nunique())
        n_clones = int(len(hits_u))
        k_tcga = int(blca_ns[blca_ns["gene_sym"] == g]["sampleId"].nunique())
        k_pcawg = int(maf_ns[(maf_ns["gene"] == g) & (maf_ns["Sample"].isin(pcawg_blca_ids))]["Sample"].nunique())

        # Biopsy-level Bayes LR (TCGA BLCA vs Normal Bladder microbiopsy)
        bayes_biop = katz_lr_ci(k_tcga, n_blca, k_biop, n_biops_bld)
        bayes_biop_clean = katz_lr_ci(k_tcga, n_blca, k_biop_clean, n_biops_bld_clean)
        # Organ/donor-level Bayes LR (TCGA BLCA vs Normal Donor organ presence)
        bayes_don = katz_lr_ci(k_tcga, n_blca, k_don, n_donors_bld)

        # Attach official Lawson Table 1 (15 transplant donors) dN/dS if significant
        t1_row = lawson_t1_transplant[lawson_t1_transplant["gene_name"] == g]
        wnon_t1 = float(t1_row["wnon_cv"].iloc[0]) if len(t1_row) else None
        wmis_t1 = float(t1_row["wmis_cv"].iloc[0]) if len(t1_row) else None
        q_t1 = float(t1_row["qglobal_cv"].iloc[0]) if len(t1_row) else None
        n_t1_ns = int(t1_row[["n_mis", "n_non", "n_spl", "n_ind"]].sum(axis=1).iloc[0]) if len(t1_row) else None

        bld_rows.append({
            "gene": g,
            "clones_20d": n_clones,
            "donors_of_20": k_don,
            "donor_freq_20": float(k_don / n_donors_bld),
            "biops_of_1637": k_biop,
            "biop_freq_all20": float(k_biop / n_biops_bld),
            "biops_clean": k_biop_clean,
            "biop_freq_clean17": float(k_biop_clean / n_biops_bld_clean),
            "tcga_blca_n": k_tcga,
            "tcga_blca_freq": float(k_tcga / n_blca),
            "pcawg_blca_n": k_pcawg,
            "pcawg_blca_freq": float(k_pcawg / n_pcawg_blca),
            "lr_biop": bayes_biop["lr"],
            "log2_lr_biop": bayes_biop["log2_lr"],
            "lr_biop_ci_lo": bayes_biop["lr_ci_lo"],
            "lr_biop_ci_hi": bayes_biop["lr_ci_hi"],
            "fisher_p_biop": bayes_biop["fisher_p"],
            "lr_biop_clean": bayes_biop_clean["lr"],
            "log2_lr_biop_clean": bayes_biop_clean["log2_lr"],
            "lr_donor": bayes_don["lr"],
            "log2_lr_donor": bayes_don["log2_lr"],
            "lawson_t1_ns_15transplant": n_t1_ns,
            "lawson_t1_wnon_15transplant": wnon_t1,
            "lawson_t1_wmis_15transplant": wmis_t1,
            "lawson_t1_qglobal": q_t1,
        })

    df_bld_genes = pd.DataFrame(bld_rows).sort_values("clones_20d", ascending=False).reset_index(drop=True)

    # Exact Euclidean L2 distance for Bladder (biopsy-level & donor-level vs TCGA BLCA)
    canon_bld_drivers = [
        "KMT2D", "KDM6A", "ARID1A", "STAG2", "RBM10", "EP300", "NOTCH2", "CDKN1A",
        "FOXQ1", "CREBBP", "RHOA", "ERCC2", "FAT1", "KMT2C", "TP53", "PIK3CA",
        "RB1", "FGFR3", "ERBB2", "ERBB3", "ELF3", "TSC1", "RHOB"
    ]
    sub_b = df_bld_genes[df_bld_genes["gene"].isin(canon_bld_drivers)].set_index("gene").loc[canon_bld_drivers]
    diff_b_biop = sub_b["tcga_blca_freq"].values - sub_b["biop_freq_all20"].values
    diff_b_don = sub_b["tcga_blca_freq"].values - sub_b["donor_freq_20"].values
    l2_bld_biop = float(np.linalg.norm(diff_b_biop, ord=2))
    l2_bld_don = float(np.linalg.norm(diff_b_don, ord=2))
    # Also Euclidean L2 between TCGA BLCA and PCAWG Bladder-TCC (sanity baseline between two cancer cohorts!)
    l2_tcga_vs_pcawg_bld = float(np.linalg.norm(sub_b["tcga_blca_freq"].values - sub_b["pcawg_blca_freq"].values, ord=2))

    # =========================================================================
    # 3. THIRD ORGAN REPLICATION: NORMAL SUN-EXPOSED SKIN (Martincorena 2015)
    # =========================================================================
    s_dir = os.path.join(MOSAIC, "martincorena2015_skin")
    skin = pd.read_csv(os.path.join(s_dir, "skin_mutation.csv"))
    s_don = pd.read_csv(os.path.join(s_dir, "donorinfo.csv")).sort_values("Age").reset_index(drop=True)
    alias = {"MLL2": "KMT2D", "MLL3": "KMT2C", "MLL": "KMT2A"}
    skin["gene"] = skin["gene_name"].replace(alias)
    per_b_s = skin.groupby(["patient", "sampleID"])["size"].first().reset_index()
    area_by_p_s = per_b_s.groupby("patient")["size"].sum().to_dict()
    total_skin_area_mm2 = float(sum(area_by_p_s.values()))
    skin_ns = skin[skin["impact"].notna() & (skin["impact"] != "Synonymous")].copy()
    skin_syn = skin[skin["impact"] == "Synonymous"].copy()

    skin_rows = []
    for g in ["NOTCH1", "NOTCH2", "FAT1", "TP53", "FGFR3", "ARID1A", "KMT2D", "NOTCH3", "RBM10", "PIK3CA"]:
        sg = skin_ns[skin_ns["gene"] == g]
        ss = skin_syn[skin_syn["gene"] == g]
        fracs = [min(1.0, sg[sg["patient"] == p]["clone.area"].sum() / area_by_p_s[p]) for p in s_don["patient"]]
        skin_rows.append({
            "gene": g,
            "n_ns": int(len(sg)),
            "n_syn": int(len(ss)),
            "donors_of_4": int(sg["patient"].nunique()),
            "mean_area_frac": float(np.mean(fracs)),
            "clones_per_cm2": float(len(sg) / (total_skin_area_mm2 / 100.0)),
        })
    df_skin = pd.DataFrame(skin_rows)

    # =========================================================================
    # SAVE & PRINT COMPLETE AUDIT SUMMARY
    # =========================================================================
    results = {
        "esophagus": {
            "n_donors_all": int(len(e_don)),
            "n_donors_aged44plus": int(len(aged_donors)),
            "n_biopsies_all": n_biops_all,
            "area_all_cm2": area_all_cm2,
            "n_biopsies_aged44plus": n_biops_aged,
            "area_aged_cm2": area_aged_cm2,
            "total_calls": int(len(esoph)),
            "total_nonsyn": int(len(e_ns)),
            "total_syn": int(len(e_syn)),
            "global_ns_ratio": float(len(e_ns) / len(e_syn)),
            "tcga_escc_n": n_escc,
            "tcga_eac_n": n_eac,
            "pcawg_eac_n": len(pcawg_eso_ids),
            "age_scaling": age_stats,
            "donors": donor_rows,
            "euclidean_l2_16drivers": {
                "genes": canon_esoph_drivers,
                "l2_dist_2x": l2_dist_2x,
                "l2_sq_total_2x": l2_sq_total_2x,
                "l2_sq_cancer_gt_normal_2x": l2_sq_above_2x,
                "l2_sq_normal_gt_cancer_2x": l2_sq_below_2x,
                "frac_sq_l2_from_normal_gt_cancer_2x": float(l2_sq_below_2x / l2_sq_total_2x),
                "notch1_sq_l2_share_2x": notch1_sq_share_2x,
                "l2_dist_1x": l2_dist_1x,
                "frac_sq_l2_from_normal_gt_cancer_1x": float(l2_sq_below_1x / l2_sq_total_1x),
            },
            "genes": esoph_gene_rows,
        },
        "bladder": {
            "n_donors_total": n_donors_bld,
            "n_transplant_cancerfree": 15,
            "n_cystectomy_cancer": 5,
            "n_biopsies_combined": n_biops_bld,
            "n_biopsies_clean17": n_biops_bld_clean,
            "tcga_blca_n": n_blca,
            "pcawg_blca_n": n_pcawg_blca,
            "official_dnds_15transplant_vs_tcga411": dnds_cmp.to_dict(orient="records"),
            "euclidean_l2_23drivers": {
                "genes": canon_bld_drivers,
                "l2_biop_vs_tcga": l2_bld_biop,
                "l2_donor_vs_tcga": l2_bld_don,
                "l2_tcga_vs_pcawg_baseline": l2_tcga_vs_pcawg_bld,
            },
            "genes": bld_rows,
        },
        "skin": {
            "n_donors": int(len(s_don)),
            "n_biopsies": int(skin["sampleID"].nunique()),
            "total_area_mm2": total_skin_area_mm2,
            "total_calls": int(len(skin)),
            "genes": skin_rows,
        },
    }

    out_json = os.path.join(MOSAIC, "mosaicism_bayes_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    df_esoph_genes.to_csv(os.path.join(MOSAIC, "esophagus_bayes_table.csv"), index=False)
    df_bld_genes.to_csv(os.path.join(MOSAIC, "bladder_bayes_table.csv"), index=False)
    df_e_donors.to_csv(os.path.join(MOSAIC, "esophagus_donor_ages.csv"), index=False)
    dnds_cmp.to_csv(os.path.join(MOSAIC, "bladder_dnds_15transplant_vs_tcga.csv"), index=False)

    print("==========================================================================")
    print("1. NORMAL HUMAN ESOPHAGUS (Martincorena 2018) vs TCGA ESCC (n=95)")
    print("==========================================================================")
    print(f"Global N/S across 74 cancer genes: {len(e_ns)}/{len(e_syn)} = {len(e_ns)/len(e_syn):.2f}x")
    print("\nKey Canonical Drivers (Aged >=44y, 6 healthy donors, 571 biopsies = 11.42 cm^2):")
    cols = ["gene", "n_ns_aged6", "donors_aged6", "p_norm_aged_1x", "p_norm_aged_2x", "p_escc", "lr_2x", "lr_1x", "fisher_p_2x", "clones_per_organ_aged", "ppv_clone_upper"]
    print(df_esoph_genes[df_esoph_genes["gene"].isin(canon_esoph_drivers)][cols].sort_values("lr_2x").to_string(index=False))

    print("\nAge Scaling across 9 cancer-free donors (ages 21.5 - 73.5):")
    for k, v in age_stats.items():
        print(f"  {k:20s}: slope={v['ols_slope_per_year']:.4f}/yr, r={v['pearson_r']:.3f} (p={v['pearson_p']:.4g}), rho={v['spearman_rho']:.3f} (p={v['spearman_p']:.4g})")

    print(f"\nEuclidean L2 Spectrum Distance (16 canonical drivers, Normal Aged Esophagus vs TCGA ESCC):")
    print(f"  ||p_ESCC - p_Norm(2x)||_2 = {l2_dist_2x:.4f}")
    print(f"  Squared-L2 share from Normal > Cancer (Class A): {100*l2_sq_below_2x/l2_sq_total_2x:.1f}% (NOTCH1 alone = {100*notch1_sq_share_2x:.1f}%!)")
    print(f"  Conservative 1x bound: ||p_ESCC - p_Norm(1x)||_2 = {l2_dist_1x:.4f}, Normal > Cancer share = {100*l2_sq_below_1x/l2_sq_total_1x:.1f}%")

    print("\n==========================================================================")
    print("2. NORMAL HUMAN BLADDER (Lawson 2020) vs TCGA BLCA (n=410) & PCAWG (n=23)")
    print("==========================================================================")
    print("Official Lawson 2020 dNdScv (15 CANCER-FREE Transplant Donors vs 411 TCGA BLCA):")
    print(dnds_cmp[["gene_name", "n_syn", "n_mis", "n_non", "n_spl", "n_ind", "wnon_cv_normal15", "wnon_cv_tcgablca", "wnon_ratio_norm_to_cancer", "wmis_cv_normal15", "wmis_cv_tcgablca", "patientfreq"]].to_string(index=False))

    print("\nBiopsy-level & Donor-level Bayes LR (23 Canonical Bladder Drivers):")
    bcols = ["gene", "clones_20d", "donors_of_20", "biop_freq_all20", "biop_freq_clean17", "tcga_blca_freq", "pcawg_blca_freq", "lr_biop", "lr_biop_clean", "lr_donor", "fisher_p_biop"]
    print(df_bld_genes[df_bld_genes["gene"].isin(canon_bld_drivers)][bcols].sort_values("lr_biop").to_string(index=False))

    print(f"\nEuclidean L2 Spectrum Distance (23 canonical bladder drivers):")
    print(f"  ||p_TCGA_BLCA - p_NormBiopsy||_2 = {l2_bld_biop:.4f}")
    print(f"  ||p_TCGA_BLCA - p_NormDonor||_2  = {l2_bld_don:.4f}")
    print(f"  ||p_TCGA_BLCA - p_PCAWG_BLCA||_2 = {l2_tcga_vs_pcawg_bld:.4f} (inter-cancer baseline)")

    print("\n==========================================================================")
    print("3. THIRD ORGAN REPLICATION: NORMAL HUMAN SKIN (Martincorena 2015, 4 donors, 234 biopsies, 463.3 mm^2)")
    print("==========================================================================")
    print(df_skin.to_string(index=False))
    print(f"\nSaved complete JSON results to: {out_json}")


if __name__ == "__main__":
    main()
