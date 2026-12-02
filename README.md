# Multi-Scale Biophysical Oncology: Continuum Organelle Transport, Morphogenetic Attractor Geometry, and Clinical Volumetric Conservation

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0%201.0-lightgrey.svg)](LICENSE)

A reproducible three-manuscript theoretical, numerical, and empirical research suite uniting continuum organelle transport physics, coupled non-equilibrium morphogenetic attractor dynamics, and macroscopic clinical tumor volumetric conservation—backed by 67 automated symbolic/numerical assertions and six public multi-omic, spatial, genomic, and longitudinal clinical imaging audits.

---

## Companion Manuscripts (`papers/`)

| Paper | Title | Target Track | Key Quantitative Contributions |
| :--- | :--- | :--- | :--- |
| **Paper 1** | [Hydrodynamic No-Go Constraints, Polarized Cytoskeletal Ratcheting, and Dual-Regime Rhodoquinone Redox Control Intercellular Organelle Trafficking in Solid Tumors](papers/paper1_organelle_redox_prxlife.md) | *PRX Life* / *Cell Systems* | Exact cylindrical Bessel-function Brinkman–Stokes resistance ($19.47\times\text{–}189.87\times$), Starling leakage, compliant bilayer bulging ($+0.13\text{ pN}$), 4,000-draw 5D sensitivity envelope, 1D 3-state BVP unifying *Saha* (2022) and uphill *Baldwin* (2024), DepMap 24Q4 ($n=1,178$)/CCLE ($649$)/PRISM ($716$) audit, and pre-registered Protocols 1 & 2. |
| **Paper 2** | [Cancer Without Genomic Sovereignty: Non-Equilibrium Morphogenetic Attractor Geometry, Multi-Scale Human Tissue Evidence, and Hysteresis-Overshoot Therapeutics](papers/paper2_cnmat_post_smt_pnas_nrc.md) | *PNAS* / *Nature Reviews Cancer* / *Cell Systems* | Nondimensionalized four-field CNMAT framework, phenomenological codimension-2 cusp reduction, signed 2D fold-overshoot Proposition IV, and four empirical pillars: 2,715 normal human biopsies vs. 835 carcinomas, 2,567 PCAWG whole genomes, 286,532 cells in 2 serial Xenium breast-cancer sections ($150\ \mu\text{m}$ block-level inference, $\langle z \rangle = 5.98$), and cross-species Polycomb models (`GSE222193`, `GSE124839`). |
| **Paper 3** | [Exact Volumetric Conservation Accounting Separates Radiographic Lesion Expansion from Net Tumor-Cell Population Kinetics](papers/paper3_clinical_kinetics_ccr.md) | *Clinical Cancer Research* / *Nature Cancer* | Exact cell-number vs. viable-volume Conservation Law III, distinct DNA-purity VAF accounting ($\pi_T \neq q_T$), parameterized $\Omega(T_{\min})$ bounds, nonlinear Ferté TGR inversion, patient-clustered **LUMIERE** GBM audit (91 patients, 599 MRI scans, 396 clean intervals, `DeepBraTumIA` `Label 1` $\leftrightarrow$ `Label 2` swap detection [`ICC(2,1) = 0.959`]), and dimensionally closed Protocol 4 ($^{2}\text{H}_2\text{O}$ GC-P-IRMS four-compartment volume ledger). |

---

## Quickstart: Independent Verification

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Core Physics & Numerical Proof Engine (67/67 Assertions)
```bash
python verify_all_physics.py
python sensitivity_sweep_paper1.py
```
This reproduces every symbolic and numerical result in Papers 1–3 (radius-dependent attrition integrals, nonlinear TGR inversions, Starling filtration budgets, exact cylindrical Bessel-function Brinkman–Stokes resistance, Kedem–Katchalsky osmotic/hydrostatic clamps, reverse-`SDH`/rhodoquinone thermodynamics, CNMAT cusp trajectories and $\epsilon^{-1/2}$ saddle-node ghost scaling, and the 1D three-state BVP) and verifies all 67 automated regression assertions.

### 3. Reproduce Public Dataset Audits (`data_strike/`)
Raw third-party public datasets are **not redistributed** in this repository to respect upstream licensing and repository size limits. Every analysis folder contains its own download script and SHA-256 `download_manifest.json` alongside the verified JSON statistical outputs:

| Dataset Pillar | Upstream Source | Download & Analysis Scripts | Verified Output JSON |
| :--- | :--- | :--- | :--- |
| **Normal-Organ Mosaicism** | *Martincorena* (2015, 2018); *Lawson* (2020, Zenodo `3966023`); TCGA | `data_strike/mosaicism/analyze_normal_mosaicism_bayes.py` | `data_strike/mosaicism/mosaicism_bayes_results.json` |
| **PCAWG Whole Genomes** | UCSC Xena ICGC/TCGA PCAWG Whitelist | `data_strike/pcawg/download_pcawg_data.py`, `analyze_pcawg_zero_driver.py`, `data_strike/audit_referee_stats.py` | `data_strike/pcawg/pcawg_zero_driver_results.json`, `data_strike/referee_stats_audit.json` |
| **Xenium Spatial Breast Tissue** | 10x Genomics / `GSE243280` (*Janesick et al.*, 2023) | `data_strike/xenium/download_xenium.py`, `analyze_xenium_unjamming.py`, `data_strike/audit_referee_stats.py` | `data_strike/xenium/xenium_unjamming_results.json`, `data_strike/referee_stats_audit.json` |
| **Cross-Species Polycomb Models** | NCBI GEO `GSE222193` (*Parreno* 2024), `GSE124839` (*Jain* 2019) | `data_strike/download_geo_strike1.py`, `analyze_parreno_ezhip.py` | `data_strike/results_parreno_ezhip.json` |
| **DepMap / CCLE / PRISM** | Broad DepMap 24Q4, CCLE Metabolomics, PRISM 24Q2 | `data_strike/depmap/download_core.py`, `download_prism.py`, `analyze_depmap_redox_organelle.py` | `data_strike/depmap/audit_results_summary.json` |
| **LUMIERE Longitudinal GBM MRI** | Figshare Collection `5904905` (*Suter et al.*, 2022) | `data_strike/lumiere/download_lumiere.py`, `analyze_lumiere_gbm.py`, `audit_lumiere_clustered.py`, `verify_label_swap.py` | `data_strike/lumiere/lumiere_conservation_audit_results.json`, `lumiere_referee_clustered_audit.json` |

---

## Publication Figures (`figures/`, 300 DPI)

* `fig1_tier1_kinetics_audit.png` — Five-cohort parameterized clinical kinetic audit (Paper 3)
* `fig2_brinkman_ratchet_protocol1.png` — Hydrodynamic No-Go Theorem, Protocol 1 hydrostatic clamp, and 1D 3-state BVP (Paper 1)
* `fig3_cnmat_cusp_attractors.png` — CNMAT codimension-2 cusp trajectories and $\epsilon^{-1/2}$ ghost scaling (Paper 2)
* `fig4_redox_dhodh_rq_phase.png` — Dual-regime hypoxic reverse-`SDH`/rhodoquinone phase diagram and Bell–Kramers `TIM23` import (Paper 1)
* `fig5_empirical_parreno_ezhip.png` — Cross-species *Drosophila* `GSE222193` and mouse MEF `GSE124839` chromatin calibration (Paper 2)
* `fig6_empirical_lumiere_conservation.png` — LUMIERE longitudinal GBM compartment & trajectory audit (Paper 3)
* `fig7_empirical_depmap_redox.png` — DepMap 24Q4 / CCLE / PRISM 24Q2 pan-cancer `DHODH`/Complex II audit (Paper 1)
* `fig8_xenium_spatial_unjamming.png` — 10x Xenium intact human breast carcinoma spatial geometry & sign-flip (Paper 2)
* `fig9_pcawg_zero_driver_genomes.png` — PCAWG purity-controlled coding-driver-negative survival & CNMAT space audit (Paper 2)
* `fig10_normal_organ_mosaicism_bayes.png` — Normal-organ mosaicism selection, `NOTCH1` ratio, and `FGFR3` tissue flip (Paper 2)
* `fig11_sovereign_genome_kill_plot.png` — Control-plane comparison of Classical SMT, Neo-SMT, Strict TOFT, and CNMAT (Paper 2)
* `fig12_cnmat_master_schematic.png` — Corrected CNMAT Master Schematic with evidential tiers & signed 2D fold geometry (Paper 2)
* `fig13_conservation_law3_graphical_abstract.png` — Conservation Law III Graphical Abstract & Protocol 4 volume ledger (Paper 3)

---

## Licensing

All original manuscripts (`papers/*.md`), pre-registered protocols, figures (`figures/*.png`), and verification/analysis code (`*.py`) in this repository are dedicated to the public domain under **CC0 1.0 Universal** — no attribution or credit required. Third-party public datasets referenced by download scripts and SHA-256 manifests remain subject to their upstream terms.
