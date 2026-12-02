import os
import json
import hashlib
import urllib.request
from datetime import datetime, timezone

OUT_DIR = r"C:\Users\brent\.gemini\antigravity\scratch\cancer-biophysics-synthesis\data_strike\pcawg"
os.makedirs(OUT_DIR, exist_ok=True)

BASE_URL = "https://pcawg.xenahubs.net/download/"
XENA_DATA_API = "https://pcawg.xenahubs.net/data/"

DIRECT_FILES = [
    "pcawg_donor_clinical_August2016_v9",
    "survival_donor",
    "pcawg_specimen_histology_August2016_v9_donor",
    "donor_wgs_exclusion_white_gray",
    "consensus.20170217.purity.ploidy_donor",
    "pcawg_whitelist_coding_drivers_v1_sep302016.donor.xena",
    "pcawg_consensus_1.6.161116.somatic_svs.xena.donor",
    "pcawg3_fusions_PKU_EBI.gene_centric.donor.xena",
    "gencode.v19.annotation.gene.probemap",
    "gencode.annotation.gene.probemap",
    "sp_specimen_type",
    "pcawg_specimen_histology_August2016_v9",
    "20170119_final_consensus_copynumber_donor",
]

CNMAT_GENES = [
    # Module 1: ECM Stiffening / Mechanotransduction
    "COL1A1", "COL1A2", "COL3A1", "FN1", "LOX", "LOXL2", "POSTN", "ACTA2",
    "YAP1", "WWTR1", "PTK2", "ITGB1",
    # Module 2: Bioelectric / Ion-Channel Remodeling
    "SLC12A2", "SCN5A", "KCNJ2", "KCNJ10", "GJA1", "CLIC1", "ATP1A1", "SLC5A8",
    # Module 3: Chromatin / PRC2 / EMT Bistability
    "EZH2", "EED", "SUZ12", "CXorf67", "EZHIP", "KDM6A", "KDM6B", "TET2",
    "ZEB1", "SNAI1", "SNAI2", "VIM", "CDH1",
    # Module 4: Hypoxia / Redox / Organelle Economy
    "HIF1A", "VEGFA", "LDHA", "SLC2A1", "SDHB", "KYNU", "DHODH", "TLN2", "RHOT1", "FAM3C",
    # Audit / Control / Context markers (proliferation, stroma/CAF, immune, epithelial)
    "MKI67", "TOP2A", "PCNA", "FAP", "TGFB1", "CDH2", "EPCAM", "PTPRC", "CD3D",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(name):
    url = BASE_URL + name
    dest = os.path.join(OUT_DIR, name)
    if not os.path.exists(dest) or os.path.getsize(dest) == 0:
        print(f"Downloading {name} ...", flush=True)
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as out:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
    else:
        print(f"Already present: {name} ({os.path.getsize(dest):,} bytes)", flush=True)

    size = os.path.getsize(dest)
    digest = sha256_file(dest)
    with open(dest, "rb") as f:
        header = f.readline().decode("utf-8", errors="replace").rstrip("\r\n")
        n_lines = 1 + sum(1 for _ in f)
    return {
        "filename": name,
        "url": url,
        "bytes": size,
        "sha256": digest,
        "n_lines": n_lines,
        "header_preview": header[:200],
    }


def xena_query(query_str):
    req = urllib.request.Request(
        XENA_DATA_API,
        data=query_str.encode("utf-8"),
        headers={"Content-Type": "text/plain"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_xena_matrix_subset(dataset_name, probe_to_gene, out_filename):
    print(f"Querying Xena API for {len(probe_to_gene)} probes in {dataset_name} ...", flush=True)
    # 1. Get exact ordered sample list
    q_samples = (
        f'(let [s (query {{:select [:value] :from [:field] '
        f':where [:= :name "sampleID"] '
        f':join [:dataset [:= :dataset.id :dataset_id]] '
        f'}}) ] s)'
    )
    # Official Xena edn query for dataset samples:
    q_samples = (
        f'(map :value (query {{:select [:code.value] '
        f':from [:dataset] '
        f':where [:= :dataset.name "{dataset_name}"] '
        f':join [:field [:= :dataset.id :field.dataset_id] '
        f':code [:= :field.id :code.field_id]] '
        f':order-by [[:code.ordering :asc]]}}))'
    )
    samples = xena_query(q_samples)
    print(f"  Retrieved {len(samples)} samples for {dataset_name}", flush=True)

    # 2. Fetch values for each probe in chunks
    probes = list(probe_to_gene.keys())
    probes_edn = " ".join(f'"{p}"' for p in probes)
    q_vals = (
        f'(let [ds "{dataset_name}" '
        f'probes [{probes_edn}] '
        f'samples (map :value (query {{:select [:code.value] :from [:dataset] '
        f':where [:= :dataset.name ds] '
        f':join [:field [:= :dataset.id :field.dataset_id] :code [:= :field.id :code.field_id]] '
        f':order-by [[:code.ordering :asc]]}}))] '
        f'(fetch [{{:table ds :columns probes :samples samples}}]))'
    )
    # Better: use Xena's built-in fetch / probe values query
    # Let's test standard Xena probe_values edn syntax
    q_fetch = f'(xena-query/fetch [{{:table "{dataset_name}" :columns [{probes_edn}]}}])'
    # Actually let's use standard Xena query for scores per probe:
    rows = []
    # Query all probes at once using (fetch [{:table ... :samples ... :columns ...}])
    # First get exact sample order via standard dataset-samples helper
    q_ds_samples = f'(map :value (query {{:select [:code.value] :from [:dataset] :where [:= :dataset.name "{dataset_name}"] :join [:field [:and [:= :dataset.id :field.dataset_id] [:= :field.name "sampleID"]] :code [:= :field.id :code.field_id]] :order-by [[:code.ordering :asc]]}}))'
    samples = xena_query(q_ds_samples)
    samples_edn = " ".join(f'"{s}"' for s in samples)
    q_data = f'(fetch [{{:table "{dataset_name}" :samples [{samples_edn}] :columns [{probes_edn}]}}])'
    data = xena_query(q_data)
    # Xena fetch returns [ [col1_vals_across_samples], [col2_vals_across_samples], ... ]
    assert len(data) == len(probes), f"Expected {len(probes)} probes, got {len(data)}"
    assert len(data[0]) == len(samples), f"Expected {len(samples)} samples, got {len(data[0])}"

    dest = os.path.join(OUT_DIR, out_filename)
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        f.write("ensembl_id\tgene_symbol\t" + "\t".join(samples) + "\n")
        for p, vals in zip(probes, data):
            g = probe_to_gene[p]
            val_strs = ["NA" if v is None else f"{v:.6g}" for v in vals]
            f.write(f"{p}\t{g}\t" + "\t".join(val_strs) + "\n")

    size = os.path.getsize(dest)
    digest = sha256_file(dest)
    return {
        "filename": out_filename,
        "url": f"{XENA_DATA_API} (dataset={dataset_name}, {len(probes)} CNMAT+control probes, {len(samples)} samples; full file >350MB)",
        "source_full_file_url": BASE_URL + dataset_name,
        "bytes": size,
        "sha256": digest,
        "n_probes": len(probes),
        "n_samples": len(samples),
    }


def main():
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hub": "https://pcawg.xenahubs.net",
        "files": [],
    }

    for name in DIRECT_FILES:
        info = download_file(name)
        manifest["files"].append(info)

    # Parse gencode.v19.annotation.gene.probemap to map CNMAT_GENES -> exact probe IDs
    pm_path = os.path.join(OUT_DIR, "gencode.v19.annotation.gene.probemap")
    gene_set = set(CNMAT_GENES)
    probe_to_gene = {}
    found_genes = set()
    with open(pm_path, "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        print("Probemap columns:", hdr)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pid, gene = parts[0], parts[1]
                if gene in gene_set:
                    probe_to_gene[pid] = gene
                    found_genes.add(gene)

    missing_genes = sorted(gene_set - found_genes)
    print(f"Mapped {len(probe_to_gene)} probes for {len(found_genes)}/{len(gene_set)} genes.")
    print("Missing gene symbols in gencode v19 probemap:", missing_genes)

    # Fetch donor-level and specimen-level RNA-seq subsets via official Xena API
    info_donor_rna = fetch_xena_matrix_subset(
        "tophat_star_fpkm_uq.v2_aliquot_gl.donor.log",
        probe_to_gene,
        "pcawg_rnaseq_cnmat_donor.tsv",
    )
    info_donor_rna["missing_gene_symbols"] = missing_genes
    manifest["files"].append(info_donor_rna)

    info_sp_rna = fetch_xena_matrix_subset(
        "tophat_star_fpkm_uq.v2_aliquot_gl.sp.log",
        probe_to_gene,
        "pcawg_rnaseq_cnmat_specimen.tsv",
    )
    info_sp_rna["missing_gene_symbols"] = missing_genes
    manifest["files"].append(info_sp_rna)

    manifest_path = os.path.join(OUT_DIR, "download_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
