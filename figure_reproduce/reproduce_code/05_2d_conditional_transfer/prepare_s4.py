"""Prepare primary 2D diagnostics and the archived empirical sensitivity sweep for S4."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from conditional_resampling_baseline import selected_jobs
from workflow import STUDY_DIR, TASK_IDENTITY, check_run_config, declared_jobs, expected_decoder, job_id, load_config

IDENTITY = ["job_id", *TASK_IDENTITY]
KEYS = ["job_id", "gene"]
SCORE_FIELDS = ["median_gene_pearson", "moran_corr"]
DIRECTIONS = {
    "DLPFC · within donor": ("151675_to_151676", "151676_to_151675"),
    "DLPFC · cross donor": ("151670_to_151675", "151675_to_151670", "151670_to_151676", "151676_to_151670"),
    "DLPFC · half-slice": tuple(f"{sid}_low_x_to_high_x" for sid in ("151670","151675","151676")),
    "MERFISH · cross-slice": ("Zhuang-ABCA-1.006_to_Zhuang-ABCA-1.007", "Zhuang-ABCA-1.007_to_Zhuang-ABCA-1.006"),
    "MERFISH · half-slice": tuple(f"Zhuang-ABCA-1.{sid}_low_x_to_high_x" for sid in ("006","007")),
}


def verify_scores(summary, per_gene):
    computed = []
    for job, group in per_gene.groupby("job_id"):
        pair = group[["target_moran_i","generated_moran_i"]].dropna()
        value = np.corrcoef(pair.target_moran_i, pair.generated_moran_i)[0,1]
        computed.append({"job_id":job, "median_gene_pearson":group.pearson.median(),
                         "moran_corr":value, "n_finite_pearson":int(np.isfinite(group.pearson).sum()),
                         "n_gene_rows":len(group)})
    computed = pd.DataFrame(computed).set_index("job_id", verify_integrity=True)
    stored = summary.set_index("job_id", verify_integrity=True).loc[computed.index]
    np.testing.assert_allclose(computed[SCORE_FIELDS], stored[SCORE_FIELDS], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(computed.n_gene_rows, stored.n_genes)
    return computed[["n_finite_pearson","n_gene_rows"]]


def prepare(zenodo, config_path, result_root=None, empirical_root=None):
    archived = zenodo / "results" / STUDY_DIR.name
    results = result_root or archived
    empirical = empirical_root or archived
    output = results / "figure_s4"
    config = load_config(config_path)
    check_run_config(results / "run_config.yaml", config)
    jobs = declared_jobs(config)
    primary_jobs = selected_jobs(config)
    primary_ids = {job_id(config, job) for job in primary_jobs}
    panel_sizes = {key: entry["gene_panel"]["expected_genes"] for key, entry in config["datasets"].items()}
    expected_gene_rows = sum(panel_sizes[job.dataset] for job in jobs)
    expected_primary_gene_rows = sum(panel_sizes[job.dataset] for job in primary_jobs)
    data_types = {"source":str,"target":str,"gene":str}
    score_root = results / "scores"
    report = json.loads((results / "study05_complete_validation.json").read_text())
    assert report["configuration_id"] == config["configuration_id"]
    assert report["validated_jobs"] == len(jobs) and report["scores"]["per_gene_rows"] == expected_gene_rows
    tasks = pd.read_csv(score_root / "summary.csv", dtype=data_types)
    support = pd.read_csv(score_root / "support_audit.csv", dtype=data_types)
    per_gene = pd.read_csv(score_root / "per_gene_metrics.csv.gz", dtype=data_types)
    assert len(tasks) == len(support) == len(jobs) and len(per_gene) == expected_gene_rows
    assert set(tasks.job_id) == {job_id(config, job) for job in jobs}
    np.testing.assert_array_equal(tasks.n_genes, tasks.dataset.map(panel_sizes))
    assert not per_gene.duplicated(KEYS).any()
    pd.testing.assert_frame_equal(tasks[IDENTITY].sort_values("job_id").reset_index(drop=True),
                                   per_gene[IDENTITY].drop_duplicates().sort_values("job_id").reset_index(drop=True))
    counts = verify_scores(tasks, per_gene)
    tasks = tasks.merge(support[IDENTITY + ["target_candidate_spots","target_retained_spots",
                                          "excluded_target_label_counts_json"]], on=IDENTITY, validate="one_to_one")
    tasks = tasks.join(counts, on="job_id")
    np.testing.assert_array_equal(tasks.n_target_spots, tasks.target_retained_spots)
    np.testing.assert_allclose(tasks.target_retained_fraction,
                               tasks.target_retained_spots/tasks.target_candidate_spots, rtol=0, atol=1e-15)
    primary = tasks.loc[tasks.job_id.isin(primary_ids)].copy()
    assert len(primary) == len(primary_jobs) and primary.primary_setting.all()
    empirical_config = load_config(empirical / "run_config.yaml")
    empirical_version = str(empirical_config["required_feast_version"])
    support_fields = ["target_candidate_spots", "target_retained_spots"]
    empirical_support = pd.read_csv(empirical / "scores/support_audit.csv", dtype=data_types)
    coverage = primary[TASK_IDENTITY + support_fields].merge(
        empirical_support[TASK_IDENTITY + support_fields], on=TASK_IDENTITY,
        suffixes=("_current", "_empirical"), validate="one_to_one")
    assert len(coverage) == len(primary_jobs)
    for field in support_fields:
        np.testing.assert_array_equal(coverage[f"{field}_current"], coverage[f"{field}_empirical"])
    empirical_summary = pd.read_csv(empirical / "scores/summary.csv", dtype=data_types)
    compared = primary[IDENTITY + SCORE_FIELDS].merge(
        empirical_summary[IDENTITY + SCORE_FIELDS], on=TASK_IDENTITY,
        suffixes=("_current", "_empirical"), validate="one_to_one")
    assert len(compared) == len(primary_jobs)
    compared["feast_version_current"] = str(config["required_feast_version"])
    compared["feast_version_empirical"] = empirical_version

    task_order = pd.DataFrame([{"direction":key, "task_group":group}
                              for group, directions in DIRECTIONS.items() for key in directions])
    primary = task_order.merge(primary, on="direction", validate="one_to_one")
    assert len(primary) == len(primary_jobs)
    exclusions = []
    for row in primary.itertuples(index=False):
        excluded = json.loads(row.excluded_target_label_counts_json)
        assert sum(excluded.values()) == row.target_candidate_spots-row.target_retained_spots
        exclusions.extend({"job_id":row.job_id,"direction":row.direction,"dataset":row.dataset,"mode":row.mode,
                           "assignment_randomness":row.assignment_randomness,"label":label,"excluded_spots":n}
                          for label,n in excluded.items())
    primary_genes = per_gene.loc[per_gene.job_id.isin(primary_ids)].copy()
    assert len(primary_genes) == expected_primary_gene_rows
    primary_genes["pearson_defined"] = np.isfinite(primary_genes.pearson)
    finite = int(primary_genes.pearson_defined.sum())
    ar_path = empirical / "figure_s4/ar_data.csv"
    direction_rows = pd.read_csv(ar_path, dtype=data_types)
    empirical_cross = [job for job in declared_jobs(empirical_config) if job.mode == "cross_slice"]
    assert len(direction_rows) == len(empirical_cross)
    assert set(direction_rows.job_id) == {job_id(empirical_config, job) for job in empirical_cross}
    assert set(direction_rows.decode_method) == {expected_decoder(empirical_config)}
    assert set(direction_rows.seed) == {empirical_config["public_seed"]}

    output.mkdir(parents=True, exist_ok=True)
    primary.to_csv(output / "task_summary.csv", index=False)
    primary_genes.to_csv(output / "gene_data.csv.gz", index=False)
    if ar_path.resolve() != (output / "ar_data.csv").resolve():
        copyfile(ar_path, output / "ar_data.csv")
    compared.to_csv(output / "score_comparison.csv", index=False)
    pd.DataFrame(exclusions).to_csv(output / "support_by_class.csv", index=False)
    fields = ["direction","target_retained_spots","target_candidate_spots","n_finite_pearson"]
    (output / "provenance.json").write_text(json.dumps({
        "study05_scores": os.path.relpath(score_root, zenodo),
        "primary_feast_version": str(config["required_feast_version"]),
        "seed": config["public_seed"], "primary_assignment_randomness": config["primary_assignment_randomness"],
        "jobs": len(jobs), "primary_tasks": len(primary_jobs), "primary_gene_rows": len(primary_genes),
        "pearson_defined": finite, "pearson_undefined": len(primary_genes) - finite,
        "empirical_sensitivity_source": os.path.relpath(ar_path, zenodo), "empirical_feast_version": empirical_version,
        "fixed_seed_sensitivity_rows": len(direction_rows), "primary_support_matches_empirical": True,
        "task_support":primary[fields].to_dict("records"),
    },indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo", type=Path, default=Path("Zenodo"))
    parser.add_argument("--config", type=Path, default=STUDY_DIR / "config_modeled.yaml")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--empirical-results", type=Path)
    args = parser.parse_args()
    prepare(args.zenodo, args.config, args.results, args.empirical_results)
