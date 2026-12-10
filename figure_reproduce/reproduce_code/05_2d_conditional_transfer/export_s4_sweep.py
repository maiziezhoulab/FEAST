"""Export S4d–e from a scored, validated Study 05 empirical sweep."""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

from workflow import STUDY_DIR, declared_jobs, expected_job_path, job_id, load_config


def read_sweep(run, zenodo):
    config = load_config(run / "run_config.yaml")
    jobs = declared_jobs(config)
    validation = json.loads((run / "study05_complete_validation.json").read_text())
    scores = run / "scores"
    identity = {"source": str, "target": str}
    summary = pd.read_csv(scores / "summary.csv", dtype=identity, float_precision="round_trip")
    support = pd.read_csv(scores / "support_audit.csv", dtype=identity)
    genes = pd.read_csv(scores / "per_gene_metrics.csv.gz", usecols=["job_id", "pearson"])
    if (validation["configuration_id"] != config["configuration_id"]
            or validation["validated_jobs"] != len(jobs) or not validation["scores"]["valid"]
            or set(summary.job_id) != {job_id(config, job) for job in jobs}
            or set(summary["mode"]) != {"cross_slice"} or set(summary.decode_method) != {"empirical_rank"}):
        raise ValueError(f"Incomplete empirical cross-section sweep in {run}")

    runs = []
    for job in jobs:
        directory = expected_job_path(run / "final", job)
        record = json.loads((directory / "provenance.json").read_text())
        if record["runtime"]["version"] != config["required_feast_version"]:
            raise ValueError(f"Unexpected FEAST version in {directory}")
        runs.append(record)
    revision, = {record["runtime"]["source_revision"] for record in runs}
    scored = json.loads((scores / "provenance.json").read_text())

    columns = ["job_id", "target_candidate_spots", "target_retained_spots", "excluded_target_label_counts_json"]
    table = summary.merge(support[columns], on="job_id", validate="one_to_one")
    counts = genes.groupby("job_id").pearson.agg(n_finite_pearson="count", n_gene_rows="size")
    table = table.join(counts, on="job_id", validate="one_to_one")
    table["feast_version"] = config["required_feast_version"]
    metadata = {
        "empirical_sensitivity_source": os.path.relpath(scores / "summary.csv", zenodo),
        "empirical_feast_version": config["required_feast_version"],
        "empirical_source_revision": revision,
        "empirical_configuration_id": config["configuration_id"],
        "empirical_decoder": "empirical_rank",
        "empirical_seed": config["public_seed"],
        "empirical_generation_started_at": min(record["started_at"] for record in runs),
        "empirical_generation_completed_at": max(record["completed_at"] for record in runs),
        "empirical_scoring_completed_at": scored["completed_at"],
        "fixed_seed_sensitivity_rows": len(table),
    }
    return table, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo", type=Path, required=True)
    parser.add_argument("--sweep-results", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Existing S4 plotting directory")
    args = parser.parse_args()
    study = args.zenodo / "results" / STUDY_DIR.name
    output = args.output_dir or study / "figure_s4"
    table, metadata = read_sweep(args.sweep_results or study / "empirical_sweep", args.zenodo)
    record = output / "provenance.json"
    provenance = json.loads(record.read_text())
    provenance.update(metadata)
    table.to_csv(output / "ar_data.csv", index=False)
    record.write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
