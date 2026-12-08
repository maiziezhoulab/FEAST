"""Replay the five half-section jobs after altering their withheld counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from workflow import STUDY_DIR, check_job_provenance, check_run_config, dataset_config, declared_jobs, expected_job_path, load_config


def scale_withheld(matrix, withheld):
    if sparse.issparse(matrix):
        scaled = matrix.tocsr(copy=True)
        scaled.data[np.repeat(withheld, np.diff(scaled.indptr))] *= 17
        return scaled
    scaled = matrix.copy()
    scaled[withheld] *= 17
    return scaled


def differing_entries(first, second):
    return (sparse.csr_matrix(first) != sparse.csr_matrix(second)).nnz


def check_alignment(first, second, annotation):
    if not first.obs_names.equals(second.obs_names) or not first.var_names.equals(second.var_names):
        raise ValueError("Replay observation or gene identities differ")
    np.testing.assert_array_equal(first.obsm["spatial"], second.obsm["spatial"])
    np.testing.assert_array_equal(first.obs[annotation].astype(str), second.obs[annotation].astype(str))


def build_variants(inputs, output, config, jobs):
    manifest = pd.read_csv(inputs / "input_files.csv", dtype=str)
    manifest = manifest.set_index(["dataset", "slice_id"])
    variant_dir = output / "inputs"
    variant_dir.mkdir(parents=True, exist_ok=True)
    variant_manifest = output / "input_files.csv"
    variants = manifest.copy()
    metadata = {}
    for job in jobs:
        index = (job.dataset, job.source)
        source = inputs / manifest.loc[index, "relative_path"]
        relative = Path(job.dataset) / source.name
        variants.loc[index, "relative_path"] = str(relative)
        variant = variant_dir / relative
        variant.parent.mkdir(parents=True, exist_ok=True)
        data = ad.read_h5ad(source)
        x = data.obsm["spatial"][:, int(config["mask_half"]["split_axis"])]
        split = float(np.quantile(x, float(config["mask_half"]["split_quantile"])))
        withheld = x > split
        scaled_x = scale_withheld(data.X, withheld)
        scaled_counts = scale_withheld(data.layers["counts"], withheld)
        changed_x = differing_entries(data.X[withheld], scaled_x[withheld])
        changed_counts = differing_entries(data.layers["counts"][withheld], scaled_counts[withheld])
        if changed_x == 0 or changed_counts == 0:
            raise ValueError(f"Replay did not change withheld X and counts for {job}")
        if not variant.exists():
            data.X = scaled_x
            data.layers["counts"] = scaled_counts
            pending = variant.with_suffix(".work.h5ad")
            data.write_h5ad(pending, compression="gzip")
            os.replace(pending, variant)
        altered = ad.read_h5ad(variant)
        check_alignment(data, altered, dataset_config(config, job.dataset)["annotation_key"])
        if differing_entries(altered.X, scaled_x) or differing_entries(altered.layers["counts"], scaled_counts):
            raise ValueError(f"Replay input differs from the intended withheld-count change for {job}")
        metadata[job] = {"withheld_spots": int(withheld.sum()), "threshold": split,
                         "changed_x_entries": changed_x, "changed_count_entries": changed_counts}
    variants.reset_index().to_csv(variant_manifest, index=False)
    return variant_dir, variant_manifest, metadata


def perturb(inputs, results, config_path, workers, dataset, slice_id):
    config = load_config(config_path)
    check_run_config(results / "run_config.yaml", config)
    all_jobs = [job for job in declared_jobs(config) if job.mode == "mask_half"]
    jobs = all_jobs if dataset is None else [
        job for job in all_jobs if (job.dataset, job.source) == (dataset, slice_id)
    ]
    if not jobs:
        raise ValueError(f"Unknown Study 05 half-section {dataset}/{slice_id}")

    primary_root = results / "final"
    first = expected_job_path(primary_root, jobs[0])
    runtime = json.loads((first / "provenance.json").read_text())["runtime"]
    revision = runtime["source_revision"]
    import_path = Path(runtime["import_path"])
    checkout = import_path.parents[2]
    if (checkout / ".git").exists():
        current = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if current != revision:
            raise ValueError(f"FEAST checkout revision is {current}, primary used {revision}")
    environment = dict(os.environ, PYTHONPATH=str(import_path.parents[1]))
    if revision is not None:
        environment["FEAST_SOURCE_REVISION"] = revision
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[variable] = "1"
    for job in jobs:
        primary = check_job_provenance(expected_job_path(primary_root, job), config, job, revision)
        if primary["runtime"]["import_path"] != str(import_path):
            raise ValueError(f"Different primary FEAST import path for {job}")

    output = results / "withheld_count_validation"
    replay_config = output / "run_config.yaml"
    check_run_config(replay_config, config)
    variant_dir, variant_manifest, metadata = build_variants(inputs, output, config, all_jobs)
    if not replay_config.exists():
        with replay_config.open("x") as handle:
            handle.write(config_path.read_text())
    generation = output / "generated"
    logs = output / "logs"
    logs.mkdir(exist_ok=True)

    def run(job):
        folder = expected_job_path(generation, job)
        if not folder.exists():
            command = [sys.executable, os.path.relpath(STUDY_DIR / "run.py"), "--config", os.path.relpath(config_path),
                       "--manifest", str(variant_manifest), "--input-dir", str(variant_dir), "--output-dir", str(generation),
                       "--mode", "mask_half", "--dataset", job.dataset, "--slice", job.source]
            with (logs / f"{job.dataset}_{job.source}.log").open("w") as handle:
                handle.write(json.dumps(command) + "\n")
                handle.flush()
                subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
        replay = check_job_provenance(folder, config, job, revision)
        if replay["runtime"]["import_path"] != str(import_path):
            raise ValueError(f"Replay used a different FEAST source for {job}")
        original = expected_job_path(primary_root, job) / "generated.h5ad"
        variant = folder / "generated.h5ad"
        original_data = ad.read_h5ad(original)
        altered_data = ad.read_h5ad(variant)
        check_alignment(original_data, altered_data, dataset_config(config, job.dataset)["annotation_key"])
        np.testing.assert_array_equal(original_data.obs["target_obs_id"], altered_data.obs["target_obs_id"])
        changes = [differing_entries(a, b) for a, b in
                   ((original_data.X, altered_data.X), (original_data.layers["counts"], altered_data.layers["counts"]))]
        if changes != [0, 0]:
            raise RuntimeError(f"Withheld expression changed the generated X/counts for {job}: {changes}")
        return {"dataset": job.dataset, "slice_id": job.source, "seed": config["public_seed"],
                "withheld_count_multiplier": 17, **metadata[job], "generated_x_changed": changes[0],
                "generated_counts_changed": changes[1]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(run, jobs))
    comparison_name = "comparison.csv" if dataset is None else f"comparison_pilot_{dataset}_{slice_id}.csv"
    pd.DataFrame(checks).to_csv(output / comparison_name, index=False)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo", type=Path, default=Path("Zenodo"))
    parser.add_argument("--config", type=Path, default=STUDY_DIR / "config_modeled.yaml")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--dataset", choices=("dlpfc", "merfish"))
    parser.add_argument("--slice")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (args.dataset is None) != (args.slice is None):
        parser.error("--dataset and --slice must be supplied together")
    inp = args.zenodo / "inputs" / STUDY_DIR.name
    results = args.results or args.zenodo / "results" / STUDY_DIR.name
    perturb(inp, results, args.config, args.workers, args.dataset, args.slice)
