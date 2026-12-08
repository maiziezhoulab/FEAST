"""Compare the registered zero-policy pilots on matched half-sections."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from conditional_resampling_baseline import conditional_donor_indices, selected_jobs
from evaluate_resampling_metrics import HEADLINE_METRICS, evaluate_job
from workflow import STUDY_DIR, check_job_provenance, direction_id, expected_job_path, inspect_inputs, load_config, prepare_job


PILOTS = {"dlpfc": "151670", "merfish": "Zhuang-ABCA-1.007"}
POLICIES = ("modeled", "observed")


def counts(data):
    matrix = data.layers["counts"]
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def group_diagnostics(reference, target, generated, annotation):
    records = []
    source_labels, target_labels = (obj.obs[annotation].to_numpy().astype(str) for obj in (reference, target))
    diagnostics = generated.uns["de_novo"]["count_diagnostics"]
    if set(diagnostics) != set(target_labels):
        raise ValueError("Decoder diagnostic groups differ from the held-out groups")
    if not generated.obs_names.equals(target.obs_names) or not generated.var_names.equals(target.var_names):
        raise ValueError("The generated and held-out identities differ")
    for label, diagnostic in diagnostics.items():
        source = counts(reference[source_labels == label])
        held_out = counts(target[target_labels == label])
        n_spots = len(held_out)
        detected = np.mean(source > 0, axis=0)
        absent = detected == 0
        rare = (detected > 0) & (detected < .01)
        requested_zero = diagnostic["target_zero_prop"]
        realized_zero = diagnostic["generated_zero_prop"]
        requested_total = diagnostic["requested_total"]
        requested_positive = n_spots - np.rint(requested_zero * n_spots)
        for name, selected in (("all", np.ones(len(detected), dtype=bool)), ("rare_source_lt_1pct", rare), ("source_absent", absent)):
            if not selected.any():
                continue
            records.append({
                "group": label, "gene_subset": name, "genes": int(selected.sum()), "target_spots": n_spots,
                "target_zero_fraction": float(requested_zero[selected].mean()),
                "realized_zero_fraction": float(realized_zero[selected].mean()),
                "mean_absolute_zero_target_error": float(np.abs(realized_zero - requested_zero)[selected].mean()),
                "totals_below_requested_positive_count": int(np.count_nonzero((requested_total < requested_positive) & selected)),
                "total_count_adjustment": float(np.sum(diagnostic["total_adjustment"][selected])),
                "raw_mean_mae_vs_held_out": float(np.abs(diagnostic["generated_mean"] - held_out.mean(axis=0))[selected].mean()),
                "raw_variance_mae_vs_held_out": float(np.abs(diagnostic["generated_variance"] - held_out.var(axis=0, dtype=np.float64))[selected].mean()),
            })
    return records


def compare(zenodo, output, datasets, archive):
    study = STUDY_DIR.name
    inputs = zenodo / "inputs" / study
    results = zenodo / "results"
    pilots = results / study / "pilots"
    configs = {policy: load_config(STUDY_DIR / f"config_{policy}.yaml") for policy in POLICIES}
    modeled, observed = (configs[policy] for policy in POLICIES)
    if ({**modeled, "generation": {**modeled["generation"], "zero_target_source": "observed"}} != observed):
        raise ValueError("Pilot configs differ in fields beyond the zero-target policy")
    config, paths, panels = inspect_inputs(STUDY_DIR / "config_modeled.yaml", inputs / "input_files.csv", inputs)
    version = str(config["required_feast_version"])
    archive_version = json.loads((archive / "scores/provenance.json").read_text())["feast_version"]
    keys = ["dataset", "mode", "direction", "source", "target"]
    dtype = {"source": str, "target": str}
    archive_support = pd.read_csv(archive / "scores/summary.csv", dtype=dtype).set_index(keys, verify_integrity=True)
    archive_metrics = pd.read_csv(
        archive / "baselines/conditional_metric_comparison/feast_comparison.csv", dtype=dtype,
    ).set_index([*keys, "metric"], verify_integrity=True)
    targets = {(dataset, PILOTS[dataset]): ad.read_h5ad(paths[dataset, PILOTS[dataset]]) for dataset in datasets}
    seeds = [int(config["public_seed"]) + i for i in range(10)]
    rngs = [np.random.default_rng(seed) for seed in seeds]
    metric_rows, calibration_rows = [], []
    for job in selected_jobs(config):
        prepared = prepare_job(config, paths, panels, job)
        annotation = config["datasets"][job.dataset]["annotation_key"]
        if job.mode != "mask_half" or (job.dataset, job.target) not in targets:
            # Keep the same continuous resampling streams as the complete 13-task run.
            for rng in rngs:
                conditional_donor_indices(prepared.reference.obs[annotation], prepared.target_contract.obs[annotation], rng)
            continue
        target = targets[job.dataset, job.target][prepared.target_contract.obs_names, prepared.genes]
        matched = {}
        for policy in POLICIES:
            final = pilots / policy / "final"
            folder = expected_job_path(final, job)
            provenance = json.loads((folder / "provenance.json").read_text())
            check_job_provenance(folder, configs[policy], job, provenance["runtime"]["source_revision"])
            match = ad.read_h5ad(folder / "generated.h5ad")
            local = json.loads(match.uns["local_generation_json"])
            matched[policy] = {key: local[key] for key in (
                "random_seed", "count_seed", "parameter_seed", "genes", "group_weights", "merging", "batch"
            )}
            matched[policy]["source"] = {key: provenance["runtime"][key] for key in ("source_revision", "import_path")}
            for row in group_diagnostics(prepared.reference, target, match, annotation):
                calibration_rows.append({"dataset": job.dataset, "slice": job.target, "policy": policy, **row})
            draws = (rngs, seeds) if policy == "modeled" else ([], [])
            for row in evaluate_job(configs[policy], paths, panels, job, targets, *draws, final):
                metric_rows.append({"build": version, "policy": policy if row["method"] == "feast" else "shared", **row})
        if matched["modeled"] != matched["observed"]:
            raise ValueError(f"Pilot reference groups or streams differ for {job}")
        identity = (job.dataset, job.mode, direction_id(job), job.source, job.target)
        support = archive_support.loc[identity]
        if (support.n_target_spots, support.n_genes, support.seed) != (target.n_obs, target.n_vars, seeds[0]):
            raise ValueError(f"Archived pilot scores use different support or seed for {job}")
        prior = archive_metrics.loc[[(*identity, metric) for metric in HEADLINE_METRICS], "feast"]
        metric_rows.append({
            "build": archive_version, "policy": "modeled", **dict(zip(keys, identity)),
            "method": "feast", "replicate": -1, "donor_stratum": support.donor_stratum,
            "n_target_spots": support.n_target_spots, "n_genes": support.n_genes,
            **dict(zip(HEADLINE_METRICS, prior)),
        })
    metrics = pd.DataFrame(metric_rows)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(calibration_rows).to_csv(output / "pilot_count_calibration.csv", index=False)
    metrics.to_csv(output / "pilot_method_metrics.csv", index=False)
    baseline = metrics.loc[metrics.method.ne("feast")].groupby(["dataset", "target"])[list(HEADLINE_METRICS)].mean()
    feast = metrics.loc[metrics.method.eq("feast"), ["dataset", "target", "build", "policy", *HEADLINE_METRICS]]
    paired = feast.merge(baseline.add_suffix("_resampling_mean").reset_index(), on=["dataset", "target"], validate="many_to_one")
    paired.to_csv(output / "pilot_metrics.csv", index=False)
    print(paired.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo", type=Path, default=Path("Zenodo"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prior-parametric-results", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(PILOTS))
    args = parser.parse_args()
    default = args.zenodo / "results" / STUDY_DIR.name / "pilots/comparison"
    compare(args.zenodo, args.output or default, [args.dataset] if args.dataset else list(PILOTS),
            args.prior_parametric_results)
