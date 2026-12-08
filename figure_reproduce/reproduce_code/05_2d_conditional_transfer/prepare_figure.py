"""Build Figure 5a/b source tables and compare the primary tasks with historical runs."""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from conditional_resampling_baseline import conditional_donor_indices, selected_jobs
from evaluate_resampling_metrics import HEADLINE_METRICS
from workflow import STUDY_DIR, TASK_IDENTITY, check_run_config, declared_jobs, direction_id, expected_job_path, inspect_inputs, job_id

CASES = (
    ("A", "dlpfc", "cross_slice", "151676", "151675", "GFAP", "within_donor"),
    ("B", "dlpfc", "mask_half", "151676", "151676", "MBP", "within_slice"),
    ("C", "merfish", "cross_slice", "Zhuang-ABCA-1.006", "Zhuang-ABCA-1.007", "Frzb", "donor_not_declared"),
    ("D", "merfish", "mask_half", "Zhuang-ABCA-1.007", "Zhuang-ABCA-1.007", "Igfbp4", "within_slice"),
)
ID = ["dataset", "mode", "direction"]


def marker(data, gene):
    return np.asarray(data[:, [gene]].layers["counts"].sum(axis=1)).ravel()


def frames(config, paths, panels, results, output, metrics, genes):
    inputs = {key: ad.read_h5ad(path) for key, path in paths.items()}
    rng = np.random.default_rng(config["public_seed"])
    by_task = {(dataset, mode, source, target): (col, gene)
               for col, dataset, mode, source, target, gene, _ in CASES}
    draw_zero = metrics.loc[metrics.replicate.eq(0)].set_index(ID, verify_integrity=True)
    data_rows, selections, donors = [], [], []
    for job in selected_jobs(config):
        name = direction_id(job)
        source, target = inputs[job.dataset, job.source], inputs[job.dataset, job.target]
        label = config["datasets"][job.dataset]["annotation_key"]
        path = expected_job_path(results / "final", job)
        record = json.loads((path / "provenance.json").read_text())
        assert not record["target_expression_loaded_by_generation"]
        support = record["support"]
        source_xy, target_xy = source.obsm["spatial"], target.obsm["spatial"]
        source_label, target_label = source.obs[label].astype(str), target.obs[label].astype(str)
        in_source = source_label.isin(support["eligible_labels"]).to_numpy()
        in_target = target_label.isin(support["eligible_labels"]).to_numpy()
        split = np.nan
        if job.mode == "mask_half":
            split = float(np.median(source_xy[:, 0]))
            in_source &= source_xy[:, 0] <= split
            in_target &= target_xy[:, 0] > split
        assert in_source.sum() == support["source_retained_spots"]
        assert in_target.sum() == support["target_retained_spots"]
        selected = np.flatnonzero(in_source)
        donor = selected[conditional_donor_indices(source_label.iloc[selected].to_numpy(),
                                                   target_label.loc[in_target].to_numpy(), rng)]
        source_panel = panels[job.dataset]
        source_library = np.asarray(source[:, source_panel].layers["counts"].sum(axis=1)).ravel()
        target_library = np.asarray(target[in_target, source_panel].layers["counts"].sum(axis=1)).ravel()
        expected_w1 = draw_zero.loc[(job.dataset, job.mode, name), "library_size_wasserstein"]
        replay_w1 = wasserstein_distance(target_library, source_library[donor])
        np.testing.assert_allclose(replay_w1, expected_w1, rtol=1e-10, atol=1e-10)
        donors.append(pd.DataFrame({"dataset": job.dataset, "mode": job.mode, "direction": name,
                                    "target_obs_id": target.obs_names[in_target], "donor_obs_id": source.obs_names[donor],
                                    "donor_library_size": source_library[donor], "target_library_size": target_library}))
        key = (job.dataset, job.mode, job.source, job.target)
        if key not in by_task:
            continue
        col, gene = by_task[key]
        generated = ad.read_h5ad(path / "generated.h5ad")
        assert generated.obs_names.equals(target.obs_names[in_target])
        np.testing.assert_array_equal(generated.obsm["spatial"], target_xy[in_target])
        np.testing.assert_array_equal(generated.obs[label].astype(str), target_label.loc[in_target])
        assert generated.var_names.tolist() == source_panel
        source_counts, target_counts = marker(source, gene), marker(target, gene)
        for method, ids, xy, mask, values in [
            ("source", source.obs_names, source_xy, in_source, source_counts[in_source]),
            ("truth", target.obs_names, target_xy, in_target, target_counts[in_target]),
            ("feast", target.obs_names, target_xy, in_target, marker(generated, gene)),
            ("resampling", target.obs_names, target_xy, in_target, source_counts[donor]),
        ]:
            points = pd.DataFrame({"column": col, "gene": gene, "method": method, "spot_id": ids,
                                   "x": xy[:, 0], "y": xy[:, 1], "retained": mask})
            points.loc[mask, "count"] = values
            data_rows.append(points)
        score = genes.loc[genes.direction.eq(name) & genes.gene.eq(gene)]
        assert len(score) == 1
        selections.append({"column": col, "gene": gene, "dataset": job.dataset, "mode": job.mode,
                           "direction": name, "source": job.source, "target": job.target,
                           "pearson": score.pearson.iloc[0], "source_support": int(in_source.sum()),
                           "target_support": int(in_target.sum()), "split": split, "draw_0_library_w1": replay_w1})
    points = pd.concat(data_rows, ignore_index=True)
    assert len(selections) == len(CASES)
    points.to_csv(output / "map_points.csv.gz", index=False)
    pd.concat(donors, ignore_index=True).to_csv(output / "draw_0_donors.csv.gz", index=False)
    pd.DataFrame(selections).sort_values("column").to_csv(output / "map_selection.csv", index=False)
    eligible = []
    for col, dataset, mode, source, _, gene, stratum in CASES:
        candidate_genes = [gene] if col != "B" else [gene, "SCGB2A2", "TUBA1B", "MT-CO2"]
        frame = genes.loc[genes.dataset.eq(dataset) & genes["mode"].eq(mode) &
                          genes.gene.isin(candidate_genes) & genes.donor_stratum.eq(stratum)]
        if col == "B":
            frame = frame.loc[frame.source.eq(source)]
        eligible.append(frame.assign(column=col))
    pd.concat(eligible).to_csv(output / "map_candidates.csv", index=False)
    return float(np.log1p(points["count"].max()))


def prepare(zenodo, config_path, result_root=None, empirical_root=None, prior_parametric=None):
    study = STUDY_DIR.name
    inputs = zenodo / "inputs" / study
    results = result_root or zenodo / "results" / study
    empirical = empirical_root or zenodo / "results" / study
    output = results / "figure05_sources"
    config, paths, panels = inspect_inputs(config_path, inputs / "input_files.csv", inputs)
    check_run_config(results / "run_config.yaml", config)
    jobs = declared_jobs(config)
    primary_jobs = selected_jobs(config)
    primary_ids = {job_id(config, job) for job in primary_jobs}
    primary_gene_rows = sum(len(panels[job.dataset]) for job in primary_jobs)
    baseline = Path("baselines/conditional_metric_comparison")
    summarize = Path("scores/summary.csv")
    dtype = {"source": str, "target": str}
    baseline_provenance = json.loads((results / baseline / "provenance.json").read_text())
    draws = baseline_provenance["replicates"]
    assert baseline_provenance["configuration_id"] == config["configuration_id"]
    assert baseline_provenance["seeds"] == list(range(config["public_seed"], config["public_seed"] + 10))
    assert draws == len(baseline_provenance["seeds"])

    data = pd.read_csv(results / baseline / "method_metrics.csv", dtype=dtype)
    pairs = pd.read_csv(results / baseline / "feast_comparison.csv", dtype=dtype)
    task_ids = {(job.dataset, job.mode, direction_id(job)) for job in primary_jobs}
    expected_pairs = {(*task, metric) for task in task_ids for metric in HEADLINE_METRICS}
    assert len(pairs) == len(expected_pairs) and set(pairs[ID + ["metric"]].itertuples(index=False, name=None)) == expected_pairs
    baseline_draws = data.loc[data.method.eq("conditional_whole_spot_resampling")]
    feast_draws = data.loc[data.method.eq("feast")]
    assert len(data) == len(primary_jobs) * (draws + 1)
    assert set(baseline_draws[ID + ["replicate"]].itertuples(index=False, name=None)) == {
        (*task, draw) for task in task_ids for draw in range(draws)
    }
    assert len(feast_draws) == len(primary_jobs) and set(feast_draws[ID].itertuples(index=False, name=None)) == task_ids
    claimed = pairs.set_index(ID + ["metric"])
    derived = baseline_draws.groupby(ID)[list(HEADLINE_METRICS)].mean().stack()
    feast = feast_draws.set_index(ID)[list(HEADLINE_METRICS)].stack()
    np.testing.assert_allclose(derived.loc[claimed.index], claimed.baseline_mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(feast.loc[claimed.index], claimed.feast, rtol=1e-10, atol=1e-12)

    scores = pd.read_csv(results / "scores/per_gene_metrics.csv.gz", dtype=dtype)
    primary = scores.loc[scores.job_id.isin(primary_ids)]
    assert len(scores) == sum(len(panels[job.dataset]) for job in jobs)
    assert len(primary) == primary_gene_rows and set(primary.job_id) == primary_ids and primary.primary_setting.all()
    assert not scores.duplicated(["job_id", "gene"]).any()
    summary = pd.read_csv(results / summarize, dtype=dtype)
    assert set(summary.job_id) == {job_id(config, job) for job in jobs} and len(summary) == len(jobs)
    current = summary.loc[summary.job_id.isin(primary_ids)]
    current_version = str(config["required_feast_version"])
    score_comparisons, metric_comparisons, historical_runs = [], [], {}
    comparisons = [("empirical", empirical), ("article", inputs / "article_comparison")]
    if prior_parametric is not None:
        comparisons.append(("prior_parametric", prior_parametric))
    for name, root in comparisons:
        version = json.loads((root / "scores/provenance.json").read_text())["feast_version"]
        historical_runs[name] = {"path": str(root), "feast_version": version}
        historical = pd.read_csv(root / summarize, dtype=dtype)
        comparison = current.merge(historical, on=TASK_IDENTITY, suffixes=("_current", "_historical"), validate="one_to_one")
        assert len(comparison) == len(primary_jobs)
        for field in ("n_target_spots", "n_genes", "n_reference_observed_genes"):
            np.testing.assert_array_equal(comparison[f"{field}_current"], comparison[f"{field}_historical"])
        np.testing.assert_allclose(comparison.target_retained_fraction_current,
                                   comparison.target_retained_fraction_historical, rtol=0, atol=1e-15)
        build = {"historical_run": name, "feast_version_current": current_version, "feast_version_historical": version}
        score_comparisons.append(comparison.assign(**build))
        historical_pairs = pd.read_csv(root / baseline / "feast_comparison.csv", dtype=dtype)
        paired = pairs.merge(historical_pairs, on=ID + ["metric"], suffixes=("_current", "_historical"), validate="one_to_one")
        assert len(paired) == len(expected_pairs)
        metric_comparisons.append(paired.assign(**build))

    output.mkdir(parents=True, exist_ok=True)
    vmax = frames(config, paths, panels, results, output, data, primary)
    pairs.to_csv(output / "panel_b_pairs.csv", index=False)
    pd.concat(score_comparisons, ignore_index=True).to_csv(output / "score_comparison.csv", index=False)
    pd.concat(metric_comparisons, ignore_index=True).to_csv(output / "paired_metric_comparison.csv", index=False)
    platform_metrics = []
    for (dataset, metric), group in pairs.groupby(["dataset", "metric"], sort=False):
        gain = group.feast - group.baseline_mean
        wins = (gain < 0) if metric.endswith("_wasserstein") else (gain > 0)
        platform_metrics.append({"dataset": dataset, "metric": metric, "tasks": len(group),
                                 "feast_median": group.feast.median(), "baseline_median": group.baseline_mean.median(),
                                 "tasks_favoring_feast": int(wins.sum())})
    report = {"configuration_id": config["configuration_id"], "feast_version": current_version,
              "zero_target_source": config.get("generation", {}).get("zero_target_source"),
              "historical_runs": historical_runs, "predictions": len(jobs), "primary_pairs": len(primary_jobs),
              "method_evaluations": len(data), "primary_gene_rows": len(primary),
              "current_finite_pearson": int(np.isfinite(primary.pearson).sum()), "platform_metrics": platform_metrics,
              "draw": 0, "draw_seed": config["public_seed"], "draw_stream_tasks": len(primary_jobs), "unclipped_log1p_max": vmax}
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo", type=Path, default=Path("Zenodo"))
    parser.add_argument("--config", type=Path, default=STUDY_DIR / "config_modeled.yaml")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--empirical-results", type=Path)
    parser.add_argument("--prior-parametric-results", type=Path)
    args = parser.parse_args()
    prepare(args.zenodo, args.config, args.results, args.empirical_results, args.prior_parametric_results)
