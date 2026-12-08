"""Export Study 06 coverage and the four Figure 5d metric distributions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["conditional_expression_wasserstein", "conditional_zero_fraction_wasserstein", "moran_profile_correlation", "residual_moran_profile_correlation"]
KEYS = ["gap", "target_slice"]


def prepare(results):
    generation = results / "reconstruction"
    plan = json.loads((generation / "plan.json").read_text())
    inventory = pd.read_csv(generation / "input_manifest.csv").set_index("slice_id", verify_integrity=True)
    rows = [row for arm in plan["densities"].values() for row in arm["targets"]]
    expected = pd.MultiIndex.from_tuples(sorted((row["gap"], row["target_slice"]) for row in rows), names=KEYS)
    metrics = pd.read_csv(results / "spatialz_evaluation/metrics.csv")
    draws = pd.read_csv(generation / "baselines/five_reference_conditional_resampling/method_metrics.csv")
    for method in ("feast", "spatialz"):
        pd.testing.assert_index_equal(metrics.loc[metrics.method.eq(method)].set_index(KEYS, verify_integrity=True).sort_index().index, expected)
    feast = metrics.loc[metrics.method.eq("feast")].set_index(KEYS).sort_index()
    baseline_feast = draws.loc[draws.method.eq("feast")].set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(feast.index, baseline_feast.index)
    np.testing.assert_allclose(feast[METRICS], baseline_feast[METRICS], rtol=1e-9, atol=1e-10)
    resamples = draws.loc[draws.method.eq("conditional_whole_spot_resampling")]
    resamples.set_index(KEYS + ["replicate"], verify_integrity=True)
    if not resamples.seed.eq(resamples.replicate + 2026).all() or not resamples.groupby(KEYS).size().eq(10).all():
        raise ValueError("Study 06 resampling draws differ from the registered design")
    means = resamples.groupby(KEYS)[METRICS].mean().reset_index().assign(method="resampling")
    pd.testing.assert_index_equal(means.set_index(KEYS).index, expected)
    comparison = pd.concat([metrics[[*KEYS, "method", *METRICS]], means], ignore_index=True).sort_values(KEYS)
    matched = []
    for metric in METRICS:
        paired = comparison.pivot(index=KEYS, columns="method", values=metric).dropna().reset_index()
        matched.append(paired[KEYS].assign(metric=metric))
    support = pd.concat(matched, ignore_index=True)
    coverage = []
    for arm in plan["densities"].values():
        references = set(arm["reference_pool"])
        for order, slice_id in enumerate(plan["available_slices"]):
            coverage.append({"gap": arm["spec"]["gap"], "slice_id": slice_id, "stack_index": order,
                             "z": inventory.loc[slice_id, "z"], "source_kind": "real" if slice_id in references else "simulated"})
    output = results / "figure05_sources"
    output.mkdir(exist_ok=True)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    comparison.to_csv(output / "panel_d_metrics.csv", index=False)
    support.to_csv(output / "panel_d_support.csv", index=False)
    print(support.groupby(["metric", "gap"]).size().unstack().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    prepare(parser.parse_args().results)
