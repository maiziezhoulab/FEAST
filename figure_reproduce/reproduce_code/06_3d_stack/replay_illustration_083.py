"""Replay the historical two-bracket empirical illustration."""

import argparse
import json
import os
from pathlib import Path

import FEAST
from FEAST.de_novo import ReferenceFitConfig, fit_reference, simulate_from_reference
import numpy as np
from scipy import sparse
import yaml

from run import convergence_summary, make_blueprint, read_reference, simulation_config, target_metadata


def replay(inputs, output):
    archive = inputs / "illustration_083"
    record = json.loads((archive / "provenance.json").read_text())
    config = yaml.safe_load((archive / "frozen_config.yaml").read_text())
    if record["donor_support"] or record["target_slice"] != 83:
        raise ValueError("The registered two-reference illustration differs")
    label = config["dataset"]["label_key"]
    weights = record["reference_weights"]
    references = [read_reference(inputs / "h5ad" / f"{name}.h5ad", name, label) for name in weights]
    target = target_metadata(inputs / "h5ad/Zhuang-ABCA-1.083.h5ad", config)
    model = fit_reference(references, label, ReferenceFitConfig(**config["reference_fit"]))
    # The empirical decoder reads each fitted reference as dense float32 for every gene.
    for reference in model.references:
        counts = reference.adata.layers["counts"]
        if sparse.issparse(counts):
            reference.adata.layers["counts"] = counts.astype(np.float32).toarray()
    generated = simulate_from_reference(
        model, make_blueprint(target, label),
        config=simulation_config(config, record["assignment_randomness"], False),
        random_seed=record["target_seed"], reference_weights=weights, marginal_model="empirical_reference",
    )
    np.testing.assert_array_equal(generated.obs["_target_obs_name"], target["obs_names"])
    np.testing.assert_array_equal(generated.obs[label].astype(str), target["labels"])
    if not generated.var_names.is_unique:
        raise ValueError("Cannot align duplicated gene names in the section 083 replay")
    np.testing.assert_array_equal(np.sort(generated.var_names), np.sort(target["var_names"]))
    generated = generated[:, target["var_names"]].copy()
    np.testing.assert_array_equal(generated.var_names, target["var_names"])
    generated.obs_names = target["obs_names"]
    generated.obs["z"] = target["z"]
    generated.obsm["spatial"] = target["spatial"]
    generated.obsm["spatial_3d"] = target["spatial_3d"]
    info = {key: record[key] for key in ("target_slice", "target_seed", "reference_weights", "assignment_randomness")}
    info.update(status="complete", feast_version=str(FEAST.__version__), feast_import_path=FEAST.__file__,
                feast_commit=os.environ["FEAST_SOURCE_REVISION"], target_expression_accessed=False,
                marginal_model="empirical_reference", solver_diagnostics=convergence_summary(generated, config["transport"]),
                archived_recipe=str(archive / "frozen_config.yaml"))
    output.mkdir(parents=True, exist_ok=False)
    generated.write_h5ad(output / "generated.h5ad", compression="gzip")
    (output / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.inputs, args.output)
