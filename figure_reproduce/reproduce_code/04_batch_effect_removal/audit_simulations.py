"""Compare the validated same-slice ladder against the measured inputs and prior run."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from FEAST.FEAST_core.theta_transform import theta_to_stats
from run import load_config, raw_input_paths
from validate import validate_ladder


def moments(matrix):
    values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    return (
        values.mean(axis=0, dtype=np.float64),
        values.var(axis=0, dtype=np.float64),
        np.mean(values == 0, axis=0),
    )


def zero_library_spots(data, genes):
    libraries = np.asarray(data[:, genes].X.sum(axis=1)).ravel()
    return data.obs_names[libraries == 0].tolist()


def audit(run, previous, config):
    validate_ladder(run, config)
    prior_provenance = json.loads((previous / "simulations/provenance.json").read_text())
    prior_version = str(prior_provenance["feast"]["version"])
    genes = pd.read_csv(run / "panel/panel.csv").gene.tolist()
    old_genes = pd.read_csv(previous / "panel/panel.csv").gene.tolist()
    if genes != old_genes:
        raise ValueError("The fixed gene panel differs from the prior measured-reference panel")
    reference, _ = raw_input_paths(config)
    raw = ad.read_h5ad(reference)
    reference_mean, reference_variance, reference_zero = moments(raw.X)
    rows = []
    exclusions = []
    theta_columns = ["theta_mu_batch", "theta_omega_batch", "theta_pi0_batch"]
    for row in pd.read_csv(run / "simulations/manifest.csv").itertuples(index=False):
        data = ad.read_h5ad(run / row.file)
        old = ad.read_h5ad(previous / row.file)
        if not data.obs_names.equals(old.obs_names) or not data.var_names.equals(old.var_names):
            raise ValueError(f"Old and new matrices differ in spot or gene order for {row.file}")
        np.testing.assert_array_equal(data.obsm["spatial"], old.obsm["spatial"])
        target = theta_to_stats(data.var[theta_columns].to_numpy()).clip(lower=1e-10)
        diag = data.uns["batch_deformation"]["count_diagnostics"]
        mean, variance, zero = moments(data.X)
        old_mean, old_variance, old_zero = moments(old.X)
        for name, observed in zip(("mean", "variance", "zero_prop"), (mean, variance, zero)):
            np.testing.assert_allclose(observed, diag[f"generated_{name}"], rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(
            np.rint(mean * data.n_obs), np.asarray(diag["requested_total"]) + np.asarray(diag["total_adjustment"])
        )
        current_ids, old_ids = zero_library_spots(data, genes), zero_library_spots(old, genes)
        for version, ids in ((prior_version, old_ids), (str(config["feast_version"]), current_ids)):
            exclusions.extend({"mode": row.mode, "alpha": row.alpha, "feast_version": version, "spot_id": spot} for spot in ids)
        rows.append({
            "mode": row.mode, "alpha": row.alpha, "genes": data.n_vars, "spots": data.n_obs,
            "reference_mean": reference_mean.mean(), "target_mean": target["mean"].mean(),
            "achieved_mean": mean.mean(), "prior_achieved_mean": old_mean.mean(),
            "reference_variance": reference_variance.mean(), "affine_target_variance": target["variance"].mean(),
            "achieved_variance": variance.mean(), "prior_achieved_variance": old_variance.mean(),
            "reference_zero_fraction": reference_zero.mean(), "allocation_target_zero_fraction": np.mean(diag["target_zero_prop"]),
            "achieved_zero_fraction": zero.mean(), "prior_achieved_zero_fraction": old_zero.mean(),
            "genes_with_adjusted_totals": np.count_nonzero(diag["total_adjustment"]),
            "total_adjustment": np.sum(diag["total_adjustment"]),
            "fixed_panel_zero_spots": len(current_ids), "prior_fixed_panel_zero_spots": len(old_ids),
        })
    folder = run.parent / "comparison"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "simulation_moments.csv", index=False)
    pd.DataFrame(exclusions, columns=["mode", "alpha", "feast_version", "spot_id"]).to_csv(
        folder / "fixed_panel_zero_library_spots.csv", index=False
    )
    print(f"Validated {len(rows)} ladder matrices and compared their moments with FEAST {prior_version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run_dir, args.previous, load_config(args.config))
