"""Compare requested, target and realized count summaries for Studies 01–03."""

import argparse
from pathlib import Path

import anndata as ad
import pandas as pd


def inputs(root, study, include_expanded):
    if study == "01_clustering":
        stages = ("run", "expanded/simulations") if include_expanded else ("run",)
        for stage in stages:
            manifest = pd.read_csv(root / stage / "simulation_manifest.csv", dtype={"slice_id": str})
            for row in manifest.itertuples(index=False):
                yield (row.slice_id, row.simulation_id), root / stage / row.file_path
    elif study == "02_alignment":
        rotations = pd.read_csv(root / "rotations/rotation_manifest.csv")
        for row in rotations.drop_duplicates("alteration").itertuples(index=False):
            yield ("151675", row.alteration), root / "rotations" / row.source_path
    else:
        run = root / "cell_class"
        manifest = pd.read_csv(run / "simulation_manifest.csv", dtype={"slice_id": str})
        for row in manifest.drop_duplicates("slice_id").itertuples(index=False):
            yield (row.slice_id, "baseline"), run / row.cell_level_path


def summaries(root, study, include_expanded=True):
    rows = []
    for (slice_id, simulation_id), path in inputs(root, study, include_expanded):
        data = ad.read_h5ad(path, backed="r")
        try:
            diagnostics = data.uns["simulation_diagnostics"]
            alteration = data.uns.get("alteration_diagnostics", diagnostics)
            requested = alteration.get("requested_config") or {}
            if requested == "none":
                requested = {}
            row = {
                "slice_id": slice_id,
                "simulation_id": simulation_id,
                "n_cells_or_spots": data.n_obs,
                "n_genes": data.n_vars,
                "requested_mean_fold_change": requested.get("mean_fold_change", 1.0),
                "requested_variance_fold_change": requested.get("variance_fold_change", 1.0),
                "requested_variance_dispersion": requested.get("variance_dispersion", 1.0),
                "requested_zero_logit_shift": requested.get("sparsity_logit_shift", 0.0),
                "mean_variance_coupling": requested.get("mean_variance_coupling", "none"),
            }
            for stage in ("target", "realized"):
                changes = alteration[f"{stage}_stage_achieved_change"]
                for moment in ("mean", "variance", "zero_prop"):
                    row[f"{stage}_{moment}_ratio"] = changes[moment]
            row.update(diagnostics["boundary_clipping"])
            rows.append(row)
        finally:
            data.file.close()
    return pd.DataFrame(rows).set_index(["slice_id", "simulation_id"], verify_integrity=True).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", choices=("01_clustering", "02_alignment", "03_deconvolution"))
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "Zenodo/results")
    parser.add_argument("--previous-results", type=Path, required=True)
    parser.add_argument("--primary-only", action="store_true", help="Use the main Figure 3 conditions")
    args = parser.parse_args()
    for study in args.studies:
        current_run = args.results / study
        current = summaries(current_run, study, include_expanded=not args.primary_only)
        previous = summaries(args.previous_results / study, study, include_expanded=not args.primary_only)
        pd.testing.assert_index_equal(current.index, previous.index)
        comparison = current.add_suffix("_current").join(previous.add_suffix("_prior"))
        output = current_run / "comparison/target_and_realized_moments.csv"
        output.parent.mkdir(exist_ok=True)
        comparison.to_csv(output)
        print(f"{len(comparison)} matched FEAST moment summaries in {output}")


if __name__ == "__main__":
    main()
