#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

results="$ZENODO/results"
cluster="$results/01_clustering"
alignment="$results/02_alignment"
deconvolution="$results/03_deconvolution"
inputs="$ZENODO/inputs/01_clustering"
config="$inputs/expanded_config.yaml"
extension="$cluster/expanded"
logs="$extension/logs"
command=("$CODE/01_clustering/run_expanded_sensitivity.py" --config "$config" --output-root "$extension")

if [[ ! -s "$extension/simulations/provenance.json" ]]; then
    logged "$logs/simulate.log" fp "${command[@]}" simulate --raw-dir "$inputs" --jobs 2 --resume
fi
wait_for "$cluster/fixed_panels/provenance.json" "$cluster/logs/fixed_panels.log"
if [[ ! -s "$extension/fixed_panels/provenance.json" ]]; then
    logged "$logs/panels.log" "$FEAST_PY" "${command[@]}" panels
fi
wait_for "$cluster/metrics/fixed_panel_benchmark_metrics.csv" "$cluster/logs/score_and_render.log"
logged "$logs/graphst.log" "$FEAST_PY" "${command[@]}" method --method GraphST \
    --python "$LAB/envs/GraphST/bin/python" --resume
cuda_libs=$("$FEAST_PY" -c 'from pathlib import Path; import sys; print(":".join(str(Path(sys.argv[1]) / p) for p in Path(sys.argv[2]).read_text().splitlines()))' "$LAB" "$ZENODO/environments/stagate_cuda_paths.txt")
logged "$logs/stagate.log" env TF_FORCE_GPU_ALLOW_GROWTH=true LD_LIBRARY_PATH="$cuda_libs" \
    "$FEAST_PY" "${command[@]}" method --method STAGATE_mclust --python "$LAB/envs/STAGATE/bin/python" --resume
logged "$logs/leiden.log" "$FEAST_PY" "${command[@]}" method --method Leiden_unsupervised --python "$FEAST_PY" --resume
logged "$logs/score.log" "$FEAST_PY" "${command[@]}" score
logged "$logs/validate.log" "$FEAST_PY" "$CODE/01_clustering/validate_expanded_sensitivity.py" \
    --config "$config" --output-root "$extension"

wait_for "$alignment/metrics_v3_validation.csv" "$alignment/logs/score_and_render.log"
wait_for "$deconvolution/cell_class/validation_cell_class.csv" "$deconvolution/logs/score_and_render.log"
logged "$logs/deconvolution_classes.log" "$FEAST_PY" "$CODE/03_deconvolution/summarize_supplementary_classes.py" \
    --run-dir "$deconvolution/cell_class" --output-dir "$deconvolution/supplementary_diagnostics_S2"
logged "$logs/prepare_S2.log" "$FEAST_PY" "$CODE/prepare_s2.py" --zenodo "$ZENODO" \
    --previous-results "$ARCHIVED_RESULTS"
preview="$cluster/s2_preview"
render_supplement Figure_S2 Fig_S2 425 "$preview" "$ZENODO" a b c d
