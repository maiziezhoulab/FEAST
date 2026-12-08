#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=00_simulator_benchmark
inputs="$ZENODO/inputs/$study"
code="$CODE/$study"
results="$ZENODO/results/$study"
article="$ARCHIVED_RESULTS/$study/article"
config="$inputs/config.yaml"
logs="$results/logs"
plots="$FIGURES/Figure_02"
preview="$results/figure02_preview"

logged "$logs/inputs.log" "$FEAST_PY" "$code/validate.py" --stage inputs --data-root "$inputs"
logged "$logs/generate.log" fp "$code/run.py" --config "$config" \
    --reference-dir "$inputs/reference" --output-dir "$results/run" --resume
logged "$logs/validate.log" "$FEAST_PY" "$code/validate.py" --stage simulations --simulation-dir "$results/run"
if [[ ! -s "$results/feast_metrics/provenance.json" ]]; then
    logged "$logs/score.log" "$FEAST_PY" "$code/score.py" --config "$config" --data-root "$inputs" \
        --simulation-dir "$results/run" --output-dir "$results/feast_metrics" --feast-only
fi
if [[ ! -s "$results/metrics/provenance.json" ]]; then
    logged "$logs/score.log" "$FEAST_PY" "$code/assemble_fidelity_metrics.py" --config "$config" \
        --retained-dir "$article/external_only" --feast-dir "$results/feast_metrics" --output-dir "$results/metrics"
fi
logged "$logs/validate.log" "$FEAST_PY" "$code/validate.py" --stage metrics --metrics-dir "$results/metrics"
logged "$logs/render.log" "$FEAST_PY" "$plots/a.py" --metrics-csv "$results/metrics/simulator_quality_metrics.csv" \
    --results-dir "$results/figure2" --output-dir "$preview"
logged "$logs/render.log" "$FEAST_PY" "$plots/b.py" --reference-dir "$inputs/reference" \
    --feast-dir "$results/run/simulations" --srtsim-dir "$inputs/external/SRTsim" \
    --sccube-dir "$inputs/external/scCube" --archived-dir "$article/figure2" \
    --results-dir "$results/figure2" --output-dir "$preview"
logged "$logs/render.log" "$FEAST_PY" "$plots/assemble.py" --panel-dir "$preview" \
    --output "$preview/Figure2_simulator_bench.pdf"
logged "$logs/compare.log" "$FEAST_PY" "$code/compare_fidelity.py" --results-dir "$results" \
    --article-dir "$article" --output-dir "$results/comparison"
logged "$logs/s1.log" "$FEAST_PY" "$code/prepare_s1.py" --zenodo "$ZENODO" --article-dir "$article"
render_supplement Figure_S1 Fig_S1 410 "$results/s1_preview" "$ZENODO" a b c
