#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=06_3d_stack
scripts="$CODE/$study"
inputs="$ZENODO/inputs/$study"
results="$ZENODO/results/${study}"
reconstruction="$results/reconstruction"
logs="$results/logs"
previous="$ARCHIVED_RESULTS/$study"
retained_spatialz="$previous/spatialz"
spatialz="$results/spatialz"

wait_for "$reconstruction/validation_summary.json" "$logs/preflight.log" "$logs/gap_3_target_119.log" \
    "$logs/gap_3.log" "$logs/gap_5.log" "$logs/gap_10.log" "$logs/validate.log"
logged "$logs/aggregate.log" fp "$scripts/aggregate.py" --output-dir "$reconstruction"
logged "$logs/resampling.log" fp "$scripts/evaluate_resampling_metrics.py" --output-root "$reconstruction" --replicates 10
logged "$logs/spatialz_compare.log" fp "$scripts/spatialz_evaluate.py" --feast-root "$reconstruction" \
    --spatialz-root "$retained_spatialz" --archive-config "$scripts/config_spatialz.yaml" --output-dir "$results/spatialz_evaluation"
mkdir -p -- "$spatialz"
ln -srfnT -- "$retained_spatialz/targets" "$spatialz/targets"
ln -srfnT -- "$results/spatialz_evaluation" "$spatialz/evaluation"
logged "$logs/regional_metrics.log" fp "$scripts/evaluate_five_metrics.py" --feast-root "$reconstruction" \
    --spatialz-root "$spatialz" --output-dir "$results/benchmark"
logged "$logs/prepare_panel_d.log" "$FEAST_PY" "$scripts/prepare_panel_d.py" --results "$results"

inset="$results/illustration_083"
if [[ ! -s "$inset/generated.h5ad" || ! -s "$inset/provenance.json" ]]; then
    logged "$logs/illustration_083.log" fp "$scripts/replay_illustration_083.py" --inputs "$inputs" --output "$inset"
fi
logged "$logs/prepare_maps.log" "$ATLAS_PY" "$scripts/prepare_maps.py" --zenodo "$ZENODO" \
    --results "$results" --illustration "$inset"
preview="$results/figure05_preview"
for letter in c d e; do
    logged "$logs/render_figure05.log" "$ATLAS_PY" "$FIGURES/Figure_05/$letter.py" \
        --zenodo "$ZENODO" --output "$preview/$letter.pdf"
done
cluster_python="$LAB/miniconda3/envs/sctm-pub-20260718/bin/python"
logged "$logs/s5_clustering.log" "$cluster_python" "$scripts/analyze_s5_expression_structure.py" \
    --zenodo "$ZENODO" --results "$results" --output-dir "$results/expression_structure"
logged "$logs/prepare_S5.log" "$ATLAS_PY" "$scripts/prepare_s5.py" --zenodo "$ZENODO" --results "$results" \
    --previous-results "$previous"
render_supplement Figure_S5 Fig_S5 425 "$results/s5_preview" "$ZENODO" a b
