#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=06_3d_stack
scripts="$CODE/$study"
results="$ZENODO/results/${study}"
reconstruction="$results/reconstruction"
config="$scripts/config.yaml"
logs="$results/logs"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

if [[ ! -s "$reconstruction/preflight.json" ]]; then
    logged "$logs/preflight.log" fp "$scripts/preflight.py" --config "$config" \
        --data-dir "$ZENODO/inputs/$study/h5ad" --output-dir "$reconstruction"
fi
if [[ ! -s "$reconstruction/canary_validation_summary.json" ]]; then
    if [[ ! -s "$reconstruction/shard_manifests/gap_3_targets_119.json" ]]; then
        logged "$logs/gap_3_target_119.log" fp "$scripts/run.py" --output-dir "$reconstruction" \
            --gap 3 --target-id 119
    fi
    logged "$logs/validate_target_119.log" fp "$scripts/validate.py" --output-dir "$reconstruction" \
        --canary-target 3:119
fi
for gap in 3 5 10; do
    if [[ ! -s "$reconstruction/shard_manifests/gap_${gap}_shard_000_of_001.json" ]]; then
        logged "$logs/gap_$gap.log" fp "$scripts/run.py" --output-dir "$reconstruction" --gap "$gap"
    fi
done
if [[ ! -s "$reconstruction/validation_summary.json" ]]; then
    logged "$logs/validate.log" fp "$scripts/validate.py" --output-dir "$reconstruction"
fi
