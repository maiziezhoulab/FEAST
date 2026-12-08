#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=07_3d_transfer
scripts="$CODE/$study"
results="$ZENODO/results/${study}"
config="$scripts/config.yaml"
logs="$results/logs"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2

command=${1:-generate}
case $command in
    prepare|generate) ;;
    *) printf 'Usage: bash %s {prepare|generate}\n' "$0" >&2; exit 2 ;;
esac
if [[ $command == generate ]]; then
    mkdir -p -- "$results"
    # Keep concurrent launchers from writing the same generation shard.
    exec {generation_lock}< "$results"
    if ! flock -n "$generation_lock"; then
        printf 'Study 07 generation is already running in %s\n' "$results" >&2
        exit 75
    fi
    unified="$results/reconstruction/unified"
    if [[ -s "$unified/completion.json" && -s "$unified/E15.5_FEAST_3D.h5ad" &&
          -s "$unified/E18.5_FEAST_3D.h5ad" ]]; then
        printf 'Study 07 atlas volumes are complete in %s\n' "$unified"
        exit 0
    fi
fi
for age in E15.5 E18.5; do
    if [[ ! -s "$results/blueprints/$age.blueprint.provenance.json" ]]; then
        logged "$logs/prepare_$age.log" fp "$scripts/prepare.py" --config "$config" --age "$age"
    fi
done
if [[ $command == prepare ]]; then
    exit 0
fi
logged "$logs/preflight.log" fp "$scripts/preflight.py" --config "$config"
for pair in 'E15.5 158' 'E18.5 202'; do
    read -r age levels <<< "$pair"
    logged "$logs/generate_$age.log" fp "$scripts/run.py" --config "$config" --age "$age" \
        --shard-id full --start-index 0 --stop-index "$levels"
    logged "$logs/consolidate_$age.log" fp "$scripts/consolidate.py" --config "$config" --age "$age"
done
logged "$logs/validate.log" fp "$scripts/validate.py" --config "$config" --age both
logged "$logs/evaluate.log" fp "$scripts/evaluate.py" --config "$config"
logged "$logs/combine.log" fp "$scripts/combine.py" --config "$config" --age both
