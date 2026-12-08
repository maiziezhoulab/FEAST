#!/usr/bin/env bash
# Shared runtime for the local figure reruns.
set -euo pipefail

FINAL=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
bundle_repo=$(dirname -- "$FINAL")
LAB=${LAB:-$(cd -- "$bundle_repo/../.." && pwd -P)}
FEAST=$(cd -- "${FEAST_SOURCE:-$bundle_repo}" && pwd -P)
ZENODO="$FINAL/Zenodo"
ARCHIVED_RESULTS="$ZENODO/retained_results"
CODE="$FINAL/reproduce_code"
FIGURES="$FINAL/reproduce_figures/Scripts"
FEAST_PY="${FEAST_PY:-$LAB/envs/feast-prepublication-py311/bin/python}"
ATLAS_PY="${ATLAS_PY:-$LAB/envs/feast-py311-conda/bin/python}"
FEAST_SOURCE_REVISION=$(git -C "$FEAST" rev-parse HEAD)
export FEAST_SOURCE_REVISION
export FEAST_FONT_DIR="${FEAST_FONT_DIR:-$LAB/miniconda3/fonts}"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
cache_dir="${TMPDIR:-/tmp}/feast-reproduce-$(id -u)"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$cache_dir/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$cache_dir/mpl}"
mkdir -p -- "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
cd -- "$FINAL"

fp() {
    FEAST_SOURCE="$FEAST" PYTHONPATH="$FEAST/src" "$FEAST_PY" "$@"
}

FEAST_VERSION=$(fp -c 'import FEAST; print(FEAST.__version__)')
export FEAST_VERSION

logged() {
    local log_path="$1"
    shift
    mkdir -p -- "$(dirname -- "$log_path")"
    printf '%s  %s\n' "$(date -Is)" "$log_path"
    {
        printf '\n%s ' "$(date -Is)"
        printf '%q ' "$@"
        printf '\n'
        "$@"
    } >> "$log_path" 2>&1
}

wait_for() {
    local artifact="$1"
    shift
    if [[ ! -s "$artifact" ]]; then
        printf 'Waiting for %s\n' "$artifact"
    fi
    until [[ -s "$artifact" ]]; do
        if (( $# )) && rg -q '^Traceback|^FAILED ' "$@" 2>/dev/null; then
            printf 'Producer failed while preparing %s\n' "$artifact" >&2
            return 1
        fi
        sleep 15
    done
}

render_supplement() {
    local figure="$1" plate="$2" width="$3" output="$4" data="$5" letter
    shift 5
    mkdir -p -- "$output"
    for letter in "$@"; do
        logged "$output/render.log" "$FEAST_PY" "$FIGURES/$figure/$letter.py" \
            --zenodo "$data" --output "$output/$letter.pdf"
    done
    logged "$output/render.log" "$FEAST_PY" "$FIGURES/$figure/assemble.py" \
        --panels "$output" --output "$output/$plate.pdf"
    pdftoppm -scale-to-x "$((width * 2))" -scale-to-y -1 -png -singlefile \
        "$output/$plate.pdf" "$output/${plate}_${width}bp"
    pdfinfo -box "$output/$plate.pdf" >> "$output/render.log"
}
