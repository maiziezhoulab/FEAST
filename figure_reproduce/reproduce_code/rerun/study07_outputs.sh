#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=07_3d_transfer
scripts="$CODE/$study"
results="$ZENODO/results/${study}"
previous="$ARCHIVED_RESULTS/$study"
config="$scripts/ccc_rerun/config.json"
atlas_config="$scripts/config.yaml"
ccc="$results/ccc"
logs="$results/logs"
export CCC_PYTHON="${CCC_PYTHON:-/maiziezhou_lab/manfeifei/0Env/COMMOT/bin/python}"
export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow LP_NUM_THREADS=2 VTK_SMP_MAX_THREADS=2

parallel_comflow=false
case ${1:-} in
    '') ;;
    --parallel-comflow) parallel_comflow=true ;;
    *) printf 'Usage: bash %s [--parallel-comflow]\n' "$0" >&2; exit 2 ;;
esac

for age in E15.5 E18.5; do
    wait_for "$results/reconstruction/unified/${age}_FEAST_3D.h5ad" \
        "$logs/preflight.log" "$logs/generate_E15.5.log" "$logs/generate_E18.5.log" "$logs/combine.log"
done
logged "$logs/verify_atlas.log" "$ATLAS_PY" "$scripts/verify_atlas.py" --zenodo "$ZENODO" \
    --results "$results" --config "$atlas_config"
logged "$logs/ccc_preflight.log" bash "$scripts/ccc_rerun/run.sh" check --config "$config" --output-root "$ccc"

for input in GSM8323035_E14M_1_2D GSM8323030_E18M_1_2D; do
    # verify_ccc compares the reused matrices with the staged measured inputs and settings.
    ln -srfnT -- "$previous/ccc/$input" "$ccc/$input"
done
comflow_pids=()
for input in E15.5_3D E18.5_3D; do
    if [[ ! -s "$ccc/$input/run_settings.json" ]]; then
        command=(bash "$scripts/ccc_rerun/run.sh" run
                 --config "$config" --dataset "$input" --output-root "$ccc")
        if "$parallel_comflow"; then
            logged "$logs/ccc_$input.log" "${command[@]}" &
            comflow_pids+=("$!")
        else
            logged "$logs/ccc_$input.log" "${command[@]}"
        fi
    fi
done
comflow_status=0
for pid in "${comflow_pids[@]}"; do
    wait "$pid" || comflow_status=$?
done
if (( comflow_status )); then
    exit "$comflow_status"
fi
logged "$logs/verify_ccc.log" "$ATLAS_PY" "$scripts/verify_ccc.py" --zenodo "$ZENODO" \
    --results "$results" --config "$config" --workers 1
logged "$logs/prepare_figures.log" "$ATLAS_PY" "$scripts/prepare_figures.py" --zenodo "$ZENODO" \
    --results "$results" --config "$config" --previous-results "$previous"

logged "$logs/atlas_anatomy.log" "$ATLAS_PY" "$FIGURES/Figure_06/render_anatomy.py" --zenodo "$ZENODO"
logged "$logs/atlas_native.log" "$ATLAS_PY" "$FIGURES/Figure_07/render_native.py" --zenodo "$ZENODO"
for pair in '06 Figure6_3D_denovo' '07 Figure7_3D_CCC'; do
    read -r number plate <<< "$pair"
    preview="$results/figure${number}_preview"
    figure="$FIGURES/Figure_$number"
    for letter in a b c d e f; do
        logged "$logs/render_figure$number.log" "$ATLAS_PY" "$figure/$letter.py" \
            --zenodo "$ZENODO" --output "$preview/$letter.pdf"
    done
    logged "$logs/render_figure$number.log" "$ATLAS_PY" "$figure/assemble.py" --panel-dir "$preview" \
        --output "$preview/$plate.pdf"
    pdftoppm -scale-to-x 840 -scale-to-y -1 -png -singlefile "$preview/$plate.pdf" "$preview/${plate}_420bp"
    pdfinfo -box "$preview/$plate.pdf" >> "$logs/render_figure$number.log"
done
