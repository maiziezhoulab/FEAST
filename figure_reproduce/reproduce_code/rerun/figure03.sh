#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

results="$ZENODO/results"
cluster="$results/01_clustering"
alignment="$results/02_alignment"
deconvolution="$results/03_deconvolution"

render_panels() {
    local output="$1" letter
    shift
    for letter in "$@"; do
        "$FEAST_PY" "$FIGURES/Figure_03/$letter.py" --output "$output/$letter.pdf"
    done
}

score_clustering() {
    "$FEAST_PY" "$code/score.py" --panel-dir "$r/fixed_panels" --method-dir "$r/methods" --output-dir "$r/metrics"
    "$FEAST_PY" "$code/validate.py" --config "$config" --raw-dir "$inputs" --simulation-dir "$r/run" \
        --panel-dir "$r/fixed_panels" --method-dir "$r/methods" --report-dir "$r/metrics"
    render_panels "$r/preview" a b
    "$FEAST_PY" "$code/compare.py" --run "$r" --previous "$ARCHIVED_RESULTS/01_clustering/metrics/fixed_panel_benchmark_metrics.csv"
    "$FEAST_PY" "$CODE/report_figure3_moments.py" \
        --previous-results "$ARCHIVED_RESULTS" --primary-only 01_clustering
}

score_alignment() {
    "$FEAST_PY" "$code/score_paste2.py" --config "$config" --reference "$inputs/151675.h5ad" \
        --rotation-dir "$r/rotations" --run-dir "$r/paste2" --output-dir "$r/paste2/scores"
    "$FEAST_PY" "$code/validate_metrics_v3.py" --config "$config" --rotation-dir "$r/rotations" \
        --spateo-scores "$r/spateo_scores" --paste2-scores "$r/paste2/scores" --output "$r/metrics_v3_validation.csv"
    "$FEAST_PY" "$code/compare.py" --run "$r" \
        --previous-spateo "$ARCHIVED_RESULTS/02_alignment/spateo_scores/alignment_metrics.csv" \
        --previous-paste2 "$ARCHIVED_RESULTS/02_alignment/paste2/scores/alignment_metrics.csv"
    "$FEAST_PY" "$CODE/report_figure3_moments.py" \
        --previous-results "$ARCHIVED_RESULTS" --primary-only 02_alignment
    render_panels "$r/preview" e
}

score_deconvolution() {
    local cell_class="$r/cell_class"
    "$FEAST_PY" "$code/score.py" --config "$config" --run-dir "$cell_class" --output-dir "$cell_class/scores"
    "$FEAST_PY" "$code/validate.py" --config "$config" --run-dir "$cell_class" --scores-dir "$cell_class/scores" \
        --output "$cell_class/validation_cell_class.csv"
    "$FEAST_PY" "$code/compare.py" --run "$r" \
        --previous "$ARCHIVED_RESULTS/03_deconvolution/cell_class/scores/deconvolution_scores.csv"
    render_panels "$r/preview" c d
}

case "${1:-}" in
    clustering)
        r="$cluster"
        code="$CODE/01_clustering"
        inputs="$ZENODO/inputs/01_clustering"
        config="$inputs/config.yaml"
        logged "$r/logs/generation.log" fp "$code/run_simulations.py" --config "$config" \
            --input-dir "$inputs" --output-dir "$r/run" --jobs 2 --resume --first 151676/sparsity_pos_1
        if [[ ! -s "$r/fixed_panels/provenance.json" ]]; then
            logged "$r/logs/fixed_panels.log" "$FEAST_PY" "$code/build_fixed_panels.py" --config "$config" \
                --raw-dir "$inputs" --simulation-dir "$r/run" --output-dir "$r/fixed_panels"
        fi
        command=("$FEAST_PY" "$code/run_methods.py" --config "$config"
                 --manifest "$r/fixed_panels/fixed_panel_manifest.csv" --panel-dir "$r/fixed_panels"
                 --output-dir "$r/methods" --jobs 1 --resume)
        logged "$r/logs/graphst.log" "${command[@]}" --method GraphST --python "$LAB/envs/GraphST/bin/python"
        cuda_libs=$("$FEAST_PY" -c 'from pathlib import Path; import sys; print(":".join(str(Path(sys.argv[1]) / p) for p in Path(sys.argv[2]).read_text().splitlines()))' "$LAB" "$ZENODO/environments/stagate_cuda_paths.txt")
        logged "$r/logs/stagate.log" env TF_FORCE_GPU_ALLOW_GROWTH=true LD_LIBRARY_PATH="$cuda_libs" \
            "${command[@]}" --method STAGATE_mclust --python "$LAB/envs/STAGATE/bin/python"
        logged "$r/logs/leiden.log" "${command[@]}" --method Leiden_unsupervised --python "$FEAST_PY"
        logged "$r/logs/score_and_render.log" score_clustering
        ;;
    alignment)
        r="$alignment"
        code="$CODE/02_alignment"
        inputs="$ZENODO/inputs/02_alignment"
        config="$inputs/config.yaml"
        if [[ ! -s "$r/rotations/provenance.json" ]]; then
            logged "$r/logs/rotations.log" fp "$code/prepare.py" --config "$config" \
                --reference "$inputs/151675.h5ad" --output-dir "$r/rotations"
        fi
        logged "$r/logs/spateo.log" "$FEAST_PY" "$code/run.py" --config "$config" \
            --reference "$inputs/151675.h5ad" --rotation-dir "$r/rotations" --methods spateo \
            --spateo-python "$ATLAS_PY" --output-dir "$r/methods" --resume
        if [[ ! -s "$r/spateo_scores/alignment_metrics.csv" ]]; then
            logged "$r/logs/spateo_score.log" "$FEAST_PY" "$code/score.py" --config "$config" \
                --reference "$inputs/151675.h5ad" --rotation-dir "$r/rotations" --methods-dir "$r/methods" \
                --methods spateo --output-dir "$r/spateo_scores"
        fi
        logged "$r/logs/paste2.log" "$FEAST_PY" "$code/run_paste2_grid.py" \
            --config "$inputs/paste2_config.yaml" --rotation-config "$config" --reference "$inputs/151675.h5ad" \
            --rotation-dir "$r/rotations" --python "$LAB/envs/paste2-py311/bin/python" --output-dir "$r/paste2" \
            --jobs 4 --resume
        logged "$r/logs/score_and_render.log" score_alignment
        ;;
    deconvolution)
        r="$deconvolution"
        code="$CODE/03_deconvolution"
        inputs="$ZENODO/inputs/03_deconvolution"
        config="$inputs/config.yaml"
        if [[ ! -d "$r/rctd_lookup" ]]; then
            cp -a -- "$inputs/rctd_lookup" "$r/rctd_lookup"
        fi
        logged "$r/logs/deconvolution.log" fp "$code/run.py" --config "$config" --input-dir "$inputs" \
            --output-dir "$r/cell_class" --resume --methods rctd cell2location --jobs 1 \
            --rctd-python "$FEAST_PY" --rscript "$LAB/envs/rctd_bioc/bin/Rscript" \
            --cell2location-python "$LAB/envs/cell2loc_env/bin/python"
        logged "$r/logs/score_and_render.log" score_deconvolution
        ;;
    assemble)
        preview="$cluster/figure3_preview"
        mkdir -p -- "$preview"
        for letter in a b c d e; do
            case "$letter" in
                a|b) r="$cluster" ;;
                c|d) r="$deconvolution" ;;
                e) r="$alignment" ;;
            esac
            wait_for "$r/preview/$letter.pdf" "$r/logs/score_and_render.log"
            cp -- "$r/preview/$letter.pdf" "$preview/$letter.pdf"
        done
        plate="$preview/Figure3_clust_decon.pdf"
        logged "$preview/render.log" "$FEAST_PY" "$FIGURES/Figure_03/assemble.py" --panels "$preview" --output "$plate"
        pdftoppm -scale-to-x 840 -scale-to-y -1 -png -singlefile "$plate" "$preview/Figure3_clust_decon_420bp"
        pdfinfo -box "$plate" >> "$preview/render.log"
        ;;
    *)
        printf 'Usage: %s {clustering|alignment|deconvolution|assemble}\n' "$0" >&2
        exit 2
        ;;
esac
