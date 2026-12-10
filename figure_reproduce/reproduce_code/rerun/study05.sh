#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=05_2d_conditional_transfer
scripts="$CODE/$study"
inputs="$ZENODO/inputs/$study"
results="$ZENODO/results/$study"
archived="$ARCHIVED_RESULTS/$study"
prior_parametric="$ARCHIVED_RESULTS/${study}_parametric_v1_1_0"

case ${1:-} in
    sweep)
        logged "$results/logs/empirical_sweep.log" fp "$scripts/run_study.py" --feast-source "$FEAST" \
            --source-revision "$FEAST_SOURCE_REVISION" --zenodo "$ZENODO" --config "$scripts/config_s4_empirical.yaml" \
            --output-root "$results/empirical_sweep" --workers "${S4_WORKERS:-1}" --skip-resampling
        ;;
    pilots)
        for policy in modeled observed; do
            config="$scripts/config_$policy.yaml"
            pilot="$results/pilots/$policy"
            logs="$pilot/logs"
            data=(--config "$config" --manifest "$inputs/input_files.csv" --input-dir "$inputs")
            if [[ ! -s "$pilot/preflight.json" ]]; then
                logged "$logs/preflight.log" fp "$scripts/preflight.py" "${data[@]}" --report "$pilot/preflight.json"
            fi
            for example in 'merfish Zhuang-ABCA-1.007' 'dlpfc 151670'; do
                read -r dataset slice_id <<< "$example"
                job=(--mode mask_half --dataset "$dataset" --slice "$slice_id" --output-dir "$pilot/final")
                path="$pilot/final/mask_half/$dataset/${slice_id}_low_x_to_high_x/ar_0_3"
                if [[ ! -d "$path" ]]; then
                    logged "$logs/$dataset.log" fp "$scripts/run.py" "${data[@]}" "${job[@]}"
                fi
                logged "$logs/${dataset}_validation.log" fp "$scripts/validate.py" "${data[@]}" "${job[@]}"
                logged "$logs/${dataset}_replay.log" fp "$scripts/verify_withheld.py" --zenodo "$ZENODO" \
                    --config "$config" --results "$pilot" --dataset "$dataset" --slice "$slice_id" --workers 1
            done
        done
        logged "$results/pilots/compare.log" fp "$scripts/compare_zero_pilots.py" --zenodo "$ZENODO" \
            --prior-parametric-results "$prior_parametric"
        ;;
    primary)
        case ${2:-} in
            modeled|observed) policy="$2" ;;
            *) printf 'Usage: bash %s primary {modeled|observed}\n' "$0" >&2; exit 2 ;;
        esac
        config="$scripts/config_$policy.yaml"
        logged "$results/logs/production.log" fp "$scripts/run_study.py" --feast-source "$FEAST" \
            --source-revision "$FEAST_SOURCE_REVISION" --zenodo "$ZENODO" --config "$config" \
            --output-root "$results" --workers 1
        logged "$results/logs/withheld_replays.log" fp "$scripts/verify_withheld.py" --zenodo "$ZENODO" \
            --config "$config" --results "$results" --workers 1
        logged "$results/logs/prepare_figure.log" fp "$scripts/prepare_figure.py" --zenodo "$ZENODO" \
            --config "$config" --results "$results" --empirical-results "$archived" \
            --prior-parametric-results "$prior_parametric"
        logged "$results/logs/prepare_s4.log" fp "$scripts/prepare_s4.py" --zenodo "$ZENODO" \
            --config "$config" --results "$results" --empirical-results "$archived"
        preview="$results/figure05_preview"
        stack="$ZENODO/results/06_3d_stack"
        for letter in a b; do
            logged "$results/logs/render_figure05.log" "$ATLAS_PY" "$FIGURES/Figure_05/$letter.py" \
                --zenodo "$ZENODO" --output "$preview/$letter.pdf"
        done
        render_supplement Figure_S4 Fig_S4 425 "$results/s4_preview" "$ZENODO" a b c d e
        for letter in c d e; do
            wait_for "$stack/figure05_preview/$letter.pdf" "$stack/logs/render_figure05.log"
            cp -- "$stack/figure05_preview/$letter.pdf" "$preview/$letter.pdf"
        done
        logged "$results/logs/render_figure05.log" "$ATLAS_PY" "$FIGURES/Figure_05/assemble.py" \
            --panel-dir "$preview" --output "$preview/Figure5_3D_merfish.pdf"
        pdftoppm -scale-to-x 840 -scale-to-y -1 -png -singlefile \
            "$preview/Figure5_3D_merfish.pdf" "$preview/Figure5_3D_merfish_420bp"
        ;;
    *) printf 'Usage: bash %s {sweep|pilots|primary {modeled|observed}}\n' "$0" >&2; exit 2 ;;
esac
