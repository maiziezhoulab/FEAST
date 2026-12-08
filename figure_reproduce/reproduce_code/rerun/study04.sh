#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"

study=04_batch_effect_removal
scripts="$CODE/$study"
real_scripts="$scripts/real_slice_robustness"
results="$ZENODO/results/${study}"
previous="$ARCHIVED_RESULTS/$study"
same="$results/same_slice"
real="$results/real_slices"
logs="$results/logs"
cfg_a="$scripts/config.yaml"
cfg_b="$real_scripts/config.yaml"

if [[ ! -s "$same/simulations/provenance.json" ]]; then
    logged "$logs/04a_simulate.log" fp "$scripts/run.py" --config "$cfg_a" --stage simulate --output-dir "$same"
fi
if [[ ! -s "$same/panel/provenance.json" ]]; then
    logged "$logs/04a_panel.log" fp "$scripts/run.py" --config "$cfg_a" --stage panel --output-dir "$same"
fi
if [[ ! -s "$results/comparison/simulation_moments.csv" || ! -s "$results/comparison/fixed_panel_zero_library_spots.csv" ]]; then
    logged "$logs/04a_audit.log" fp "$scripts/audit_simulations.py" --config "$cfg_a" --run-dir "$same" \
        --previous "$previous/same_slice"
fi

(
    if [[ ! -s "$real/prepare_provenance.json" ]]; then
        logged "$logs/04b_prepare.log" fp "$real_scripts/run.py" --config "$cfg_b" --stage prepare --output-dir "$real"
    fi
    if [[ ! -s "$real/prepared_validation.json" ]]; then
        logged "$logs/04b_prepared_validation.log" fp "$real_scripts/validate.py" \
            --config "$cfg_b" --run-dir "$real" --stage prepared
    fi
) &
prepare_pid=$!

if [[ ! -s "$same/validation/summary.json" ]]; then
    if ! logged "$logs/04a_methods.log" fp "$scripts/run.py" --config "$cfg_a" --stage methods --output-dir "$same"; then
        if [[ ! -s "$same/method_run_manifest.csv" ]]; then
            printf 'Method startup failed. See %s/04a_methods.log\n' "$logs" >&2
            exit 1
        fi
        # The retry script checks the recorded CUDA non-finiteness and finite plateau.
        failures=$("$FEAST_PY" - "$same/method_run_manifest.csv" <<'PY'
import sys
import pandas as pd

m = pd.read_csv(sys.argv[1])
failed = m.loc[m.status.eq('failed')]
if failed.empty or not (failed.method.eq('STAMP') & failed.alpha.eq(1.5)).all():
    raise SystemExit('Study 04A has a failure outside the registered STAMP retry cases')
for row in failed.itertuples(index=False):
    print(row.mode, row.output_dir)
PY
        )
        while read -r mode failure; do
            logged "$logs/04a_retry_stamp_$mode.log" fp "$scripts/retry_stamp.py" --config "$cfg_a" \
                --run-dir "$same" --mode "$mode" --failure-dir "$same/$failure"
        done <<< "$failures"
        logged "$logs/04a_methods.log" fp "$scripts/run.py" --config "$cfg_a" --stage methods --output-dir "$same"
    fi
    if [[ ! -s "$same/metrics/provenance.json" ]]; then
        logged "$logs/04a_score.log" fp "$scripts/score.py" --config "$cfg_a" --run-dir "$same"
    fi
    logged "$logs/04a_validate.log" fp "$scripts/validate.py" --config "$cfg_a" --run-dir "$same"
fi

if [[ ! -s "$results/s3_preview/Fig_S3.pdf" ]]; then
    for section in ladder context; do
        logged "$logs/plot_$section.log" fp "$scripts/prepare_figure_data.py" --same-slice "$same" \
            --real-slices "$real" --output-dir "$results/plot_data" --section "$section"
    done
    logged "$logs/prepare_S3.log" fp "$scripts/prepare_s3.py" --zenodo "$ZENODO" --results "$results" \
        --previous-results "$previous"
    render_supplement Figure_S3 Fig_S3 425 "$results/s3_preview" "$ZENODO" a b c
fi

wait "$prepare_pid"
logged "$logs/04b_methods.log" fp "$real_scripts/run.py" --config "$cfg_b" --stage methods --output-dir "$real"
logged "$logs/04b_score.log" fp "$real_scripts/score.py" --config "$cfg_b" --run-dir "$real"
logged "$logs/04b_validate.log" fp "$real_scripts/validate.py" --config "$cfg_b" --run-dir "$real" --stage complete
for section in design real_slices; do
    logged "$logs/plot_$section.log" fp "$scripts/prepare_figure_data.py" --same-slice "$same" \
        --real-slices "$real" --output-dir "$results/plot_data" --section "$section"
done
logged "$logs/compare.log" fp "$scripts/compare.py" --run "$results" \
    --previous-same "$previous/same_slice/metrics" --previous-real "$previous/real_slices/metrics" \
    --previous-transfer "$previous/plot_data/same_slice/same_slice_layer_transfer_spatial_scores.csv"
preview="$results/figure04_preview"
for letter in a b c d e; do
    logged "$logs/render.log" "$FEAST_PY" "$FIGURES/Figure_04/$letter.py" --results "$results" --output "$preview/$letter.pdf"
done
logged "$logs/render.log" "$FEAST_PY" "$FIGURES/Figure_04/assemble.py" --panels "$preview" \
    --output "$preview/Figure4_batch_removal.pdf"
pdftoppm -scale-to-x 800 -scale-to-y -1 -png -singlefile \
    "$preview/Figure4_batch_removal.pdf" "$preview/Figure4_batch_removal_400bp"
pdfinfo -box "$preview/Figure4_batch_removal.pdf" >> "$logs/render.log"
