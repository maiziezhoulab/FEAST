# Study 02. Fixed-plate spatial alignment

Figure 3e and S2d use Study 02’s 1.1.3 expression conditions and the completed Spateo and PASTE2 alignment fits. The study settings are in [config.yaml](config.yaml) and [paste2_config.yaml](paste2_config.yaml). The full-study command is `bash reproduce_code/rerun/figure03.sh alignment` from `figure_reproduce/`. For the saved results, use the [compact plotting bundle](../../reproduce_figures/README.md).

<details>
<summary>Historical FEAST 1.1.1 workspace and commands</summary>

The [measured input](../../Zenodo/inputs/02_alignment/) is DLPFC 151675. This earlier run used the local **FEAST-py 1.1.1** build. FEAST 1.0.6 generated the four deposited expression conditions at seed 2026. The sparsity alteration subtracts `log(2)` from the log zero odds of the sampled profiles. The seven partial overlaps use inclusive clipping to the measured bounding box. Each angle has identical ordered barcodes and geometry across expression conditions. PASTE2 receives the retained fraction as its partial transport mass.

Use the [environment setup](../../Zenodo/README.md#local-execution) from the project root. Launch PASTE2 through its virtual-environment executable. Spateo requires CUDA.

The alignment worker sets `clip_overshoot_factor=0.0`, as in Figure 2. FEAST still applies its internal count ceiling before rounding. The four deposited base simulations inherited the former extra clipping setting of 0.1 and recorded zero clipped genes.

The commands below reproduce the 1.1.1 run. Use fresh stage directories for a separate replay.

```bash
S=02_alignment
C="reproduce_code/$S"
I="Zenodo/inputs/$S"
CONFIG="$I/config_feast_v1_1_1.yaml"
R="Zenodo/results/${S}_feast_v1_1_1"
REF="$I/151675.h5ad"
"$FEAST_PY" "$C/prepare.py" --config "$CONFIG" --reference "$REF" --output-dir "$R/rotations"
"$FEAST_PY" "$C/run.py" --config "$CONFIG" --reference "$REF" --rotation-dir "$R/rotations" --methods spateo --spateo-python "$SPATEO_PY" --output-dir "$R/methods"
"$FEAST_PY" "$C/run_paste2_grid.py" --config "$I/paste2_config.yaml" --rotation-config "$CONFIG" --reference "$REF" --rotation-dir "$R/rotations" --python "$PASTE2_PY" --output-dir "$R/paste2" --jobs 6
"$FEAST_PY" "$C/score.py" --config "$CONFIG" --reference "$REF" --rotation-dir "$R/rotations" --methods-dir "$R/methods" --methods spateo --output-dir "$R/spateo_scores"
"$FEAST_PY" "$C/score_paste2.py" --config "$CONFIG" --reference "$REF" --rotation-dir "$R/rotations" --run-dir "$R/paste2" --output-dir "$R/paste2/scores"
"$FEAST_PY" "$C/validate_metrics_v3.py" --config "$CONFIG" --rotation-dir "$R/rotations" --spateo-scores "$R/spateo_scores" --paste2-scores "$R/paste2/scores" --output "$R/metrics_v3_validation.csv"
"$FEAST_PY" "$C/compare.py" --run "$R" --previous-spateo "Zenodo/results/$S/spateo_scores/alignment_metrics.csv" --previous-paste2 "Zenodo/results/$S/paste2/scores/alignment_metrics.csv"
"$FEAST_PY" reproduce_figures/Scripts/Figure_03/e.py --feast-version 1.1.1 --output "$R/preview/e.pdf"
```

The [archived rescore](../../Zenodo/results/02_alignment/comparison/archived_spateo_rescore/) covers the 28 Spateo records in the dated method manifest. The [per-column comparison](../../Zenodo/results/02_alignment/comparison/archived_spateo_rescore_differences.csv) compares the rescore with the corresponding `scores_v3/alignment_metrics.csv`, keyed by job. All 43 numeric columns matched within absolute tolerance `1e-10` and relative tolerance `1e-12`. Use `--resume` to reuse verified Spateo jobs. The PASTE2 grid starts in a fresh output directory.

</details>
