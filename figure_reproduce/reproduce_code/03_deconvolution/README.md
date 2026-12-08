# Study 03. Cell-class deconvolution in known mixtures

Figures 3c–d and S2c use the 1.1.3 Study 03 mixtures for sections 007, 050 and 100 and their completed RCTD and Cell2location fits. The [configuration](config.yaml) records both resolutions. The full-study command is `bash reproduce_code/rerun/figure03.sh deconvolution` from `figure_reproduce/`. For the saved results, use the [compact plotting bundle](../../reproduce_figures/README.md).

<details>
<summary>Historical FEAST 1.1.1 workspace and commands</summary>

The [staged measured sections](../../Zenodo/inputs/03_deconvolution/) are Allen Zhuang-ABCA-1 sections 007, 050, and 100. This earlier run used the local **FEAST-py 1.1.1** build. The deposited FEAST 1.0.6 run used seed 2026 and the same expression draw at both aggregation factors within each section. The 1.1.1 runner generates one cell-level H5AD per section and reuses it at both resolutions. It retains that matrix and each factor's barcode-to-hexagon assignments, aggregate counts, and true cell-number proportions.

RCTD uses spacexr 1.2.0, full mode, one core, and seed 2026. Both methods use the same-section measured reference and classes with at least 50 reference cells. Cell2location fits the positive-library spots, saves the full grid in its input order, and records reference and spatial training for 250 and 25,000 epochs. The [lookup resources](../../Zenodo/inputs/03_deconvolution/rctd_lookup/resources.csv) identify the five BiocRCTD Q matrices and installed `X_vals.rds`.

The commands below reproduce the 1.1.1 run. Use fresh stage directories for a separate replay.

```bash
S=03_deconvolution
C="reproduce_code/$S"
I="Zenodo/inputs/$S"
CONFIG="$I/config_feast_v1_1_1.yaml"
R="Zenodo/results/${S}_feast_v1_1_1/cell_class"
mkdir -p "$(dirname "$R")"
cp -a -- "$I/rctd_lookup" "$(dirname "$R")/"

"$FEAST_PY" "$C/run.py" --config "$CONFIG" --input-dir "$I" --output-dir "$R" --simulate-only
"$FEAST_PY" "$C/run.py" --config "$CONFIG" --input-dir "$I" --output-dir "$R" --resume --methods cell2location rctd --jobs 8 --rctd-python "$FEAST_PY" --rscript "$RCTD_R" --cell2location-python "$CELL2LOC_PY"
"$FEAST_PY" "$C/score.py" --config "$CONFIG" --run-dir "$R" --output-dir "$R/scores"
"$FEAST_PY" "$C/validate.py" --config "$CONFIG" --run-dir "$R" --scores-dir "$R/scores" --output "$R/validation_cell_class.csv"
"$FEAST_PY" "$C/compare.py" --run "$(dirname "$R")" --previous "Zenodo/results/$S/cell_class/scores/deconvolution_scores.csv"
"$FEAST_PY" "$C/summarize_supplementary_classes.py" --run-dir "$R" --output-dir "$(dirname "$R")/supplementary_diagnostics_S2"
for letter in c d; do "$FEAST_PY" "reproduce_figures/Scripts/Figure_03/$letter.py" --feast-version 1.1.1 --output "$(dirname "$R")/preview/$letter.pdf"; done
```

The scores use exactly the shared positive-library spots and fitted class support. Base-2 JSD and pooled RMSE include Other. Pearson averages defined correlations across fitted classes. Figure 3d uses the full grid and the recorded display threshold and ROI. The [archived cell-class rescore](../../Zenodo/results/03_deconvolution/comparison/archived_cell_class_rescore/) uses the same corrected scorer on the public run's raw prediction artifacts.

The staged 1.1.1 config resolves the RCTD cache beside the new run. The five BiocFileCache paths were checked through R against that copy. Set `rctd.cache_dir` in the replay configuration when using a different cache copy.

</details>
