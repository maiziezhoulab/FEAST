# Study 05. Two-dimensional reference-guided generation

To reproduce the primary 1.1.3 run, use `bash reproduce_code/rerun/study05.sh primary modeled` from `figure_reproduce/`. For the complete figures, run the S4 sweep and generate the Study 06 panels first. [Study commands and archive setup](../rerun/README.md)

Figure 5a–b and S4a–c use 13 primary tasks run with FEAST 1.1.3, modeled zero targets and assignment randomness 0.3. Each task fits a single reference parameter cloud and transports the spatial field on supplied target coordinates and annotations. [Primary run configuration](config_modeled.yaml)

Panels S4d–e use a separate FEAST 1.1.3 empirical-rank sweep. Each of eight transfer directions was simulated at assignment randomness 0, 0.1, 0.2, 0.3 and 0.5 with seed 2026. S4d reports the median gene-wise Pearson correlation at matched coordinates. S4e reports the correlation between measured and generated gene-wise Moran’s I. [Sweep configuration](config_s4_empirical.yaml) · [Plotting table](../../reproduce_figures/plot_data/results/05_2d_conditional_transfer/figure_s4/ar_data.csv) · [Run provenance](../../reproduce_figures/plot_data/results/05_2d_conditional_transfer/figure_s4/provenance.json)

To regenerate the sweep from the measured inputs and render S4, run these commands from `figure_reproduce/` with the archive and Python environment described in the study guide. Set `S4_WORKERS` to the number of candidates to generate, score or validate concurrently. It defaults to one.

```bash
bash reproduce_code/rerun/study05.sh sweep
python reproduce_code/05_2d_conditional_transfer/export_s4_sweep.py --zenodo Zenodo \
  --output-dir reproduce_figures/plot_data/results/05_2d_conditional_transfer/figure_s4
bash reproduce_figures/render_pdfs.sh S4
```

### Primary run in a separate output directory

Use Python 3.11 with the FEAST dependencies. From the FEAST root, set `ZENODO` to the directory of the extracted full study archive. The input manifest paths are relative to the manifest directory. Use a new result root for an independent repeat and one worker on a high-memory CPU allocation.

```bash
S=05_2d_conditional_transfer
C="figure_reproduce/reproduce_code/$S"
CFG="$C/config_modeled.yaml"
RUN="$ZENODO/results/${S}_parametric_repeat"
EMPIRICAL="$ZENODO/retained_results/$S"
PRIOR="$ZENODO/retained_results/${S}_parametric_v1_1_0"
FEAST_REV=$(git rev-parse HEAD)

python "$C/run_study.py" --feast-source "$PWD" --source-revision "$FEAST_REV" \
  --zenodo "$ZENODO" --config "$CFG" --output-root "$RUN" --workers 1
python "$C/verify_withheld.py" --zenodo "$ZENODO" --config "$CFG" --results "$RUN" --workers 1
python "$C/prepare_figure.py" --zenodo "$ZENODO" --config "$CFG" --results "$RUN" --empirical-results "$EMPIRICAL" --prior-parametric-results "$PRIOR"
python "$C/prepare_s4.py" --zenodo "$ZENODO" --config "$CFG" --results "$RUN" --empirical-results "$EMPIRICAL"
```

The original 45-job empirical workflow uses `config.yaml` and FEAST 1.0.6. The [manuscript rendering guide](../../reproduce_figures/README.md) describes the compact plotting inputs and panel exports.
