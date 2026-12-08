# Study 00 and journal Figure 2

Figures 2 and S1 use the 12 FEAST 1.1.3 simulations and 48 retained external results. The reviewed settings are in [config.yaml](config.yaml). The full-study command is `bash reproduce_code/rerun/study00.sh` from `figure_reproduce/`. For the saved results, use the [compact plotting bundle](../../reproduce_figures/README.md).

<details>
<summary>Historical FEAST 1.1.2 workspace and commands</summary>

Run these commands from `Final_reproduce`. The Study 00 matrices and scores in this historical run used **FEAST-py 1.1.2**. The 1.1.1 rerun and the 1.0.6 deposit provide the paired comparisons. [Environment setup](../../Zenodo/README.md#local-execution) · [Active run](../../Zenodo/results/00_simulator_benchmark_feast_v1_1_2/) · [1.1.1 run](../../Zenodo/results/00_simulator_benchmark_feast_v1_1_1/) · [1.0.6 deposit](../../Zenodo/results/00_simulator_benchmark/) · [Tagged 1.1.2 source](../../Zenodo/FEAST-1.1.2-source.tar.gz)

## Render from the staged results

Set `FEAST_PY` to the Python 3.11 interpreter for the recorded environment and `FEAST_FONT_DIR` to the directory containing Arial regular, bold, italic and bold italic. The assembler uses Ghostscript's PDF interpreter.

The copied plotting helpers use round-trip CSV parsing for the benchmark metrics and read backed sparse markers through SciPy's in-memory sparse matrices for AnnData 0.10.9 and SciPy 1.17.1 compatibility.

```bash
"$FEAST_PY" reproduce_figures/Scripts/Figure_02/a.py
"$FEAST_PY" reproduce_figures/Scripts/Figure_02/b.py
"$FEAST_PY" reproduce_figures/Scripts/Figure_02/assemble.py
pdfinfo reproduce_figures/Outputs/Figure_02/Figure2_simulator_bench.pdf
```

Copy the verified PDFs to the deposit directory.

```bash
mkdir -p Zenodo/figures/Figure_02
cp -- reproduce_figures/Outputs/Figure_02/{a.pdf,b.pdf,Figure2_simulator_bench.pdf} Zenodo/figures/Figure_02/
```

## Generate new FEAST simulations with 1.1.2

Use fresh output directories and the tagged 1.1.2 checkout from the environment setup. The staged manifest includes 12 measured references and 48 retained outputs for SRTsim, scCube, Splatter and Splatter Simple. The retained Slide-seq scCube matrix, identity map and historical environment record describe its 2026-seeded identity run. The archived R workers leave the historical seeds undocumented.

```bash
S=00_simulator_benchmark
C="reproduce_code/$S"
I="Zenodo/inputs/$S"
ARCH="Zenodo/results/$S/article"
PREVIOUS="Zenodo/results/${S}_feast_v1_1_1"
CONFIG="Zenodo/results/${S}_feast_v1_1_2/run_config.yaml"
R="Zenodo/results/${S}_feast_v1_1_2_replay"
export FEAST_SOURCE_REVISION=$(git -C "$FEAST_SOURCE" rev-parse HEAD)

"$FEAST_PY" "$C/validate.py" --stage inputs --data-root "$I"
PYTHONPATH="$FEAST_SOURCE/src" "$FEAST_PY" "$C/run.py" --config "$CONFIG" --reference-dir "$I/reference" \
    --output-dir "$R/run" --feast-version 1.1.2
"$FEAST_PY" "$C/validate.py" --stage simulations --simulation-dir "$R/run"
"$FEAST_PY" "$C/score.py" --config "$CONFIG" --data-root "$I" \
    --simulation-dir "$R/run" --output-dir "$R/feast_metrics" --feast-only
"$FEAST_PY" "$C/assemble_fidelity_metrics.py" --config "$CONFIG" \
    --retained-dir "$ARCH/external_only" --feast-dir "$R/feast_metrics" \
    --output-dir "$R/metrics"
"$FEAST_PY" "$C/validate.py" --stage metrics --metrics-dir "$R/metrics"
```

Render the replay in its own directory before comparing it with the retained article sources.

```bash
SCRIPTS=reproduce_figures/Scripts/Figure_02
"$FEAST_PY" "$SCRIPTS/a.py" --metrics-csv "$R/metrics/simulator_quality_metrics.csv" --results-dir "$R/figure2" --output-dir "$R/preview"
"$FEAST_PY" "$SCRIPTS/b.py" --feast-dir "$R/run/simulations" --archived-dir "$ARCH/figure2" --results-dir "$R/figure2" --output-dir "$R/preview"
"$FEAST_PY" "$SCRIPTS/assemble.py" --panel-dir "$R/preview" --output "$R/preview/Figure2_simulator_bench.pdf"
"$FEAST_PY" "$C/compare_fidelity.py" --results-dir "$R" --article-dir "$ARCH" --output-dir "$R/comparison/versus_1.0.6"
"$FEAST_PY" "$C/compare_fidelity.py" --results-dir "$R" --article-dir "$PREVIOUS" --output-dir "$R/comparison/versus_1.1.1"
"$FEAST_PY" "$C/compare_count_moments.py" --reference-dir "$I/reference" --previous-dir "$PREVIOUS/run/simulations" \
    --simulation-dir "$R/run/simulations" --output-dir "$R/comparison"
"$FEAST_PY" "$C/prepare_s1.py" --results "$R"
```

The shared 60-row score table and 18,000-row Moran table are in [metrics](../../Zenodo/results/00_simulator_benchmark_feast_v1_1_2/metrics/). Figure S1 uses the same FEAST simulations and corrected comparator data. Its retained cloud and caption sources are in [article/s1](../../Zenodo/results/00_simulator_benchmark/article/s1/).

</details>
