# Study 01. Clustering agreement under expression alteration

Figure 3a–b and S2a–b use the 1.1.3 primary and extended runs on sections 151508, 151670 and 151676. The [primary](config.yaml) and [extension](expanded_config.yaml) configurations record the registered conditions. The full-study command is `bash reproduce_code/rerun/figure03.sh clustering` from `figure_reproduce/`. For the saved results, use the [compact plotting bundle](../../reproduce_figures/README.md).

<details>
<summary>Historical FEAST 1.1.1 workspace and commands</summary>

The [registered inputs](../../Zenodo/inputs/01_clustering/) are measured sections 151508, 151670, and 151676. This earlier run used the local **FEAST-py 1.1.1** build. The deposited FEAST 1.0.6 run generated 27 conditions per section at seed 2026, with exact global hybrid assignment, reference ranks, and distributional alteration. One ordered 3,000-gene Seurat-v3 panel from each measured section supplies all its simulated and measured clustering inputs. Normalize panel counts to 10,000 and apply log1p once.

Use the [environment setup](../../Zenodo/README.md#local-execution) from the project root. The Study 01 GraphST worker fits at seed 2026. Its installed clustering routine uses PCA seed 42 and mclust seed 2020. STAGATE reads the recorded CUDA library paths. Each fit runs in its own process. Those paths are also present in the fresh STAGATE metadata.

The commands below reproduce the 1.1.1 run. Use fresh stage directories for a separate replay.

```bash
S=01_clustering
C="reproduce_code/$S"
I="Zenodo/inputs/$S"
CONFIG="$I/config_feast_v1_1_1.yaml"
R="Zenodo/results/${S}_feast_v1_1_1"
STAGATE_CUDA_LIBS=$("$FEAST_PY" -c 'from pathlib import Path; import sys; print(":".join(str(Path(sys.argv[1]) / p) for p in Path(sys.argv[2]).read_text().splitlines()))' "$LAB" Zenodo/environments/stagate_cuda_paths.txt)

"$FEAST_PY" "$C/run_simulations.py" --config "$CONFIG" --input-dir "$I" --output-dir "$R/run" --jobs 12
"$FEAST_PY" "$C/build_fixed_panels.py" --config "$CONFIG" --raw-dir "$I" --simulation-dir "$R/run" --output-dir "$R/fixed_panels"
for method in GraphST STAGATE_mclust Leiden_unsupervised; do
    worker_env=()
    case "$method" in
        GraphST) worker="$GRAPHST_PY"; jobs=3 ;;
        STAGATE_mclust)
            worker="$STAGATE_PY"
            jobs=2
            worker_env=(env "LD_LIBRARY_PATH=$STAGATE_CUDA_LIBS" TF_FORCE_GPU_ALLOW_GROWTH=true TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1)
            ;;
        Leiden_unsupervised) worker="$FEAST_PY"; jobs=4 ;;
    esac
    "${worker_env[@]}" "$FEAST_PY" "$C/run_methods.py" --config "$CONFIG" --manifest "$R/fixed_panels/fixed_panel_manifest.csv" --panel-dir "$R/fixed_panels" --method "$method" --python "$worker" --jobs "$jobs" --output-dir "$R/methods"
done
"$FEAST_PY" "$C/score.py" --panel-dir "$R/fixed_panels" --method-dir "$R/methods" --output-dir "$R/metrics"
"$FEAST_PY" "$C/validate.py" --config "$CONFIG" --raw-dir "$I" --simulation-dir "$R/run" --panel-dir "$R/fixed_panels" --method-dir "$R/methods" --report-dir "$R/metrics"

for letter in a b; do "$FEAST_PY" "reproduce_figures/Scripts/Figure_03/$letter.py" --feast-version 1.1.1 --output "$R/preview/$letter.pdf"; done
"$FEAST_PY" "$C/intervention_profile.py" --run-dir "$R" --previous "Zenodo/results/$S/run/intervention_profile_data.csv"
"$FEAST_PY" "$C/compare.py" --run "$R" --previous "Zenodo/results/$S/metrics/fixed_panel_benchmark_metrics.csv"
```

The jobs option controls concurrent independent simulations. The original simulation seed and internal FEAST options apply to each job. Use `--resume` on the simulation and method dispatchers to reuse successful jobs in their existing output roots. Commands for the mean and variance extension are in [the Figure S2 plan](../../Aduit_record/plan_for_each_figure/Figure_S2.md#extension-and-class-summary-commands).

The S2 extension uses `expanded_config_feast_v1_1_1.yaml` and its recorded `base_artifacts`. For a separate replay, point those three result paths at the corresponding primary run. The 1.1.1 run dispatched its 12 independent extension simulations with `simulate --jobs 6` and used one worker per method for the extension fits. [Extension workflow](../../Aduit_record/plan_for_each_figure/Figure_S2.md#extension-and-class-summary-commands)

</details>
