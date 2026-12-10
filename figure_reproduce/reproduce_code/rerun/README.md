# FEAST figure rerun

These full-study launchers document the analysis that produced the FEAST 1.1.3 results. For the saved figures, use the [compact renderer](../../reproduce_figures/README.md).

For a separate study replay, work from `figure_reproduce/` in the checkout containing these scripts and place the extracted study archive at `figure_reproduce/Zenodo/`. The launcher imports the enclosing checkout's `src/FEAST` by default. It reads the input manifests and retained comparator runs from the archive and writes to its `results/<study>/` directories. The Study 00–03 YAML files beside the analysis scripts are copies of the configurations under `Zenodo/inputs/<study>/`. The launchers use the archive copies so that their relative input and result paths resolve.

The full studies use the lab's separate Python, R, CUDA and ComFlow environments. The shared launcher accepts `LAB`, `FEAST_PY`, `ATLAS_PY` and `FEAST_FONT_DIR`. Study 04 also defines worker paths in its two YAML configs, and the Study 07 output launcher accepts `CCC_PYTHON`.

Run each figure group in order. Check the study logs, validation outputs and candidate previews before starting the next group.

| Figures | Commands | Candidate outputs under `Zenodo/results` |
| --- | --- | --- |
| 2 and S1 | `bash reproduce_code/rerun/study00.sh` | `00_simulator_benchmark/figure02_preview` and `s1_preview` |
| 3 | `bash reproduce_code/rerun/figure03.sh clustering`, then run that same launcher with `alignment`, `deconvolution` and `assemble` in order | `01_clustering/figure3_preview` |
| S2 | `bash reproduce_code/rerun/figure_s2.sh` after the Figure 3 studies | `01_clustering/s2_preview` |
| 4 and S3 | `bash reproduce_code/rerun/study04.sh` | `04_batch_effect_removal/figure04_preview` and `s3_preview` |
| 5 policy pilots | `bash reproduce_code/rerun/study05.sh pilots` | `05_2d_conditional_transfer/pilots/comparison` |
| S4d–e | `bash reproduce_code/rerun/study05.sh sweep` | `05_2d_conditional_transfer/empirical_sweep` |
| 5c–e and S5 | `bash reproduce_code/rerun/study06.sh`, then `bash reproduce_code/rerun/study06_outputs.sh` | `06_3d_stack/figure05_preview` and `s5_preview` |
| 5a–b, S4 and the full Figure 5 | `bash reproduce_code/rerun/study05.sh primary modeled` after the empirical sweep and Study 06 previews | `05_2d_conditional_transfer/figure05_preview` and `s4_preview` |
| 6 and 7 | Use the [Study 07 commands below](#study-07-source-checkout). | `07_3d_transfer/figure06_preview` and `figure07_preview` |

Study 05 writes Figure 5a–b and S4 before assembling the full Figure 5 with the Study 06 panels.

For long 3D runs, start the generation and output steps in the same tmux session so scoring begins after validation succeeds.

```bash
tmux new-session -d -s feast-stack -c "$PWD" \
    'bash reproduce_code/rerun/study06.sh && bash reproduce_code/rerun/study06_outputs.sh'
tmux attach -t feast-stack
```

The launchers write logs beside the study outputs. On interruption, inspect the logs and completed manifests before resuming.

## Study 07 source checkout

The reviewed atlases record FEAST revision `47425bc` (tag `v1.1.3`). For a fresh atlas run from a later bundle commit, create a worktree for that tag once. From `figure_reproduce/`, run

```bash
git -C .. worktree add --detach ../FEAST-v1.1.3 v1.1.3
(
    export FEAST_SOURCE="$(cd ../../FEAST-v1.1.3 && pwd -P)"
    bash reproduce_code/rerun/study07.sh && bash reproduce_code/rerun/study07_outputs.sh
)
```

If you already have the tagged source, set `FEAST_SOURCE` to its absolute path. The analysis scripts and archive paths come from the bundle checkout. The launcher imports FEAST from the tagged worktree and Study 07 records that revision in the generated atlases. Rendering Figures 6 and 7 from saved plot data requires only the bundle checkout.
