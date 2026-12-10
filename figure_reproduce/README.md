# Manuscript reproduction

## Rendered figures

Download a complete figure from the table. The figure folders also contain the individual panels and available PNG and SVG exports. [All rendered files](reproduce_figures/Outputs/)

| Figure | Main figure (PDF) | Figure | Supplementary figure (PDF) |
| --- | --- | --- | --- |
| 1 | [FEAST pipeline](reproduce_figures/Outputs/Figure_01/Figure1_pipeline.pdf) | S1 | [Dataset-specific fidelity](reproduce_figures/Outputs/Figure_S1/Fig_S1.pdf) |
| 2 | [Simulation fidelity](reproduce_figures/Outputs/Figure_02/Figure2_simulator_bench.pdf) | S2 | [Expression control, deconvolution and alignment](reproduce_figures/Outputs/Figure_S2/Fig_S2.pdf) |
| 3 | [Clustering, deconvolution and alignment](reproduce_figures/Outputs/Figure_03/Figure3_clust_decon.pdf) | S3 | [Integration sensitivity and layer transfer](reproduce_figures/Outputs/Figure_S3/Fig_S3.pdf) |
| 4 | [Batch-effect removal](reproduce_figures/Outputs/Figure_04/Figure4_batch_removal.pdf) | S4 | [2D agreement and target coverage](reproduce_figures/Outputs/Figure_S4/Fig_S4.pdf) |
| 5 | [Reference-guided generation](reproduce_figures/Outputs/Figure_05/Figure5_3D_merfish.pdf) | S5 | [Matched sections and clusters](reproduce_figures/Outputs/Figure_S5/Fig_S5.pdf) |
| 6 | [Atlas-conditioned generation](reproduce_figures/Outputs/Figure_06/Figure6_3D_denovo.pdf) | | |
| 7 | [Developmental communication](reproduce_figures/Outputs/Figure_07/Figure7_3D_CCC.pdf) | | |

## Reproduce the figures

The primary manuscript runs used FEAST-py 1.1.3. Panels S4d–e use 40 empirical-rank simulations generated and scored with 1.1.3 across eight transfer directions and five assignment-randomness settings. [Study 05 methods](reproduce_code/05_2d_conditional_transfer/README.md) · [S4d–e plotting data](reproduce_figures/plot_data/results/05_2d_conditional_transfer/figure_s4/ar_data.csv)

| Task | Entry point |
| --- | --- |
| Render Figures 1–7 and S1–S5 from the bundled data | [Plotting commands](reproduce_figures/README.md) |
| Rerun Studies 00–07 using the Zenodo archive | [Study commands](reproduce_code/rerun/README.md) |

The reviewed PDFs are in the archive's `figures/` directory. For a full study replay, extract the archive to `figure_reproduce/Zenodo/`. If `FEAST/` and `Zenodo/` already sit side by side, run this once from the FEAST repository root.

```bash
ln -s ../../Zenodo figure_reproduce/Zenodo
```
