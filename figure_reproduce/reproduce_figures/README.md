# Reproduce the manuscript figures

The bundle contains the reviewed FEAST 1.1.3 results for Figures 2–7 and S1–S5. The PDF renderer reads the compact inputs included in this checkout. From the FEAST repository root, use Python 3.11 and run

```bash
python -m pip install -r figure_reproduce/reproduce_figures/requirements.txt
bash figure_reproduce/reproduce_figures/render_pdfs.sh
```

The command writes 46 panel PDFs and 11 assembled plates under `figure_reproduce/reproduce_figures/Outputs/Figure_*/` and copies the supplied Figure 1 schematic. For manuscript typography, install Arial or set `FEAST_FONT_DIR` to its font directory. To build a subset, pass the figure identifiers.

```bash
bash figure_reproduce/reproduce_figures/render_pdfs.sh 03 04 05
```

## Sources for each figure

| Figures | Reviewed plotting inputs |
| --- | --- |
| 2, S1 | Twelve fresh FEAST 1.1.3 sections and 48 retained simulator results. Figure 2b uses the 42 map tiles and color limits from the reviewed Study 00 panel. S1 includes the gene clouds for DLPFC 151670 and MERFISH 120. |
| 3, S2 | Clustering scores and spot partitions, deconvolution scores and section 100 compositions, and alignment errors. Figure 3b computes all 15 printed ARIs from 3,431 barcodes in section 151676. S2 includes the mean and variance extension. |
| 4, S3 | Study 04 same-slice and real-section integration results. Figure 4e uses diagonal-affine predictions for 3,611 paired spots. S3b–c use the corresponding shift-only and diagonal-affine confusion counts. |
| 5a–b, S4 | The 13 primary Study 05 tasks used FEAST 1.1.3 with modeled zero targets. S4d–e use the retained FEAST 1.0.6 empirical sweep of eight transfer directions at five settings. |
| 5c–e, S5 | Section 083 uses the 1.1.3 empirical replay from brackets 082 and 084. The stack benchmark includes 336 generated targets and retained SpatialZ results. S5 uses matched marker sections and saved cluster assignments. |
| 6, 7 | Geometry and marker projections from the two 1.1.3 atlases. ComFlow was fitted on both generated atlases. The E14 and E18 measured runs were retained. Figure 6b uses three gene-specific scales shared across ages, and 7b uses eight native route images. |

The [compact input map](plot_data/README.md) describes the tables, artwork and source identities. For a full study replay, the [analysis launchers](../reproduce_code/rerun/README.md) also require the study archive and method environments. Values and version attribution come from the individual studies. The archive-wide environment snapshot describes an older FEAST 1.0.6 run.

For supplementary PNG and SVG exports, invoke the individual panel scripts with `--zenodo figure_reproduce/reproduce_figures/plot_data` from the FEAST root, then run their assembler without `--pdf-only`. PNG export requires Poppler’s `pdftoppm`.

## Verification of the saved 1.1.3 results

The local output copies of all 46 panels and 11 plates matched the reviewed PDFs byte-for-byte, including the corrected 2a and 4b labels and the repaired 5c inset. Figure 1 matched the supplied schematic. The 15 ARIs from the compact 3b partitions agreed with the printed labels. All eight S3 macro-F1s agreed with the saved confusion counts. In raw, GraphST, STAMP and scVI order, the diagonal-affine values printed in both 4e and S3c were 0.624, 0.617, 0.639 and 0.673.

This update reused the completed studies and artwork. An end-to-end render of the updated checkout remains unverified.
