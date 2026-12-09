# Render the manuscript PDFs

The reviewed FEAST-py 1.1.3 manuscript figures are available as complete figures and individual panels. [Download Figures 1–7 and S1–S5](../README.md#rendered-figures)

From the FEAST repository root, use Python 3.11. Install Arial or set `FEAST_FONT_DIR` to its directory for manuscript typography.

```bash
python -m pip install -r figure_reproduce/reproduce_figures/requirements.txt
bash figure_reproduce/reproduce_figures/render_pdfs.sh
```

The command copies Figure 1 and builds 46 panels and 11 plates under `figure_reproduce/reproduce_figures/Outputs/`. To render a subset, append figure IDs such as `03 04 S3`. [Bundled plotting inputs](plot_data/README.md)

The full command was verified at commit `89079dc`. The paired Zenodo archive contains the reviewed PDFs and supplementary PNG/SVG exports. [Archive layout](../README.md) · [Full study commands](../reproduce_code/rerun/README.md)
