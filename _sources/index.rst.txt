FEAST | Spatial Transcriptomics Simulator
=========================================

**FEAST** (Feature-space-based modeling of Spatial Transcriptomics) generates
high-fidelity synthetic spatial transcriptomics data by modeling gene expression
through a parameter cloud capturing mean, variance, and sparsity.

This guide covers FEAST-py |release| on Python 3.11. See :doc:`installation`
for the PyPI command and :doc:`tutorials` for six worked examples.

Key capabilities:

- **Single-slice simulation** — reproduce realistic ST data from a reference
- **Controllable alterations** — systematically modify expression statistics for benchmarking
- **Alignment benchmarks** — paired datasets with controlled geometric transformations
- **Deconvolution ground truth** — multi-resolution data with known cell-type compositions
- **De novo generation** — build virtual slices from blueprints, motifs, and parameter clouds

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   tutorials
   api

Repository scope
----------------

The FEAST repository contains the installable Python tool, documentation,
tutorial notebooks, and article reproduction scripts under ``figure_reproduce/``.

Download Figures 1–7 and S1–S5 from the
`manuscript figure index <https://github.com/maiziezhoulab/FEAST/tree/main/figure_reproduce>`_.
To render the PDFs with the bundled inputs, run
``bash figure_reproduce/reproduce_figures/render_pdfs.sh`` from the repository root.
Repeating the underlying analyses also requires the study archive.
