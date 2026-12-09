# FEAST | controllable statistical generative modeling of spatial transcriptomics data
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

**FEAST** simulates spatial transcriptomics counts by modeling each gene's mean, variance and sparsity. Use a measured slice to generate new counts on the same tissue layout, or design a virtual slice from a spatial blueprint. The package also supports alignment, deconvolution and batch-effect benchmarks.

## Documentation

[FEAST documentation](https://maiziezhoulab.github.io/FEAST/) · [Tutorials](https://maiziezhoulab.github.io/FEAST/tutorials.html) · [API reference](https://maiziezhoulab.github.io/FEAST/api.html)

## Installation

The manuscript studies use FEAST-py 1.1.3 and Python 3.11. Install the release from PyPI in a Python 3.11 environment.

```bash
python -m pip install "FEAST-py==1.1.3"
python -c "from importlib.metadata import version; import FEAST; print(version('FEAST-py'), FEAST.__file__)"
```

To install from a checkout, run `python -m pip install .` in the repository root. For an editable Conda installation, follow the [source installation guide](https://maiziezhoulab.github.io/FEAST/installation.html).

## Generate a slice

```python
import scanpy as sc
from FEAST import Alteration, simulate

# Supply raw counts in X and XY coordinates in obsm["spatial"].
adata = sc.read_h5ad("your_spatial_data.h5ad")
simulated_adata = simulate(adata, seed=2026)

```

## Tutorials

The six notebooks cover single-slice simulation and GraphST clustering, alignment, deconvolution, scVI batch correction, 2D conditional transfer and 3D atlas transfer. The guide lists the input files and environment for each example. [Tutorial guide](https://github.com/maiziezhoulab/FEAST/blob/main/tutorial/README.md)

## Article Reproduction

Browse the rendered Figures 1–7 and S1–S5, download individual panels, or rerun the plots using the bundled inputs. The paired Zenodo archive contains the study inputs, method outputs and comparator data. [Figures and reproduction guide](https://github.com/maiziezhoulab/FEAST/tree/main/figure_reproduce)
