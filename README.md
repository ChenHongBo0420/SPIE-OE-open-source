# Waveshaper-free weight programming for IM/DD photonic convolution

Code and reproducibility materials for:

**Waveshaper-free weight programming for IM/DD photonic convolution using a nonflat multiwavelength spectral library**  
Hongbo Chen, *Optical Engineering* 65(06), 068105, 2026.  
DOI: [10.1117/1.OE.65.6.068105](https://doi.org/10.1117/1.OE.65.6.068105)

![Example optical spectrum](docs/assets/spectrum_example.jpg)

## Repository Contents

```text
.
├── data/                 # Spectral-library CSV files used by the scripts
├── docs/assets/          # Lightweight visual assets for documentation
├── models/               # Small Keras checkpoints used for reproduction
├── results/              # Saved search traces and generated figure files
├── scripts/              # Training, search, mapping, and figure-generation scripts
├── simulations/          # OptiSystem/photonic simulation project files
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

The cleaned repository intentionally excludes raw MNIST cache files, presentation files, draft PDFs, IDE metadata, duplicate figure folders, and unrelated legacy files from the original working directory.

## Installation

Python 3.9+ is recommended.

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS, activate with:

```bash
source .venv/bin/activate
```

## Quick Start

Train the non-negative LeNet-5 baseline:

```bash
python scripts/train_nonnegative_lenet.py --output models/mnist.h5
```

Run the paper-style figure workflow:

```bash
python scripts/make_figures.py
```

If TensorFlow is not available and you only want to regenerate shape-score plots:

```bash
python scripts/make_figures.py --proxy-only
```

Run the search baselines:

```bash
python scripts/brute_force_search.py
python scripts/hill_climbing.py
python scripts/bayesian_optimization.py
```

Train the pump-to-spectrum mapping model:

```bash
python scripts/train_power_mapping.py
```

## Data Files

- `data/weight.csv`: measured or simulated multiwavelength spectral-library weights.
- `data/output.csv`: pump-setting and spectral-output table used by mapping and figure scripts.
- `data/topM_summary.csv`: compact summary table from earlier candidate screening.

MNIST is loaded through `tensorflow.keras.datasets.mnist`; the raw MNIST cache is not tracked in this repository.

## Models

- `models/mnist.h5`: non-negative LeNet-5 checkpoint used by the search and figure scripts.
- `models/mnist_lenet.h5`: additional LeNet checkpoint preserved from the original experiment folder.

Generated model outputs such as `models/pump_to_spectrum.pt` are ignored by default and can be regenerated with `scripts/train_power_mapping.py`.

## Reproducibility Notes

The original folder contained several historical scripts and figure variants. This cleaned release keeps the reproducibility path compact:

1. Train or reuse the non-negative MNIST checkpoint.
2. Search for photonic spectral-library candidates using brute force, hill climbing, or Bayesian optimization.
3. Generate publication-style figures from `weight.csv`, `output.csv`, and the selected checkpoint.

`scripts/make_figures.py` reports raw computed accuracies and shape scores without hidden offsets in the plotted values.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@article{chen2026waveshaper,
  title   = {Waveshaper-free weight programming for IM/DD photonic convolution using a nonflat multiwavelength spectral library},
  author  = {Chen, Hongbo},
  journal = {Optical Engineering},
  volume  = {65},
  number  = {06},
  pages   = {068105},
  year    = {2026},
  doi     = {10.1117/1.OE.65.6.068105}
}
```

## License

This code is released under the MIT License. See `LICENSE` for details.
