# Bayesian Adversarial Privacy

Code and figures accompanying the paper **"Bayesian Adversarial Privacy"** (Bell, Johnston, Luciano and Robert).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/bap_framework_dark.png">
    <img src="figures/bap_framework_white.png" alt="BAP Framework" width="800"/>
  </picture>
</p>

## Contents

| Path | Role |
|---|---|
| `notebooks/example1_cointoss.ipynb` | Example 1 (coin toss): full, null and randomised-response releases, linear-programming optimum, risk–utility map, Table 1. Exact arithmetic and PuLP. |
| `notebooks/example2_gaussian.ipynb` | Example 2 (Gaussian hypothesis testing, JAX): Cases 1–6 (full, null, noisy full, noisy mean, noisy median, one-bit) against the mean, maximum and multiple-Eve adversaries; tables, figures and risk–utility maps. |
| `notebooks/pickle/final_results_EXTREME.pkl` | Saved integrated risks of Example 2 at the resolution used in the paper. |
| `figures/paper/` | The nine figures of the main text. |
| `figures/supplementary/` | The seven figures of the Supplementary Material. |
| `tables/` | The four LaTeX tables (coin toss; Gaussian mean, maximum and multiple-Eve adversaries). |

## Reproducing the results

Launch Jupyter from the repository root and run the two notebooks:

```bash
jupyter notebook notebooks/
```

1. **`example1_cointoss.ipynb`** runs in a few seconds and writes `figures/paper/plot_rumap_cointoss.pdf` and `tables/cointoss_table.tex`.
2. **`example2_gaussian.ipynb`** has two modes, selected by which cells you execute in the *Computation* section.
   - *Reuse the saved results*: skip the "Rerun computation" and "Save pickle" cells and run "Load pickle". The tables and figures are then produced in under a minute from `notebooks/pickle/final_results_EXTREME.pkl`.
   - *Recompute*: run "Rerun computation" with the `RESOLUTION` switch set at the top of that cell: `FAST` (about a minute, to see the behaviour), `NORMAL` (200-point grids, intermediate Monte Carlo sizes), or `EXTREME` (500-point grids and the Monte Carlo sizes used for the figures of the paper; about 70 minutes on a laptop). The run overwrites the pickle of that resolution.
   - The last section draws the three risk–utility maps from the results in memory.

Output file names carry the resolution as a suffix (`..._extreme.pdf`); the manuscript uses the `extreme` versions. Figures are saved to `figures/` and tables to `tables/`.

## Installation

Tested with **Python 3.10.13**.

```bash
pyenv local 3.10.13          # optional, enforces the Python version in this directory
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

A Conda environment works equally well:

```bash
conda create -n bap python=3.10.13
conda activate bap
pip install -r requirements.txt
```

## Citation

See `CITATION.cff`. The paper is available as [arXiv:2603.04199](https://arxiv.org/abs/2603.04199).
