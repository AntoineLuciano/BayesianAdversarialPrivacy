# Bayesian Adversarial Privacy

Code and figures accompanying the paper **"Bayesian Adversarial Privacy"** (Bell, Johnston, Luciano and Robert).

<p align="center">
  <img src="figures/framework_dark.png" alt="BAP Framework" width="800"/>
</p>

## Contents

| Path | Role |
|---|---|
| `scripts/example1_binary.py` | Example 1 (a binary outcome, Section 4 and Supplement A): full, null and randomised-response releases under the 0–1 loss, Brier and logarithmic scores, linear-programming optimum (PuLP), risk–utility maps, Table 1 and the summary table of Supplement A. |
| `notebooks/example1_cointoss.ipynb` | Earlier version of Example 1 (coin toss with an asymmetric loss for Eve), kept for reference; not used by the current manuscript. |
| `notebooks/example2_gaussian.ipynb` | Example 2 (Gaussian hypothesis testing, JAX): Cases 1–6 (full, null, noisy full, noisy mean, noisy median, one-bit) against the mean and maximum adversaries and the multiple-Eve criterion (Case 7 of Supplement B); tables, figures and risk–utility maps. |
| `notebooks/pickle/final_results_EXTREME.pkl` | Saved integrated risks of Example 2 at the resolution used in the paper. |
| `figures/paper/` | Figures of the main text. |
| `figures/supplementary/` | Figures of the Supplementary Material. |
| `tables/` | LaTeX tables: binary example (`binary_table.tex`, `binary_scores_table.tex`), Gaussian mean, maximum and multiple-Eve adversaries. |

## Reproducing the results

1. **Example 1** runs in a few seconds:

   ```bash
   python scripts/example1_binary.py
   ```

   It prints the calibrated λ, the best randomised responses and the linear-programming optimum, and writes `figures/paper/plot_rumap_cointoss_01.pdf`, `figures/supplementary/plot_{omega,rumap}_supplementary_{brier,log}.pdf`, `tables/binary_table.tex` and `tables/binary_scores_table.tex`.
2. **Example 2**: launch Jupyter from the repository root (`jupyter notebook notebooks/`) and run **`example2_gaussian.ipynb`**, which has two modes, selected by which cells you execute in the *Computation* section.
   - *Reuse the saved results*: skip the "Rerun computation" and "Save pickle" cells and run "Load pickle". The tables and figures are then produced in under a minute from `notebooks/pickle/final_results_EXTREME.pkl`.
   - *Recompute*: run "Rerun computation" with the `RESOLUTION` switch set at the top of that cell: `FAST` (about a minute, to see the behaviour), `NORMAL` (200-point grids, intermediate Monte Carlo sizes), or `EXTREME` (500-point grids and the Monte Carlo sizes used for the figures of the paper; about 100 minutes on a laptop). The run overwrites the pickle of that resolution.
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
