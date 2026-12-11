"""Example 1 (a binary outcome): computations, figures and tables of Section 4 and Supplement A.

Model: prevalence theta in {0, 1/2} with uniform prior, one patient X | theta ~ Bern(theta), so P(X=1) = 1/4.
Bob decides whether the condition is present (0-1 loss on theta). Eve, the insurer, uses one of
  - the 0-1 loss (surcharge or not; main text),
  - the Brier score (Supplement A),
  - the logarithmic score (Supplement A).
lambda is calibrated so that the full and null releases share the same risk R_A.

Outputs (run from anywhere; paths are relative to the repository root):
  figures/paper/plot_rumap_cointoss_01.pdf               risk-utility map of the main text (Figure 2)
  figures/supplementary/plot_omega_supplementary_{brier,log}.pdf
  figures/supplementary/plot_rumap_supplementary_{brier,log}.pdf
  tables/binary_table.tex                                Table 1 of the main text
  tables/binary_scores_table.tex                         summary table of Supplement A

Usage: python scripts/example1_binary.py
"""
from fractions import Fraction
from pathlib import Path

import matplotlib
import numpy as np
import pulp
from scipy.optimize import minimize_scalar

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_PAPER = ROOT / "figures" / "paper"
FIG_SUPP = ROOT / "figures" / "supplementary"
TABLES = ROOT / "tables"

P1 = 0.25  # prior probability that the patient is sick, P(X = 1)


# ---------------------------------------------------------------------------
# Posterior losses as functions of p = P(X = 1 | eta)
# ---------------------------------------------------------------------------
def b(p):
    """Bob's minimal posterior loss: P(theta = 1/2 | eta) = (1 + 2p)/3, error = smaller posterior."""
    return np.minimum((2 - 2 * p) / 3, (1 + 2 * p) / 3)


def entropy(p):
    """Binary entropy h(p), natural logarithm."""
    p = np.clip(p, 1e-300, 1.0)
    q = np.clip(1 - p, 1e-300, 1.0)
    return -(p * np.log(p) + q * np.log(q))


EVES = {
    "01": ("0–1 loss", lambda p: np.minimum(p, 1 - p)),
    "brier": ("Brier score", lambda p: p * (1 - p)),
    "log": ("logarithmic score", entropy),
}


def calibrated_lambda(e):
    """(R_B^null - R_B^full) / (R_E^null - R_E^full) = (1/2 - 1/4) / e(1/4)."""
    return 0.25 / e(P1)


# ---------------------------------------------------------------------------
# Full, null and randomised-response releases
# ---------------------------------------------------------------------------
def full_null(e):
    return {"full": (0.25, 0.0), "null": (0.5, float(e(P1)))}


def randomised_response(e, w):
    """eta = x with probability 1 - w, 1 - x with probability w. Returns (R_B, R_E)."""
    w = np.asarray(w, dtype=float)
    a = (1 + 2 * w) / 4                     # P(eta = 1)
    p_hi = (1 - w) / (1 + 2 * w)            # P(X = 1 | eta = 1)
    p_lo = w / (3 - 2 * w)                  # P(X = 1 | eta = 0)
    return 0.25 + w / 2, a * e(p_hi) + (1 - a) * e(p_lo)


def best_randomised_response(e, lam):
    if e is EVES["01"][1]:
        w = 0.25  # R_A is piecewise linear, kink at w = 1/4 (Eve's indifference point)
    else:
        res = minimize_scalar(lambda w: (lambda r: r[0] - lam * r[1])(randomised_response(e, w)),
                              bounds=(0.0, 0.5), method="bounded", options={"xatol": 1e-12})
        w = res.x
    rb, re = randomised_response(e, w)
    return float(w), float(rb), float(re)


# ---------------------------------------------------------------------------
# Global optimum for the 0-1 loss: linear program over releases eta = (delta_B, delta_E)
# ---------------------------------------------------------------------------
def optimal_release_lp(lam=1.0):
    """Section 4.3. Variables gamma[i, j, k] = P(eta = (i, j), X = k)."""
    px = {0: 0.75, 1: 0.25}
    post_half = {0: Fraction(1, 3), 1: Fraction(1)}            # pi(theta = 1/2 | X = k)
    LB = {(k, i): float(post_half[k] if i == 0 else 1 - post_half[k]) for k in (0, 1) for i in (0, 0.5)}
    LE = {(k, j): float((j == 1 and k == 0) or (j == 0 and k == 1)) for k in (0, 1) for j in (0, 1)}
    I, J, K = (0, 0.5), (0, 1), (0, 1)

    prob = pulp.LpProblem("binary_bap", pulp.LpMinimize)
    g = {(i, j, k): pulp.LpVariable(f"g_{int(2 * i)}_{j}_{k}", lowBound=0) for i in I for j in J for k in K}
    prob += pulp.lpSum((LB[k, i] - lam * LE[k, j]) * g[i, j, k] for i in I for j in J for k in K)
    for k in K:
        prob += pulp.lpSum(g[i, j, k] for i in I for j in J) == px[k]
    for i in I:
        for j in J:
            for i2 in I:  # Bob's recommended decision is Bayes-optimal
                prob += pulp.lpSum((LB[k, i] - LB[k, i2]) * g[i, j, k] for k in K) <= 0
            for j2 in J:  # Eve's recommended decision is Bayes-optimal
                prob += pulp.lpSum((LE[k, j] - LE[k, j2]) * g[i, j, k] for k in K) <= 0
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    gam = {key: v.value() for key, v in g.items()}
    rb = sum(LB[k, i] * gam[i, j, k] for i in I for j in J for k in K)
    re = sum(LE[k, j] * gam[i, j, k] for i in I for j in J for k in K)
    q = {(i, j, k): gam[i, j, k] / px[k] for (i, j, k) in gam if gam[i, j, k] > 1e-9}
    return rb, re, q


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FIG_RC = {"pdf.fonttype": 42, "axes.linewidth": 0.9, "axes.labelsize": 13, "xtick.labelsize": 11,
          "ytick.labelsize": 11, "legend.fontsize": 10, "legend.framealpha": 0.95, "legend.edgecolor": "0.7",
          "lines.solid_capstyle": "round"}
TEAL, ORANGE, GREEN = "#1f8a8a", "#E07B39", "#286937"
W = np.linspace(0, 0.5, 1001)


def plot_omega(e, lam, path):
    """Three panels R_B, R_E, R_A of randomised response against omega, full and null as benchmarks."""
    (rb1, re1), (rb2, re2) = full_null(e).values()
    rb, re = randomised_response(e, W)
    series = [(rb, rb1, rb2, "$R_B$", "Bob's risk $R_B$"),
              (re, re1, re2, "$R_E$", "Eve's risk $R_E$"),
              (rb - lam * re, rb1 - lam * re1, rb2 - lam * re2, "$R_A$", "Alice's risk $R_A$")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for n, (ax, (y, yf, yn, ylab, title)) in enumerate(zip(axes, series)):
        if n < 2:
            ax.axhline(yf, color="gray", linestyle="-", label="Full")
            ax.axhline(yn, color="gray", linestyle="--", label="Null")
        else:
            ax.axhline(yf, color="gray", linestyle="--", label="Full = Null")
        ax.plot(W, y, color="black", label="Randomised response")
        ax.set_xlabel(r"$\omega$", fontsize=12)
        ax.set_ylabel(ylab, fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rumap(e, lam, path, opt=None):
    """Risk-utility map (U, R) = (-R_B, -R_E): randomised-response curve, calibrated level line, optima."""
    rb, re = randomised_response(e, W)
    (rb1, re1), (rb2, re2) = full_null(e).values()
    uf, rf, un, rn = -rb1, -re1, -rb2, -re2
    with plt.rc_context(FIG_RC):
        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        ax.plot(-rb, -re, "-", color=ORANGE, lw=1.8, label=r"Randomised response $q^{(\omega)}$")
        ax.plot([un, uf], [rn, rf], color=TEAL, lw=2.4, zorder=2, label=r"$R_A=R_A^{\dagger}=R_A^{\mathrm{full}}$")
        dw, dh = uf - un, rf - rn
        xl, yl = (un - 0.08 * dw, uf + 0.22 * dw), (rn - 0.12 * dh, rf + 0.16 * dh)
        if opt is not None:
            xs = np.array(xl)
            ax.plot(xs, (opt[0] - lam * opt[1] + xs) / lam, color=TEAL, lw=1.4, ls="--", zorder=2)
        ax.plot([uf, uf], [rf, rn], ls=":", color="0.55", lw=1.2, zorder=1)
        ax.plot([un, uf], [rn, rn], ls=":", color="0.55", lw=1.2, zorder=1)
        ax.scatter([uf], [rf], color=TEAL, s=34, zorder=6)
        ax.annotate(r"Full $q^{\mathrm{full}}$", (uf, rf), textcoords="offset points", xytext=(-4, 4),
                    ha="right", fontsize=10.5, color=TEAL)
        ax.scatter([un], [rn], color=TEAL, s=34, zorder=6)
        ax.annotate(r"Null $q^{\dagger}$", (un, rn), textcoords="offset points", xytext=(5, -13),
                    fontsize=10.5, color=TEAL)
        ax.scatter([uf], [rn], marker="o", s=46, facecolor="none", edgecolor="0.55", lw=1.2, zorder=5)
        ax.annotate(r"corner $R_A^\star$", (uf, rn), textcoords="offset points", xytext=(5, -14),
                    fontsize=9.5, color="0.4")
        w, rbw, rew = best_randomised_response(e, lam)
        wl = r"\frac{1}{4}" if abs(w - 0.25) < 1e-6 else f"{w:.2f}"
        ax.scatter([-rbw], [-rew], marker="o", s=42, color=ORANGE, edgecolor="k", lw=0.4, zorder=7,
                   label=r"$q^{(\omega^\star)}$, $\omega^\star=%s$" % wl)
        if opt is not None:
            ax.scatter([-opt[0]], [-opt[1]], marker="X", s=95, color=GREEN, edgecolor="k", lw=0.4, zorder=8,
                       label=r"Optimal release $q^\star$")
        ax.set_xlabel(r"Utility $U=-R_B$", fontsize=13)
        ax.set_ylabel(r"Disclosure risk $R=-R_E$", fontsize=13)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        h, lab = ax.get_legend_handles_labels()
        order = [1, 0, 2, 3] if opt is not None else [1, 0, 2]
        ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper left",
                  labelspacing=0.3, borderpad=0.35, borderaxespad=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def row(name, rb, re, lam, extra=""):
    return f"        {name} & {rb:.3f} & {re:.3f} & {rb - lam * re:.3f}{extra} \\\\"


def eps_str(w):
    if w == 0:
        return r"$\infty$"
    if w == 0.5:
        return "0"
    return f"{np.log((1 - w) / w):.3f}"


def main():
    for d in (FIG_PAPER, FIG_SUPP, TABLES):
        d.mkdir(parents=True, exist_ok=True)

    results = {}
    for key, (name, e) in EVES.items():
        lam = calibrated_lambda(e)
        w, rb, re = best_randomised_response(e, lam)
        results[key] = dict(name=name, e=e, lam=lam, w=w, rb=rb, re=re)
        print(f"[{name}] lambda = {lam:.4f}  R_E(null) = {e(P1):.4f}  "
              f"best RR: omega* = {w:.4f}, eps = {eps_str(w)}, R_B = {rb:.4f}, R_E = {re:.4f}, R_A = {rb - lam * re:.4f}")

    rb_opt, re_opt, q_opt = optimal_release_lp(lam=results["01"]["lam"])
    print(f"[LP, 0-1 loss] R_B = {rb_opt:.4f}, R_E = {re_opt:.4f}, R_A = {rb_opt - re_opt:.4f}")
    for (i, j, k), v in sorted(q_opt.items()):
        print(f"    q(eta = (delta_B={i}, delta_E={j}) | X = {k}) = {v:.4f}")

    # Figures
    r = results["01"]
    plot_rumap(r["e"], r["lam"], FIG_PAPER / "plot_rumap_cointoss_01.pdf", opt=(rb_opt, re_opt))
    for key in ("brier", "log"):
        r = results[key]
        plot_omega(r["e"], r["lam"], FIG_SUPP / f"plot_omega_supplementary_{key}.pdf")
        plot_rumap(r["e"], r["lam"], FIG_SUPP / f"plot_rumap_supplementary_{key}.pdf")

    # Table 1 of the main text (0-1 loss, lambda = 1)
    r = results["01"]
    lines = [r"\begin{tabular}{l|ccc}", r"        Mechanism & $R_B$ & $R_E$ & $R_A$\\", r"        \hline",
             row("Full", 0.25, 0.0, r["lam"]), row("Null", 0.5, 0.25, r["lam"]),
             row(r"Randomised ($\omega^\star = 1/4$)", r["rb"], r["re"], r["lam"]),
             row(r"Optimal ($q^\star$)", rb_opt, re_opt, r["lam"]).rstrip(" \\"), r"\end{tabular}"]
    (TABLES / "binary_table.tex").write_text("\n".join(lines) + "\n")

    # Summary table of Supplement A (three losses)
    lam_lab = {"01": "=1", "brier": "=4/3", "log": r"\approx0.445"}
    lines = [r"\begin{tabular}{l|cccc}", r"        Mechanism & $R_B$ & $R_E$ & $R_A$ & $\epsilon$\\"]
    for key in ("01", "brier", "log"):
        r = results[key]
        lines += [r"        \hline",
                  rf"        \multicolumn{{5}}{{l}}{{\emph{{{r['name'].replace('0–1', '$0$--$1$').replace('log', 'Log')}, $\lambda{lam_lab[key]}$}}}}\\",
                  row("Full", 0.25, 0.0, r["lam"], r" & $\infty$"),
                  row("Null", 0.5, float(r["e"](P1)), r["lam"], " & 0"),
                  row(rf"Randomised ($\omega^\star={r['w']:.3f}$)", r["rb"], r["re"], r["lam"], f" & {eps_str(r['w'])}")]
    lines[-1] = lines[-1].rstrip(" \\")
    lines.append(r"\end{tabular}")
    (TABLES / "binary_scores_table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
