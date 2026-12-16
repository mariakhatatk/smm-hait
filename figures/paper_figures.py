"""Paper versions of the result figures: same data and drawing code as final_figures.py, fig_e4_morris.py and
fig_ai_learning.py, with full panel titles and the current symbol names, saved as 300-dpi PNG; plus the
training figure (E0 accuracy, Brier score, label-shuffle control). Reads only stored results; the locked
scripts are imported, not changed.

  python figures/paper_figures.py      # writes figures/out/paper/*.png and *_data.csv
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.axes
import matplotlib.collections
import matplotlib.colors
import matplotlib.figure
import matplotlib.lines
import matplotlib.spines
import matplotlib.text
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from sim.config import ROOT  # noqa: E402

OUTP = ROOT / "figures" / "out" / "paper"
TEXTWIDTH = 5.95          # inches; acmart manuscript text width (430 pt). Figures are drawn at print size.
FIGSIZE = [(TEXTWIDTH, 3.5),   # E1 main comparison
           (4.6, 3.0),         # E2 ablations
           (TEXTWIDTH, 5.0),   # E3 regime map
           (TEXTWIDTH, 2.5),   # E5 held-out regimes
           (TEXTWIDTH, 2.4),   # E7 scaling
           (TEXTWIDTH, 2.4),   # E8 knowledge graph
           (TEXTWIDTH, 2.6),   # E0 AI learning
           (5.65, 6.2)]        # E4 Morris (labels add width; final PNG ≤ text width)
_subplots = plt.subplots
_sizes = list(FIGSIZE)


def subplots(*a, **k):
    k["figsize"] = _sizes.pop(0)
    return _subplots(*a, **k)

TITLES = {
    "Task success": "A  Task success by condition",
    "Time": "B  Time per task by condition",
    "Ablations of the dynamic SMM": "Task success when one component of P is removed",
    "P − B1,  ρ = 0.4": r"A  P − B1 (no SMM), $\rho$ = 0.4",
    "P − B1,  ρ = 0.8": r"B  P − B1 (no SMM), $\rho$ = 0.8",
    "P − B6,  ρ = 0.4": r"C  P − B6 (Bayesian), $\rho$ = 0.4",
    "P − B6,  ρ = 0.8": r"D  P − B6 (Bayesian), $\rho$ = 0.8",
    "H1 unseen workers": "A  H1: unseen workers",
    "H2 unseen difficulty (Hard)": "B  H2: unseen hard tasks",
    "H3 reliability drop (2nd half)": "C  H3: AI reliability drop",
    "Compute per decision": "A  Computation time per decision",
    "Knowledge-graph size": "B  Knowledge-graph size",
    "Knowledge items": "A  Knowledge items",
    "Mismatch with and without an item": "B  Mismatch with and without an item",
    "A  AI accuracy grows with training data": "A  Test AUC grows with training data",
    "B  Prediction accuracy on future tasks": "B  Prediction accuracy on future tasks",
}
MORRIS_TITLES = {"Task success": "A  Effect on task success",
                 "Time": "B  Effect on time per task"}

_set_title = matplotlib.axes.Axes.set_title
_savefig = matplotlib.figure.Figure.savefig
_to_csv = pd.DataFrame.to_csv
_titles = TITLES


def set_title(self, label, *a, **k):
    k["fontsize"] = 8.5
    return _set_title(self, _titles.get(label, label), *a, **k)


# symbols in axis labels and notes written as in the paper (R2.3)
SYMBOLS = {"(α₀ < τ)": r"($\alpha_0 < \tau$)", "|d_z| ≥ 0.2": r"$|d_z| \geq 0.2$"}
_set_ylabel = matplotlib.axes.Axes.set_ylabel
_suptitle = matplotlib.figure.Figure.suptitle


def _sym(t):
    for a, b in SYMBOLS.items():
        t = t.replace(a, b)
    return t


def set_ylabel(self, label, *a, **k):
    return _set_ylabel(self, _sym(label), *a, **k)


def suptitle(self, t, *a, **k):
    return _suptitle(self, _sym(t), *a, **k)


def _grey(c):
    """True for a grey or near-black colour that is not light (light grid lines and white edges are kept)."""
    r, g, b = matplotlib.colors.to_rgb(c)
    return max(r, g, b) - min(r, g, b) < 0.08 and (r + g + b) / 3 < 0.85


def _black_text(fig):
    """All text and all grey lines in black: titles, labels, tick labels, notes, legends, axes, ticks, error bars
    and reference lines. White labels on dark cells, light grid lines and the coloured data series are kept."""
    fig.canvas.draw()                             # creates the tick labels
    for t in fig.findobj(matplotlib.text.Text):
        if matplotlib.colors.to_rgb(t.get_color()) != (1.0, 1.0, 1.0):
            t.set_color("black")
    for ln in fig.findobj(matplotlib.lines.Line2D):
        if _grey(ln.get_color()):
            ln.set_color("black")
        if ln.get_marker() not in (None, "None", "") and _grey(ln.get_markeredgecolor()):
            ln.set_markeredgecolor("black")
    for col in fig.findobj(matplotlib.collections.LineCollection):
        ec = col.get_edgecolor()
        if len(ec) and all(_grey(c) for c in ec):
            col.set_edgecolor("black")
    for sp in fig.findobj(matplotlib.spines.Spine):
        sp.set_edgecolor("black")


def savefig(self, fname, *a, **k):
    p = Path(fname)
    if p.suffix == ".png":
        _black_text(self)
        return _savefig(self, OUTP / p.name, dpi=300, bbox_inches="tight", pad_inches=0.03)
    return None                                   # PDFs are not needed for the paper


def to_csv(self, path=None, *a, **k):
    if path is not None and "figures" in str(path):
        path = OUTP / Path(path).name
    return _to_csv(self, path, *a, **k)


def training_figure():
    import fig_ai_learning as fa
    res = ROOT / "results" / "e0_ai_learning"
    lc = pd.read_csv(res / "learning_curve.csv")
    sc = pd.read_csv(res / "shuffle_control.csv")
    g = lc.groupby("n_train").agg(acc=("accuracy", "mean"), acc_ci=("accuracy", fa.ci95),
                                  brier=("brier", "mean"), brier_ci=("brier", fa.ci95)).reset_index()
    s = sc.groupby("training").agg(auc=("auc", "mean"), auc_ci=("auc", fa.ci95), n=("auc", "size")).reset_index()
    s = s.set_index("training").reindex(["real labels", "shuffled labels"]).reset_index()
    fig, (a1, a2, a3) = _subplots(1, 3, figsize=(TEXTWIDTH, 2.5), constrained_layout=True)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=fa.GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    for ax, col, ylab, ttl in [(a1, "acc", "Accuracy on Jul–Dec 2023 tasks", "A  Test accuracy"),
                               (a2, "brier", "Brier score on Jul–Dec 2023 tasks", "B  Brier score (lower is better)")]:
        ax.fill_between(g["n_train"], g[col] - g[f"{col}_ci"], g[col] + g[f"{col}_ci"], color=fa.BLUE, alpha=0.18,
                        linewidth=0)
        ax.plot(g["n_train"], g[col], color=fa.BLUE, linewidth=2, marker="o", markersize=4)
        ax.set_xlabel("Training tasks (Jan–Jun 2023)")
        ax.set_ylabel(ylab)
        _set_title(ax, ttl, loc="left", fontsize=8.5, color=fa.INK)
    x = np.arange(2)
    a3.bar(x, s["auc"], yerr=s["auc_ci"], width=0.55, color=[fa.BLUE, "#a3a29b"], ecolor=fa.INK, capsize=3,
           edgecolor="white", linewidth=1.5)
    for xi, v in zip(x, s["auc"]):
        a3.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, color=fa.INK)
    a3.axhline(0.5, color=fa.MUTED, linewidth=1, linestyle=(0, (4, 3)))
    a3.set_xticks(x, ["real labels", "shuffled labels"])
    a3.set_ylim(0, 1)
    a3.set_ylabel("AUC on Jul–Dec 2023 tasks")
    _set_title(a3, "C  Real vs. shuffled labels", loc="left", fontsize=8.5, color=fa.INK)
    fig.savefig(OUTP / "fig_ai_training.png")
    g.assign(panel="AB").to_csv(OUTP / "fig_ai_training_data_AB.csv", index=False)
    s.assign(panel="C").to_csv(OUTP / "fig_ai_training_data_C.csv", index=False)
    plt.close(fig)


def main():
    global _titles
    OUTP.mkdir(parents=True, exist_ok=True)
    matplotlib.axes.Axes.set_title = set_title
    matplotlib.figure.Figure.savefig = savefig
    matplotlib.axes.Axes.set_ylabel = set_ylabel
    matplotlib.figure.Figure.suptitle = suptitle
    pd.DataFrame.to_csv = to_csv
    plt.subplots = subplots
    sys.argv = [sys.argv[0]]
    import final_figures
    import fig_ai_learning
    import fig_e4_morris
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})   # printed size, figures are not scaled
    final_figures.main()
    fig_ai_learning.main()
    # notation as in the paper (R2.3): italic symbols, upright word subscripts, rendered with mathtext
    fig_e4_morris.LABEL.update({
        "tau": r"$\tau$ mismatch threshold", "eta_total": r"$\eta_H + \eta_A$", "eta_share": r"$\eta_H$ share",
        "r_max": r"$R_{\mathrm{max}}$", "c_comm": r"$c_{\mathrm{comm}}$", "theta": r"$\theta$ similarity",
        "c_clar": r"$c_{\mathrm{clar}}$", "kappa": r"$\kappa$ trust rate ($=\lambda_{\mathrm{mem}}$)",
        "t0": r"$T_0$ initial trust", "p_min": r"$p_{\mathrm{min}}$ reassign", "p_check": r"$p_{\mathrm{check}}$",
        "rho": r"$\rho$ AI-check catch rate", "c_reassign": r"$c_{\mathrm{reassign}}$", "c_check": r"$c_{\mathrm{check}}$",
        "k_cand": r"$k_{\mathrm{cand}}$", "alpha": r"$\gamma_H$", "beta": r"$\beta_H$", "gamma": r"$\gamma_A$",
        "delta": r"$\beta_A$", "c_ext": r"$c_{\mathrm{ext}}$", "lambda_max": r"$\lambda_{\mathrm{max}}$",
        "v_min": r"$v_{\mathrm{min}}$", "v_tol": r"$v_{\mathrm{tol}}$", "epsilon_ext": r"$\epsilon_{\mathrm{ext}}$ (assumption)"})
    _titles = MORRIS_TITLES
    fig_e4_morris.main()
    _titles = TITLES
    training_figure()
    print("saved to", OUTP)


if __name__ == "__main__":
    main()
