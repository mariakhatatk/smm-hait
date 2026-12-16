"""Development figure (seeds 100-109; not a paper figure): success and time per condition and ablation.
Reads results/dev_all_conditions/summary.csv. Horizontal bars, mean and 95% CI."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29b"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    df = pd.read_csv(ROOT / "results" / "dev_all_conditions" / "summary.csv")
    order = list(dict.fromkeys(df["label"]))
    s = df.groupby("label").agg(success=("success", "mean"), s_ci=("success", ci95),
                                time=("time", "mean"), t_ci=("time", ci95)).reindex(order)
    color = [ORANGE if l.startswith("P Dynamic") else (GREY if l.startswith("P -") else BLUE) for l in order]
    y = np.arange(len(order))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True, constrained_layout=True)
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    a1.barh(y, s["success"], xerr=s["s_ci"], color=color, height=0.65, ecolor=INK, capsize=2,
            error_kw={"lw": 0.8}, edgecolor="white", lw=1.5)
    for yi, v, e in zip(y, s["success"], s["s_ci"]):
        a1.text(v + e + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
    a1.set_xlim(0.4, 0.72)
    a1.set_yticks(y, order)
    a1.set_xlabel("Task success rate")
    a1.set_title("Success", loc="left", fontsize=9, color=INK)
    a2.barh(y, s["time"], xerr=s["t_ci"], color=color, height=0.65, ecolor=INK, capsize=2,
            error_kw={"lw": 0.8}, edgecolor="white", lw=1.5)
    for yi, v in zip(y, s["time"]):
        a2.text(v + 0.15, yi, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
    a2.set_xlim(36, 41.5)
    a2.set_xlabel("Mean minutes per task (incl. coordination)")
    a2.set_title("Time", loc="left", fontsize=9, color=INK)
    fig.suptitle("Development seeds 100–109, ρ = 0.4 — not a reported result.  Blue: baselines · orange: "
                 "proposed · grey: ablations of the proposed model", fontsize=7.5, color=MUTED, x=0.99, ha="right")
    out = ROOT / "figures" / "out"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_dev_all_conditions.pdf")
    fig.savefig(out / "fig_dev_all_conditions.png", dpi=200)
    s.reset_index().to_csv(out / "fig_dev_all_conditions_data.csv", index=False)


if __name__ == "__main__":
    main()
