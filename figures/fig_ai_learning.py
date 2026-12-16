"""Figure: the AI agent learns from data (R6.4). Reads only results/e0_ai_learning/*.csv.

Panel A - line graph: test AUC vs number of training tasks (mean and 95% CI over seeds).
Panel B - line graph: accuracy on each block of 50 future tasks, retrained (expanding) vs trained once.
Writes figures/out/fig_ai_learning.{pdf,png} and the exact plotted numbers to fig_ai_learning_data.csv.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT  # noqa: E402

RES = ROOT / "results" / "e0_ai_learning"
OUT = ROOT / "figures" / "out"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # validated categorical slots 1-2 (CVD-safe on white)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def ci95(x):
    x = np.asarray(x)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lc = pd.read_csv(RES / "learning_curve.csv")
    ot = pd.read_csv(RES / "over_time.csv")

    a = lc.groupby("n_train")["auc"].agg(mean="mean", ci=ci95).reset_index()
    ot["block"] = ot["task_index"] // 50
    acc = []
    for (seed, block), g in ot.groupby(["seed", "block"]):
        acc.append({"seed": seed, "block": block, "first_task": g["task_index"].min() + 1,
                    "online": ((g["p_online"] >= 0.5) == g["y"]).mean(),
                    "static": ((g["p_static"] >= 0.5) == g["y"]).mean()})
    acc = pd.DataFrame(acc)
    b = acc.groupby(["block", "first_task"]).agg(online=("online", "mean"), online_ci=("online", ci95),
                                                 static=("static", "mean"), static_ci=("static", ci95)).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))

    ax1.fill_between(a["n_train"], a["mean"] - a["ci"], a["mean"] + a["ci"], color=BLUE, alpha=0.18, linewidth=0)
    ax1.plot(a["n_train"], a["mean"], color=BLUE, linewidth=2, marker="o", markersize=4)
    ax1.set_xlabel("Training tasks (Jan–Jun 2023, in time order)")
    ax1.set_ylabel("AUC on Jul–Dec 2023 tasks")
    ax1.set_ylim(0.45, 0.85)
    ax1.text(a["n_train"].iloc[-1], 0.515, "chance", color=MUTED, ha="right", fontsize=8)
    ax1.set_title("A  AI accuracy grows with training data", loc="left", fontsize=9, color=INK)

    x = b["first_task"]
    for col, color, label in [("static", ORANGE, "Trained once (Jan–Jun)"),
                              ("online", BLUE, "Retrained every 50 tasks")]:
        ax2.fill_between(x, b[col] - b[f"{col}_ci"], b[col] + b[f"{col}_ci"], color=color, alpha=0.15, linewidth=0)
        ax2.plot(x, b[col], color=color, linewidth=2, marker="o", markersize=3.5, label=label)
    ax2.set_xlabel("Test task index (Jul–Dec 2023, blocks of 50)")
    ax2.set_ylabel("Accuracy in block")
    ax2.set_ylim(0.45, 0.95)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.set_title("B  Prediction accuracy on future tasks", loc="left", fontsize=9, color=INK)

    fig.savefig(OUT / "fig_ai_learning.pdf")
    fig.savefig(OUT / "fig_ai_learning.png", dpi=200)
    a.assign(panel="A").to_csv(OUT / "fig_ai_learning_data_A.csv", index=False)
    b.assign(panel="B").to_csv(OUT / "fig_ai_learning_data_B.csv", index=False)
    print("saved", OUT / "fig_ai_learning.pdf")


if __name__ == "__main__":
    main()
