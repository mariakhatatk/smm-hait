"""Exploratory figure after step 4 (10 seeds; not a paper figure).

A (bar):  how well the AI's decision estimate separates successes from failures (AUC), by condition.
B (bar):  task success at AI-check reliability rho = 0.4 and 0.8 (grouped), mean and 95% CI.
C (line): knowledge graph in the dynamic SMM: validated items and share of tasks that used an item.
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

RES = ROOT / "results" / "e_step4_explore"
OUT = ROOT / "figures" / "out"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    summ = pd.read_csv(RES / "summary.csv")
    rho = pd.read_csv(RES / "rho_check.csv")
    log = pd.read_csv(RES / "log.csv")

    order_a = ["No SMM", "Static SMM", "No repair", "Dynamic SMM, no KG", "Dynamic SMM", "No SMM, oracle reading"]
    a = summ[summ["label"].isin(order_a)].groupby("label")["decision_auc"].agg(mean="mean", ci=ci95).reindex(order_a)
    order_b = ["No SMM", "Dynamic SMM, no KG", "Dynamic SMM", "No SMM, oracle reading"]
    b = rho.groupby(["label", "rho"])["success"].agg(mean="mean", ci=ci95).reset_index()
    p = log[log["label"] == "Dynamic SMM"].copy()
    p["block"] = p["t"] // 50
    c = p.groupby(["seed", "block"]).agg(validated=("n_validated", "last"), used=("item_used", "mean")).reset_index()
    c = c.groupby("block").agg(validated=("validated", "mean"), used=("used", "mean")).reset_index()
    x_c = c["block"] * 50 + 50

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    xs = np.arange(len(order_a))
    a1.bar(xs, a["mean"], width=0.6, color=BLUE, yerr=a["ci"], ecolor=INK, capsize=3, error_kw={"lw": 1},
           edgecolor="white", lw=2)
    for i, (v, e) in enumerate(zip(a["mean"], a["ci"])):
        a1.text(i, v + e + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    a1.set_ylim(0.6, 0.74)
    a1.set_xticks(xs, ["No SMM", "Static", "No repair", "Dyn. no KG", "Dynamic", "Oracle read"], rotation=25,
                  ha="right")
    a1.set_ylabel("AUC of AI decision estimate")
    a1.set_title("A  Alignment restores task understanding", loc="left", fontsize=9, color=INK)

    xs = np.arange(len(order_b))
    for j, (r, color) in enumerate([(0.4, ORANGE), (0.8, BLUE)]):
        d = b[b["rho"] == r].set_index("label").reindex(order_b)
        a2.bar(xs + (j - 0.5) * 0.36, d["mean"], width=0.34, color=color, yerr=d["ci"], ecolor=INK, capsize=2,
               error_kw={"lw": 1}, edgecolor="white", lw=2, label=f"AI check catch rate ρ = {r}")
    a2.set_xticks(xs, ["No SMM", "Dyn. no KG", "Dynamic", "Oracle read"], rotation=25, ha="right")
    a2.set_ylim(0.5, 0.78)
    a2.set_ylabel("Task success rate")
    a2.legend(frameon=False, fontsize=7.5, loc="upper left")
    a2.set_title("B  Success depends on AI-check reliability", loc="left", fontsize=9, color=INK)

    a3.plot(x_c, c["validated"], color=BLUE, lw=2, marker="o", ms=3.5, label="Validated items (count)")
    a3.set_ylabel("Validated knowledge items")
    a3.set_xlabel("Test task index")
    a3.set_title("C  Knowledge graph grows over time", loc="left", fontsize=9, color=INK)
    a3.text(x_c.iloc[-1], 1.0, f"items used on {c['used'].iloc[-1]:.0%}\nof tasks (last block)",
            ha="right", va="bottom", fontsize=7.5, color=MUTED)

    fig.suptitle("Exploratory check after step 4 (10 seeds) — not a reported result", fontsize=8, color=MUTED,
                 x=0.99, ha="right")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_step4_explore.pdf")
    fig.savefig(OUT / "fig_step4_explore.png", dpi=200)
    a.reset_index().to_csv(OUT / "fig_step4_explore_data_A.csv", index=False)
    b.to_csv(OUT / "fig_step4_explore_data_B.csv", index=False)
    c.to_csv(OUT / "fig_step4_explore_data_C.csv", index=False)


if __name__ == "__main__":
    main()
