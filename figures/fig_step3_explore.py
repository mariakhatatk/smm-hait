"""Exploratory figure after step 3 (5 seeds; not a paper figure). Reads results/e_step3_explore/log.csv.

A (line): trust of the executing worker over the test period, dynamic SMM (P), vs the AI's actual
          correctness rate in the same block (what calibrated trust should track).
B (line): alignment before (alpha0) and after repair (alpha_final) in P, per block of 50 tasks.
C (bar):  task success by condition, mean over seeds with 95% CI.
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

RES = ROOT / "results" / "e_step3_explore" / "log.csv"
OUT = ROOT / "figures" / "out"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
BAR = "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
ORDER = ["B0", "B1", "B2", "no_repair", "P"]
LABELS = {"B0": "Human only", "B1": "No SMM", "B2": "Static SMM", "no_repair": "No repair", "P": "Dynamic SMM"}


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    log = pd.read_csv(RES)
    log["block"] = log["t"] // 50
    p = log[log["condition"] == "P"].copy()
    p["ai_correct"] = ((p["p_a"] >= 0.5) == p["raw_success"]).astype(float)
    per = p.groupby(["seed", "block"]).agg(trust=("trust_exec", "mean"), correct=("ai_correct", "mean"),
                                           a0=("alpha0", "mean"), af=("alpha_final", "mean")).reset_index()
    blk = per.groupby("block").agg(trust=("trust", "mean"), trust_ci=("trust", ci95),
                                   correct=("correct", "mean"), correct_ci=("correct", ci95),
                                   a0=("a0", "mean"), af=("af", "mean")).reset_index()
    x = blk["block"] * 50 + 1
    succ = log.groupby(["condition", "seed"])["success"].mean().reset_index()
    bars = succ.groupby("condition")["success"].agg(mean="mean", ci=ci95).reindex(ORDER)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.0, 2.9), constrained_layout=True)
    for ax in (a1, a2, a3):
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    for col, color, label in [("correct", ORANGE, "AI correctness (block)"), ("trust", BLUE, "Trust in AI")]:
        a1.fill_between(x, blk[col] - blk[f"{col}_ci"], blk[col] + blk[f"{col}_ci"], color=color, alpha=0.15, lw=0)
        a1.plot(x, blk[col], color=color, lw=2, marker="o", ms=3.5, label=label)
    a1.set_ylim(0.4, 0.9)
    a1.set_xlabel("Test task index (blocks of 50)")
    a1.set_ylabel("Share / trust level")
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    a1.set_title("A  Trust moves toward AI reliability", loc="left", fontsize=9, color=INK)

    a2.plot(x, blk["a0"], color=ORANGE, lw=2, marker="o", ms=3.5, label="Before repair (α₀)")
    a2.plot(x, blk["af"], color=BLUE, lw=2, marker="o", ms=3.5, label="After repair")
    a2.axhline(0.80, color=MUTED, lw=1, ls=(0, (4, 3)))
    a2.text(x.iloc[-1], 0.805, "τ = 0.80", color=MUTED, ha="right", va="bottom", fontsize=8)
    a2.set_ylim(0.75, 0.95)
    a2.set_xlabel("Test task index (blocks of 50)")
    a2.set_ylabel("Mean alignment α")
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    a2.set_title("B  Alignment, dynamic SMM", loc="left", fontsize=9, color=INK)

    xs = np.arange(len(ORDER))
    a3.bar(xs, bars["mean"], width=0.6, color=BAR, yerr=bars["ci"], ecolor=INK, capsize=3,
           error_kw={"lw": 1}, edgecolor="white", linewidth=2)
    for i, (v, e) in enumerate(zip(bars["mean"], bars["ci"])):
        a3.text(i, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    a3.set_xticks(xs, [LABELS[c] for c in ORDER], rotation=20, ha="right")
    a3.set_ylim(0, 0.75)
    a3.set_ylabel("Task success rate")
    a3.set_title("C  Success by condition", loc="left", fontsize=9, color=INK)

    fig.suptitle("Exploratory check after step 3 (5 seeds) — not a reported result", fontsize=8, color=MUTED,
                 x=0.99, ha="right")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_step3_explore.pdf")
    fig.savefig(OUT / "fig_step3_explore.png", dpi=200)
    blk.to_csv(OUT / "fig_step3_explore_data_AB.csv", index=False)
    bars.reset_index().to_csv(OUT / "fig_step3_explore_data_C.csv", index=False)
    print(bars.round(3).to_string())


if __name__ == "__main__":
    main()
