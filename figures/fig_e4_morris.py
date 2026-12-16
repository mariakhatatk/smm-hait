"""Figure for E4: Morris mu* (with 95% bootstrap CI) per parameter, for task success and time.
Reads results/<final|dev_final>/E4/morris_all_indices.csv. Horizontal bars, sorted by mu*.

  python figures/fig_e4_morris.py          # final (evaluation seeds)
  python figures/fig_e4_morris.py --dev    # development dry run
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT  # noqa: E402

BLUE = "#2a78d6"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
LABEL = {"tau": "τ mismatch threshold", "eta_total": "η_H + η_A", "eta_share": "η_H share", "r_max": "R_max",
         "c_comm": "c_comm", "theta": "θ similarity", "c_clar": "c_clar", "kappa": "κ trust rate (= λ_mem)",
         "t0": "T₀ initial trust", "p_min": "p_min reassign", "p_check": "p_check", "rho": "ρ AI-check catch rate",
         "c_reassign": "c_reassign", "c_check": "c_check", "k_cand": "k_cand", "alpha": "α", "beta": "β",
         "gamma": "γ", "delta": "δ", "c_ext": "c_ext", "lambda_max": "λ_max", "v_min": "v_min", "v_tol": "v_tol",
         "epsilon_ext": "ε_ext (assumption)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    base = ROOT / "results" / ("dev_final" if args.dev else "final") / "E4"
    idx = pd.read_csv(base / "morris_all_indices.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2), constrained_layout=True)
    for ax, (metric, unit) in zip(axes, [("success", "task success (share)"), ("time", "minutes per task")]):
        t = idx[idx["metric"] == metric].sort_values("mu_star")
        y = range(len(t))
        ax.barh(y, t["mu_star"], xerr=t["mu_star_conf"], color=BLUE, height=0.65, ecolor=INK, capsize=2,
                error_kw={"lw": 0.8}, edgecolor="white", lw=1.2)
        ax.set_yticks(list(y), [LABEL.get(p, p) for p in t["parameter"]])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"Morris μ* (effect on {unit})")
        ax.set_title(f"{'Task success' if metric == 'success' else 'Time'}", loc="left", fontsize=9, color=INK)
    if args.dev:
        fig.suptitle("Development dry run (r = 4, 1 seed) — not a reported result", fontsize=7.5, color=MUTED,
                     x=0.99, ha="right")
    out = ROOT / "figures" / "out"
    out.mkdir(parents=True, exist_ok=True)
    name = "fig_e4_morris" + ("_dev" if args.dev else "")
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    idx.to_csv(out / f"{name}_data.csv", index=False)


if __name__ == "__main__":
    main()
