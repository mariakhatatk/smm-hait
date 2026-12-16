"""All result figures of the paper, drawn only from results/<final|dev_final>/<E>/ files.

  python figures/final_figures.py          # final results (evaluation seeds)
  python figures/final_figures.py --dev    # development dry-run results (marked as such)

Writes figures/out/<final|dev>/fig_E*.{pdf,png} and the exact plotted numbers as fig_E*_data.csv.
Colours: validated categorical palette (blue = proposed model P, grey = others); 95% CIs everywhere.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT  # noqa: E402
from sim.stats import mean_ci  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29b"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def ci_table(per_seed, metric, by="label"):
    rows = []
    for lab, g in per_seed.groupby(by, sort=False):
        m, lo, hi = mean_ci(g[metric].dropna())
        rows.append({by: lab, "mean": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def hbar(ax, t, order, title, xlabel, highlight=("P",), xlim=None, fmt="{:.3f}"):
    t = t.set_index(t.columns[0]).reindex(order)
    y = np.arange(len(order))[::-1]
    cols = [BLUE if any(str(l).startswith(h) for h in highlight) else GREY for l in order]
    err = np.vstack([t["mean"] - t["lo"], t["hi"] - t["mean"]])
    ax.barh(y, t["mean"], xerr=err, color=cols, height=0.65, ecolor=INK, capsize=2, error_kw={"lw": 0.8},
            edgecolor="white", lw=1.2)
    for yi, v, h in zip(y, t["mean"], t["hi"]):
        if np.isfinite(v):
            ax.text(h + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.01 if xlim is None else h + (xlim[1] - xlim[0]) * 0.01,
                    yi, fmt.format(v), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, order)
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=9, color=INK)


def save(fig, out, name, data):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    data.to_csv(out / f"{name}_data.csv", index=False)
    plt.close(fig)


def fig_e1(res, out, note):
    ps = pd.read_csv(res / "E1" / "per_seed.csv")
    order = list(dict.fromkeys(ps["label"]))
    s, t = ci_table(ps, "success"), ci_table(ps, "time")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, constrained_layout=True)
    hbar(a1, s, order, "Task success", "Share of successful tasks", xlim=(0.4, 0.75))
    hbar(a2, t, order, "Time", "Minutes per task (incl. coordination)", xlim=(36, 42), fmt="{:.1f}")
    fig.suptitle(note, fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E1_main_comparison", s.assign(metric="success").merge(t.assign(metric="time"), how="outer"))


def fig_e2(res, out, note):
    ps = pd.read_csv(res / "E2" / "per_seed.csv")
    order = list(dict.fromkeys(ps["label"]))
    s = ci_table(ps, "success")
    fig, ax = plt.subplots(figsize=(6.0, 3.6), constrained_layout=True)
    hbar(ax, s, order, "Ablations of the dynamic SMM", "Share of successful tasks", highlight=("P Dynamic",),
         xlim=(0.55, 0.7))
    fig.suptitle(note, fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E2_ablations", s)


def fig_e3(res, out, note):
    cells = pd.read_csv(res / "E3" / "cells.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2), constrained_layout=True)
    lim = np.nanmax(np.abs(cells["diff"])) or 0.05
    for i, ref in enumerate(["B1", "B6"]):
        for j, rho in enumerate(sorted(cells["rho"].unique())):
            ax = axes[i, j]
            c = cells[(cells["vs"] == ref) & (cells["rho"] == rho)]
            grid = c.pivot(index="novice_share", columns="tacit_share", values="diff").sort_index(ascending=False)
            verd = c.pivot(index="novice_share", columns="tacit_share", values="verdict").reindex(grid.index)
            im = ax.imshow(grid.values, cmap="RdBu", vmin=-lim, vmax=lim)       # diverging, neutral midpoint
            for r in range(grid.shape[0]):
                for k in range(grid.shape[1]):
                    mark = "*" if verd.iloc[r, k] != "no difference" else ""
                    v = grid.iloc[r, k]
                    ax.text(k, r, f"{v:+.3f}{mark}", ha="center", va="center", fontsize=8,
                            color="white" if abs(v) > 0.6 * lim else INK)
            ax.set_xticks(range(grid.shape[1]), [f"{v:.2f}" for v in grid.columns])
            ax.set_yticks(range(grid.shape[0]), [f"{v:.2f}" for v in grid.index])
            ax.set_xlabel("Tacit share")
            ax.set_ylabel("Novice share")
            ax.set_title(f"P − {ref},  ρ = {rho}", loc="left", fontsize=9, color=INK)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Difference in success (P − baseline)")
    fig.suptitle(note + "   * = significant after Holm and |d_z| ≥ 0.2", fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E3_regime_map", cells)


def fig_e5(res, out, note):
    ps = pd.read_csv(res / "E5" / "per_seed.csv")
    ps["regime"] = ps["label"].str.extract(r"(H\d)")
    ps["model"] = ps["label"].str.split().str[0]
    rows = []
    for (reg, mod), g in ps.groupby(["regime", "model"]):
        m, lo, hi = mean_ci(g["success_heldout_group"].dropna())
        rows.append({"regime": reg, "model": mod, "mean": m, "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    names = {"H1": "H1 unseen workers", "H2": "H2 unseen difficulty (Hard)", "H3": "H3 reliability drop (2nd half)"}
    models = ["B1", "B6", "B7", "P"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), constrained_layout=True)
    for ax, reg in zip(axes, ["H1", "H2", "H3"]):
        d = t[t["regime"] == reg].set_index("model").reindex(models)
        x = np.arange(len(models))
        ax.bar(x, d["mean"], yerr=np.vstack([d["mean"] - d["lo"], d["hi"] - d["mean"]]), width=0.6,
               color=[BLUE if m == "P" else GREY for m in models], ecolor=INK, capsize=2, edgecolor="white", lw=1.5)
        ax.set_xticks(x, models)
        ax.set_ylim(0, max(0.8, np.nanmax(d["hi"]) + 0.05))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("Success in held-out group")
        ax.set_title(names[reg], loc="left", fontsize=9, color=INK)
    fig.suptitle(note, fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E5_heldout", t)


def fig_e7(res, out, note):
    d = pd.read_csv(res / "E7" / "per_run.csv").groupby("workers").mean(numeric_only=True).reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.0), constrained_layout=True)
    a1.plot(d["workers"], d["ms_per_task"], color=BLUE, lw=2, marker="o", ms=4)
    a1.set_xlabel("Team size (workers)")
    a1.set_ylabel("ms per task decision")
    a1.set_title("Compute per decision", loc="left", fontsize=9, color=INK)
    a2.plot(d["workers"], d["kg_triples"], color=BLUE, lw=2, marker="o", ms=4)
    a2.set_xlabel("Team size (workers)")
    a2.set_ylabel("Knowledge-graph triples")
    a2.set_title("Knowledge-graph size", loc="left", fontsize=9, color=INK)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
    fig.suptitle(note, fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E7_scaling", d)


def fig_e8(res, out, note):
    ps = pd.read_csv(res / "E8" / "per_seed.csv")
    cols = ["items_created_end", "items_validated_end", "coverage_last_q", "mismatch_with_item", "mismatch_without_item"]
    t = ps.groupby("label")[cols].mean().reset_index()
    p = t[t["label"] == "P Dynamic SMM"].iloc[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 2.8), constrained_layout=True)
    a1.bar([0, 1], [p["items_created_end"], p["items_validated_end"]], color=[GREY, BLUE], width=0.55,
           edgecolor="white", lw=1.5)
    a1.set_xticks([0, 1], ["created", "validated"])
    a1.set_ylabel("Knowledge items (end of year)")
    a1.set_title("Knowledge items", loc="left", fontsize=9, color=INK)
    a2.bar([0, 1], [p["mismatch_without_item"], p["mismatch_with_item"]], color=[GREY, BLUE], width=0.55,
           edgecolor="white", lw=1.5)
    a2.set_xticks([0, 1], ["no item loaded", "item loaded"])
    a2.set_ylabel("Mismatch rate (α₀ < τ)")
    a2.set_title("Mismatch with and without an item", loc="left", fontsize=9, color=INK)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(note, fontsize=7.5, color=MUTED, x=0.99, ha="right")
    save(fig, out, "fig_E8_knowledge_graph", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    res = ROOT / "results" / ("dev_final" if args.dev else "final")
    out = ROOT / "figures" / "out" / ("dev" if args.dev else "final")
    out.mkdir(parents=True, exist_ok=True)
    note = "Development dry run — not a reported result" if args.dev else ""
    for f, e in [(fig_e1, "E1"), (fig_e2, "E2"), (fig_e3, "E3"), (fig_e5, "E5"), (fig_e7, "E7"), (fig_e8, "E8")]:
        if (res / e).exists():
            f(res, out, note)
            print("drew", e)
        else:
            print("missing results for", e)


if __name__ == "__main__":
    main()
