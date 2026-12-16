"""E3 regime map (ODD §8.3, decided 18 Nov 2026): where does the dynamic SMM help?

Grid: novice share {0.15, 0.40, 0.65} x tacit share {0.15, 0.40, 0.65} (9 generated datasets, same
generator) x AI-check reliability rho {0.4, 0.8}. Conditions: P, B1 (No SMM, the ODD comparison) and
B6 (Bayesian teammate, the strongest baseline in development runs). 20 evaluation seeds per cell.
Reports, per cell, P - B1 and P - B6 in task success with 95% CI, paired test and Holm correction
over the 18 cells of each comparison.

  python experiments/e3_regime.py                       # evaluation seeds (after the design lock)
  python experiments/e3_regime.py --dev --seeds 5       # development dry run
  python experiments/e3_regime.py --interpreter keyword   # override the reader (default: config)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.make_variants import NOVICE, TACIT  # noqa: E402
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402
from sim.stats import holm, paired_test, verdict  # noqa: E402

CONDS = ["P", "B1", "B6"]
RHOS = [0.4, 0.8]


def one(nov, tac, rho, cond, seed, interpreter):
    d = ROOT / "data" / "variants" / f"e3_nov{nov:.2f}_tac{tac:.2f}"
    ov = {"decision": {"rho": rho}}
    if interpreter:
        ov["use_case_2"] = {"interpreter": interpreter}
    log = SMMHAITModel(cond, seed=seed, cfg=load_config(overrides=ov), data_dir=d).run()
    return {"novice_share": nov, "tacit_share": tac, "rho": rho, "condition": cond, "seed": seed,
            "success": log["success"].mean(), "time": log["time"].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--interpreter", default=None)
    args = ap.parse_args()
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0] if args.dev else cfg["run"]["seeds"][0]
    seeds = list(range(lo, lo + args.seeds))
    out = ROOT / "results" / ("dev_final" if args.dev else "final") / "E3"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, t, r, c, s, args.interpreter) for n in NOVICE for t in TACIT for r in RHOS for c in CONDS for s in seeds]
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(*j) for j in jobs)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "per_seed.csv", index=False)

    cells = []
    for (n, t, r), g in per_seed.groupby(["novice_share", "tacit_share", "rho"]):
        w = g.pivot(index="seed", columns="condition", values="success")
        for ref in ["B1", "B6"]:
            res = paired_test(w["P"], w[ref])
            cells.append({"novice_share": n, "tacit_share": t, "rho": r, "vs": ref, "P": w["P"].mean(),
                          "ref": w[ref].mean(), **res})
    cells = pd.DataFrame(cells)
    for ref in ["B1", "B6"]:
        m = cells["vs"] == ref
        cells.loc[m, "p_holm"] = holm(cells.loc[m, "p"].fillna(1.0))
    cells["verdict"] = [verdict(p, d).replace("improvement", "P better").replace("deterioration", "P worse")
                        for p, d in zip(cells["p_holm"], cells["d_z"])]
    cells.to_csv(out / "cells.csv", index=False)
    print(cells[["rho", "novice_share", "tacit_share", "vs", "P", "ref", "diff", "diff_lo", "diff_hi", "p_holm",
                 "verdict"]].round(3).to_string())
    print(f"\n{len(jobs)} runs -> {out}")


if __name__ == "__main__":
    main()
