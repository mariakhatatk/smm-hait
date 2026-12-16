"""Exploratory run after step 3 (5 seeds): code check and first look. NOT a reported result.

Final results come from E1 with 50 seeds once all components and baselines exist (ODD §8).
Writes results/e_step3_explore/log.csv (one row per task, condition and seed).
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

OUT = ROOT / "results" / "e_step3_explore"
CONDITIONS = ["B0", "B1", "B2", "no_repair", "P"]
SEEDS = range(5)


def one(condition, seed):
    return SMMHAITModel(condition, seed=seed).run()


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    logs = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(c, s) for c in CONDITIONS for s in SEEDS)
    log = pd.concat(logs, ignore_index=True)
    log.to_csv(OUT / "log.csv", index=False)
    per_seed = log.groupby(["condition", "seed"]).agg(
        success=("success", "mean"), raw_success=("raw_success", "mean"), time=("time", "mean"),
        overhead=("overhead", "mean"), reassigned=("reassigned", "mean"), checks=("check", "mean"),
        relied=("relied", "mean"), rounds=("rounds", "mean"), alpha0=("alpha0", "mean"))
    print(per_seed.groupby("condition").mean().round(3).loc[CONDITIONS].to_string())


if __name__ == "__main__":
    main()
