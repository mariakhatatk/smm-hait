"""Development check of all conditions and ablations (DEVELOPMENT seeds 100-109; not a reported result).

Purpose: confirm that every baseline and ablation behaves sensibly before the design lock.
The final comparison (E1, E2) runs on evaluation seeds 1000-1049 after the lock.
Writes results/dev_all_conditions/summary.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import ABLATIONS, SMMHAITModel  # noqa: E402

CONDS = [("B0 Human only", "B0", {}, {}), ("B1 No SMM", "B1", {}, {}), ("B2 Static SMM", "B2", {}, {}),
         ("B3 Rule-based", "B3", {}, {}), ("B4 After-action review", "B4", {}, {}),
         ("B5 Capability (static)", "B5", {}, {}), ("B6 Bayesian teammate", "B6", {}, {}),
         ("B7 Trust-based", "B7", {}, {}), ("P Dynamic SMM", "P", {}, {})]
CONDS += [(f"P {name}", c, fl, ov) for name, (c, fl, ov) in ABLATIONS.items()]


def one(label, cond, flags, ov, seed):
    g = SMMHAITModel(cond, seed=seed, cfg=load_config(overrides=ov), flags=flags).run()
    return {"label": label, "seed": seed, "success": g["success"].mean(), "time": g["time"].mean(),
            "overhead": g["overhead"].mean(), "reassigned": g["reassigned"].mean(), "checks": g["check"].mean()}


if __name__ == "__main__":
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0]
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(*c, s) for c in CONDS for s in range(lo, lo + 10))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "dev_all_conditions"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    summ = df.groupby("label").agg(success=("success", "mean"), sd=("success", "std"), time=("time", "mean"),
                                   overhead=("overhead", "mean"), reassigned=("reassigned", "mean"),
                                   checks=("checks", "mean"))
    print(summ.reindex([c[0] for c in CONDS]).round(3).to_string())
