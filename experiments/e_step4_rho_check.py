"""Exploratory: does better task understanding pay off when the AI check is more reliable? (rho 0.4 vs 0.8)

NOT a reported result; a first look at the rho dimension that ODD §7 already plans to sweep.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

RUNS = [("No SMM", "B1", {}), ("Dynamic SMM, no KG", "P", {"knowledge_graph": {"enabled": False}}),
        ("Dynamic SMM", "P", {}), ("No SMM, oracle reading", "B1", {"use_case_2": {"interpreter": "oracle"}})]


def one(label, cond, ov, rho, seed):
    ov = {**ov, "decision": {"rho": rho}}
    g = SMMHAITModel(cond, seed=seed, cfg=load_config(overrides=ov)).run()
    return {"label": label, "rho": rho, "seed": seed, "success": g["success"].mean(), "time": g["time"].mean()}


if __name__ == "__main__":
    cfg = load_config()
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(l, c, o, r, s)
                                                 for l, c, o in RUNS for r in (0.4, 0.8) for s in range(10))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "e_step4_explore"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rho_check.csv", index=False)
    print(df.groupby(["rho", "label"])[["success", "time"]].agg(["mean", "std"]).round(3).to_string())
