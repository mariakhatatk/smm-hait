"""Development check of the knowledge graph after design review K1-K3 (DEVELOPMENT seeds 100-109 only).

Not a reported result. Shows how the revised KG behaves; the design is not tuned on these numbers.
Writes results/dev_kg_check/summary.csv.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

RUNS = [("No SMM", "B1", {}), ("Dynamic SMM, no KG", "P", {"knowledge_graph": {"enabled": False}}),
        ("Dynamic SMM, KG", "P", {})]


def one(label, cond, ov, rho, seed):
    g = SMMHAITModel(cond, seed=seed, cfg=load_config(overrides={**ov, "decision": {"rho": rho}})).run()
    return {"label": label, "rho": rho, "seed": seed, "success": g["success"].mean(), "time": g["time"].mean(),
            "rounds": g["rounds"].mean(), "reevaluated": g["reevaluated"].mean(),
            "mismatch": (g["alpha0"] < load_config()["alignment"]["tau"]).mean(),
            "items_created": g["n_items"].iloc[-1], "validated_end": g["n_validated"].iloc[-1],
            "item_used": g["item_used"].mean()}


if __name__ == "__main__":
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0]
    seeds = range(lo, lo + 10)
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(l, c, o, r, s)
                                                 for l, c, o in RUNS for r in (0.4, 0.8) for s in seeds)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "dev_kg_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    print(df.groupby(["rho", "label"]).agg(["mean", "std"]).drop(columns="seed").round(3).to_string())
