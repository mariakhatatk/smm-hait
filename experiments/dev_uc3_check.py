"""Development check of Use Case 3, expert departure (DEVELOPMENT seeds 100-109; not a reported result).

Design as pre-specified for E9 (ODD §1.4, §8.3): P vs B1, B2 and P without externalization;
epsilon_ext in {0, 0.3}; targeted vs random departure. Metrics per run:
  pre / post   task success before and after the departure (test period)
  tacit_post   success of Novice/Intermediate executors on tacit/implicit tasks after the departure
  recovery     tasks after the departure until the 30-task rolling success first reaches the lower
               bound of the pre-departure 95% CI (NaN if it never does)
Writes results/dev_uc3_check/summary.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

RUNS = [("P, eps=0.3", "P", {}, 0.3), ("P, eps=0", "P", {}, 0.0),
        ("P -externalization", "P", {"externalize": False}, 0.3),
        ("B1 No SMM", "B1", {}, 0.3), ("B2 Static SMM", "B2", {}, 0.3)]
WINDOW = 30


def recovery(log):
    pre = log[~log["after_departure"]]["success"]
    p, n = pre.mean(), len(pre)
    lower = p - 1.96 * np.sqrt(p * (1 - p) / n)
    post = log[log["after_departure"]]["success"].astype(float).reset_index(drop=True)
    roll = post.rolling(WINDOW).mean()
    hit = roll[roll >= lower]
    return float(hit.index[0] + 1) if len(hit) else np.nan


def one(label, cond, flags, eps, selection, seed):
    ov = {"use_case_3": {"active": True, "selection": selection}, "knowledge_graph": {"epsilon_ext": eps}}
    log = SMMHAITModel(cond, seed=seed, cfg=load_config(overrides=ov), flags=flags).run()
    post = log[log["after_departure"]]
    tac = post[post["knowledge_type"].isin(["Tacit", "Implicit"]) & (post["experience_exec"] != "Expert")]
    return {"label": label, "selection": selection, "seed": seed,
            "pre": log.loc[~log["after_departure"], "success"].mean(), "post": post["success"].mean(),
            "tacit_post": tac["success"].mean(), "recovery": recovery(log), "time_post": post["time"].mean(),
            "items_used_post": post["item_used"].mean(), "validated_end": log["n_validated"].iloc[-1]}


if __name__ == "__main__":
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0]
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(*r, sel, s) for r in RUNS
                                                 for sel in ("most_tacit_episodes", "random")
                                                 for s in range(lo, lo + 10))
    df = pd.DataFrame(rows)
    df["change"] = df["post"] - df["pre"]
    out = ROOT / "results" / "dev_uc3_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    cols = ["pre", "post", "change", "tacit_post", "recovery", "time_post", "items_used_post", "validated_end"]
    print(df.groupby(["selection", "label"])[cols].mean().round(3).to_string())
    print("\nrecovery: share of runs that recovered:",
          df.assign(rec=df["recovery"].notna()).groupby(["selection", "label"])["rec"].mean().round(2).to_dict())
