"""Exploratory run after step 4 (10 seeds): does SMM alignment help when the AI misreads requests?

NOT a reported result. Compares conditions with the keyword interpreter (I0, makes mistakes) and with
an oracle interpreter (always right). Also reports how well the AI's decision estimate separates
successes from failures (AUC of p_star), which is the mechanism through which alignment can help.
Writes results/e_step4_explore/{log.csv, summary.csv}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

OUT = ROOT / "results" / "e_step4_explore"
SEEDS = range(10)
RUNS = [  # label, condition, config overrides
    ("Human only", "B0", {}),
    ("No SMM", "B1", {}),
    ("Static SMM", "B2", {}),
    ("No repair", "no_repair", {}),
    ("Dynamic SMM, no KG", "P", {"knowledge_graph": {"enabled": False}}),
    ("Dynamic SMM", "P", {}),
    ("No SMM, oracle reading", "B1", {"use_case_2": {"interpreter": "oracle"}}),
    ("Dynamic SMM, oracle reading", "P", {"use_case_2": {"interpreter": "oracle"}}),
]


def one(label, condition, overrides, seed):
    log = SMMHAITModel(condition, seed=seed, cfg=load_config(overrides=overrides)).run()
    log["label"] = label
    return log


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    logs = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one)(l, c, o, s) for l, c, o in RUNS for s in SEEDS)
    log = pd.concat(logs, ignore_index=True)
    log.to_csv(OUT / "log.csv", index=False)

    def per_run(g):
        auc = roc_auc_score(g["raw_success"], g["p_star"]) if g["p_star"].notna().all() else np.nan
        return pd.Series({"success": g["success"].mean(), "time": g["time"].mean(), "overhead": g["overhead"].mean(),
                          "reading_ok": g["interp_ok"].mean(), "clarified": g["clarified"].mean(),
                          "reevaluated": g["reevaluated"].mean(), "rounds": g["rounds"].mean(),
                          "item_used": g["item_used"].mean(), "validated_end": g["n_validated"].iloc[-1],
                          "decision_auc": auc})
    summ = log.groupby(["label", "seed"]).apply(per_run, include_groups=False).reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)
    order = [r[0] for r in RUNS]
    print(summ.groupby("label").mean(numeric_only=True).drop(columns="seed").loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
