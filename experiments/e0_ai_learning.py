"""E0: does the AI agent learn? (answers R6.4; evidence for Algorithm 1 lines 5-7 and 14)

Writes raw per-seed results to results/e0_ai_learning/. Figures are made by figures/fig_ai_learning.py.

(a) learning curve: Random Forest trained on the first n tasks of Jan-Jun 2023 (chronological),
    evaluated on all Jul-Dec 2023 tasks (unseen, later in time).
(b) over time: predictions for Jul-Dec tasks made before each task happened, with the model
    retrained every 50 tasks on all past tasks (expanding window) vs trained once on Jan-Jun.
(c) label-shuffle control: the same model trained on Jan-Jun with the success labels randomly permuted
    (features unchanged), evaluated on the true Jul-Dec labels. If the AI learns real patterns, this
    control must fall to chance (AUC about 0.5) while the real model stays well above it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.ai_learning import RiskModel, online_predictions  # noqa: E402
from sim.config import ROOT, load_config  # noqa: E402
from sim.data import load_tasks, temporal_split  # noqa: E402

OUT = ROOT / "results" / "e0_ai_learning"
SIZES = [50, 100, 200, 300, 400, None]     # None = all Jan-Jun tasks


def curve_one_seed(seed, hist, test, cfg):
    rows = []
    for n in SIZES:
        train = hist if n is None else hist.iloc[:n]
        p = RiskModel(cfg, seed).fit(train).predict(test)
        rows.append({"seed": seed, "n_train": len(train), "auc": roc_auc_score(test["success"], p),
                     "accuracy": accuracy_score(test["success"], p >= 0.5),
                     "brier": brier_score_loss(test["success"], p)})
    return rows


def over_time_one_seed(seed, hist, test, cfg):
    online = online_predictions(hist, test, cfg, seed)
    static = RiskModel(cfg, seed).fit(hist).predict(test)
    return pd.DataFrame({"seed": seed, "task_index": np.arange(len(test)), "start": test["start"].values,
                         "y": test["success"].values, "p_online": online, "p_static": static})


def shuffle_one_seed(seed, hist, test, cfg):
    """Label-shuffle control (permutation of y within the training data, seeded)."""
    shuffled = hist.copy()
    shuffled["success"] = np.random.default_rng(seed).permutation(hist["success"].values)
    rows = []
    for kind, train in [("real labels", hist), ("shuffled labels", shuffled)]:
        p = RiskModel(cfg, seed).fit(train).predict(test)
        rows.append({"seed": seed, "training": kind, "auc": roc_auc_score(test["success"], p),
                     "accuracy": accuracy_score(test["success"], p >= 0.5),
                     "brier": brier_score_loss(test["success"], p)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="development seeds, results/dev_e0_ai_learning/")
    args = ap.parse_args()
    cfg = load_config()
    lo, hi = cfg["run"]["dev_seeds"] if args.dev else cfg["run"]["seeds"]
    seeds = range(lo, hi + 1)
    out = ROOT / "results" / "dev_e0_ai_learning" if args.dev else OUT
    hist, test = temporal_split(load_tasks(), cfg["run"]["split_date"])
    out.mkdir(parents=True, exist_ok=True)

    sh = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(shuffle_one_seed)(s, hist, test, cfg) for s in seeds)
    sh = pd.DataFrame([r for rows in sh for r in rows])
    sh.to_csv(out / "shuffle_control.csv", index=False)
    print(sh.groupby("training")[["auc", "accuracy", "brier"]].agg(["mean", "std"]).round(3))

    curve = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(curve_one_seed)(s, hist, test, cfg) for s in seeds)
    pd.DataFrame([r for rows in curve for r in rows]).to_csv(out / "learning_curve.csv", index=False)

    over = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(over_time_one_seed)(s, hist, test, cfg) for s in seeds)
    pd.concat(over).to_csv(out / "over_time.csv", index=False)

    lc = pd.read_csv(out / "learning_curve.csv")
    print(lc.groupby("n_train")[["auc", "accuracy", "brier"]].agg(["mean", "std"]).round(3))
    ot = pd.read_csv(out / "over_time.csv")
    for col in ["p_online", "p_static"]:
        aucs = ot.groupby("seed").apply(lambda g: roc_auc_score(g["y"], g[col]), include_groups=False)
        print(f"{col}: test AUC mean {aucs.mean():.3f} (sd {aucs.std():.3f}); "
              f"majority-class accuracy {max(test['success'].mean(), 1 - test['success'].mean()):.3f}")


if __name__ == "__main__":
    main()
