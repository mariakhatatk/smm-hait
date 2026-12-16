"""Final experiments of the paper (ODD §8.3). Run only after the design lock on EVALUATION seeds.

  python experiments/final.py --exp E1            # evaluation seeds 1000-1049 -> results/final/E1/
  python experiments/final.py --exp E1 --dev      # development seeds 100-109  -> results/dev_final/E1/

Experiments:
  E1  main comparison: P vs B0-B7
  E2  ablations of P
  E4  sensitivity, Morris elementary effects over the ODD §7 parameters (P)
  E5  held-out regimes H1 (unseen workers, 5 folds), H2 (unseen difficulty), H3 (reliability shift)
  E8  knowledge modelling: KG growth, item use, within-pattern mismatch before/after validation
  (E6 GenAI needs the LLM step; E3 regime map and E7 scaling need generated datasets and are pending.)
Every run writes its full per-task log; per-seed metrics and the statistics table are derived from it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import ABLATIONS, SMMHAITModel  # noqa: E402
from sim.stats import reference_vs_conditions  # noqa: E402

E1_CONDS = [("B0 Human only", "B0"), ("B1 No SMM", "B1"), ("B2 Static SMM", "B2"), ("B3 Rule-based", "B3"),
            ("B4 After-action review", "B4"), ("B5 Capability (static)", "B5"), ("B6 Bayesian teammate", "B6"),
            ("B7 Trust-based", "B7"), ("P Dynamic SMM", "P")]
METRICS = ["success", "time", "overhead", "rounds", "mismatch", "decision_auc", "checks", "reassigned",
           "tce", "gini_tasks", "novice_kh_gain"]
LOWER_IS_BETTER = {"time", "overhead", "mismatch", "tce", "gini_tasks"}


# ---------------- per-run metrics ----------------
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else 0.0


def run_metrics(log, cfg):
    m = {"success": log["success"].mean(), "time": log["time"].mean(), "overhead": log["overhead"].mean(),
         "rounds": log["rounds"].mean(), "checks": log["check"].mean(), "reassigned": log["reassigned"].mean()}
    a0 = log["alpha0"].dropna()
    m["mismatch"] = float((a0 < cfg["alignment"]["tau"]).mean()) if len(a0) else np.nan
    est = log.dropna(subset=["p_star"])
    m["decision_auc"] = (roc_auc_score(est["raw_success"], est["p_star"])
                         if len(est) == len(log) and est["raw_success"].nunique() == 2 else np.nan)
    if len(est) == len(log):
        correct = ((est["p_star"] >= 0.5) == est["raw_success"]).astype(float)
        m["tce"] = float((log["trust_exec"] - correct.rolling(cfg["trust"]["tce_window"], min_periods=10).mean()).abs().mean())
    else:
        m["tce"] = np.nan
    m["gini_tasks"] = gini(log["executor"].value_counts().values)
    nov = log[log["experience_exec"] == "Novice"]
    m["novice_kh_gain"] = float(nov["k_h_exec"].tail(50).mean() - nov["k_h_exec"].head(50).mean()) if len(nov) >= 100 else np.nan
    return m


def one_run(exp, label, cond, flags, overrides, seed, out_logs):
    cfg = load_config(overrides=overrides)
    log = SMMHAITModel(cond, seed=seed, cfg=cfg, flags=flags).run()
    log.insert(0, "label", label)
    log.to_csv(out_logs / f"{label.replace(' ', '_').replace('/', '-')}__{seed}.csv.gz", index=False)
    met = run_metrics(log, cfg)
    if exp == "E5" and cfg["heldout"]["mode"] == "unseen_workers":
        hw = log[log["heldout_worker"]]
        met["success_heldout_group"] = hw["success"].mean()
    if exp == "E5" and cfg["heldout"]["mode"] == "unseen_difficulty":
        met["success_heldout_group"] = log[log["complexity"] == "Hard"]["success"].mean()
    if exp == "E5" and cfg["heldout"]["mode"] == "reliability_shift":
        met["success_heldout_group"] = log.iloc[len(log) // 2:]["success"].mean()
    if exp == "E8":
        met.update(kg_metrics(log))
    return {"label": label, "seed": seed, **met}


def kg_metrics(log):
    tac = log[log["knowledge_type"].isin(["Tacit", "Implicit"])]
    out = {"items_created_end": log["n_items"].iloc[-1], "items_validated_end": log["n_validated"].iloc[-1],
           "coverage_last_q": tac.iloc[-len(tac) // 4:]["item_used"].mean() if len(tac) else np.nan,
           "externalized": log["externalized"].sum()}
    used, unused = log[log["item_used"]], log[~log["item_used"]]
    out["mismatch_with_item"] = (used["alpha0"] < 0.8).mean() if len(used) else np.nan
    out["mismatch_without_item"] = (unused["alpha0"] < 0.8).mean() if len(unused) else np.nan
    return out


# ---------------- experiment definitions: list of (label, condition, flags, overrides) ----------------
def runs_for(exp):
    if exp == "E1":
        return [(l, c, {}, {}) for l, c in E1_CONDS]
    if exp == "E2":
        return [("P Dynamic SMM", "P", {}, {})] + [(f"P {n}", c, fl, ov) for n, (c, fl, ov) in ABLATIONS.items()]
    if exp == "E5":
        out = []
        for lab, cond in [("P", "P"), ("B1", "B1"), ("B6", "B6"), ("B7", "B7")]:
            for k in range(5):
                out.append((f"{lab} H1 fold{k}", cond, {}, {"heldout": {"mode": "unseen_workers", "fold": k}}))
            out.append((f"{lab} H2", cond, {}, {"heldout": {"mode": "unseen_difficulty"}}))
            out.append((f"{lab} H3", cond, {}, {"heldout": {"mode": "reliability_shift"}}))
        return out
    if exp == "E8":
        return [("P Dynamic SMM", "P", {}, {}), ("P -KG structure", "P", {"kg_flat": True}, {}),
                ("P eps=0", "P", {}, {"knowledge_graph": {"epsilon_ext": 0.0}})]
    raise ValueError(exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E1", "E2", "E5", "E8"])
    ap.add_argument("--dev", action="store_true", help="development seeds (first 10) instead of evaluation seeds")
    args = ap.parse_args()
    cfg = load_config()
    lo, hi = cfg["run"]["dev_seeds"] if args.dev else cfg["run"]["seeds"]
    seeds = list(range(lo, lo + 10)) if args.dev else list(range(lo, hi + 1))
    out = ROOT / "results" / ("dev_final" if args.dev else "final") / args.exp
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    runs = runs_for(args.exp)
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(one_run)(args.exp, *r, s, logs) for r in runs for s in seeds)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "per_seed.csv", index=False)

    if args.exp in ("E1", "E2"):
        ref = "P Dynamic SMM"
        tables = [reference_vs_conditions(per_seed, m, ref, higher_is_better=m not in LOWER_IS_BETTER)
                  for m in ["success", "time", "decision_auc", "tce"]]
        stats = pd.concat(tables, ignore_index=True)
        stats.to_csv(out / "stats_vs_P.csv", index=False)
        print(stats[["metric", "condition", "condition_mean", "diff", "diff_lo", "diff_hi", "d_z", "test", "p_holm", "verdict"]]
              .round(4).to_string())
    summary = per_seed.drop(columns="seed").groupby("label").agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    print(per_seed.groupby("label")[["success", "time"]].mean().round(3).to_string())
    print(f"\n{len(runs)} configurations x {len(seeds)} seeds -> {out}")


if __name__ == "__main__":
    main()
