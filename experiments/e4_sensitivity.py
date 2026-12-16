"""E4: sensitivity analysis of the proposed model P over the ODD §7 parameter ranges.

Step 1, Morris elementary effects (screening): mu* (overall influence) and sigma (non-linearity /
interactions) for every parameter. Step 2, Sobol indices (S1, ST) for the four most influential
parameters from step 1.

  python experiments/e4_sensitivity.py --method morris --r 20 --seeds 3          # evaluation seeds
  python experiments/e4_sensitivity.py --method morris --r 4 --seeds 1 --dev     # pipeline check
  python experiments/e4_sensitivity.py --method sobol --params tau rho kappa p_check --N 256 --seeds 3

Each sampled parameter vector is run with the same seeds (common random numbers), and the metric is
averaged over those seeds. eta_h and eta_a are sampled as eta_total in [0, 1] and eta_share in [0, 1]
(eta_h = share * total, eta_a = (1 - share) * total), so that eta_h + eta_a <= 1 always holds and
each rate still covers 0-0.6 of the ODD range (and beyond, up to 1).
Integer parameters are rounded. Writes results/<final|dev_final>/E4/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from SALib.analyze import morris as morris_analyze
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import morris as morris_sample
from SALib.sample import sobol as sobol_sample

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

# name, config section, key (None = derived), low, high, integer?   -- ranges from ODD §7
PARAMS = [
    ("tau", "alignment", "tau", 0.0, 0.95, False),
    ("eta_total", "alignment", None, 0.0, 1.0, False),
    ("eta_share", "alignment", None, 0.0, 1.0, False),
    ("r_max", "alignment", "r_max", 1, 5, True),
    ("c_comm", "alignment", "c_comm", 0.5, 5.0, False),
    ("theta", "use_case_2", "theta", 0.5, 0.99, False),
    ("c_clar", "use_case_2", "c_clar", 1.0, 10.0, False),
    ("kappa", "trust", "kappa", 0.01, 0.5, False),
    ("t0", "trust", "t0", 0.1, 0.9, False),
    ("p_min", "decision", "p_min", 0.2, 0.6, False),
    ("p_check", "decision", "p_check", 0.4, 0.8, False),
    ("rho", "decision", "rho", 0.0, 0.8, False),
    ("c_reassign", "decision", "c_reassign", 1.0, 10.0, False),
    ("c_check", "decision", "c_check", 1.0, 10.0, False),
    ("k_cand", "decision", "k_cand", 1, 6, True),
    ("alpha", "knowledge_update", "alpha", 0.01, 0.2, False),
    ("beta", "knowledge_update", "beta", 0.01, 0.2, False),
    ("gamma", "knowledge_update", "gamma", 0.01, 0.2, False),
    ("delta", "knowledge_update", "delta", 0.01, 0.2, False),
    ("c_ext", "knowledge_graph", "c_ext", 1.0, 10.0, False),
    ("lambda_max", "knowledge_graph", "lambda_max", 0.0, 1.0, False),
    ("v_min", "knowledge_graph", "v_min", 1, 10, True),
    ("v_tol", "knowledge_graph", "v_tol", 0.0, 0.15, False),
    ("epsilon_ext", "knowledge_graph", "epsilon_ext", 0.0, 1.0, False),
]
BY_NAME = {p[0]: p for p in PARAMS}


def problem(names):
    return {"num_vars": len(names), "names": list(names),
            "bounds": [[BY_NAME[n][3], BY_NAME[n][4]] for n in names]}


def to_overrides(names, x):
    """Map one sampled vector to nested config overrides (unsampled parameters keep their defaults)."""
    ov = {}
    vals = dict(zip(names, x))
    for n, v in vals.items():
        _, sec, key, lo, hi, is_int = BY_NAME[n]
        if key is None:
            continue
        ov.setdefault(sec, {})[key] = int(round(v)) if is_int else float(v)
    if "eta_total" in vals or "eta_share" in vals:
        d = load_config()["alignment"]
        total = vals.get("eta_total", d["eta_h"] + d["eta_a"])
        share = vals.get("eta_share", d["eta_h"] / (d["eta_h"] + d["eta_a"]))
        ov.setdefault("alignment", {}).update({"eta_h": float(share * total), "eta_a": float((1 - share) * total)})
    return ov


def evaluate(i, names, x, seeds):
    ov = to_overrides(names, x)
    cfg = load_config(overrides=ov)
    succ, time = [], []
    for s in seeds:
        log = SMMHAITModel("P", seed=s, cfg=cfg).run()
        succ.append(log["success"].mean())
        time.append(log["time"].mean())
    return {"i": i, **dict(zip(names, x)), "success": float(np.mean(succ)), "time": float(np.mean(time))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["morris", "sobol"], required=True)
    ap.add_argument("--r", type=int, default=20, help="Morris trajectories")
    ap.add_argument("--N", type=int, default=256, help="Sobol base sample size")
    ap.add_argument("--params", nargs="*", default=None, help="Sobol: parameter names (default: all)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0] if args.dev else cfg["run"]["seeds"][0]
    seeds = list(range(lo, lo + args.seeds))
    out = ROOT / "results" / ("dev_final" if args.dev else "final") / "E4"
    out.mkdir(parents=True, exist_ok=True)

    names = [p[0] for p in PARAMS] if args.method == "morris" else (args.params or [p[0] for p in PARAMS])
    prob = problem(names)
    if args.method == "morris":
        X = morris_sample.sample(prob, N=args.r, num_levels=4, seed=2026)
    else:
        X = sobol_sample.sample(prob, args.N, calc_second_order=False, seed=2026)
    rows = Parallel(n_jobs=cfg["run"]["n_jobs"])(delayed(evaluate)(i, names, x, seeds) for i, x in enumerate(X))
    res = pd.DataFrame(rows).sort_values("i")
    tag = f"{args.method}_{'_'.join(names) if args.method == 'sobol' else 'all'}"
    res.to_csv(out / f"{tag}_runs.csv", index=False)

    tables = []
    for metric in ["success", "time"]:
        Y = res[metric].values
        if args.method == "morris":
            si = morris_analyze.analyze(prob, X, Y, num_levels=4, seed=2026)
            t = pd.DataFrame({"parameter": names, "mu_star": si["mu_star"], "mu_star_conf": si["mu_star_conf"],
                              "sigma": si["sigma"], "mu": si["mu"]})
        else:
            si = sobol_analyze.analyze(prob, Y, calc_second_order=False, seed=2026)
            t = pd.DataFrame({"parameter": names, "S1": si["S1"], "S1_conf": si["S1_conf"],
                              "ST": si["ST"], "ST_conf": si["ST_conf"]})
        t.insert(0, "metric", metric)
        tables.append(t)
    idx = pd.concat(tables, ignore_index=True)
    idx.to_csv(out / f"{tag}_indices.csv", index=False)
    key = "mu_star" if args.method == "morris" else "ST"
    print(idx.sort_values(["metric", key], ascending=[True, False]).round(4).to_string())
    print(f"\n{len(X)} parameter vectors x {len(seeds)} seeds -> {out}")


if __name__ == "__main__":
    main()
