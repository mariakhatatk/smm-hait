"""E7 engineering cost and scaling (ODD §8.3, answers R4.11; decided 18 Nov 2026).

The proposed model P on teams of 20 (released data), 50, 100 and 200 workers (generated with the same
composition proportions). Measures wall-clock time per task decision (including AI retraining), the
size of the SMM knowledge graph, and the time of one knowledge-item lookup. LLM latency per request is
measured separately in E6 (it does not depend on team size). Keyword interpreter for timing.

  python experiments/e7_scaling.py             # 3 evaluation seeds per size (after the design lock)
  python experiments/e7_scaling.py --dev       # development dry run (1 seed)
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.config import ROOT, load_config  # noqa: E402
from sim.kg import pattern_of  # noqa: E402
from sim.model import SMMHAITModel  # noqa: E402

SIZES = [(20, None), (50, "e7_n50"), (100, "e7_n100"), (200, "e7_n200")]


def one(n, variant, seed):
    d = ROOT / "data" / "variants" / variant if variant else None
    # keyword reader for timing: the LLM reading is precomputed, its latency is reported separately (E6)
    cfg = load_config(overrides={"use_case_2": {"interpreter": "keyword"}})
    m = SMMHAITModel("P", seed=seed, cfg=cfg, data_dir=d)
    t0 = time.perf_counter()
    log = m.run()
    wall = time.perf_counter() - t0
    pats = [pattern_of(r) for r in m.test.head(200).to_dict("records")]
    t1 = time.perf_counter()
    for _ in range(5):
        for p in pats:
            m.kg.validated_item(p)
    lookup_us = (time.perf_counter() - t1) / (5 * len(pats)) * 1e6
    return {"workers": n, "seed": seed, "tasks": len(log), "wall_s": wall, "ms_per_task": wall / len(log) * 1000,
            "kg_triples": m.kg.n_triples, "kg_nodes": m.kg.g.number_of_nodes(), "items": len(m.kg.items),
            "item_lookup_us": lookup_us, "success": log["success"].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    lo = cfg["run"]["dev_seeds"][0] if args.dev else cfg["run"]["seeds"][0]
    seeds = [lo] if args.dev else list(range(lo, lo + 3))
    out = ROOT / "results" / ("dev_final" if args.dev else "final") / "E7"
    out.mkdir(parents=True, exist_ok=True)
    rows = [one(n, v, s) for n, v in SIZES for s in seeds]     # sequential: timing must not compete for cores
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_run.csv", index=False)
    print(df.groupby("workers").mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
