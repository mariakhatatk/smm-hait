"""Precompute G1 (LLM task interpretation) or I1 (embedding) for all 1,050 requests and save them.

The simulation never calls the LLM itself; it reads these files, so every seed and condition sees exactly
the same interpretations and the results can be reproduced without a GPU.

Usage:
  python experiments/llm_precompute_g1.py --model gemma4:e4b
  python experiments/llm_precompute_g1.py --embedding nomic-embed-text
Output: llm/outputs/g1_<model>.csv   (Task, field values, confidences, valid, latency summary in .json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm.client import OllamaClient  # noqa: E402
from llm.embedding import EmbeddingInterpreter  # noqa: E402
from llm.tasks import FIELDS, PROMPT_VERSION, g1_interpret  # noqa: E402
from sim.config import ROOT, load_config  # noqa: E402
from sim.data import temporal_split  # noqa: E402
from sim.model import data_paths, load_with_requests  # noqa: E402

OUT = ROOT / "llm" / "outputs"


def safe(name):
    return name.replace(":", "_").replace("/", "_")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--embedding")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests (smoke test)")
    ap.add_argument("--heldout", action="store_true", help="read the held-out-wording requests (E6 fair test)")
    ap.add_argument("--data-dir", default=None, help="a generated variant folder (E3); output goes to <dir>/llm/")
    args = ap.parse_args()
    cfg = load_config()
    paths = data_paths(args.data_dir) if args.data_dir else None
    df = load_with_requests(paths=paths)
    if args.heldout:                           # same tasks, paraphrased requests with new vocabulary
        held = pd.read_csv(ROOT / "data" / "task_requests_heldout.csv")[["Task", "request"]]
        df = df.drop(columns="request").merge(held, on="Task", how="left", validate="one_to_one")
    if args.limit:
        df = df.head(args.limit)
    out_dir = paths["llm"] if paths else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.model:
        client = OllamaClient(args.model, host=cfg["llm"]["host"], temperature=cfg["llm"]["temperature"],
                              seed=cfg["llm"]["seed"], think=cfg["llm"]["think"])
        rows, n_cached = [], 0
        for task, text in zip(df["Task"], df["request"]):
            fields, conf, valid, cached = g1_interpret(client, text)
            n_cached += cached
            rows.append({"Task": task, **{f: fields[f] for f in FIELDS},
                         **{f"conf_{f}": conf[f] for f in FIELDS}, "valid": valid})
        name, digest, kind = args.model, client.model_digest(), "llm"
    else:
        client = OllamaClient(args.embedding, host=cfg["llm"]["host"])
        hist, _ = temporal_split(load_with_requests(paths=paths), cfg["run"]["split_date"])   # prototypes: base wording only
        interp = EmbeddingInterpreter(client, hist["request"], hist)
        read = interp.interpret_many(df["request"])
        rows = [{"Task": t, **r, "valid": True} for t, r in zip(df["Task"], read)]
        name, digest, kind, n_cached = args.embedding, client.model_digest(), "embedding", 0

    out = pd.DataFrame(rows)
    tag = "_heldout" if args.heldout else ""
    path = out_dir / f"g1_{safe(name)}{tag}.csv"
    out.to_csv(path, index=False)
    truth = df.set_index("Task")
    acc = {f: float((out.set_index("Task")[f] == truth.loc[out["Task"], f].fillna("None").values).mean()) for f in FIELDS}
    meta = {"model": name, "digest": digest, "kind": kind, "prompt_version": PROMPT_VERSION if kind == "llm" else None,
            "n": len(out), "valid_share": float(out["valid"].mean()), "cached_replies": int(n_cached),
            "wall_seconds": round(time.time() - t0, 1), "accuracy_all_rows": acc}
    meta["requests"] = "heldout" if args.heldout else "base"
    meta["data_dir"] = str(args.data_dir) if args.data_dir else "released dataset"
    (out_dir / f"g1_{safe(name)}{tag}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
