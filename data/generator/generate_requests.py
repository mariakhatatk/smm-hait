"""Free-text task requests for Use Case 2 (ODD §5.2).

Each task row gets one short request written as an operator or planner would write it, produced by a
hand-written template grammar with three registers (formal work order, operator shorthand, incomplete
request) and synonym lists. Each attribute is dropped with probability 0.2. The dataset row is the
ground truth. A few phrases are deliberately ambiguous for keyword matching (e.g., "not too complex",
"setup and inspection of fixtures"), as real requests are.

Output: data/task_requests.csv (Task, request, register, dropped). Deterministic for a given seed.
Usage:  python generate_requests.py --seed 2026
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TYPE = {
    "Physical": ["assembly of the sub-module", "assemble the housing", "fit and mount the bracket",
                 "mount the gearbox cover", "assembly job on line 2"],
    "Cognitive": ["quality inspection of the batch", "inspect the parts for defects", "check tolerances on the CNC parts",
                  "defect classification", "review CNC parameters"],
    "Mixed": ["machine setup", "changeover to the new variant", "retool the press", "setup and inspection of fixtures",
              "line changeover"],
}
COMPLEXITY = {
    "Easy": ["simple", "routine", "quick", "easy"],
    "Medium": ["standard", "moderate", "normal", "not too complex"],
    "Hard": ["complex", "difficult", "tricky", "non-standard"],
}
KNOWLEDGE = {
    "Explicit": ["follow the SOP", "per the manual", "documented procedure", "as in the spec sheet"],
    "Implicit": ["the usual way", "as we normally do it", "from experience", "like last time"],
    "Tacit": ["needs a feel for it", "by touch", "expert judgement needed", "hard to explain, just know it"],
}
TOOLS = {
    "Software": ["on the MES terminal", "using the inspection software"],
    "Tools": ["with hand tools", "torque wrench needed"],
    "None": [""],
}


# Held-out vocabulary (written by hand on 19 Nov 2026 for the fair reading test, E6). Same meaning and the
# same list lengths as above, so every held-out request is a paraphrase of its base request (identical
# register, dropped fields and phrase index). It contains none of the keyword reader's (I0) keywords;
# a test checks this.
HELDOUT = {
    "TYPE": {
        "Physical": ["put together the motor casing", "join the frame parts", "bolt the panel onto the chassis",
                     "build up the gear unit", "attach the cover plate"],
        "Cognitive": ["examine the batch for flaws", "measure the machined parts against limits",
                      "verify the surface finish", "sort scrap from good parts", "audit the lathe settings"],
        "Mixed": ["switch the line to the new product", "prepare the machine for the next run", "swap the press dies",
                  "re-rig the station and verify the jigs", "convert the cell to variant B"],
    },
    "COMPLEXITY": {
        "Easy": ["straightforward", "basic", "light", "no-brainer"],
        "Medium": ["average", "typical", "middling", "regular"],
        "Hard": ["demanding", "intricate", "challenging", "awkward"],
    },
    "KNOWLEDGE": {
        "Explicit": ["work instruction available", "checklist on the station", "written steps provided",
                     "follow the drawing"],
        "Implicit": ["how we always do it", "habit of the team", "same as yesterday", "practiced drill"],
        "Tacit": ["needs a trained eye", "go by the sound", "only the old hands know", "you sense it in your fingers"],
    },
    "TOOLS": {
        "Software": ["via the planning app", "on the tablet terminal"],
        "Tools": ["with spanners", "impact driver needed"],
        "None": [""],
    },
}
BASE = {"TYPE": TYPE, "COMPLEXITY": COMPLEXITY, "KNOWLEDGE": KNOWLEDGE, "TOOLS": TOOLS}


def phrase(options, rng):
    return options[rng.integers(len(options))]


def make_request(row, rng, p_drop=0.2, vocab=None):
    v = vocab or BASE
    tool = row["ToolsUsed"] if isinstance(row["ToolsUsed"], str) else "None"
    parts = {
        "type": phrase(v["TYPE"][row["TaskType"]], rng),
        "complexity": phrase(v["COMPLEXITY"][row["TaskComplexity"]], rng),
        "knowledge": phrase(v["KNOWLEDGE"][row["KnowledgeType"]], rng),
        "tools": phrase(v["TOOLS"][tool], rng),
    }
    register = ["formal", "shorthand", "incomplete"][rng.integers(3)]
    drop_p = p_drop * (2 if register == "incomplete" else 1)
    dropped = [k for k in ["complexity", "knowledge", "tools"] if rng.random() < drop_p]
    for k in dropped:
        parts[k] = ""
    if register == "formal":
        text = f"Work order: {parts['type']}. {parts['complexity'].capitalize()} task. {parts['knowledge'].capitalize()}. {parts['tools']}"
    elif register == "shorthand":
        text = f"{parts['complexity']} {parts['type']}, {parts['knowledge']} {parts['tools']}"
    else:
        text = f"{parts['type']} {parts['complexity']} {parts['tools']}"
    text = " ".join(t for t in text.replace(" .", "").split() if t not in {".", ","})
    return text.strip(" ,."), register, ";".join(dropped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    here = Path(__file__).resolve().parent.parent
    ap.add_argument("--data", default=str(here / "smm_task_performance_v2.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--vocab", choices=["base", "heldout"], default="base")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(here / ("task_requests.csv" if args.vocab == "base" else "task_requests_heldout.csv"))
    vocab = BASE if args.vocab == "base" else HELDOUT
    df = pd.read_csv(args.data)
    rng = np.random.default_rng(args.seed)
    rows = []
    for _, r in df.iterrows():
        text, register, dropped = make_request(r, rng, vocab=vocab)
        rows.append({"Task": r["Task"], "request": text, "register": register, "dropped": dropped})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} requests -> {args.out}")


if __name__ == "__main__":
    main()
