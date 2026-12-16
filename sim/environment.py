"""Environment: the structural response model that produces task outcomes (ODD §5.1).

It calls the *same functions* as the dataset generator (`sample_state`, `execute_task`), so the
simulation and the released dataset rest on one set of assumptions. Nothing here gives the AI an
advantage: the AI does not execute tasks (the 0.9x / +5 rules of the submitted paper are gone).
The hidden worker traits stay inside this class; agents never read them.
"""
import importlib.util

import numpy as np

from sim.config import ROOT
from sim.data import load_hidden_workers

_spec = importlib.util.spec_from_file_location("generate_dataset", ROOT / "data" / "generator" / "generate_dataset.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

STATE_COLUMNS = {"fatigue": "FatigueLevel", "motivation": "MotivationalLevel", "stress": "StressLevel",
                 "comm": "CommunicationFrequency", "collab": "CollaborationScore",
                 "feedback": "FeedbackResponseTime"}
INITIAL_EMA = {"Novice": 0.25, "Intermediate": 0.45, "Expert": 0.65}   # as in the generator


class Environment:
    def __init__(self, df_hist, seed, traits_path=None):
        self.workers, self.params, self.k_all = load_hidden_workers(traits_path)
        self.rng = np.random.default_rng(seed)
        # Worker history at the start of the test period, replayed from the training log.
        self.history = {}
        for hid, w in self.workers.items():
            g = df_hist[df_hist["HumanID"] == hid]
            ema = INITIAL_EMA[w["ExperienceLevel"]]
            for s in g["success"]:
                ema = 0.8 * ema + 0.2 * s
            self.history[hid] = {"n": len(g), "succ_ema": ema, "acc_hist": list(g["HumanAccuracy"])}

    def observed_state(self, row):
        """Pre-task state of the requested worker, as logged in the dataset."""
        return {k: int(row[c]) for k, c in STATE_COLUMNS.items()}

    def counterfactual_state(self, worker_id, row):
        """Pre-task state of another worker who would do this task instead (reassignment)."""
        w = self.workers[worker_id]
        return gen.sample_state(w, self.history[worker_id], row["hours_in"], row["TaskType"],
                                row["TaskComplexity"], row["KnowledgeType"], row["WorkingConditions"],
                                self.rng, self.k_all)

    def execute(self, worker_id, state, row, tacit_penalty_factor=1.0):
        """Sample the outcome of worker_id doing task `row` and update that worker's history."""
        w = self.workers[worker_id]
        h = self.history[worker_id]
        res = gen.execute_task(w, h["n"], state, row["TaskType"], row["TaskComplexity"], row["KnowledgeType"],
                               row["WorkingConditions"], row["ToolsUsed"], self.rng, self.params,
                               tacit_penalty_factor=tacit_penalty_factor)
        h["n"] += 1
        h["acc_hist"].append(res["accuracy"])
        h["succ_ema"] = 0.8 * h["succ_ema"] + 0.2 * res["success"]
        return res

    def experience(self, worker_id):
        return self.workers[worker_id]["ExperienceLevel"]
