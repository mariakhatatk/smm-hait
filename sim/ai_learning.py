"""AI learning (Algorithm 1, lines 5-7 and 14; ODD §2.2).

Replaces the submitted version's degenerate training (y_train = [1]) and the prescribed
0.9x / +5 rules. The AI learns only from pre-task features of tasks that have already happened.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from sim.data import PRE_TASK_FEATURES, build_features


class RiskModel:
    """Random Forest that predicts P(success) of a task from pre-task features."""

    def __init__(self, cfg, seed):
        self.cfg = cfg["ai_learning"]
        self.seed = seed
        self.clf = None
        self.n_train = 0

    def fit(self, rows, columns=PRE_TASK_FEATURES):
        X = build_features(rows, columns)          # raises LeakageError on forbidden columns
        y = rows["success"].values
        if len(np.unique(y)) < 2:
            raise ValueError("training data must contain both successes and failures")
        self.clf = RandomForestClassifier(n_estimators=self.cfg["n_estimators"],
                                          min_samples_leaf=self.cfg["min_samples_leaf"],
                                          class_weight=self.cfg["class_weight"],
                                          random_state=self.seed, n_jobs=1)
        self.clf.fit(X.values, y)
        self.columns = list(columns)
        self.n_train = len(rows)
        return self

    def predict(self, rows):
        X = build_features(rows, self.columns)
        return self.clf.predict_proba(X.values)[:, 1]


class TeammateModel:
    """Bayesian Beta-Bernoulli model of each worker's success per task type (ODD §2.2)."""

    def __init__(self, cfg):
        self.prior = tuple(cfg["ai_learning"]["beta_prior"])
        self.ab = {}

    def init_from(self, rows):
        for (w, t), g in rows.groupby(["HumanID", "TaskType"]):
            s = int(g["success"].sum())
            self.ab[(w, t)] = [self.prior[0] + s, self.prior[1] + len(g) - s]
        return self

    def mean(self, worker, task_type):
        a, b = self.ab.get((worker, task_type), list(self.prior))
        return a / (a + b)

    def update(self, worker, task_type, success):
        a, b = self.ab.setdefault((worker, task_type), list(self.prior))
        self.ab[(worker, task_type)] = [a + int(success), b + 1 - int(success)]


def online_predictions(df_hist, df_test, cfg, seed):
    """Expanding-window retraining every `retrain_every` tasks (Algorithm 1, line 14).

    Returns the predicted P(success) for every test task, made before that task happened.
    """
    every = cfg["ai_learning"]["retrain_every"]
    seen = df_hist.copy()
    preds = np.empty(len(df_test))
    for start in range(0, len(df_test), every):
        block = df_test.iloc[start:start + every]
        model = RiskModel(cfg, seed).fit(seen)
        preds[start:start + len(block)] = model.predict(block)
        seen = pd.concat([seen, block], ignore_index=True)
    return preds
