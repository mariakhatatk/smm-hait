"""Load the synthetic task log, split it in time, and build leakage-safe AI features (ODD §6.1)."""
import json

import numpy as np
import pandas as pd

from sim.config import ROOT

# Pre-task features: the only columns the AI may learn from (data/generator/data_dictionary.csv).
PRE_TASK_FEATURES = [
    "ExperienceLevel", "TaskType", "TaskComplexity", "StressLevel", "MotivationalLevel", "FatigueLevel",
    "CommunicationFrequency", "FeedbackResponseTime", "CollaborationScore", "WorkingConditions",
    "ToolsUsed", "ConfidenceLevel", "EmotionalState", "SkillLevel", "KnowledgeType",
    "PerformanceTrend", "LearningCurve",
]
# Columns measured during or after the task, or identifiers: never AI inputs.
FORBIDDEN_FEATURES = {
    "HumanAccuracy", "HumanEfficiency", "HumanCompletionTime", "TaskEndTime", "TaskOutcome",
    "SatisfactionLevel", "FocusLevel", "Task", "HumanID", "TaskStartTime",
}
# Fixed category lists, so that training and test matrices always have the same columns.
CATEGORIES = {
    "ExperienceLevel": ["Novice", "Intermediate", "Expert"],
    "TaskType": ["Cognitive", "Physical", "Mixed"],
    "TaskComplexity": ["Easy", "Medium", "Hard"],
    "WorkingConditions": ["Quiet", "Noisy", "Distracting"],
    "ToolsUsed": ["Software", "Tools", "None"],
    "ConfidenceLevel": ["Low", "Medium", "High"],
    "EmotionalState": ["Calm", "Frustrated", "Anxious"],
    "SkillLevel": ["Technical", "Problem-Solving", "None"],
    "KnowledgeType": ["Explicit", "Implicit", "Tacit"],
    "PerformanceTrend": ["Improving", "Stable", "Declining"],
}


def load_tasks(path=None):
    """Task log ordered by start time, with parsed timestamps and a success label."""
    df = pd.read_csv(path or ROOT / "data" / "smm_task_performance_v2.csv")
    df["ToolsUsed"] = df["ToolsUsed"].fillna("None")
    df["SkillLevel"] = df["SkillLevel"].fillna("None")
    df["start"] = pd.to_datetime(df["TaskStartTime"])
    df["success"] = (df["TaskOutcome"] == "Success").astype(int)
    df["hours_in"] = (df["start"] - df["start"].dt.normalize() - pd.Timedelta(hours=8)).dt.total_seconds() / 3600
    return df.sort_values("start", kind="stable").reset_index(drop=True)


def temporal_split(df, split_date):
    """History (training) = tasks before split_date; test = tasks on or after it (ODD §6.1)."""
    cut = pd.Timestamp(split_date)
    return df[df["start"] < cut].reset_index(drop=True), df[df["start"] >= cut].reset_index(drop=True)


def check_no_leakage(columns):
    bad = set(columns) & FORBIDDEN_FEATURES
    if bad:
        raise LeakageError(f"post-task or identifier columns passed to the AI: {sorted(bad)}")
    unknown = set(columns) - set(PRE_TASK_FEATURES)
    if unknown:
        raise LeakageError(f"columns not declared as pre-task features: {sorted(unknown)}")


class LeakageError(ValueError):
    """Raised when the AI would see information it could not have before the task (test V9)."""


def build_features(rows, columns=PRE_TASK_FEATURES):
    """One-hot encode categorical pre-task features with fixed category lists."""
    check_no_leakage(columns)
    parts = []
    for col in columns:
        if col in CATEGORIES:
            vals = rows[col].fillna("None")
            for cat in CATEGORIES[col]:
                parts.append(pd.Series((vals == cat).astype(float).values, name=f"{col}={cat}"))
        else:
            parts.append(pd.Series(rows[col].astype(float).values, name=col))
    return pd.concat(parts, axis=1)


def load_hidden_workers(path=None):
    """Hidden worker traits and generator parameters. For the Environment only (ODD §5.1)."""
    meta = json.loads((path or ROOT / "data" / "generation_params.json").read_text())
    workers = {}
    for w in meta["workers"]:
        workers[w["HumanID"]] = {k: (float(v) if k in ("ability", "learn_k", "comm_prop", "collab_prop",
                                                       "motivation_base", "stress_trait") else v)
                                 for k, v in w.items()}
    k_all = np.array([w["learn_k"] for w in workers.values()])
    return workers, meta["params"], k_all
