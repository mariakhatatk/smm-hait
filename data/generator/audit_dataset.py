"""Audit a task-performance CSV for the problems found in the original dataset.

Usage: python audit_dataset.py <csv> [<csv> ...]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

TEAMING = ["KnowledgeType", "CommunicationFrequency", "CollaborationScore", "FeedbackResponseTime",
           "LearningCurve", "MotivationalLevel", "TaskType", "WorkingConditions", "ToolsUsed", "SkillLevel"]
PRE_TASK = ["ExperienceLevel", "TaskType", "TaskComplexity", "StressLevel", "MotivationalLevel", "FatigueLevel",
            "CommunicationFrequency", "FeedbackResponseTime", "CollaborationScore", "WorkingConditions",
            "ToolsUsed", "ConfidenceLevel", "EmotionalState", "SkillLevel", "KnowledgeType",
            "PerformanceTrend", "LearningCurve"]


def cv_auc(df, cols, y, groups):
    X = pd.get_dummies(df[cols].fillna("None"), dtype=float)
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0)
    proba = cross_val_predict(clf, X, y, cv=GroupKFold(5), groups=groups, method="predict_proba")[:, 1]
    return roc_auc_score(y, proba)


def audit(path):
    df = pd.read_csv(path)
    y = (df["TaskOutcome"] == "Success").astype(int).values
    g = df["HumanID"].values
    print(f"\n=== {path}  ({df.shape[0]} rows x {df.shape[1]} cols) ===")
    print(f"success rate                         : {y.mean():.3f}")

    # 1. leakage
    for c in ["FocusLevel", "SatisfactionLevel"]:
        ct = pd.crosstab(df[c], df["TaskOutcome"], normalize="index").round(2)
        print(f"P(Success | {c:17s})        : {dict(ct['Success'])}")
    tree = DecisionTreeClassifier(max_depth=1).fit(df[["HumanAccuracy"]], y)
    print(f"one-threshold rule on accuracy acc.  : {tree.score(df[['HumanAccuracy']], y):.3f}")

    # 2. signal of teaming variables (worker-grouped CV, so no person leaks across folds)
    print(f"AUC teaming/SMM vars only            : {cv_auc(df, TEAMING, y, g):.3f}")
    print(f"AUC experience + complexity only     : {cv_auc(df, ['ExperienceLevel', 'TaskComplexity'], y, g):.3f}")
    print(f"AUC all pre-task vars                : {cv_auc(df, PRE_TASK, y, g):.3f}")
    print("mean accuracy by KnowledgeType      :", df.groupby("KnowledgeType")["HumanAccuracy"].mean().round(1).to_dict())
    for kt, sub in df.groupby("KnowledgeType"):
        r = np.corrcoef(sub["CommunicationFrequency"], sub["HumanAccuracy"])[0, 1]
        print(f"   corr(Communication, Accuracy) | {kt:8s}: {r:+.3f}")

    # 3. learning over time
    d = df.copy()
    d["start"] = pd.to_datetime(d["TaskStartTime"])
    d["order"] = d.sort_values("start").groupby("HumanID").cumcount()
    d["acc_dm"] = d["HumanAccuracy"] - d.groupby("HumanID")["HumanAccuracy"].transform("mean")
    d["ord_dm"] = d["order"] - d.groupby("HumanID")["order"].transform("mean")
    print(f"within-worker corr(order, accuracy)  : {np.corrcoef(d['ord_dm'], d['acc_dm'])[0, 1]:+.3f}")
    for lvl, sub in d.groupby("ExperienceLevel"):
        print(f"   {lvl:12s}: {np.corrcoef(sub['ord_dm'], sub['acc_dm'])[0, 1]:+.3f}")

    # 4. worker identity
    n_lvls = df.groupby("HumanID")["ExperienceLevel"].nunique()
    print(f"workers with >1 ExperienceLevel      : {(n_lvls > 1).sum()} / {len(n_lvls)}")

    # 5. timestamps
    dur = (pd.to_datetime(df["TaskEndTime"]) - pd.to_datetime(df["TaskStartTime"])).dt.total_seconds() / 60
    print(f"end < start                          : {(dur < 0).mean():.1%}")
    print(f"corr(duration, CompletionTime)       : {np.corrcoef(dur, df['HumanCompletionTime'])[0, 1]:+.3f}")

    # 6. deterministic relations
    print(f"Fatigue == 11 - Motivation           : {(df['FatigueLevel'] == 11 - df['MotivationalLevel']).mean():.1%}")
    print(f"corr(Stress, Accuracy)               : {np.corrcoef(df['StressLevel'], df['HumanAccuracy'])[0, 1]:+.3f}")
    emo = df.groupby("EmotionalState")["StressLevel"].agg(["min", "max"]).to_dict("index")
    print("Stress range per EmotionalState     :", emo)
    print("ConfidenceLevel per Experience       :",
          pd.crosstab(df["ExperienceLevel"], df["ConfidenceLevel"]).to_dict("index"))
    print("Success rate per Experience          :", df.groupby("ExperienceLevel")["TaskOutcome"]
          .apply(lambda s: round((s == "Success").mean(), 3)).to_dict())
    print("Accuracy per Complexity (min/mean/max):",
          df.groupby("TaskComplexity")["HumanAccuracy"].agg(["min", "mean", "max"]).round(1).to_dict("index"))
    print("CompletionTime per Complexity        :",
          df.groupby("TaskComplexity")["HumanCompletionTime"].agg(["min", "mean", "max"]).round(1).to_dict("index"))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        audit(p)
