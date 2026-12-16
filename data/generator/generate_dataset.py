"""
Synthetic human-task performance dataset generator (v2) for the SMM / Human-AI teaming paper.

Same schema as the original realistic_task_performance_data.csv (27 columns, 1050 rows,
20 workers H001-H020, same categories and value ranges). What changed is HOW the values
are produced: every row now comes from an explicit, documented causal process.

Design principles
-----------------
1. Persistent workers: each worker has a fixed ExperienceLevel, a latent ability, a learning
   rate, a communication propensity, a motivation baseline, a stress trait and a skill.
2. Time-ordered tasks: each worker's tasks happen on real 2023 working days inside an
   08:00-16:00 shift; TaskEndTime = TaskStartTime + HumanCompletionTime (minutes).
3. Learning over time: performance improves with practice following an exponential
   learning curve (faster for novices, small for experts).
4. Teaming effects: communication and collaboration improve performance, and the effect is
   moderated by KnowledgeType (largest for tacit knowledge, smallest for explicit knowledge),
   which is the core assumption of the shared mental model idea.
5. No deterministic rules: every variable has noise; no column is a fixed function of another.
6. Measurement timing is explicit (see data_dictionary.csv). Post-task variables
   (TaskOutcome, SatisfactionLevel) must not be used as predictors of the outcome.

All coefficients are in PARAMS below and are written to generation_params.json.

Usage:  python generate_dataset.py --seed 2026 --out ../smm_task_performance_v2.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = {
    "n_workers": 20,
    "n_tasks": 1050,
    "worker_levels": {"Novice": 6, "Intermediate": 8, "Expert": 6},
    # latent performance score z (standardised units)
    "experience_effect": {"Novice": -0.55, "Intermediate": 0.0, "Expert": 0.55},
    "ability_sd": 0.25,
    "complexity_effect": {"Easy": 0.55, "Medium": 0.0, "Hard": -0.60},
    # learning curve: gain = G_max * (1 - exp(-k * n_prior_tasks))
    "practice_gain_max": {"Novice": 0.60, "Intermediate": 0.45, "Expert": 0.12},
    "learning_rate_range": {"Novice": [0.05, 0.09], "Intermediate": [0.03, 0.06], "Expert": [0.01, 0.03]},
    # teaming effects moderated by knowledge type (per 2.5 points on the 1-10 scale)
    "comm_effect": {"Tacit": 0.22, "Implicit": 0.13, "Explicit": 0.04},
    "collab_effect": {"Tacit": 0.22, "Implicit": 0.13, "Explicit": 0.04},
    "tacit_novice_penalty": -0.25,
    "feedback_delay_effect": -0.10,
    "stress_effect": -0.15,
    "focus_effect": 0.25,
    "skill_match_effect": 0.18,
    "tool_fit_effect": 0.12,
    "noise_sd": 0.45,
    # mapping latent score -> observed metrics
    "accuracy_mean": 65.0,
    "accuracy_scale": 13.0,
    "base_completion_time": {"Easy": 25.0, "Medium": 38.0, "Hard": 50.0},
    "physical_time_extra": 3.0,
    "time_z_scale": 0.15,
    "time_noise_sd": 0.15,
    # quality check that decides TaskOutcome
    "qc_threshold": 72.0,
    "qc_softness": 3.5,
    "overtime_penalty": 1.0,
}

TASK_TYPES = ["Cognitive", "Physical", "Mixed"]
COMPLEXITIES = ["Easy", "Medium", "Hard"]
CONDITIONS = ["Quiet", "Noisy", "Distracting"]
KNOWLEDGE = ["Explicit", "Implicit", "Tacit"]
LEVEL_IDX = {"Novice": 0, "Intermediate": 1, "Expert": 2}
CX_IDX = {"Easy": 0, "Medium": 1, "Hard": 2}


def clip_round(x, lo, hi):
    return int(np.clip(np.round(x), lo, hi))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_workers(rng, p):
    levels = sum(([lvl] * n for lvl, n in p["worker_levels"].items()), [])
    rng.shuffle(levels)
    workers = []
    for i, lvl in enumerate(levels):
        lo, hi = p["learning_rate_range"][lvl]
        comm_prop = rng.normal(5.5, 1.2)
        workers.append({
            "HumanID": f"H{i + 1:03d}",
            "ExperienceLevel": lvl,
            "ability": rng.normal(0, p["ability_sd"]),
            "learn_k": rng.uniform(lo, hi),
            "comm_prop": comm_prop,
            "collab_prop": 0.6 * comm_prop + 0.4 * rng.normal(5.5, 1.2),
            "motivation_base": rng.normal(6.0, 1.1),
            "stress_trait": rng.normal(0, 0.6),
            "skill": rng.choice(["Technical", "Problem-Solving", "None"], p=[0.35, 0.35, 0.30]),
        })
    return workers


def schedule(rng, p, workers):
    """Assign each task to a worker, a 2023 working day and a start time within the shift."""
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    counts = rng.multinomial(p["n_tasks"], [1 / p["n_workers"]] * p["n_workers"])
    rows = []
    for w, n in zip(workers, counts):
        chosen = np.sort(rng.choice(len(days), size=n, replace=False))
        for d in chosen:
            hours_in = rng.uniform(0, 7.0)
            start = days[d] + pd.Timedelta(hours=8) + pd.Timedelta(hours=hours_in)
            rows.append((start.floor("s"), w["HumanID"], hours_in))
    rows.sort(key=lambda r: r[0])
    return rows


def _trend(acc):
    """Least-squares slope of recent integer accuracies, compared with ±1.2 in exact integer arithmetic.

    np.polyfit gave platform-dependent results when the slope was exactly ±1.2 (macOS vs Linux BLAS),
    which changed 3 PerformanceTrend cells between machines. Exact arithmetic removes that.
    slope = (n·Σxy − Σx·Σy) / (n·Σx² − (Σx)²); slope > 1.2  <=>  5·num > 6·den (den > 0).
    """
    y = [int(a) for a in acc]
    n = len(y)
    x = range(n)
    num = n * sum(i * v for i, v in zip(x, y)) - sum(x) * sum(y)
    den = n * sum(i * i for i in x) - sum(x) ** 2
    if 5 * num > 6 * den:
        return "Improving"
    if 5 * num < -6 * den:
        return "Declining"
    return "Stable"


def sample_state(w, s, hours_in, ttype, cx, kt, cond, rng, k_all):
    """Pre-task human state of worker w (traits) with history s = {"succ_ema", "acc_hist"}.

    Shared by the dataset generator and the simulation environment (single source of truth).
    The order of random draws is fixed; changing it changes the released dataset.
    """
    e_idx = LEVEL_IDX[w["ExperienceLevel"]]
    fatigue = clip_round(2.5 + 0.55 * hours_in - 0.2 * (w["motivation_base"] - 6) + rng.normal(0, 1.3), 1, 10)
    motivation = clip_round(w["motivation_base"] - 0.15 * (fatigue - 5) + rng.normal(0, 1.2), 1, 10)
    stress = clip_round(3.2 + w["stress_trait"] + 0.7 * CX_IDX[cx] + 0.5 * (cond != "Quiet")
                        + 0.15 * (fatigue - 5) - 0.4 * e_idx + rng.normal(0, 1.0), 1, 8)
    comm = clip_round(w["comm_prop"] + 0.5 * (kt == "Tacit") + 0.3 * (ttype == "Mixed") + rng.normal(0, 1.3), 1, 10)
    collab = clip_round(0.5 * w["collab_prop"] + 0.4 * comm + 0.3 + rng.normal(0, 1.3), 1, 10)
    feedback = clip_round(5.5 - 0.25 * (comm - 5.5) + rng.normal(0, 1.8), 1, 10)
    learning_curve = clip_round(1 + 9 * (w["learn_k"] - k_all.min()) / (np.ptp(k_all) + 1e-9)
                                + rng.normal(0, 1.2), 1, 10)

    conf_score = 0.7 * e_idx + 2.0 * (s["succ_ema"] - 0.45) + rng.normal(0, 0.7)
    confidence = "Low" if conf_score < 0.5 else ("Medium" if conf_score < 1.4 else "High")
    emo_score = stress + rng.normal(0, 1.0)
    emotion = "Calm" if emo_score < 3.5 else ("Frustrated" if emo_score < 5.5 else "Anxious")
    if len(s["acc_hist"]) >= 4:
        trend = _trend(s["acc_hist"][-6:])
    else:
        trend = "Stable"
    return {"fatigue": fatigue, "motivation": motivation, "stress": stress, "comm": comm, "collab": collab,
            "feedback": feedback, "learning_curve": learning_curve, "confidence": confidence,
            "emotion": emotion, "trend": trend}


def execute_task(w, n_prior, st, ttype, cx, kt, cond, tool, rng, p=PARAMS, tacit_penalty_factor=1.0):
    """Structural performance model: outcome of worker w doing one task, given pre-task state st.

    Shared by the dataset generator and the simulation environment (single source of truth).
    tacit_penalty_factor < 1 is used only by the simulation (validated knowledge item, ODD §5.9c);
    the generator always uses 1.0.
    """
    lvl = w["ExperienceLevel"]
    motivation, fatigue, stress = st["motivation"], st["fatigue"], st["stress"]
    comm, collab, feedback = st["comm"], st["collab"], st["feedback"]

    # --- during task ---
    focus_lat = (0.25 * (motivation - 5.5) - 0.18 * (fatigue - 5)
                 - 0.4 * (cond == "Noisy") - 0.7 * (cond == "Distracting") + rng.normal(0, 0.8))
    focus = "Low" if focus_lat < -0.6 else ("Medium" if focus_lat < 0.3 else "High")

    practice = p["practice_gain_max"][lvl] * (1 - np.exp(-w["learn_k"] * n_prior))
    skill_match = (w["skill"] == "Technical" and ttype == "Physical") or \
                  (w["skill"] == "Problem-Solving" and ttype == "Cognitive")
    tool_fit = (tool == "Software" and ttype != "Physical") or (tool == "Tools" and ttype != "Cognitive")
    tacit_pen = p["tacit_novice_penalty"] * tacit_penalty_factor if (kt == "Tacit" and lvl == "Novice") else 0.0
    z_det = (w["ability"] + p["experience_effect"][lvl] + practice + p["complexity_effect"][cx]
             + p["comm_effect"][kt] * (comm - 5.5) / 2.5
             + p["collab_effect"][kt] * (collab - 5.5) / 2.5
             + tacit_pen
             + p["feedback_delay_effect"] * (feedback - 5.5) / 2.5
             + p["stress_effect"] * (stress - 4.5) / 2.0
             + p["focus_effect"] * focus_lat
             + p["skill_match_effect"] * skill_match
             + p["tool_fit_effect"] * tool_fit)
    z = z_det + rng.normal(0, p["noise_sd"])

    accuracy = clip_round(p["accuracy_mean"] + p["accuracy_scale"] * z, 35, 99)
    base_t = p["base_completion_time"][cx] + p["physical_time_extra"] * (ttype == "Physical")
    ct = clip_round(base_t * np.exp(-p["time_z_scale"] * z_det + rng.normal(0, p["time_noise_sd"])), 10, 69)
    efficiency = clip_round(70 + 0.4 * (accuracy - 70) + 25 * np.log(base_t / ct) + rng.normal(0, 5), 40, 99)

    # --- post-task ---
    overtime = ct > 1.2 * base_t
    p_succ = sigmoid((accuracy - p["qc_threshold"]) / p["qc_softness"] - p["overtime_penalty"] * overtime)
    success = bool(rng.random() < p_succ)
    sat_score = (1.2 * success + 0.03 * (accuracy - 70) + 0.1 * (motivation - 5.5)
                 - 0.1 * (stress - 4.5) + rng.normal(0, 0.8))
    satisfaction = "Low" if sat_score < 0.3 else ("Medium" if sat_score < 1.1 else "High")
    return {"focus": focus, "accuracy": accuracy, "ct": ct, "efficiency": efficiency, "success": success,
            "satisfaction": satisfaction, "z_det": z_det, "p_success": p_succ}


BASE_KT_PROBS = {"Cognitive": [0.45, 0.35, 0.20], "Physical": [0.20, 0.35, 0.45], "Mixed": [1 / 3] * 3}


def kt_probs_for_tacit_share(share):
    """Knowledge-type probabilities per task type with an overall tacit share `share` (E3 variants).
    The tacit probability of each task type is scaled by the same factor, so tacit knowledge stays most
    common in physical work; explicit and implicit keep their base ratio."""
    base_tacit = np.mean([v[2] for v in BASE_KT_PROBS.values()])
    out = {}
    for t, (e, i, tac) in BASE_KT_PROBS.items():
        new_tac = min(0.95, tac * share / base_tacit)
        rest = 1 - new_tac
        out[t] = [rest * e / (e + i), rest * i / (e + i), new_tac]
    return out


def worker_levels_for(n_workers, novice_share=None):
    """Worker counts per experience level for a team size (E7) and novice share (E3).
    Default share = 6/20; Intermediate and Expert keep their base ratio 8:6."""
    novice_share = 6 / 20 if novice_share is None else novice_share
    n_nov = int(round(novice_share * n_workers))
    rest = n_workers - n_nov
    n_int = int(round(rest * 8 / 14))
    return {"Novice": n_nov, "Intermediate": n_int, "Expert": rest - n_int}


def variant_params(n_workers=None, novice_share=None):
    """A copy of PARAMS for a generated variant (E3/E7). The released dataset uses PARAMS unchanged."""
    q = json.loads(json.dumps(PARAMS))
    if n_workers is not None:
        q["n_workers"] = n_workers
        q["n_tasks"] = int(round(PARAMS["n_tasks"] / PARAMS["n_workers"] * n_workers))
    if n_workers is not None or novice_share is not None:
        q["worker_levels"] = worker_levels_for(q["n_workers"], novice_share)
    return q


def generate(seed, p=PARAMS, kt_probs=None):
    rng = np.random.default_rng(seed)
    workers = make_workers(rng, p)
    wmap = {w["HumanID"]: w for w in workers}
    k_all = np.array([w["learn_k"] for w in workers])
    state = {w["HumanID"]: {"n": 0, "succ_ema": [0.25, 0.45, 0.65][LEVEL_IDX[w["ExperienceLevel"]]],
                            "acc_hist": []} for w in workers}

    out = []
    for t_idx, (start, hid, hours_in) in enumerate(schedule(rng, p, workers), start=1):
        w, s = wmap[hid], state[hid]
        lvl = w["ExperienceLevel"]
        e_idx = LEVEL_IDX[lvl]

        # --- task context (pre-task) ---
        ttype = rng.choice(TASK_TYPES)
        cx = rng.choice(COMPLEXITIES)
        kt_p = (kt_probs or BASE_KT_PROBS)[ttype]
        kt = rng.choice(KNOWLEDGE, p=kt_p)
        cond = rng.choice(CONDITIONS, p=[0.36, 0.34, 0.30])
        tool_probs = {"Cognitive": [0.65, 0.05, 0.30], "Physical": [0.10, 0.60, 0.30], "Mixed": [0.35, 0.35, 0.30]}[ttype]
        tool = rng.choice(["Software", "Tools", "None"], p=tool_probs)

        st = sample_state(w, s, hours_in, ttype, cx, kt, cond, rng, k_all)
        fatigue, motivation, stress = st["fatigue"], st["motivation"], st["stress"]
        comm, collab, feedback = st["comm"], st["collab"], st["feedback"]
        learning_curve, confidence, emotion, trend = (st["learning_curve"], st["confidence"],
                                                      st["emotion"], st["trend"])
        r = execute_task(w, s["n"], st, ttype, cx, kt, cond, tool, rng, p)
        focus, accuracy, ct, efficiency = r["focus"], r["accuracy"], r["ct"], r["efficiency"]
        success, satisfaction = r["success"], r["satisfaction"]

        out.append({
            "Task": f"Task_{t_idx}", "HumanID": hid, "ExperienceLevel": lvl,
            "HumanCompletionTime": ct, "HumanAccuracy": accuracy, "HumanEfficiency": efficiency,
            "TaskType": ttype, "TaskComplexity": cx,
            "TaskStartTime": start, "TaskEndTime": start + pd.Timedelta(minutes=ct),
            "TaskOutcome": "Success" if success else "Failure", "FocusLevel": focus,
            "StressLevel": stress, "MotivationalLevel": motivation, "FatigueLevel": fatigue,
            "CommunicationFrequency": comm, "FeedbackResponseTime": feedback, "CollaborationScore": collab,
            "WorkingConditions": cond, "ToolsUsed": None if tool == "None" else tool,
            "ConfidenceLevel": confidence, "EmotionalState": emotion,
            "SkillLevel": None if w["skill"] == "None" else w["skill"], "KnowledgeType": kt,
            "PerformanceTrend": trend, "LearningCurve": learning_curve, "SatisfactionLevel": satisfaction,
        })

        s["n"] += 1
        s["acc_hist"].append(accuracy)
        s["succ_ema"] = 0.8 * s["succ_ema"] + 0.2 * success

    return pd.DataFrame(out), workers


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "smm_task_performance_v2.csv"))
    ap.add_argument("--novice-share", type=float, default=None, help="E3 variant: share of novice workers")
    ap.add_argument("--tacit-share", type=float, default=None, help="E3 variant: overall share of tacit tasks")
    ap.add_argument("--n-workers", type=int, default=None, help="E7 variant: team size (tasks scale with it)")
    args = ap.parse_args()
    variant = any(v is not None for v in (args.novice_share, args.tacit_share, args.n_workers))
    p = variant_params(args.n_workers, args.novice_share) if variant else PARAMS
    kt = kt_probs_for_tacit_share(args.tacit_share) if args.tacit_share is not None else None
    df, workers = generate(args.seed, p, kt_probs=kt)
    df.to_csv(args.out, index=False)
    meta = {"seed": args.seed, "params": p,
            "workers": [{k: (float(v) if isinstance(v, (float, np.floating)) else str(v)) for k, v in w.items()}
                        for w in workers]}
    if variant:
        meta["variant"] = {"novice_share": args.novice_share, "tacit_share": args.tacit_share,
                           "n_workers": args.n_workers, "kt_probs": kt}
    Path(args.out).with_name("generation_params.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(df)} rows -> {args.out}")
