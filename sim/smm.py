"""Shared-mental-model core: Algorithm 3 and the mental-model functions f_h, f_a (ODD §5.3–5.6).

Pure functions on numpy arrays, so that each property can be tested in isolation (V2–V5).
Dimensions: m1 task difficulty, m2 knowledge-transfer need, m3 capability, m4 strain, m5 expected success.
"""
import numpy as np

DIMS = ["difficulty", "knowledge_need", "capability", "strain", "expected_success"]


def _clip(x):
    return float(min(1.0, max(0.0, x)))


def weights(cfg):
    w = np.asarray(cfg["alignment"]["weights"], dtype=float)
    return w / w.sum()


def strain(fatigue, stress):
    return ((fatigue - 1) / 9 + (stress - 1) / 7) / 2


def human_model(row, bias, cfg):
    """f_h: the human's own view of the task and of themself (ODD §5.3, column 'Human M_H')."""
    mm = cfg["mental_model"]
    m1 = mm["complexity_map"][row["TaskComplexity"]]
    m2 = mm["knowledge_map"][row["KnowledgeType"]]
    self_view = mm["confidence_map"][row["ConfidenceLevel"]] + mm["trend_shift"][row["PerformanceTrend"]]
    m3 = _clip(self_view)
    m4 = _clip(strain(row["FatigueLevel"], row["StressLevel"]) + bias)
    m5 = _clip(self_view + mm["m5_difficulty_adjust"] * (m1 - 0.5))
    return np.array([m1, m2, m3, m4, m5])


def ai_model(interp, p_success, teammate_mean, k_h, row, rng, cfg):
    """f_a: the AI's view (ODD §5.3, column 'AI M_A').

    interp: task attributes as the AI reads them.
    p_success: task-level estimate (Random Forest, averaged with retrieved cases when the pattern is known).
    m5 (expected success) combines the AI's task model and team model with equal weight:
    m5 = (p_success + m3) / 2. Revision of 18 Nov 2026 (after development runs): before it, the team
    model (m3) reached no decision, an inconsistency first recorded in step 3. No parameter is fitted.
    """
    mm = cfg["mental_model"]
    m1 = mm["complexity_map"][interp["TaskComplexity"]]
    m2 = mm["knowledge_map"][interp["KnowledgeType"]]
    b = mm["capability_blend_kh"]
    m3 = _clip((1 - b) * teammate_mean + b * k_h)
    m4 = _clip(strain(row["FatigueLevel"], row["StressLevel"]) + rng.normal(0, mm["ai_sensor_noise_sd"]))
    m5 = _clip(0.5 * p_success + 0.5 * m3)
    return np.array([m1, m2, m3, m4, m5])


def distance(m_h, m_a, w):
    return float(np.sum(w * np.abs(m_h - m_a)))


def align(m_h, m_a, cfg):
    """Algorithm 3, part A. Returns (consensus m*, repair rounds r, initial distance d0, final distance, M_H, M_A).

    Repair is the two-agent linear-averaging update (DeGroot, 1974), applied simultaneously.
    No round is run when tau = 0 (never a mismatch) or eta_h + eta_a = 0 (nothing can change).
    """
    a = cfg["alignment"]
    w = weights(cfg)
    m_h, m_a = np.array(m_h, float), np.array(m_a, float)
    d0 = distance(m_h, m_a, w)
    d, r = d0, 0
    can_change = (a["eta_h"] + a["eta_a"]) > 0
    while can_change and (1 - d) < a["tau"] and r < a["r_max"]:
        m_h, m_a = m_h + a["eta_h"] * (m_a - m_h), m_a + a["eta_a"] * (m_h - m_a)
        r += 1
        d = distance(m_h, m_a, w)
    return (m_h + m_a) / 2, r, d0, d, m_h, m_a


def update_trust(t, correct, cfg):
    """Algorithm 3, part B: T <- T + kappa (c - T)."""
    return t + cfg["trust"]["kappa"] * (float(correct) - t)


def team_task_estimate(p_task, teammate_mean, k_h, cfg):
    """The same m5 rule for a reassignment candidate: (task estimate + capability m3) / 2."""
    b = cfg["mental_model"]["capability_blend_kh"]
    m3 = _clip((1 - b) * teammate_mean + b * k_h)
    return _clip(0.5 * p_task + 0.5 * m3)
