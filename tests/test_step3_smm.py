"""Step-3 verification tests V1-V7 (ODD §9.1) for the SMM core and the Mesa model."""
import numpy as np
import pandas as pd
import pytest

from sim import smm
from sim.config import load_config
from sim.model import SMMHAITModel


def cfg_with(**alignment):
    return load_config(overrides={"alignment": alignment} if alignment else None)


RNG = np.random.default_rng(123)
PAIRS = [(RNG.random(5), RNG.random(5)) for _ in range(20)]


# ---------- V2, V3: properties of the repair update (DeGroot linear averaging) ----------
@pytest.mark.parametrize("eta_h,eta_a", [(0.3, 0.3), (0.5, 0.2), (0.1, 0.6)])
def test_V2_geometric_convergence(eta_h, eta_a):
    cfg = cfg_with(eta_h=eta_h, eta_a=eta_a)
    w = smm.weights(cfg)
    for m_h, m_a in PAIRS:
        d0 = smm.distance(m_h, m_a, w)
        for r in range(1, 6):
            cfg_r = cfg_with(eta_h=eta_h, eta_a=eta_a, tau=1.0, r_max=r)    # force exactly r rounds
            _, rounds, _, d_r, _, _ = smm.align(m_h, m_a, cfg_r)
            assert rounds == r
            assert d_r == pytest.approx((1 - eta_h - eta_a) ** r * d0, abs=1e-9)


@pytest.mark.parametrize("eta_h,eta_a", [(0.3, 0.3), (0.5, 0.2), (0.1, 0.6)])
def test_V3_consensus_invariant(eta_h, eta_a):
    cfg = cfg_with(eta_h=eta_h, eta_a=eta_a, tau=1.0, r_max=5)
    for m_h, m_a in PAIRS:
        inv0 = eta_a * m_h + eta_h * m_a
        _, _, _, _, h, a = smm.align(m_h, m_a, cfg)
        assert np.allclose(eta_a * h + eta_h * a, inv0, atol=1e-12)


def test_rounds_needed_matches_closed_form():
    cfg = cfg_with(eta_h=0.3, eta_a=0.3, tau=0.95, r_max=50)
    w = smm.weights(cfg)
    for m_h, m_a in PAIRS:
        d0 = smm.distance(m_h, m_a, w)
        _, rounds, _, _, _, _ = smm.align(m_h, m_a, cfg)
        expected = 0 if 1 - d0 >= 0.95 else int(np.ceil(np.log(0.05 / d0) / np.log(0.4) - 1e-12))
        assert rounds == expected


def test_symmetric_repair_keeps_the_simple_average():
    """Consequence of V3 when eta_h = eta_a: repair does not move the average of the two models."""
    cfg = cfg_with(eta_h=0.3, eta_a=0.3, tau=1.0, r_max=3)
    for m_h, m_a in PAIRS:
        m_star, *_ = smm.align(m_h, m_a, cfg)
        assert np.allclose(m_star, (m_h + m_a) / 2, atol=1e-12)


# ---------- V5: trust calibration ----------
@pytest.mark.parametrize("r", [0.2, 0.5, 0.8])
def test_V5_trust_converges_to_reliability(r):
    cfg = load_config()
    rng = np.random.default_rng(0)
    finals = []
    for _ in range(200):
        t = cfg["trust"]["t0"]
        for _ in range(400):
            t = smm.update_trust(t, rng.random() < r, cfg)
        finals.append(t)
    assert abs(np.mean(finals) - r) < 0.03


# ---------- model-level tests (one seed each, so they stay fast) ----------
@pytest.fixture(scope="module")
def runs():
    return {c: SMMHAITModel(c, seed=3).run() for c in ["P", "B0", "B1", "B2"]}


def test_V1_reductions():
    """Proposition 3: with tau = 0 or eta_h = eta_a = 0 the dynamic SMM runs no repair, learns nothing in
    its alignment memory, and becomes exactly the no-repair ablation (same seed, identical log)."""
    base = SMMHAITModel("no_repair", seed=3).run().drop(columns="condition")
    for overrides in [{"tau": 0.0}, {"eta_h": 0.0, "eta_a": 0.0}]:
        log = SMMHAITModel("P", seed=3, cfg=cfg_with(**overrides)).run()
        assert (log["rounds"] == 0).all()
        assert (log["memory_h"] == 0).all() and (log["memory_a"] == 0).all()
        pd.testing.assert_frame_equal(log.drop(columns="condition"), base)


def test_alignment_now_reaches_decisions():
    """After Option C: on tasks with a repair, the AI's decision estimate differs from the no-repair run."""
    p = SMMHAITModel("P", seed=3).run()
    nr = SMMHAITModel("no_repair", seed=3).run()
    first = p.index[(p["rounds"] > 0) | p["reevaluated"]][0]  # identical before the first alignment activity
    assert np.allclose(p.loc[:first - 1, "p_star"], nr.loc[:first - 1, "p_star"])
    assert p.loc[first, "p_star"] != pytest.approx(nr.loc[first, "p_star"])
    assert (p["memory_a"] != 0).any()


def test_V4_bounds(runs):
    for log in runs.values():
        for col in ["trust_exec", "k_h_exec"]:
            assert log[col].between(0, 1).all()
        ai = log.dropna(subset=["alpha0"])
        assert ai["alpha0"].between(0, 1).all() and ai["alpha_final"].between(0, 1).all()
        assert (ai["alpha_final"] >= ai["alpha0"] - 1e-12).all()     # repair never reduces alignment


def test_V6_determinism():
    a = SMMHAITModel("P", seed=11).run()
    b = SMMHAITModel("P", seed=11).run()
    pd.testing.assert_frame_equal(a, b)


def test_V7_task_conservation(runs):
    for log in runs.values():
        assert len(log) == log["task"].nunique() == 518
        assert log["t"].tolist() == list(range(518))


def test_human_only_has_no_ai_activity(runs):
    b0 = runs["B0"]
    assert not b0[["reassigned", "check", "relied", "caught"]].any().any()
    assert (b0["overhead"] == 0).all()


def test_static_smm_and_no_smm_never_repair(runs):
    assert (runs["B1"]["rounds"] == 0).all() and (runs["B2"]["rounds"] == 0).all()
    assert (runs["B1"]["trust_exec"] == load_config()["trust"]["t0"]).all()


def test_ai_expected_success_combines_task_and_team_model():
    """Revision of 18 Nov 2026: m5 of M_A = (task estimate + capability m3) / 2, no fitted weight."""
    cfg = load_config()
    row = {"FatigueLevel": 5, "StressLevel": 4}
    interp = {"TaskComplexity": "Hard", "KnowledgeType": "Tacit"}
    m = smm.ai_model(interp, 0.30, 0.80, 0.60, row, np.random.default_rng(0), cfg)
    b = cfg["mental_model"]["capability_blend_kh"]
    m3 = (1 - b) * 0.80 + b * 0.60
    assert m[2] == pytest.approx(m3) and m[4] == pytest.approx(0.5 * 0.30 + 0.5 * m3)
    assert smm.team_task_estimate(0.30, 0.80, 0.60, cfg) == pytest.approx(m[4])
