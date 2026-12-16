"""Tests for the statistics module (ODD §8.4) and the held-out regimes H1-H3 (ODD §6.1)."""
import numpy as np
import pandas as pd
import pytest

from sim.config import load_config
from sim.model import SMMHAITModel
from sim.stats import compare_to_reference, holm, mean_ci, paired_test, reference_vs_conditions, verdict

SEED = 105


# ---------- statistics ----------
def test_mean_ci_contains_mean():
    m, lo, hi = mean_ci([0.6, 0.62, 0.61, 0.63, 0.59])
    assert lo < m < hi and m == pytest.approx(0.61)


def test_paired_test_identical_samples():
    r = paired_test([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])
    assert r["diff"] == 0 and r["p"] == 1.0


def test_paired_test_detects_clear_shift():
    rng = np.random.default_rng(0)
    b = rng.normal(0.6, 0.02, 50)
    a = b + 0.03 + rng.normal(0, 0.005, 50)
    r = paired_test(a, b)
    assert r["p"] < 1e-6 and r["d_z"] > 2


def test_holm_matches_hand_calculation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_verdict_needs_significance_and_effect():
    assert verdict(0.01, 0.5) == "improvement"
    assert verdict(0.01, -0.5) == "deterioration"
    assert verdict(0.01, 0.1) == "no difference"         # tiny effect
    assert verdict(0.2, 0.9) == "no difference"          # not significant
    assert verdict(0.01, 0.5, higher_is_better=False) == "deterioration"


def test_compare_to_reference_table():
    df = pd.DataFrame({"label": ["A"] * 5 + ["B"] * 5 + ["C"] * 5, "seed": list(range(5)) * 3,
                       "success": [0.6, 0.61, 0.62, 0.6, 0.61] + [0.7, 0.71, 0.72, 0.7, 0.71] + [0.6, 0.6, 0.61, 0.61, 0.6]})
    t = compare_to_reference(df, "success", "A")
    assert set(t["condition"]) == {"B", "C"} and "p_holm" in t and (t["p_holm"] >= t["p"]).all()
    assert t.set_index("condition").loc["B", "verdict"] == "improvement"     # constant +0.1 on every seed


# ---------- held-out regimes ----------
def ho(mode, **kw):
    return load_config(overrides={"heldout": {"mode": mode, **kw}})


def test_H1_unseen_workers_are_unknown_to_the_ai():
    m = SMMHAITModel("P", seed=SEED, cfg=ho("unseen_workers", fold=1))
    assert len(m.heldout_workers) == 4
    assert not m.ai_hist["HumanID"].isin(m.heldout_workers).any()
    assert all(w not in m.heldout_workers for (w, _) in m.ai.teammate.ab)
    log = m.run()
    assert log["heldout_worker"].any() and len(log) == 518


def test_H2_ai_never_trained_on_hard_tasks():
    m = SMMHAITModel("B1", seed=SEED, cfg=ho("unseen_difficulty"))
    assert (m.ai_hist["TaskComplexity"] != "Hard").all() and len(m.ai_hist) < len(m.hist)


def test_H3_reliability_drops_in_second_half():
    log = SMMHAITModel("B1", seed=SEED, cfg=ho("reliability_shift", rho_before=1.0, rho_after=0.0)).run()
    half = len(log) // 2
    assert not log.loc[half:, "caught"].any()
    first = log.loc[:half - 1]
    assert (first.loc[first["relied"] & ~first["raw_success"], "caught"]).all()


def test_no_heldout_is_the_default():
    a = SMMHAITModel("B1", seed=SEED, cfg=ho("none")).run()
    b = SMMHAITModel("B1", seed=SEED).run()
    pd.testing.assert_frame_equal(a, b)


def test_reference_view_flips_sign_and_verdict():
    df = pd.DataFrame({"label": ["P"] * 5 + ["B"] * 5, "seed": list(range(5)) * 2,
                       "success": [0.6, 0.61, 0.62, 0.6, 0.61] + [0.7, 0.71, 0.72, 0.7, 0.71]})
    t = reference_vs_conditions(df, "success", "P").set_index("condition")
    assert t.loc["B", "diff"] == pytest.approx(-0.1) and t.loc["B", "verdict"] == "P worse"
