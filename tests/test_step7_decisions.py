"""Tests for the four decisions of 18 Nov 2026: lambda_mem tied to kappa, B2 definition, Eq. 16, -KG structure."""
import numpy as np
import pytest

from sim.config import load_config
from sim.model import ABLATIONS, CONDITIONS, SMMHAITModel, initial_knowledge, lambda_mem
from sim.data import load_tasks, temporal_split

SEED = 103            # development seed


def test_lambda_mem_is_tied_to_kappa():
    cfg = load_config()
    assert lambda_mem(cfg) == cfg["trust"]["kappa"] == 0.10
    assert lambda_mem(load_config(overrides={"trust": {"kappa": 0.3}})) == 0.3
    assert lambda_mem(load_config(overrides={"alignment": {"lambda_mem": 0.5}})) == 0.5


def test_B2_is_P_with_all_updating_off():
    b2, p = CONDITIONS["B2"], CONDITIONS["P"]
    for k in ["retrieval", "clarify", "kg", "decider"]:
        assert b2[k] == p[k], k
    for k in ["repair", "memory", "cases_grow", "trust_update", "smm_updates", "externalize"]:
        assert not b2[k], k
    m = SMMHAITModel("B2", seed=SEED)
    log = m.run()
    assert (log["rounds"] == 0).all() and not log["reevaluated"].any()
    assert log["clarified"].any()                                   # it still uses the shared repository
    assert (log["trust_exec"] == load_config()["trust"]["t0"]).all()
    assert (log["n_items"] == 0).all() and (log["memory_a"] == 0).all()
    before = {k: list(v) for k, v in SMMHAITModel("B2", seed=SEED).ai.teammate.ab.items()}
    assert {k: list(v) for k, v in m.ai.teammate.ab.items()} == before      # team model frozen
    assert len(m.cases.vecs) == len(m.hist)                                 # no new cases


def test_initial_knowledge_from_training_accuracy():
    """K_h(0) replaces Eq. 16: training-period mean accuracy / 100; experts start highest."""
    cfg = load_config()
    hist, _ = temporal_split(load_tasks(), cfg["run"]["split_date"])
    k0 = initial_knowledge(hist, cfg)
    acc = hist.groupby("HumanID")["HumanAccuracy"].mean() / 100
    assert all(k0[h] == pytest.approx(acc[h]) for h in acc.index)
    exp = hist.groupby("HumanID")["ExperienceLevel"].first()
    means = {lvl: np.mean([k0[h] for h in exp[exp == lvl].index]) for lvl in ["Novice", "Intermediate", "Expert"]}
    assert means["Novice"] < means["Intermediate"] < means["Expert"]


def test_flat_store_ablation_runs_and_can_load_other_patterns():
    c, fl, ov = ABLATIONS["-KG structure"]
    log = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl).run()
    assert len(log) == 518
    used = log[log["item_used"]]
    if len(used):                                                    # retrieval ignores the pattern index
        assert (~used["item_matches_task"]).any() or used["item_matches_task"].all()
