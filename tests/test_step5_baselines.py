"""Step-5 tests: baselines B3-B7 behave as defined (ODD §8.1) and ablations switch off what they claim (§8.2)."""
import numpy as np
import pandas as pd
import pytest

from sim.config import load_config
from sim.model import ABLATIONS, CONDITIONS, SMMHAITModel

SEED = 101          # development seed


@pytest.fixture(scope="module")
def runs():
    return {c: SMMHAITModel(c, seed=SEED).run() for c in ["B3", "B4", "B5", "B6", "B7"]}


def test_all_conditions_process_every_task(runs):
    for c, log in runs.items():
        assert len(log) == 518 and log["task"].nunique() == 518, c


def test_B3_rules(runs):
    log = runs["B3"]
    assert log["p_star"].isna().all()                                   # no probability estimate
    r = log[log["reassigned"]]
    assert (r["experience_exec"] == "Expert").all()                     # only to experts
    m = SMMHAITModel("B3", seed=SEED)
    reads = pd.DataFrame(m.interp)
    req_exp = log["requested"].map(lambda h: m.humans[h].experience)
    assert (req_exp[log["reassigned"]] == "Novice").all()
    assert (reads.loc[log["reassigned"].values, "TaskComplexity"] == "Hard").all()
    assert (log["trust_exec"] == load_config()["trust"]["t0"]).all()    # trust fixed


def test_B4_aligns_only_at_end_of_day(runs):
    log = runs["B4"]
    assert (log["rounds"] == 0).all()                                   # no in-task repair
    assert log["aar_rounds"].sum() > 0
    log = log.assign(day=pd.to_datetime(log["start"]).dt.date)
    last_of_day = log.groupby("day")["t"].transform("max") == log["t"]
    assert (log.loc[~last_of_day, "aar_rounds"] == 0).all()             # review time only on the day's last task
    first_day = log["day"].min()
    assert (log.loc[log["day"] == first_day, "memory_a"] == 0).all()    # nothing learned before the first review


def test_B5_estimate_is_static(runs):
    log = runs["B5"]
    m = SMMHAITModel("B5", seed=SEED)
    reads = pd.DataFrame(m.interp)
    key = pd.DataFrame({"req": log["requested"], "cx": reads["TaskComplexity"], "tt": reads["TaskType"]})
    grouped = log.assign(**key).groupby(["req", "cx", "tt"])["p_star"].nunique()
    assert (grouped == 1).all()                                         # same inputs -> same estimate, all year


def test_B6_estimate_learns(runs):
    log = runs["B6"]
    first, last = log.groupby("requested")["p_star"].first(), log.groupby("requested")["p_star"].last()
    assert (first != last).any()


def test_B7_trust_but_no_smm(runs):
    log = runs["B7"]
    assert log["trust_exec"].nunique() > 1
    assert not log[["clarified", "reevaluated", "known"]].any().any() and (log["rounds"] == 0).all()


def test_ablation_minus_repair_equals_P_with_tau_zero():
    c, fl, ov = ABLATIONS["-repair"]
    a = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl).run()
    assert (a["rounds"] == 0).all() and not a["reevaluated"].any() and a["n_items"].iloc[-1] == 0


def test_ablation_minus_externalization_creates_no_items():
    c, fl, ov = ABLATIONS["-externalization"]
    a = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl).run()
    assert (a["n_items"] == 0).all() and (a["rounds"] > 0).any()


def test_ablation_minus_maintenance_validates_at_once():
    c, fl, ov = ABLATIONS["-maintenance"]
    m = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl)
    m.run()
    assert m.kg.items and all(it["status"] == "validated" for it in m.kg.items.values())


def test_ablation_minus_trust_update_keeps_trust_fixed():
    c, fl, ov = ABLATIONS["-trust update"]
    a = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl).run()
    assert (a["trust_exec"] == load_config()["trust"]["t0"]).all()


def test_ablation_minus_retrieval_never_clarifies():
    c, fl, ov = ABLATIONS["-case retrieval"]
    a = SMMHAITModel(c, seed=SEED, cfg=load_config(overrides=ov), flags=fl).run()
    assert not a["known"].any() and not a["clarified"].any()


def test_unknown_flag_combinations_are_explicit():
    for name, (c, fl, ov) in ABLATIONS.items():
        assert c in CONDITIONS and set(fl) <= set(CONDITIONS[c]), name
