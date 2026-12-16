"""Use Case 3 tests: expert departure (ODD §1.4)."""
import pandas as pd
import pytest

from sim.config import load_config
from sim.model import SMMHAITModel

SEED = 102            # development seed


def uc3(**kw):
    return load_config(overrides={"use_case_3": {"active": True, **kw}})


@pytest.fixture(scope="module")
def run_p():
    m = SMMHAITModel("P", seed=SEED, cfg=uc3())
    return m, m.run()


def test_no_effect_when_departure_never_happens():
    a = SMMHAITModel("P", seed=SEED, cfg=uc3(departure_date="2099-01-01")).run()
    b = SMMHAITModel("P", seed=SEED).run()
    pd.testing.assert_frame_equal(a, b)


def test_leavers_are_the_two_most_tacit_experts(run_p):
    m, _ = run_p
    experts = [h for h, hu in m.humans.items() if hu.experience == "Expert"]
    counts = m.hist[m.hist["KnowledgeType"] == "Tacit"].groupby("HumanID").size().reindex(experts, fill_value=0)
    top = counts.sort_values(ascending=False, kind="stable")
    assert len(m.leavers) == 2 and all(m.humans[h].experience == "Expert" for h in m.leavers)
    assert min(counts[m.leavers]) >= top.iloc[2]


def test_departed_workers_do_no_work_after_departure(run_p):
    m, log = run_p
    after = log[pd.to_datetime(log["start"]) >= pd.Timestamp("2023-10-01")]
    assert not after["executor"].isin(m.leavers).any()
    assert not after["requested"].isin(m.leavers).any()
    assert log.loc[~log["after_departure"], "executor"].isin(m.leavers).any()   # they did work before


def test_every_task_of_a_leaver_is_reallocated(run_p):
    m, log = run_p
    orig = m.test.assign(t=range(len(m.test)))
    due = orig[(orig["start"] >= pd.Timestamp("2023-10-01")) & orig["HumanID"].isin(m.leavers)]["t"]
    assert set(log.loc[log["forced_reassign"], "t"]) == set(due)
    assert len(log) == 518


def test_random_selection_is_reproducible_and_picks_experts():
    a = SMMHAITModel("B1", seed=SEED, cfg=uc3(selection="random"))
    b = SMMHAITModel("B1", seed=SEED, cfg=uc3(selection="random"))
    assert a.leavers == b.leavers and all(a.humans[h].experience == "Expert" for h in a.leavers)


@pytest.mark.parametrize("cond", ["B0", "B3", "B6"])
def test_baselines_handle_departures(cond):
    log = SMMHAITModel(cond, seed=SEED, cfg=uc3()).run()
    assert len(log) == 518 and log["forced_reassign"].any()
