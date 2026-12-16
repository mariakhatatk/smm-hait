"""Step-4 tests: Use Case 2 (Eq. 27-28, clarification) and the knowledge graph (V10-V14)."""
import numpy as np
import pandas as pd
import pytest

from sim.config import load_config
from sim.data import load_tasks, temporal_split
from sim.interpret import KeywordInterpreter, feature_vector
from sim.kg import SMMKnowledgeGraph, check_fields, template_writer
from sim.model import SMMHAITModel, load_with_requests


def cfg_over(**sections):
    return load_config(overrides=sections)


# ---------- Use Case 2 ----------
def test_eq27_unit_vector():
    v = feature_vector("complex assembly of the sub-module, needs a feel for it")
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert not feature_vector("hello world").any()


def test_keyword_interpreter_is_informative_but_imperfect():
    df = load_with_requests()
    hist, test = temporal_split(df, load_config()["run"]["split_date"])
    interp = KeywordInterpreter(hist)
    read = pd.DataFrame([interp.interpret(t) for t in test["request"]])
    for field, chance in [("TaskType", 1 / 3), ("TaskComplexity", 1 / 3), ("KnowledgeType", 1 / 3)]:
        acc = (read[field].values == test[field].values).mean()
        assert chance + 0.15 < acc < 1.0, (field, acc)


def test_requests_cover_every_task():
    df = load_with_requests()
    assert df["request"].notna().all() and len(df) == 1050


def test_clarification_reveals_true_task():
    log = SMMHAITModel("P", seed=1, cfg=cfg_over(use_case_2={"theta": 1.01})).run()   # nothing is ever "known"
    assert log["clarified"].all() and not log["known"].any()


def test_oracle_interpreter_reads_every_task_correctly():
    log = SMMHAITModel("B1", seed=1, cfg=cfg_over(use_case_2={"interpreter": "oracle"})).run()
    assert log["interp_ok"].all()


# ---------- knowledge graph ----------
@pytest.fixture(scope="module")
def p_run():
    m = SMMHAITModel("P", seed=100)                    # development seed
    log = m.run()
    return m, log


def test_V10_externalization_off_means_no_items():
    log = SMMHAITModel("P", seed=2, cfg=cfg_over(knowledge_graph={"enabled": False})).run()
    assert (log["n_items"] == 0).all() and not log["item_used"].any() and not log["externalized"].any()


def test_V11_items_without_effect_change_nothing_but_time():
    """lambda_max = 0 and epsilon_ext = 0: items are created but cannot change any decision or outcome."""
    zero = SMMHAITModel("P", seed=2, cfg=cfg_over(knowledge_graph={"lambda_max": 0.0, "epsilon_ext": 0.0})).run()
    off = SMMHAITModel("P", seed=2, cfg=cfg_over(knowledge_graph={"enabled": False})).run()
    assert zero["n_items"].iloc[-1] > 0
    cols = ["executor", "reassigned", "check", "relied", "caught", "success", "raw_success", "accuracy", "rounds"]
    pd.testing.assert_frame_equal(zero[cols], off[cols])
    assert (zero["overhead"] >= off["overhead"]).all()


def test_V12_shared_item_shrinks_distance_on_loaded_dimensions():
    cfg = load_config()
    kg = SMMKnowledgeGraph(cfg)
    item = {"fields": {"expected_difficulty": 0.6, "expected_knowledge_need": 0.9, "expected_success": 0.4},
            "status": "validated", "uses": 4, "successes": 3}
    m = SMMHAITModel.__new__(SMMHAITModel)
    m.kg, m.cfg = kg, cfg
    lam = cfg["knowledge_graph"]["lambda_max"]
    h, a = np.array([0.2, 0.0, 0.5, 0.5, 0.9]), np.array([0.8, 1.0, 0.5, 0.5, 0.3])
    h2, a2 = m._load_item(h, item), m._load_item(a, item)
    for k in (0, 1):                                   # K1: task-model dimensions only
        assert abs(h2[k] - a2[k]) == pytest.approx((1 - lam) * abs(h[k] - a[k]))
    assert np.allclose(h2[[2, 3, 4]], h[[2, 3, 4]]) and np.allclose(a2[[2, 3, 4]], a[[2, 3, 4]])


def test_V13_provenance_and_timing(p_run):
    m, log = p_run
    assert all("prov" in d and "t" in d for _, _, d in m.kg.g.edges(data=True))
    assert len(m.kg.items) > 0
    for pat, it in m.kg.items.items():
        later = log[(log["t"] > it["created_t"])]
        n_pat = sum(1 for _, r in later.iterrows()
                    if (m.test.iloc[r["t"]]["TaskType"], m.test.iloc[r["t"]]["TaskComplexity"],
                        m.test.iloc[r["t"]]["KnowledgeType"]) == pat)
        assert it["uses"] <= n_pat                         # outcomes counted only after the item existed
        assert it["source_t"] == it["created_t"]


def test_V14_items_must_match_the_episode_record():
    ep = {"pattern": ("Physical", "Hard", "Tacit"), "m_h0": np.array([0.8, 1, 0.5, 0.4, 0.7]),
          "m_a0": np.array([0.5, 0.5, 0.5, 0.4, 0.4]), "m_star": np.array([0.65, 0.75, 0.5, 0.4, 0.55]),
          "executor_experience": "Expert"}
    good = template_writer(ep)
    assert check_fields(good, ep)
    for bad in [dict(good, expected_success=0.9), dict(good, pattern=("Mixed", "Easy", "Tacit")),
                dict(good, action="improvise"), {k: v for k, v in good.items() if k != "key_cue"}]:
        assert not check_fields(bad, ep)


def test_items_are_created_and_tracked(p_run):
    m, log = p_run
    assert log["externalized"].any() and len(m.kg.items) > 0
    assert all(it["status"] in {"candidate", "validated", "deprecated"} for it in m.kg.items.values())


# ---------- K2: validation by empirical consistency ----------
def _kg_with_item(claim):
    cfg = load_config()
    kg = SMMKnowledgeGraph(cfg)
    pat = ("Physical", "Hard", "Tacit")
    kg.items[pat] = {"pattern": pat, "fields": {"expected_success": claim}, "status": "candidate",
                     "uses": 0, "successes": 0, "recent": []}
    return kg, pat


def test_K2_item_consistent_with_experience_is_validated():
    kg, pat = _kg_with_item(0.5)
    for s in [1, 0, 1, 0]:
        kg.record_outcome(pat, s)
    assert kg.items[pat]["status"] == "validated"


def test_K2_item_contradicted_by_experience_is_not_validated():
    kg, pat = _kg_with_item(0.95)
    for s in [0, 0, 0, 0, 0, 0]:
        kg.record_outcome(pat, s)
    assert kg.items[pat]["status"] == "candidate"


def test_K2_validated_item_is_deprecated_when_experience_drifts():
    kg, pat = _kg_with_item(0.6)
    for s in [1, 0, 1]:
        kg.record_outcome(pat, s)
    assert kg.items[pat]["status"] == "validated"
    for _ in range(10):
        kg.record_outcome(pat, 0)
    assert kg.items[pat]["status"] == "deprecated"
