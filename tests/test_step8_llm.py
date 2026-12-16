"""Step-8 tests with a mock LLM (no GPU): parsing, faithfulness, G3 field checks, interpreter wiring."""
import numpy as np
import pandas as pd
import pytest

from llm.client import MockClient
from llm.embedding import EmbeddingInterpreter
from llm.tasks import FIELDS, g1_interpret, g2_faithfulness, make_llm_writer
from sim.config import ROOT, load_config
from sim.data import temporal_split
from sim.kg import check_fields, template_writer
from sim.model import SMMHAITModel, load_with_requests


def good_g1(system, user, schema):
    return {f: {"value": opts[0], "confidence": 0.8} for f, opts in FIELDS.items()}


def test_g1_parses_valid_reply():
    fields, conf, valid, _ = g1_interpret(MockClient(good_g1), "complex assembly")
    assert valid and fields["TaskType"] == "Cognitive" and conf["TaskComplexity"] == 0.8


def test_g1_flags_invalid_reply():
    bad = MockClient(lambda s, u, sc: {"TaskType": {"value": "Welding", "confidence": 2}})
    fields, conf, valid, _ = g1_interpret(bad, "x")
    assert not valid and fields["TaskType"] is None and fields["KnowledgeType"] is None


def test_g2_faithfulness():
    w = np.array([1, 1, 1, 0.5, 2]) / 5.5
    m_h, m_a = np.array([0.8, 1.0, 0.5, 0.5, 0.5]), np.array([0.2, 0.0, 0.5, 0.5, 0.5])
    assert g2_faithfulness({"dimensions": ["difficulty", "knowledge_need"]}, m_h, m_a, w) == 1.0
    assert g2_faithfulness({"dimensions": ["difficulty", "strain"]}, m_h, m_a, w) == 0.5
    assert g2_faithfulness(None, m_h, m_a, w) == 0.0


EP = {"pattern": ("Physical", "Hard", "Tacit"), "m_h0": np.array([0.8, 1, 0.5, 0.4, 0.7]),
      "m_a0": np.array([0.5, 0.5, 0.5, 0.4, 0.4]), "m_star": np.array([0.65, 0.75, 0.5, 0.4, 0.55]),
      "executor_experience": "Expert", "vec": None}


def test_g3_llm_writer_accepted_when_faithful_rejected_when_not():
    faithful = lambda s, u, sc: {**{k: v for k, v in template_writer(EP).items()}, "pattern": list(EP["pattern"])}  # noqa: E731
    assert check_fields(make_llm_writer(MockClient(faithful))(EP), EP)
    wrong = lambda s, u, sc: {**faithful(s, u, sc), "expected_success": 0.95}  # noqa: E731
    assert not check_fields(make_llm_writer(MockClient(wrong))(EP), EP)
    assert not check_fields(make_llm_writer(MockClient(lambda s, u, sc: None))(EP), EP)


def test_embedding_interpreter_returns_valid_values():
    cfg = load_config()
    hist, test = temporal_split(load_with_requests(), cfg["run"]["split_date"])
    it = EmbeddingInterpreter(MockClient(good_g1), hist["request"], hist)
    out = it.interpret_many(test["request"].head(20))
    assert all(r[f] in FIELDS[f] for r in out for f in r)


def test_model_reads_precomputed_interpretations(tmp_path):
    cfg = load_config()
    df = load_with_requests()
    hist, test = temporal_split(df, cfg["run"]["split_date"])
    out = ROOT / "llm" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "g1_unit_test_mock.csv"
    g1 = df[["Task", *FIELDS]].copy()
    g1["ToolsUsed"] = g1["ToolsUsed"].fillna("None")
    g1.loc[g1.index[:5], "TaskType"] = None                      # invalid fields fall back to keywords
    g1.to_csv(path, index=False)
    try:
        log = SMMHAITModel("B1", seed=104, cfg=load_config(overrides={"use_case_2": {"interpreter": "file:unit_test_mock"}})).run()
        assert log["interp_ok"].mean() > 0.95                    # true attributes except the fallback rows
    finally:
        path.unlink()
