"""Held-out wording test (E6): paraphrases with identical structure and no keyword-reader keywords."""
import importlib.util

import pandas as pd

from sim.config import ROOT
from sim.interpret import VOCAB

spec = importlib.util.spec_from_file_location("gr", ROOT / "data" / "generator" / "generate_requests.py")
gr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gr)


def all_phrases(v):
    return [p for d in v.values() for opts in d.values() for p in opts if p]


def test_heldout_vocabulary_has_no_keyword_reader_keyword():
    for p in all_phrases(gr.HELDOUT):
        text = f" {p.lower()} "
        hits = [kw for kw in VOCAB if kw in text]
        assert not hits, (p, hits)


def test_heldout_lists_mirror_base_lists():
    for part in gr.BASE:
        for k, opts in gr.BASE[part].items():
            assert len(gr.HELDOUT[part][k]) == len(opts), (part, k)


def test_heldout_requests_are_paraphrases_with_same_structure():
    base = pd.read_csv(ROOT / "data" / "task_requests.csv")
    held = pd.read_csv(ROOT / "data" / "task_requests_heldout.csv")
    assert (base["Task"] == held["Task"]).all()
    assert (base["register"] == held["register"]).all()
    assert (base["dropped"].fillna("") == held["dropped"].fillna("")).all()
    assert (base["request"] != held["request"]).mean() > 0.95
