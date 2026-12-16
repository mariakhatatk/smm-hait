"""Step-1 checks: environment, configuration and data are what the ODD says they are."""
import hashlib
import subprocess
import sys

import pandas as pd
import pytest

from sim.config import ROOT, load_config

DATA = ROOT / "data" / "smm_task_performance_v2.csv"
PARAMS = ROOT / "data" / "generation_params.json"
GENERATOR = ROOT / "data" / "generator" / "generate_dataset.py"
DICTIONARY = ROOT / "data" / "generator" / "data_dictionary.csv"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mesa_version_is_pinned():
    import mesa
    assert mesa.__version__ == "2.3.2"


def test_config_matches_odd_defaults():
    cfg = load_config()
    assert cfg["alignment"]["tau"] == 0.80
    assert cfg["alignment"]["eta_h"] + cfg["alignment"]["eta_a"] <= 1
    assert cfg["trust"]["kappa"] == 0.10
    assert cfg["use_case_2"]["theta"] == 0.85
    assert cfg["knowledge_graph"]["epsilon_ext"] == 0.30
    assert cfg["ai_learning"]["window"] == "expanding"


def test_config_rejects_unknown_parameters():
    with pytest.raises(KeyError):
        load_config(overrides={"alignment": {"not_a_parameter": 1}})


def test_dataset_schema():
    df = pd.read_csv(DATA)
    assert df.shape == (1050, 27)
    assert df["HumanID"].nunique() == 20
    # persistent workers: one experience level per worker
    assert (df.groupby("HumanID")["ExperienceLevel"].nunique() == 1).all()
    # valid timestamps
    dur = pd.to_datetime(df["TaskEndTime"]) - pd.to_datetime(df["TaskStartTime"])
    assert (dur.dt.total_seconds() > 0).all()


def test_data_dictionary_flags_post_task_columns():
    dd = pd.read_csv(DICTIONARY)
    post = set(dd.loc[dd["Measured"].str.contains("Post-task"), "Column"])
    assert {"TaskOutcome", "SatisfactionLevel", "HumanAccuracy", "TaskEndTime"} <= post


def test_generator_reproduces_dataset_exactly(tmp_path):
    out = tmp_path / "smm_task_performance_v2.csv"
    subprocess.run([sys.executable, str(GENERATOR), "--seed", "2026", "--out", str(out)], check=True,
                   capture_output=True)
    assert sha256(out) == sha256(DATA), "regenerated CSV differs from the released dataset"
    assert sha256(out.with_name("generation_params.json")) == sha256(PARAMS)
