"""E3/E7 dataset variants: the released dataset is unchanged; variants have the requested composition."""
import pandas as pd
import pytest

from sim.config import ROOT
from sim.config import load_config
from sim.model import SMMHAITModel

V = ROOT / "data" / "variants"


@pytest.mark.parametrize("nov,tac", [(0.15, 0.65), (0.65, 0.15)])
def test_e3_variant_composition(nov, tac):
    df = pd.read_csv(V / f"e3_nov{nov:.2f}_tac{tac:.2f}" / "smm_task_performance.csv")
    w = df.groupby("HumanID")["ExperienceLevel"].first()
    assert len(df) == 1050 and df["HumanID"].nunique() == 20
    assert (w == "Novice").mean() == pytest.approx(nov, abs=0.03)
    assert (df["KnowledgeType"] == "Tacit").mean() == pytest.approx(tac, abs=0.05)
    assert (df.groupby("HumanID")["ExperienceLevel"].nunique() == 1).all()


def test_e7_variant_sizes():
    for n in (50, 100, 200):
        df = pd.read_csv(V / f"e7_n{n}" / "smm_task_performance.csv")
        assert df["HumanID"].nunique() == n and len(df) == round(52.5 * n)


def test_model_runs_on_a_variant_folder():
    # folder wiring only; keyword reader because variant LLM readings are precomputed separately
    cfg = load_config(overrides={"use_case_2": {"interpreter": "keyword"}})
    log = SMMHAITModel("P", seed=106, cfg=cfg, data_dir=V / "e3_nov0.40_tac0.40").run()
    assert len(log) > 400 and log["requested"].str.startswith("H").all()
