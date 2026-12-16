"""Step-2 tests: temporal split, leakage guard (V9), real AI learning, environment = generator (V8)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sim import environment
from sim.ai_learning import RiskModel, TeammateModel, online_predictions
from sim.config import load_config
from sim.data import LeakageError, PRE_TASK_FEATURES, load_tasks, temporal_split


@pytest.fixture(scope="module")
def data():
    cfg = load_config()
    df = load_tasks()
    hist, test = temporal_split(df, cfg["run"]["split_date"])
    return cfg, df, hist, test


def test_temporal_split_has_no_overlap(data):
    cfg, df, hist, test = data
    assert len(hist) + len(test) == len(df) == 1050
    assert hist["start"].max() < pd.Timestamp(cfg["run"]["split_date"]) <= test["start"].min()


@pytest.mark.parametrize("forbidden", ["TaskOutcome", "HumanAccuracy", "SatisfactionLevel", "FocusLevel",
                                       "HumanCompletionTime", "HumanID"])
def test_V9_leakage_guard_rejects_post_task_columns(data, forbidden):
    cfg, _, hist, _ = data
    with pytest.raises(LeakageError):
        RiskModel(cfg, seed=0).fit(hist, PRE_TASK_FEATURES + [forbidden])


def test_ai_really_learns(data):
    """Answers R6.4: with real labels the classifier beats chance on unseen future tasks."""
    cfg, _, hist, test = data
    p = RiskModel(cfg, seed=0).fit(hist).predict(test)
    auc = roc_auc_score(test["success"], p)
    assert auc > 0.75, auc
    # the submitted paper's setup (one example, one label) cannot be trained at all
    with pytest.raises(ValueError):
        RiskModel(cfg, seed=0).fit(hist.iloc[:1].assign(success=1))


def test_online_predictions_use_only_past_tasks(data):
    cfg, _, hist, test = data
    p = online_predictions(hist, test, cfg, seed=0)
    assert len(p) == len(test) and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(test["success"], p) > 0.75


def test_teammate_model_beta_update(data):
    cfg, _, hist, _ = data
    tm = TeammateModel(cfg).init_from(hist)
    w, t = hist.iloc[0]["HumanID"], hist.iloc[0]["TaskType"]
    a, b = tm.ab[(w, t)]
    tm.update(w, t, True)
    assert tm.ab[(w, t)] == [a + 1, b]
    assert tm.mean("H999", "Physical") == 0.5          # unseen worker -> prior mean


def test_V8_environment_uses_the_generator_functions():
    """The environment must call the generator's own functions, not a copy of the equations."""
    src = open(environment.__file__).read()
    assert "gen.execute_task(" in src and "gen.sample_state(" in src
    assert environment.gen.__file__.endswith("data/generator/generate_dataset.py")


def test_environment_is_deterministic(data):
    _, _, hist, test = data
    outs = []
    for _ in range(2):
        env = environment.Environment(hist, seed=7)
        outs.append([env.execute(r.HumanID, env.observed_state(r._asdict()), r._asdict())["accuracy"]
                     for r in test.head(50).itertuples()])
    assert outs[0] == outs[1]


def test_human_only_replay_matches_logged_data(data):
    """Validation: replaying the logged allocation (B0) reproduces the dataset's outcome level."""
    _, _, hist, test = data
    rates, accs = [], []
    for seed in range(20):
        env = environment.Environment(hist, seed=seed)
        res = [env.execute(r.HumanID, env.observed_state(r._asdict()), r._asdict()) for r in test.itertuples()]
        rates.append(np.mean([x["success"] for x in res]))
        accs.append(np.mean([x["accuracy"] for x in res]))
    assert abs(np.mean(rates) - test["success"].mean()) < 0.03, (np.mean(rates), test["success"].mean())
    assert abs(np.mean(accs) - test["HumanAccuracy"].mean()) < 1.5


def test_label_shuffle_control_falls_to_chance():
    """R6.4 control: with permuted training labels the AI must lose its skill (AUC near 0.5)."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sim.ai_learning import RiskModel
    from sim.config import load_config
    from sim.data import load_tasks, temporal_split
    cfg = load_config()
    hist, test = temporal_split(load_tasks(), cfg["run"]["split_date"])
    real = roc_auc_score(test["success"], RiskModel(cfg, 100).fit(hist).predict(test))
    sh = hist.copy()
    sh["success"] = np.random.default_rng(100).permutation(hist["success"].values)
    shuffled = roc_auc_score(test["success"], RiskModel(cfg, 100).fit(sh).predict(test))
    assert real > 0.75
    assert abs(shuffled - 0.5) < 0.1
