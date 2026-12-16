"""E4 parameter mapping: ranges from ODD §7, eta constraint, integer parameters."""
import importlib.util

import numpy as np

from sim.config import ROOT, load_config

spec = importlib.util.spec_from_file_location("e4", ROOT / "experiments" / "e4_sensitivity.py")
e4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e4)


def test_every_parameter_maps_to_an_existing_config_key():
    cfg = load_config()
    for name, sec, key, lo, hi, is_int in e4.PARAMS:
        assert lo < hi, name
        if key is not None:
            assert key in cfg[sec], name


def test_eta_constraint_always_holds_and_integers_are_rounded():
    names = [p[0] for p in e4.PARAMS]
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = [rng.uniform(p[3], p[4]) for p in e4.PARAMS]
        ov = e4.to_overrides(names, x)
        cfg = load_config(overrides=ov)            # load_config raises if eta_h + eta_a > 1
        a = cfg["alignment"]
        assert a["eta_h"] + a["eta_a"] <= 1 + 1e-12
        assert isinstance(cfg["alignment"]["r_max"], int) and isinstance(cfg["decision"]["k_cand"], int)
        assert isinstance(cfg["knowledge_graph"]["v_min"], int)


def test_unsampled_parameters_keep_defaults():
    ov = e4.to_overrides(["tau"], [0.5])
    assert ov == {"alignment": {"tau": 0.5}}
