"""Load model parameters from a YAML file (defaults: configs/default.yaml)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path=DEFAULT_CONFIG, overrides=None):
    """Return the parameter dictionary, optionally updated with nested overrides.

    overrides: dict like {"alignment": {"tau": 0.0}} used by baselines, ablations and sensitivity runs.
    """
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for section, values in (overrides or {}).items():
        if section not in cfg:
            raise KeyError(f"unknown config section: {section}")
        for key, value in values.items():
            if key not in cfg[section]:
                raise KeyError(f"unknown parameter: {section}.{key}")
            cfg[section][key] = value
    a = cfg["alignment"]
    if a["eta_h"] + a["eta_a"] > 1:
        raise ValueError("eta_h + eta_a must be <= 1 (ODD §5.4, Proposition 2)")
    return cfg
