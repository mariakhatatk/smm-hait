"""Statistics for the paper's comparisons (ODD §8.4).

All comparisons are *paired* across seeds: every condition is run with the same seeds, so the
difference per seed removes most of the seed-to-seed noise.

- mean and 95% CI (t distribution) per condition;
- paired test of a condition against a reference: paired t-test if the differences pass Shapiro-Wilk
  (p >= 0.05), otherwise Wilcoxon signed-rank;
- Holm correction over the family of comparisons reported in one table;
- effect size Cohen's d_z = mean(diff) / sd(diff) for paired data;
- a difference is called an improvement (or a deterioration) only if Holm-adjusted p < 0.05 AND
  |d_z| >= 0.2 (at least a small effect). Otherwise it is reported as "no difference".
"""
import numpy as np
import pandas as pd
from scipy import stats

ALPHA, SMALL_EFFECT = 0.05, 0.2


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half


def paired_test(a, b):
    """Compare paired samples a (condition) and b (reference). Returns a dict."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1) if n > 1 else np.nan
    if sd and sd > 0:
        dz = d.mean() / sd
    else:                                           # zero variance: effect is unbounded unless the difference is 0
        dz = 0.0 if np.isclose(d.mean(), 0) else float(np.sign(d.mean()) * np.inf)
    if n < 3:
        test, p = "none", np.nan
    elif np.allclose(d, d[0]):                      # identical difference on every seed (zero variance)
        test, p = "constant difference", 1.0 if np.isclose(d[0], 0) else 0.0
    else:
        normal = stats.shapiro(d).pvalue >= 0.05
        if normal:
            test, p = "paired t", float(stats.ttest_rel(a, b).pvalue)
        else:
            test, p = "Wilcoxon", float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    m, lo, hi = mean_ci(d)
    return {"n": n, "diff": m, "diff_lo": lo, "diff_hi": hi, "d_z": dz, "test": test, "p": p}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def verdict(p_adj, dz, higher_is_better=True):
    if not (p_adj < ALPHA and abs(dz) >= SMALL_EFFECT):
        return "no difference"
    better = (dz > 0) == higher_is_better
    return "improvement" if better else "deterioration"


def compare_to_reference(per_seed, metric, reference, conditions=None, higher_is_better=True):
    """per_seed: DataFrame with columns label, seed, <metric>. One row per comparison, Holm within the table."""
    wide = per_seed.pivot(index="seed", columns="label", values=metric)
    conditions = [c for c in (conditions or wide.columns) if c != reference]
    rows = []
    for c in conditions:
        pair = wide[[c, reference]].dropna()
        r = paired_test(pair[c], pair[reference])
        m, lo, hi = mean_ci(pair[c])
        rows.append({"condition": c, "reference": reference, "metric": metric, "mean": m, "lo": lo, "hi": hi, **r})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].fillna(1.0))
        out["verdict"] = [verdict(p, d, higher_is_better) for p, d in zip(out["p_holm"], out["d_z"])]
    return out


def reference_vs_conditions(per_seed, metric, reference, conditions=None, higher_is_better=True):
    """Same table seen from the reference (the proposed model): diff = reference - condition, and the
    verdict says whether the reference is better or worse than that condition."""
    t = compare_to_reference(per_seed, metric, reference, conditions, higher_is_better)
    if not len(t):
        return t
    t = t.rename(columns={"mean": "condition_mean", "lo": "condition_lo", "hi": "condition_hi"})
    t["diff"], t["diff_lo"], t["diff_hi"] = -t["diff"], -t["diff_hi"], -t["diff_lo"]
    t["d_z"] = -t["d_z"]
    t["verdict"] = [verdict(p, d, higher_is_better).replace("improvement", "P better").replace("deterioration", "P worse")
                    for p, d in zip(t["p_holm"], t["d_z"])]
    return t
