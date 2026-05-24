from pathlib import Path
import numpy as np
import pandas as pd


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(df, path):
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def clip_series(x, low, high):
    return np.minimum(np.maximum(x, low), high)


def safe_divide(numerator, denominator, default=0.0):
    denominator = np.asarray(denominator)
    numerator = np.asarray(numerator)
    out = np.full_like(numerator, fill_value=default, dtype=float)
    mask = denominator != 0
    out[mask] = numerator[mask] / denominator[mask]
    return out


def make_risk_bucket(pd_values, q=10):
    s = pd.Series(pd_values)
    ranked = s.rank(method="first")
    buckets = pd.qcut(ranked, q=q, labels=False) + 1
    return buckets.astype(int).values


def choose_from_config_mix(cfg_table, filter_col, filter_value, value_col, prob_col, rng):
    sub = cfg_table[cfg_table[filter_col].astype(str) == str(filter_value)].copy()
    if sub.empty:
        raise ValueError(f"Config row not found: {filter_col}={filter_value}")
    probs = sub[prob_col].astype(float).values
    probs = probs / probs.sum()
    return rng.choice(sub[value_col].values, p=probs)
