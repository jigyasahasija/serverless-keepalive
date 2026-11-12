"""Model inputs for each keep-alive decision, built from the decision table (`simulator.build_decisions`).

Every feature uses only what was known when the run ended: the function's earlier idle gaps (`prev_idle` and before),
the run that just ended, the time of day and static metadata. `tests/test_simulator.py` checks that changing the
future does not change any feature.
"""
import warnings

import numpy as np
import pandas as pd

from keepalive.data import MINUTES_PER_DAY

N_LAGS = 5
FEATURES = [f"lag{j}" for j in range(1, N_LAGS + 1)] + [
    "lag_mean", "lag_std", "lag_min", "lag_max", "lag_median",
    "log_n_prior", "prior_mean", "prior_within_k", "prior_over_range",
    "log_run_minutes", "log_run_invocations", "log_age", "tod_sin", "tod_cos", "log_mem_mb",
]


def group_starts(func: np.ndarray) -> np.ndarray:
    """For each row, the position of its function's first row (rows sorted by function)."""
    idx = np.arange(len(func))
    first = np.r_[True, func[1:] != func[:-1]] if len(func) else np.zeros(0, bool)
    return np.maximum.accumulate(np.where(first, idx, 0))


def recent_gaps(func: np.ndarray, prev_idle: np.ndarray, n: int) -> np.ndarray:
    """(rows, n) array: column j is the (j+1)-th most recent idle gap of the function, NaN where there is none."""
    start = group_starts(func)
    idx = np.arange(len(func))
    out = np.full((len(func), n), np.nan)
    for j in range(n):
        ok = idx - j >= start
        out[ok, j] = prev_idle[idx[ok] - j]
    return out


def prior_sum(x: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Sum of x over each function's rows up to and including this one (NaN counts as 0)."""
    x = np.nan_to_num(x, nan=0.0)
    c = np.cumsum(x, dtype=np.float64)
    return c - (c[start] - x[start])


def history_features(decisions: pd.DataFrame, k: int = 10, hist_range: int = 240) -> pd.DataFrame:
    func = decisions["func"].to_numpy()
    prev = decisions["prev_idle"].to_numpy(np.float64)
    end = decisions["end"].to_numpy()
    start = group_starts(func)
    lags = np.log1p(recent_gaps(func, prev, N_LAGS))
    f = pd.DataFrame(lags.astype(np.float32), columns=[f"lag{j}" for j in range(1, N_LAGS + 1)], index=decisions.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN rows give NaN, which is what we want
        f["lag_mean"] = np.nanmean(lags, axis=1)
        f["lag_std"] = np.nanstd(lags, axis=1)
        f["lag_min"] = np.nanmin(lags, axis=1)
        f["lag_max"] = np.nanmax(lags, axis=1)
        f["lag_median"] = np.nanmedian(lags, axis=1)
        known = ~np.isnan(prev)
        n_prior = prior_sum(known.astype(float), start)
        f["log_n_prior"] = np.log1p(n_prior)
        f["prior_mean"] = prior_sum(np.log1p(prev), start) / n_prior
        f["prior_within_k"] = prior_sum((prev <= k).astype(float), start) / n_prior
        f["prior_over_range"] = prior_sum((prev > hist_range).astype(float), start) / n_prior
    f["log_run_minutes"] = np.log1p(decisions["run_minutes"].to_numpy())
    f["log_run_invocations"] = np.log1p(decisions["run_invocations"].to_numpy())
    f["log_age"] = np.log1p(end - decisions["start"].to_numpy()[start])
    tod = (end + 1) % MINUTES_PER_DAY
    f["tod_sin"] = np.sin(2 * np.pi * tod / MINUTES_PER_DAY)
    f["tod_cos"] = np.cos(2 * np.pi * tod / MINUTES_PER_DAY)
    f["log_mem_mb"] = np.log1p(decisions["mem_mb"].to_numpy())
    return f.astype(np.float32)
