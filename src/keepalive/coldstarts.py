"""Huawei's recorded cold starts, for use with the simulator.

The Huawei trace logs, per function and minute, how many cold starts the production platform had and their average
time (`cold_starts.parquet` from `scripts/preprocess_data.py`). Two uses:

- `cold_cost_seconds` gives each function's average cold-start time, for `Simulator(..., cold_cost_s=...)`, which then
  reports cold starts weighted by how slow they are.
- `recorded_policy_row` scores what Huawei's own platform actually did on the simulator's test decisions, with the same
  `cold %` definition, so the simulated policies can be compared with reality.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from keepalive.data import Trace
from keepalive.simulator import Simulator


def load_cold_starts(trace_dir: Path, trace: Trace) -> pd.DataFrame:
    """cold_starts.parquet with `func` renumbered to the trace's (sampled) functions; other functions are dropped."""
    cold = pd.read_parquet(trace_dir / "cold_starts.parquet")
    to_trace = np.full(int(max(cold["func"].max(), trace.funcs["source_func"].max())) + 1, -1, np.int64)
    to_trace[trace.funcs["source_func"].to_numpy()] = np.arange(len(trace.funcs))
    cold["func"] = to_trace[cold["func"].to_numpy()]
    return cold[cold["func"] >= 0].reset_index(drop=True)


def cold_cost_seconds(cold: pd.DataFrame, n_funcs: int) -> np.ndarray:
    """Per function: its average cold-start time in seconds, weighted by count. Functions with no recorded cold start
    get the median over the functions that have one."""
    total = np.bincount(cold["func"], cold["count"] * cold["avg_seconds"], n_funcs)
    count = np.bincount(cold["func"], cold["count"], n_funcs)
    cost = np.divide(total, count, out=np.full(n_funcs, np.nan), where=count > 0)
    return np.where(np.isnan(cost), np.nanmedian(cost) if (count > 0).any() else 0.0, cost)


def recorded_cold_flags(sim: Simulator, cold: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """For the test decisions that have a next run: their func, and whether Huawei logged that run as a cold start.

    Cold starts look logged up to a minute late (see `huawei_eda.ipynb`, section 6), so a run counts as cold when a
    cold start is logged in its first minute or the next.
    """
    test = sim.test
    known = test["idle"].notna().to_numpy()
    func = test["func"].to_numpy()[known].astype(np.int64)
    start = (test["end"].to_numpy()[known] + test["idle"].to_numpy()[known] + 1).astype(np.int64)
    logged = cold["func"].to_numpy(np.int64) * (1 << 32) + cold["minute"].to_numpy(np.int64)
    key = func * (1 << 32) + start
    return func, np.isin(key, logged) | np.isin(key + 1, logged)


def recorded_policy_row(sim: Simulator, cold: pd.DataFrame, groups: pd.Series | np.ndarray | None = None,
                        name: str = "Recorded by Huawei") -> pd.DataFrame:
    """One table row in the format of `Simulator.run`: what Huawei's platform did on the test decisions, scored with
    the same `cold %` definition. Waste is unknown, so those columns are left out. With `groups` (one label per
    function), adds cold % per group."""
    test = sim.test
    func, is_cold = recorded_cold_flags(sim, cold)
    per_func = pd.Series(is_cold).groupby(func).mean() * 100
    invocations = np.nansum(test["next_invocations"].to_numpy())
    row = {"cold starts": int(is_cold.sum()), "cold %": 100 * is_cold.mean() if len(is_cold) else np.nan,
           "cold per 1k invocations": 1000 * is_cold.sum() / invocations if invocations else np.nan,
           "function cold % (p75)": per_func.quantile(0.75) if len(per_func) else np.nan}
    if sim.cold_cost_s is not None:
        row["cold-start seconds"] = float(sim.cold_cost_s[func][is_cold].sum())
    if groups is not None:
        g = np.asarray(groups)[func]
        for label, value in (pd.Series(is_cold).groupby(g).mean() * 100).items():
            row[f"cold % | {label}"] = value
    return pd.DataFrame([row], index=pd.Index([name], name="policy"))
