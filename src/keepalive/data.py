from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MINUTES_PER_DAY = 1440


@dataclass
class Trace:
    name: str
    n_days: int
    # One row per function: raw_id (its id in the raw files), trigger (shared group name) and mem_mb (memory charged while warm)
    funcs: pd.DataFrame
    # One row per (function, minute) with at least one invocation, sorted by function then minute
    func: np.ndarray
    minute: np.ndarray
    count: np.ndarray


def load_trace(trace_dir: Path, name: str, n_days: int, sample_frac: float) -> Trace:
    # The Parquet files come from scripts/preprocess_data.py; func in invocations.parquet is the row number in functions.parquet
    functions = pd.read_parquet(trace_dir / "functions.parquet")
    # Hash-based so a function is kept or dropped the same way on every load
    buckets = pd.util.hash_pandas_object(functions["raw_id"], index=False).to_numpy() % 10_000
    keep = buckets < sample_frac * 10_000
    invocations = pd.read_parquet(
        trace_dir / "invocations.parquet",
        filters=None if keep.all() else [("func", "in", np.flatnonzero(keep).tolist())],
    )
    # Renumber the kept functions from 0, so func is still a row number in funcs
    func = (np.cumsum(keep) - 1)[invocations["func"].to_numpy()].astype(np.int32)
    minute = invocations["minute"].to_numpy(np.int32)
    # pyarrow does not promise the file's row order after a filter, and build_runs needs function-then-minute order
    order = np.lexsort((minute, func))
    # source_func is the function's number in the Parquet files, for joining other per-function files (e.g. cold_starts.parquet)
    funcs = functions.loc[keep, ["raw_id", "trigger", "mem_mb"]].reset_index(drop=True)
    funcs["source_func"] = np.flatnonzero(keep).astype(np.int32)
    return Trace(name, n_days, funcs, func[order], minute[order], invocations["count"].to_numpy(np.int64)[order])


def build_runs(trace: Trace) -> pd.DataFrame:
    # A run is a stretch of consecutive active minutes. The keep-alive decision happens when a run ends,
    # and idle is the number of empty minutes before the function's next run (-1 if the trace ends first).
    func, minute = trace.func, trace.minute
    new_run = np.ones(len(func), bool)
    new_run[1:] = (func[1:] != func[:-1]) | (minute[1:] != minute[:-1] + 1)
    starts = np.flatnonzero(new_run)
    ends = np.r_[starts[1:], len(func)] - 1
    runs = pd.DataFrame({
        "func": func[starts],
        "start": minute[starts],
        "end": minute[ends],
        "invocations": np.add.reduceat(trace.count, starts).astype(np.float64),
    })
    same_func_next = np.r_[runs["func"].to_numpy()[1:] == runs["func"].to_numpy()[:-1], False]
    next_start = np.r_[runs["start"].to_numpy()[1:], 0]
    runs["idle"] = np.where(same_func_next, next_start - runs["end"] - 1, -1).astype(np.int32)
    runs["minutes_left"] = trace.n_days * MINUTES_PER_DAY - runs["end"] - 1
    return runs


def build_daily_profiles(trace: Trace, last_day: int) -> np.ndarray:
    # Mean invocations per minute of day over days [0, last_day), one 1,440-long row per function
    keep = trace.minute < last_day * MINUTES_PER_DAY
    profiles = np.zeros((len(trace.funcs), MINUTES_PER_DAY), np.float32)
    np.add.at(profiles, (trace.func[keep], trace.minute[keep] % MINUTES_PER_DAY), trace.count[keep])
    return profiles / last_day
