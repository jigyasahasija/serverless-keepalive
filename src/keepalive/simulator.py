"""Trace-driven keep-alive simulator.

The trace is replayed one keep-alive decision at a time. A decision happens when a function's run ends (a run is a
stretch of consecutive active minutes, see `build_runs`). A policy answers each decision with a window, the simulator
compares the window with when the function actually came back, and counts cold starts and wasted warm memory.

Minute semantics. After a run ends, its idle minutes are numbered 1, 2, 3, ... and the next run starts right after idle
minute `idle`. A window (prewarm, keep_until) keeps the function loaded during idle minutes prewarm+1 .. keep_until:

- the next run starts warm when prewarm < idle <= keep_until, and cold otherwise;
- wasted time is the loaded idle minutes before the next run (or before the end of the trace when there is none).

So a fixed 10-minute keep-alive is (0, 10): warm when the gap is 10 minutes or less, as in the EDA notebooks.

Assumptions, the same for every policy: a function stays loaded for its whole run; the first run of each function is
not a decision; execution time is ignored, since the trace has minute resolution.

Typical use:

    trace = load_trace(Path("data/processed/azure2019"), "Azure 2019", n_days=14, sample_frac=0.1)
    sim = Simulator(trace)
    results = sim.run([FixedKeepAlive(10), HybridHistogram(), Oracle()])
    results.table
"""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from keepalive.data import MINUTES_PER_DAY, Trace, build_runs
from keepalive.features import history_features

# Columns that describe what happens after a decision. Policies never see them (except the oracle).
OUTCOME_COLUMNS = ["idle", "next_invocations"]
REFERENCE_WINDOW = 10  # waste is reported relative to a fixed keep-alive of this many minutes


@dataclass
class Windows:
    """A policy's answer: per decision, idle minutes to stay unloaded first, and idle minute to unload after.

    `keep_until` may be `np.inf` (never unload). `prewarm` defaults to 0 (stay loaded from the end of the run).
    """

    keep_until: np.ndarray
    prewarm: np.ndarray | None = None

    def validated(self, n: int, name: str) -> "Windows":
        keep = np.asarray(self.keep_until, np.float64).reshape(-1)
        pre = np.zeros(n) if self.prewarm is None else np.asarray(self.prewarm, np.float64).reshape(-1)
        if len(keep) != n or len(pre) != n:
            raise ValueError(f"{name}: expected {n} windows, got keep_until={len(keep)}, prewarm={len(pre)}")
        if np.isnan(keep).any() or np.isnan(pre).any():
            raise ValueError(f"{name}: windows contain NaN")
        if (pre < 0).any() or (keep < 0).any():
            raise ValueError(f"{name}: windows must be non-negative")
        return Windows(np.maximum(keep, pre), pre)


@dataclass
class Context:
    """What a policy may look at when it decides.

    `history` holds every decision of the trace in time order per function (sorted by func, then end), with input
    columns only: no outcome columns. Each row's values were known when that run ended, so a policy may use any row
    of a function up to and including the one it decides for. `rows` are the positions in `history` to decide for.
    """

    history: pd.DataFrame
    rows: np.ndarray
    outcome: pd.DataFrame | None = None  # only given to policies with needs_outcome = True (the oracle)

    @property
    def inputs(self) -> pd.DataFrame:
        """The rows to decide for: one row per decision, in the order the windows must be returned."""
        return self.history.iloc[self.rows]


class Policy:
    """Base class for keep-alive policies. Subclass it and implement `windows`; `policies.py` has examples."""

    name: str = "policy"
    needs_outcome: bool = False  # True only for the oracle

    def fit(self, train: pd.DataFrame) -> None:
        """Optional training step. `train` has inputs, features and outcomes for decisions resolved before the test days."""

    def windows(self, ctx: Context) -> Windows:
        raise NotImplementedError


def build_decisions(trace: Trace) -> pd.DataFrame:
    """One row per keep-alive decision (the end of a run), sorted by function then time."""
    runs = build_runs(trace)
    func = runs["func"].to_numpy()
    idle = runs["idle"].to_numpy()
    first = np.r_[True, func[1:] != func[:-1]]
    has_next = idle >= 0
    invocations = runs["invocations"].to_numpy()
    funcs = trace.funcs
    return pd.DataFrame({
        "func": func.astype(np.int32),
        "start": runs["start"].to_numpy(np.int32),
        "end": runs["end"].to_numpy(np.int32),
        "run_minutes": (runs["end"] - runs["start"] + 1).to_numpy(np.int32),
        "run_invocations": invocations,
        # The gap that ended when this run started: known at decision time
        "prev_idle": np.where(first, np.nan, np.r_[np.nan, idle[:-1]]),
        "minutes_left": runs["minutes_left"].to_numpy(np.int32),
        "mem_mb": funcs["mem_mb"].to_numpy(np.float64)[func],
        "trigger": funcs["trigger"].to_numpy()[func],
        # Outcomes
        "idle": np.where(has_next, idle, np.nan),
        "next_invocations": np.where(has_next, np.r_[invocations[1:], np.nan], np.nan),
    })


def simulate(idle: np.ndarray, minutes_left: np.ndarray, w: Windows) -> tuple[np.ndarray, np.ndarray]:
    """Cold-start flag and wasted loaded minutes for each decision. `idle` is NaN when the trace ends first."""
    pre = np.zeros(len(idle)) if w.prewarm is None else w.prewarm
    has_next = ~np.isnan(idle)
    gap = np.where(has_next, idle, np.inf)
    cold = has_next & ~((gap > pre) & (gap <= w.keep_until))
    horizon = np.where(has_next, idle, minutes_left)
    waste = np.clip(np.minimum(horizon, w.keep_until) - pre, 0, None)
    return cold, waste


@dataclass
class Results:
    """`table` has one row per policy; `outcomes` has one row per scored decision for each policy."""

    table: pd.DataFrame
    outcomes: dict[str, pd.DataFrame] = field(default_factory=dict)

    def breakdown(self, groups: pd.Series | np.ndarray, metric: str = "cold %") -> pd.DataFrame:
        """A metric per group of functions. `groups` has one label per function (index = func), e.g. a cluster id."""
        labels = pd.Series(np.asarray(groups))
        rows = {}
        for name, out in self.outcomes.items():
            g = labels.to_numpy()[out["func"].to_numpy()]
            rows[name] = _metrics_by(out, g, metric)
        return pd.DataFrame(rows).T


def _metrics_by(out: pd.DataFrame, g: np.ndarray, metric: str) -> pd.Series:
    known = out["has_next"].to_numpy()
    if metric == "cold %":
        return pd.Series(out["cold"].to_numpy()[known]).groupby(g[known]).mean() * 100
    if metric == "wasted GB-min":
        return pd.Series(out["waste_gb_min"].to_numpy()).groupby(g).sum()
    raise ValueError(f"unknown metric {metric!r}; use 'cold %' or 'wasted GB-min'")


class Simulator:
    """Replays one trace. Splits it in time: policies train on the first `train_frac` of the days and are scored on
    the rest, with every earlier decision available as history.

    `features` builds the model inputs from the decision table (default: `history_features`). Pass your own function
    to add columns; it must only use each function's past, which `tests/test_simulator.py` checks for the default.
    `cold_cost_s`, one value per function, adds a "cold-start seconds" column (e.g. Huawei's recorded cold start time).
    """

    def __init__(self, trace: Trace, train_frac: float = 0.7, k: int = REFERENCE_WINDOW,
                 features: Callable[[pd.DataFrame], pd.DataFrame] | None = history_features,
                 cold_cost_s: np.ndarray | None = None):
        test_start = int(train_frac * trace.n_days) * MINUTES_PER_DAY
        if not 0 < test_start < trace.n_days * MINUTES_PER_DAY:
            raise ValueError(f"train_frac={train_frac} leaves no training or no test days")
        decisions = build_decisions(trace)
        if features is not None:
            extra = features(decisions)
            decisions = pd.concat([decisions, extra.drop(columns=decisions.columns, errors="ignore")], axis=1)
        self._setup(trace, decisions, test_start, k, cold_cost_s)

    def _setup(self, trace: Trace, decisions: pd.DataFrame, test_start: int, k: int, cold_cost_s) -> None:
        self.trace = trace
        self.k = k
        self.test_start = test_start
        self.decisions = decisions
        self.history = decisions.drop(columns=OUTCOME_COLUMNS)
        self.outcome = decisions[OUTCOME_COLUMNS]
        end = decisions["end"].to_numpy()
        idle = decisions["idle"].to_numpy()
        self.test_rows = np.flatnonzero(end >= self.test_start)
        # A training row's outcome must be known before the test days start: the next run began before them
        self.train_rows = np.flatnonzero((end < self.test_start) & (end + idle + 1 < self.test_start))
        self.cold_cost_s = None if cold_cost_s is None else np.asarray(cold_cost_s, np.float64)
        self._reference_waste: float | None = None

    def validation(self, days: int = 2) -> "Simulator":
        """A simulator over the training days only, scoring their last `days` days: the place to choose thresholds,
        quantiles or hyperparameters without looking at the test days. Choose there, then run the chosen policy here.

        It reuses this simulator's decisions and features (all causal), and treats the end of the training days as the
        end of the trace: a gap that ends in the test days is unknown, as if the trace stopped there.
        """
        train_days = self.test_start // MINUTES_PER_DAY
        if not 0 < days < train_days:
            raise ValueError(f"days must be between 1 and {train_days - 1}")
        cut = self.test_start
        d = self.decisions[self.decisions["end"].to_numpy() < cut].reset_index(drop=True)
        late = (d["end"] + d["idle"] + 1 >= cut).to_numpy()  # NaN compares False: already unknown
        d.loc[late, OUTCOME_COLUMNS] = np.nan
        d["minutes_left"] = (cut - d["end"] - 1).astype(np.int32)
        keep = self.trace.minute < cut
        trace = Trace(self.trace.name, train_days, self.trace.funcs, self.trace.func[keep], self.trace.minute[keep],
                      self.trace.count[keep])
        v = object.__new__(Simulator)
        v._setup(trace, d, (train_days - days) * MINUTES_PER_DAY, self.k, self.cold_cost_s)
        return v

    @property
    def train(self) -> pd.DataFrame:
        """Training decisions with inputs, features, outcomes and the label `back_within_k` (idle <= k)."""
        t = self.decisions.iloc[self.train_rows].copy()
        t["back_within_k"] = (t["idle"] <= self.k).astype(np.int8)
        return t

    @property
    def test(self) -> pd.DataFrame:
        """Scored decisions with outcomes, for analysis after a run. Policies never receive this."""
        return self.decisions.iloc[self.test_rows]

    def frequency_tier(self) -> pd.Series:
        """Per function: how often it was invoked in the training days. Index is func."""
        keep = self.trace.minute < self.test_start
        per_min = np.bincount(self.trace.func[keep], self.trace.count[keep], len(self.trace.funcs)) / self.test_start
        tier = np.select([per_min == 0, per_min <= 1 / 60, per_min <= 1],
                         ["not seen in training", "<= 1 per hour", "1 per hour to 1 per minute"], "> 1 per minute")
        return pd.Series(tier, name="tier")

    def cluster_groups(self, seed: int = 0) -> pd.Series:
        """Per function: its workload cluster from `clustering.fit_clusters`, fitted on the training days only so the
        labels say nothing about the test days. Clusters are numbered from the least to the most invoked, as in the
        EDA notebooks ("cluster 1" is the rarely invoked one). Index is func."""
        from keepalive.clustering import assign_clusters, fit_clusters
        from keepalive.data import build_daily_profiles

        profiles = build_daily_profiles(self.trace, self.test_start // MINUTES_PER_DAY)
        model = fit_clusters(profiles, seed)
        labels = assign_clusters(model, profiles)
        volume = pd.Series(profiles.sum(1)).groupby(labels).mean().drop(-1, errors="ignore")
        rank = {c: f"cluster {i + 1}" for i, c in enumerate(volume.sort_values().index)}
        rank[-1] = "not seen in training"
        return pd.Series([rank[c] for c in labels], name="cluster")

    def windows_for(self, policy: Policy, rows: np.ndarray | None = None) -> Windows:
        """Fit the policy on the training rows and return its windows for `rows` (default: the test rows)."""
        rows = self.test_rows if rows is None else rows
        policy.fit(self.train)
        ctx = Context(self.history, rows, self.outcome if policy.needs_outcome else None)
        return policy.windows(ctx).validated(len(rows), policy.name)

    def score(self, policy: Policy) -> tuple[dict, pd.DataFrame]:
        w = self.windows_for(policy)
        test = self.test
        idle = test["idle"].to_numpy()
        cold, waste = simulate(idle, test["minutes_left"].to_numpy(), w)
        has_next = ~np.isnan(idle)
        mem = test["mem_mb"].to_numpy()
        out = pd.DataFrame({"func": test["func"].to_numpy(), "has_next": has_next, "cold": cold,
                            "prewarm": w.prewarm, "keep_until": w.keep_until,
                            "waste_min": waste, "waste_gb_min": waste * mem / 1024})
        per_func = out.loc[has_next].groupby("func")["cold"].mean() * 100
        invocations = np.nansum(test["next_invocations"].to_numpy())
        row = {
            "cold starts": int(cold.sum()),
            "cold %": 100 * cold[has_next].mean() if has_next.any() else np.nan,
            "cold per 1k invocations": 1000 * cold.sum() / invocations if invocations else np.nan,
            "function cold % (p75)": per_func.quantile(0.75) if len(per_func) else np.nan,
            "wasted GB-min": out["waste_gb_min"].sum(),
        }
        if self.cold_cost_s is not None:
            row["cold-start seconds"] = float(self.cold_cost_s[out["func"].to_numpy()][cold].sum())
        return row, out

    def reference_waste(self) -> float:
        if self._reference_waste is None:
            from keepalive.policies import FixedKeepAlive
            self._reference_waste = float(self.score(FixedKeepAlive(REFERENCE_WINDOW))[0]["wasted GB-min"])
        return self._reference_waste

    def run(self, policies: Iterable[Policy], groups: pd.Series | np.ndarray | None = None) -> Results:
        """Score each policy on the test days. With `groups` (one label per function), adds cold % per group."""
        rows, outcomes = {}, {}
        ref = self.reference_waste()
        for p in policies:
            if p.name in rows:
                raise ValueError(f"two policies are named {p.name!r}; give one a different name")
            row, out = self.score(p)
            row[f"waste vs fixed {REFERENCE_WINDOW} %"] = 100 * row["wasted GB-min"] / ref if ref else np.nan
            rows[p.name], outcomes[p.name] = row, out
        results = Results(pd.DataFrame(rows).T.rename_axis("policy"), outcomes)
        if groups is not None:
            by = results.breakdown(groups).add_prefix("cold % | ")
            results.table = results.table.join(by)
        return results

    def sweep(self, make_policy: Callable[[float], Policy], values: Sequence[float]) -> pd.DataFrame:
        """Run one policy family over a knob (window, threshold, margin...): one row per value, for trade-off curves.

        A model inside the policy is trained once when the first value is run, if the policy only fits unfitted models
        (the adapters in `policies.py` do).
        """
        table = self.run([make_policy(v) for v in values]).table
        table.insert(0, "value", list(values))
        return table


def best_within(table: pd.DataFrame, max_waste: float = 100.0, waste: str = f"waste vs fixed {REFERENCE_WINDOW} %",
                cold: str = "cold %") -> str:
    """The policy with the fewest cold starts among those wasting at most `max_waste` (default: no more memory than the
    fixed 10-minute policy, the proposal's goal). Falls back to the least wasteful policy if none qualifies."""
    ok = table[table[waste] <= max_waste]
    return str(ok[cold].idxmin() if len(ok) else table[waste].idxmin())


def plot_tradeoff(results: Results | pd.DataFrame | None = None, curves: dict[str, pd.DataFrame] | None = None,
                  ax=None, x: str = f"waste vs fixed {REFERENCE_WINDOW} %", y: str = "cold %"):
    """Cold starts against wasted memory: one point per policy in `results`, one line per sweep in `curves`.
    Lower-left is better."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(7, 5))[1]
    for name, c in (curves or {}).items():
        ax.plot(c[x], c[y], marker=".", label=name)
    table = results.table if isinstance(results, Results) else results
    if table is not None:
        for name, r in table.iterrows():
            ax.scatter(r[x], r[y], zorder=3)
            ax.annotate(str(name), (r[x], r[y]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel(f"wasted memory ({x})")
    ax.set_ylabel(f"cold starts ({y})")
    ax.set_yscale("symlog", linthresh=0.1)
    if curves:
        ax.legend(fontsize=8)
    return ax
