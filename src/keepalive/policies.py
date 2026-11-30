"""Keep-alive policies for `keepalive.simulator`.

Baselines: `NeverWarm`, `AlwaysWarm`, `FixedKeepAlive`, `HybridHistogram` (Shahrad et al., ATC 2020) and `Oracle`.
Adapters that turn a scikit-learn-style model into a policy: `ClassifierPolicy`, `RegressorPolicy`, `QuantilePolicy`.
`FunctionPolicy` wraps any function of the decision inputs, for anything else (e.g. an LLM decision model).
`ByGroup` applies a different policy to each group of functions (e.g. per frequency tier).

Adapters train the model on the simulator's training rows when it is not fitted yet, and use it as is otherwise.
"""
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from keepalive.features import FEATURES, group_starts, histogram_stats, recent_gaps
from keepalive.simulator import Context, Policy, Windows

HIST_RANGE = 240  # minutes: the hybrid histogram's range and the default cap on learned windows


# ---------------------------------------------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------------------------------------------

class FixedKeepAlive(Policy):
    """Keep the function loaded for a fixed number of idle minutes after every run."""

    def __init__(self, minutes: float, name: str | None = None):
        self.minutes = minutes
        self.name = name or f"Fixed {minutes:g} min"

    def windows(self, ctx: Context) -> Windows:
        return Windows(np.full(len(ctx.rows), float(self.minutes)))


class NeverWarm(FixedKeepAlive):
    """Unload as soon as a run ends: every run after a gap is cold, no memory is wasted."""

    def __init__(self):
        super().__init__(0, "Never keep warm")


class AlwaysWarm(FixedKeepAlive):
    """Never unload: no cold starts, the most wasted memory."""

    def __init__(self):
        super().__init__(np.inf, "Always warm")


class Oracle(Policy):
    """Knows the next idle time. With `prewarm`, it loads the function one minute before each run (0 cold starts,
    1 minute of waste per run). Without it, it keeps the function exactly as long as needed when that is at most
    `cap` minutes, and unloads it at once otherwise. Use it as the best case."""

    needs_outcome = True

    def __init__(self, prewarm: bool = False, cap: float = HIST_RANGE):
        self.prewarm, self.cap = prewarm, cap
        self.name = "Oracle (pre-warm)" if prewarm else "Oracle (keep-alive)"

    def windows(self, ctx: Context) -> Windows:
        assert ctx.outcome is not None
        idle = ctx.outcome["idle"].to_numpy()[ctx.rows]
        known = ~np.isnan(idle)
        if self.prewarm:
            return Windows(np.where(known, idle, 0), np.where(known, idle - 1, 0))
        return Windows(np.where(known & (idle <= self.cap), idle, 0))


class HybridHistogram(Policy):
    """The hybrid histogram policy of Shahrad et al., applied per function, from the gaps seen so far.

    A histogram of the function's past idle times (1 to `hist_range` minutes) sets the window: pre-warm at the
    `head_q` percentile less `margin`, keep until the `tail_q` percentile plus `margin`. When the histogram is not
    representative (fewer than `min_obs` gaps, or a coefficient of variation below `cv_threshold`), it falls back to a
    fixed `hist_range` keep-alive. With `forecast=True`, functions whose gaps are mostly longer than the range use the
    median of their last 10 gaps instead, a stand-in for the paper's ARIMA model, which we do not re-implement.
    `min_obs` is our assumption: the paper gives no number.
    """

    def __init__(self, hist_range: int = HIST_RANGE, head_q: float = 0.05, tail_q: float = 0.99,
                 cv_threshold: float = 2.0, min_obs: int = 5, margin: float = 0.10, prewarm: bool = True,
                 forecast: bool = False, forecast_margin: float = 0.15, name: str | None = None):
        self.hist_range, self.head_q, self.tail_q = hist_range, head_q, tail_q
        self.cv_threshold, self.min_obs, self.margin = cv_threshold, min_obs, margin
        self.prewarm, self.forecast, self.forecast_margin = prewarm, forecast, forecast_margin
        self.name = name or ("Hybrid histogram" + ("" if prewarm else " (no pre-warm)") + (" + forecast" if forecast else ""))

    def windows(self, ctx: Context) -> Windows:
        h = ctx.history
        func = h["func"].to_numpy()
        prev = h["prev_idle"].to_numpy(np.float64)
        # Only the functions being decided for need their histograms
        need = np.isin(func, np.unique(func[ctx.rows]))
        q, cv, total = histogram_stats(func, prev, (self.head_q, self.tail_q), self.hist_range, need)
        ok = (total >= self.min_obs) & (cv >= self.cv_threshold)
        pre = np.where(ok, np.floor((1 - self.margin) * q[:, 0]), 0)
        keep = np.where(ok, np.ceil((1 + self.margin) * q[:, 1]), float(self.hist_range))
        if not self.prewarm:
            pre[:] = 0
        if self.forecast:
            pre, keep = self._forecast(func, prev, pre, keep)
        return Windows(keep[ctx.rows], pre[ctx.rows])

    def _forecast(self, func, prev, pre, keep):
        start = group_starts(func)
        known = ~np.isnan(prev)
        c_known, c_oob = np.cumsum(known), np.cumsum(prev > self.hist_range)
        n = c_known - (c_known[start] - known[start])
        oob = c_oob - (c_oob[start] - (prev[start] > self.hist_range))
        with np.errstate(invalid="ignore"):
            use = (n > 0) & (oob / np.maximum(n, 1) > 0.5)
        recent = np.nanmedian(np.where(use[:, None], recent_gaps(func, prev, 10), 0.0), axis=1)
        m = self.forecast_margin
        f_pre = np.floor((1 - m) * recent)
        f_keep = np.minimum(np.ceil((1 + m) * recent), f_pre + self.hist_range)
        return np.where(use, f_pre, pre), np.where(use, f_keep, keep)


# ---------------------------------------------------------------------------------------------------------------
# Adapters for trained models
# ---------------------------------------------------------------------------------------------------------------

def _is_fitted(model) -> bool:
    try:
        check_is_fitted(model)
        return True
    except NotFittedError:
        return False


def _matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    # pandas 3 returns read-only arrays, which some scikit-learn models (e.g. decision trees) reject; copy to a
    # writable one. Models therefore see plain arrays, in the column order of `features`.
    return np.array(df[features].to_numpy(), copy=True)


def _subsample(train: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or len(train) <= max_rows:
        return train
    return train.sample(max_rows, random_state=seed).sort_index()


def function_weights(train: pd.DataFrame) -> np.ndarray:
    """One over each decision's function's number of training decisions, scaled to mean 1, so every function counts
    the same in training however often it runs."""
    counts = train["func"].map(train["func"].value_counts()).to_numpy(np.float64)
    w = 1 / counts
    return w * len(w) / w.sum()


def _fit_weighted(model, X: np.ndarray, y: np.ndarray, w: np.ndarray | None):
    if w is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):  # a scikit-learn Pipeline routes the weight to its last step
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


class ModelPolicy(Policy):
    """Shared plumbing: feature columns, training on the simulator's train rows, prediction on the decisions.

    `weight="function"` weights each training decision by one over its function's decision count (see
    `function_weights`), so rarely invoked functions count as much as busy ones."""

    def __init__(self, model, features: Sequence[str] = FEATURES, max_train_rows: int | None = 1_000_000,
                 seed: int = 0, name: str | None = None, weight: str | None = None):
        if weight not in (None, "function"):
            raise ValueError("weight must be None or 'function'")
        self.model, self.features = model, list(features)
        self.max_train_rows, self.seed, self.weight = max_train_rows, seed, weight
        self.name = name or type(model).__name__

    def target(self, train: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def fit(self, train: pd.DataFrame) -> None:
        if not _is_fitted(self.model):
            if self.weight == "function":
                # Weights come from the full training set, before subsampling, so they reflect real decision counts
                train = train.assign(_w=function_weights(train))
            t = _subsample(train, self.max_train_rows, self.seed)
            w = t["_w"].to_numpy() if self.weight == "function" else None
            _fit_weighted(self.model, _matrix(t, self.features), self.target(t), w)

    def X(self, ctx: Context) -> np.ndarray:
        return _matrix(ctx.inputs, self.features)


class ClassifierPolicy(ModelPolicy):
    """A classifier of "invoked again within k minutes". Keep the function k minutes when the predicted probability
    is at least `threshold`, otherwise keep it `otherwise` minutes (default: unload at once).
    Sweep `threshold` to trace the trade-off curve."""

    def __init__(self, model, k: int = 10, threshold: float = 0.5, otherwise: float = 0, **kw):
        super().__init__(model, **kw)
        self.k, self.threshold, self.otherwise = k, threshold, otherwise
        if "name" not in kw:
            self.name = f"{self.name} p>={threshold:g} keeps {k} min"

    def target(self, train):
        return (train["idle"] <= self.k).to_numpy().astype(int)

    def windows(self, ctx):
        p = self.model.predict_proba(self.X(ctx))[:, 1]
        return Windows(np.where(p >= self.threshold, self.k, self.otherwise))


class RegressorPolicy(ModelPolicy):
    """A regressor of the next idle time, trained on log1p(idle). Keeps the function until the prediction plus
    `margin`, capped at `cap` minutes. With `prewarm`, it also unloads it until the prediction minus `margin`."""

    def __init__(self, model, margin: float = 0.10, cap: float = HIST_RANGE, prewarm: bool = False, **kw):
        super().__init__(model, **kw)
        self.margin, self.cap, self.prewarm = margin, cap, prewarm
        if "name" not in kw:
            self.name = f"{self.name} margin {margin:g}" + (" pre-warm" if prewarm else "")

    def target(self, train):
        return np.log1p(train["idle"].to_numpy())

    def windows(self, ctx):
        pred = np.clip(np.expm1(self.model.predict(self.X(ctx))), 0, None)
        pre = np.floor((1 - self.margin) * pred) if self.prewarm else np.zeros(len(pred))
        keep = np.minimum(np.ceil((1 + self.margin) * pred), pre + self.cap)
        return Windows(keep, pre)


class QuantilePolicy(Policy):
    """Two quantile models of the next idle time (e.g. the 0.05 and 0.99 quantiles of log1p(idle)): pre-warm at the
    low one less `margin`, keep until the high one plus `margin`. The load time is capped at `cap` minutes, but the
    reload can be scheduled any time ahead, so a function that runs once a day can be loaded shortly before."""

    def __init__(self, low_model, high_model, features: Sequence[str] = FEATURES, margin: float = 0.10,
                 cap: float = HIST_RANGE, max_train_rows: int | None = 1_000_000, seed: int = 0, name: str | None = None,
                 weight: str | None = None):
        self.low = ModelPolicy(low_model, features, max_train_rows, seed, weight=weight)
        self.high = ModelPolicy(high_model, features, max_train_rows, seed, weight=weight)
        for m in (self.low, self.high):
            m.target = _jittered_log_idle(seed)  # type: ignore[method-assign]
        self.margin, self.cap = margin, cap
        self.name = name or "Quantile pre-warm"

    def fit(self, train):
        self.low.fit(train)
        self.high.fit(train)

    def windows(self, ctx):
        lo = np.rint(np.clip(np.expm1(self.low.model.predict(self.low.X(ctx))), 0, None))
        hi = np.rint(np.clip(np.expm1(self.high.model.predict(self.high.X(ctx))), 0, None))
        pre = np.floor((1 - self.margin) * lo)
        keep = np.minimum(np.maximum(np.ceil((1 + self.margin) * hi), pre + 1), pre + self.cap)
        return Windows(keep, pre)


def _jittered_log_idle(seed: int):
    # Idle times are whole minutes and most are 1, so low quantiles sit on the minimum and quantile-loss trees cannot
    # split. Half a minute of uniform noise either side makes the target continuous.
    def target(train: pd.DataFrame) -> np.ndarray:
        idle = train["idle"].to_numpy()
        return np.log1p(idle + np.random.default_rng(seed).uniform(-0.5, 0.5, len(idle)))
    return target


class FunctionPolicy(Policy):
    """Any function of the decision inputs. `fn(inputs)` returns keep_until, or a (keep_until, prewarm) pair, or
    `Windows`. `inputs` has one row per decision, with the columns of `Simulator.history`."""

    def __init__(self, name: str, fn: Callable[[pd.DataFrame], object], fit: Callable[[pd.DataFrame], None] | None = None):
        self.name, self.fn, self._fit = name, fn, fit

    def fit(self, train):
        if self._fit is not None:
            self._fit(train)

    def windows(self, ctx):
        out = self.fn(ctx.inputs)
        if isinstance(out, Windows):
            return out
        if isinstance(out, tuple):
            return Windows(np.asarray(out[0]), np.asarray(out[1]))
        return Windows(np.asarray(out))


class ByGroup(Policy):
    """A different policy for each group of functions. `groups` has one label per function (index = func), e.g.
    `Simulator.frequency_tier()`; `policies` maps a label to its policy, and `default` covers labels not in it.
    Each policy is trained on all training decisions and decides only for its group's functions."""

    def __init__(self, policies: dict[str, Policy], groups: pd.Series | np.ndarray, default: Policy | None = None,
                 name: str = "By group"):
        self.policies, self.default, self.name = policies, default, name
        self.groups = np.asarray(groups)

    def fit(self, train):
        for p in {id(p): p for p in [*self.policies.values(), self.default] if p is not None}.values():
            p.fit(train)

    def windows(self, ctx):
        label = self.groups[ctx.inputs["func"].to_numpy()]
        keep, pre = np.zeros(len(ctx.rows)), np.zeros(len(ctx.rows))
        done = np.zeros(len(ctx.rows), bool)
        for g, policy in [*self.policies.items(), (None, self.default)]:
            mine = ~done if g is None else (label == g)
            if not mine.any():
                continue
            if policy is None:
                missing = sorted(set(label[mine].tolist()))
                raise ValueError(f"{self.name}: no policy for groups {missing} and no default")
            w = policy.windows(Context(ctx.history, ctx.rows[mine], ctx.outcome)).validated(int(mine.sum()), policy.name)
            keep[mine], pre[mine] = w.keep_until, w.prewarm
            done |= mine
        return Windows(keep, pre)
