"""Shared pipeline for the keep-alive feasibility notebooks.

Every trace is reduced to the same shape: one row per (entity, minute) that has at least one invocation, sorted by
entity then minute. An entity is the unit the platform keeps warm: an application on Azure and IBM, a function on
Huawei. From there the feature table, the models, the baseline policies and the simulator are identical for every
provider, which is what makes a cross-provider comparison possible.
"""
import glob
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

DAY = 1440     # minutes
K = 10         # the classifier predicts "gap longer than K minutes"
RANGE = 240    # minutes; cap on every keep-alive window (the paper's 4-hour histogram range)

# Boosting settings. scikit-learn's defaults (20 samples per leaf, early stopping on a random split) overfit on the
# Azure 2019 trace: test PR-AUC swung between 0.73 and 0.81 across seeds. Larger leaves and a lower learning rate
# make it stable.
GB_PARAMS = dict(max_iter=200, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0, early_stopping=False)

HIST_FEATURES = [f"lag{j}" for j in range(1, 6)] + [
    "roll_mean", "roll_std", "roll_min", "roll_max", "roll_median", "n_hist", "hist_mean", "hist_rate_k",
    "burst_len", "log_n_last", "act_60", "act_1440", "log_age"]
TIME_FEATURES = ["tod_sin", "tod_cos", "is_weekend"]
WASTE = "waste vs fixed 10 (%)"   # column name for wasted memory time relative to the fixed 10-minute policy


# --------------------------------------------------------------------------------------------------------------
# Loaders. Each returns `active` with integer `app`, `minute`, `n` and `obs_end`: the minute at which the block of
# consecutively observed days containing that row ends. Traces with missing days have several such blocks.
# --------------------------------------------------------------------------------------------------------------

def _finish(app, minute, n, days_present):
    """Merge duplicate (app, minute) rows, sort, and attach `obs_end`."""
    active = pd.DataFrame({"app": app, "minute": minute, "n": n}).groupby(["app", "minute"], as_index=False).n.sum()
    first_day = min(days_present)
    days = np.array(sorted(days_present)) - first_day
    active["minute"] = (active.minute - first_day * DAY).astype(np.int32)
    active["app"] = active.app.astype(np.int32)
    block_last = days[np.r_[np.diff(days) != 1, True]]                    # last day of each contiguous block
    end_of_day = block_last[np.searchsorted(block_last, days)]
    active["obs_end"] = ((end_of_day[np.searchsorted(days, active.minute // DAY)] + 1) * DAY).astype(np.int32)
    return active.sort_values(["app", "minute"], kind="stable", ignore_index=True)


def load_azure2019(azure_dir, cache_dir=None):
    """Azure Functions 2019: per-function per-minute counts, summed into applications.

    Returns (active, funcs, apps): the active table, one row per (function, day) with its trigger, and the app hash
    for each integer app code.
    """
    cache = [Path(cache_dir) / f"azure_{x}.parquet" for x in ("active", "funcs", "apps")] if cache_dir else []
    if cache and all(p.exists() for p in cache):
        active = pd.read_parquet(cache[0])
        if "obs_end" not in active:                       # cache written before this column existed
            active["obs_end"] = np.int32((int(active.minute.max()) // DAY + 1) * DAY)
        return active, pd.read_parquet(cache[1]), pd.read_parquet(cache[2])["HashApp"]
    files = sorted(glob.glob(str(Path(azure_dir) / "invocations_per_function_md.anon.d*.csv")))
    if not files:
        raise FileNotFoundError(f"No Azure invocation files in {azure_dir}")
    day_parts, funcs = [], []
    for d, f in enumerate(files):
        df = pd.read_csv(f, engine="pyarrow")
        mins = [c for c in df.columns if c.isdigit()]
        assert len(mins) == DAY, f"{f}: expected 1440 minute columns, found {len(mins)}"
        meta = df[["HashOwner", "HashApp", "HashFunction", "Trigger"]].copy()
        meta["day"] = d
        meta["invocations"] = df[mins].sum(axis=1).to_numpy()
        funcs.append(meta)
        by_app = df.groupby("HashApp", sort=False)[mins].sum()
        counts = by_app.to_numpy()
        r, c = np.nonzero(counts)
        day_parts.append((by_app.index.to_numpy(dtype=object), r, d * DAY + c, counts[r, c]))
    apps = pd.Index(np.unique(np.concatenate([p[0] for p in day_parts])))
    active = _finish(np.concatenate([apps.get_indexer(p[0])[p[1]] for p in day_parts]),
                     np.concatenate([p[2] for p in day_parts]),
                     np.concatenate([p[3] for p in day_parts]).astype(np.int64), range(len(files)))
    funcs, apps = pd.concat(funcs, ignore_index=True), pd.Series(apps, name="HashApp")
    if cache:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        active.to_parquet(cache[0]); funcs.to_parquet(cache[1]); apps.to_frame().to_parquet(cache[2])
    return active, funcs, apps


def load_wide_minutes(files):
    """Huawei layout: one CSV per day with `day`, `time` (seconds into the day) and one column per function."""
    codes, parts, days = {}, [], set()
    for f in sorted(files):
        df = pd.read_csv(f)
        day = df["day"].astype(int).to_numpy()
        days.update(np.unique(day).tolist())
        minute = day * DAY + (df["time"].astype(float).to_numpy() % 86400) // 60
        wide = df.drop(columns=["day", "time"])
        col_code = np.array([codes.setdefault(c, len(codes)) for c in wide.columns])
        counts = wide.fillna(0).to_numpy()
        r, c = np.nonzero(counts)
        parts.append((col_code[c], minute[r].astype(np.int64), counts[r, c]))
    active = _finish(*(np.concatenate([p[i] for p in parts]) for i in range(3)), days)
    return active, pd.Series(list(codes), name="entity")


def load_azure2021(path):
    """Azure Functions 2021: one row per invocation with end time and duration in seconds; binned to minutes."""
    df = pd.read_csv(path)
    start = (df.end_timestamp - df.duration).clip(lower=0)
    minute = (start // 60).astype(np.int64)
    return _finish(pd.factorize(df.app)[0], minute.to_numpy(), np.ones(len(df), np.int64), range(int(minute.max()) // DAY + 1))


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickler that only rebuilds pandas, numpy and plain built-in data. A pickle can run code when loaded, and
    these files come from the internet, so anything else is refused."""
    _builtins = {"dict", "list", "tuple", "set", "frozenset", "slice", "range", "complex", "bytearray", "object"}

    def find_class(self, module, name):
        root = module.split(".")[0]
        if root in ("pandas", "numpy") or (module == "builtins" and name in self._builtins) or \
                (module, name) in {("copyreg", "_reconstructor"), ("_codecs", "encode"), ("datetime", "datetime"),
                                   ("datetime", "date"), ("datetime", "timedelta"), ("collections", "OrderedDict")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def read_data_pickle(path):
    with open(path, "rb") as f:
        return _DataOnlyUnpickler(io.BufferedReader(f, buffer_size=1 << 24)).load()


def load_ibm(files):
    """IBM Cloud Code Engine: weekly pickles with one row per app and an array of request times in seconds.

    Requests are binned to minutes per app. Each weekly file is about 5 GB and is released before the next is read.
    """
    codes, parts = {}, []
    for f in sorted(files, key=lambda p: int(Path(p).stem.split("_")[1])):
        week = read_data_pickle(f)
        for ns, app, times in zip(week.NamespaceHash, week.AppHash, week.InvocationTimes):
            minute, n = np.unique((np.asarray(times, dtype=np.float64) // 60).astype(np.int64), return_counts=True)
            parts.append((np.full(len(minute), codes.setdefault((ns, app), len(codes))), minute, n))
        del week
    app, minute, n = (np.concatenate([p[i] for p in parts]) for i in range(3))
    return _finish(app, minute, n, np.unique(minute // DAY).tolist())


# --------------------------------------------------------------------------------------------------------------
# Feature table
# --------------------------------------------------------------------------------------------------------------

def gaps(app, minute, obs_end=None):
    """For each active minute: gap from the previous and to the next active minute of the same app.

    NaN where there is no neighbour: at the ends of an app's history, and across a hole in the observed days.
    """
    same = app[1:] == app[:-1]
    if obs_end is not None and np.ndim(obs_end):
        same &= obs_end[1:] == obs_end[:-1]
    d = np.diff(minute).astype(np.float32)
    prev = np.full(len(app), np.nan, np.float32)
    nxt = np.full(len(app), np.nan, np.float32)
    prev[1:][same] = d[same]
    nxt[:-1][same] = d[same]
    return prev, nxt


def decision_table(app, minute, n, obs_end, k=K, n_lags=10):
    """One row per active minute with history features. Inputs are sorted by (app, minute); `gap` is the target.

    `obs_end` is the minute at which observation ends: a single number, or one value per row for traces with holes.
    """
    N = len(app)
    idx = np.arange(N)
    prev, gap = gaps(app, minute, obs_end)
    first = np.r_[True, app[1:] != app[:-1]]
    app_start = np.maximum.accumulate(np.where(first, idx, 0))
    run_start = np.maximum.accumulate(np.where(prev != 1, idx, 0))  # NaN != 1, so an app's first row starts a run
    key = app.astype(np.int64) * (1 << 32) + minute

    lg = np.log1p(gap)
    lags = np.full((N, n_lags), np.nan, np.float32)                 # lag j = the j-th most recent gap that has ended
    for j in range(1, n_lags + 1):
        lags[j:, j - 1] = np.where(app[j:] == app[:-j], lg[:-j], np.nan)
    n_hist = idx - app_start

    def prior_sum(x):                                               # sum over the app's earlier rows only
        x = np.nan_to_num(x, nan=0.0)
        c = np.cumsum(x, dtype=np.float64) - x
        return c - c[app_start]

    ev = pd.DataFrame({"app": app, "t": minute, "gap": gap, "remaining": (obs_end - minute).astype(np.float32)})
    for j in range(5):
        ev[f"lag{j + 1}"] = lags[:, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        cnt = (~np.isnan(lags)).sum(axis=1)
        total = np.nansum(lags, axis=1)
        mean = np.where(cnt > 0, total / cnt, np.nan)
        ev["roll_mean"] = mean.astype(np.float32)
        ev["roll_std"] = np.sqrt(np.where(cnt > 0, np.nansum((lags - mean[:, None]) ** 2, axis=1) / cnt, np.nan)).astype(np.float32)
        ev["roll_min"] = np.where(cnt > 0, np.nanmin(np.where(np.isnan(lags), np.inf, lags), axis=1), np.nan).astype(np.float32)
        ev["roll_max"] = np.where(cnt > 0, np.nanmax(np.where(np.isnan(lags), -np.inf, lags), axis=1), np.nan).astype(np.float32)
        srt = np.sort(lags, axis=1)                                 # NaNs sort last, so the median is positional
        lo = np.take_along_axis(srt, np.maximum(cnt - 1, 0)[:, None] // 2, axis=1)[:, 0]
        hi = np.take_along_axis(srt, (cnt // 2)[:, None].clip(max=n_lags - 1), axis=1)[:, 0]
        ev["roll_median"] = np.where(cnt > 0, (lo + hi) / 2, np.nan)
        ev["n_hist"] = n_hist
        ev["hist_mean"] = (prior_sum(lg) / n_hist).astype(np.float32)
        ev["hist_rate_k"] = (prior_sum((gap <= k).astype(float)) / n_hist).astype(np.float32)
        ev["oob_share"] = (prior_sum((gap > RANGE).astype(float)) / n_hist).astype(np.float32)  # for the baseline, not a feature
    ev["burst_len"] = idx - run_start + 1
    ev["log_n_last"] = np.log1p(n).astype(np.float32)
    ev["act_60"] = idx - np.searchsorted(key, key - 59) + 1
    ev["act_1440"] = idx - np.searchsorted(key, key - (DAY - 1)) + 1
    ev["log_age"] = np.log1p(minute - minute[app_start]).astype(np.float32)
    tod = (minute + 1) % DAY
    ev["tod_sin"] = np.sin(2 * np.pi * tod / DAY).astype(np.float32)
    ev["tod_cos"] = np.cos(2 * np.pi * tod / DAY).astype(np.float32)
    ev["is_weekend"] = (((minute + 1) // DAY) % 7 >= 5).astype(np.int8)  # assumes the trace starts on a Monday
    return ev


def add_split(ev, test_start, k=K):
    """Label and chronological split. `long_idle` is NaN when observation ends before the outcome is known."""
    known = ev.gap.notna()
    ev["long_idle"] = np.where(known, ev.gap > k, np.where(ev.remaining > k, 1.0, np.nan))
    ev["train"] = known & (ev.t + ev.gap < test_start)
    ev["test"] = ev.t >= test_start
    return ev


def subsample(mask, max_rows, seed=0):
    rows = np.flatnonzero(mask)
    if len(rows) > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_rows, replace=False))
    return rows


# --------------------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------------------

def score_long_idle(y, p):
    """Metrics for the rare class 'gap longer than K minutes'. Rows with an unknown outcome are ignored."""
    m = ~np.isnan(y)
    if m.sum() == 0 or y[m].min() == y[m].max():
        return {"PR-AUC": np.nan, "ROC-AUC": np.nan, "F1@0.5": np.nan}
    return {"PR-AUC": average_precision_score(y[m], p[m]), "ROC-AUC": roc_auc_score(y[m], p[m]),
            "F1@0.5": f1_score(y[m], p[m] >= 0.5)}


def boosted_classifier(seed=0, **kw):
    return HistGradientBoostingClassifier(**GB_PARAMS, random_state=seed, **kw)


def fit_quantiles(X, gap, quantiles, seed=0):
    """One gradient-boosted quantile model of log1p(gap) per quantile.

    Gaps are whole minutes and most are exactly 1, so low quantiles sit on the minimum of the target, every
    pinball-loss gradient is identical and the trees cannot split. Uniform noise of half a minute either side
    ("jittering") makes the target continuous and removes the problem.
    """
    y = np.log1p(gap + np.random.default_rng(seed).uniform(-0.5, 0.5, len(gap)))
    return {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **GB_PARAMS, random_state=seed).fit(X, y)
            for q in quantiles}


def window(model, X):
    """Predicted gap quantile in whole minutes."""
    return np.rint(np.expm1(model.predict(X)))


# --------------------------------------------------------------------------------------------------------------
# Policies and simulator. A policy is (prewarm, end) per decision: after an active minute the app is loaded from
# `prewarm` to `end` minutes later.
# --------------------------------------------------------------------------------------------------------------

def prewarm_policy(w_low, w_high, margin=0.10, cap=RANGE):
    """Unload, reload at a low predicted quantile and keep until a high one, with the histogram policy's margins.

    `cap` limits how long the app stays loaded, not how far ahead the reload can be scheduled, so an app that runs
    once a day can be reloaded shortly before its next run.
    """
    pw = np.floor((1 - margin) * (w_low - 1)).clip(min=0)
    end = np.maximum(np.ceil((1 + margin) * w_high), pw + 1)
    end = np.minimum(end, pw + cap)
    return pw.astype(np.float32), end.astype(np.float32)


def hybrid_windows(app, prev_gap, head_q=0.05, tail_q=0.99, hist_range=RANGE, cv_threshold=2.0, min_obs=5,
                   margin=0.10, chunk=4096):
    """(prewarm, end) the hybrid histogram policy of Shahrad et al. sets at each active minute, without its ARIMA
    component, using only gaps that have already ended.

    `min_obs` is our assumption: the paper says "too few" observations trigger the fallback but gives no number.
    """
    N = len(app)
    pw = np.zeros(N, np.float32)
    end = np.full(N, hist_range, np.float32)
    bounds = np.flatnonzero(np.r_[True, app[1:] != app[:-1], True])
    bin_of = np.where((prev_gap >= 1) & (prev_gap <= hist_range), prev_gap, 0).astype(np.int32)  # 0 = none or out of range
    for s, e in zip(bounds[:-1], bounds[1:]):
        carry = np.zeros(hist_range, np.int32)
        for cs in range(s, e, chunk):
            ce = min(e, cs + chunk)
            b = bin_of[cs:ce]
            onehot = np.zeros((ce - cs, hist_range), np.int32)
            hit = np.flatnonzero(b > 0)
            onehot[hit, b[hit] - 1] = 1
            hist = np.cumsum(onehot, axis=0) + carry      # histogram including the gap that just ended
            carry = hist[-1]
            total = hist.sum(axis=1)
            cdf = np.cumsum(hist, axis=1)
            head = (cdf >= np.ceil(head_q * total)[:, None]).argmax(axis=1) + 1
            tail = (cdf >= np.ceil(tail_q * total)[:, None]).argmax(axis=1) + 1
            mean = total / hist_range
            cv = np.divide(hist.std(axis=1), mean, out=np.zeros(len(total)), where=mean > 0)
            ok = (total >= min_obs) & (cv >= cv_threshold)
            pw[cs:ce] = np.where(ok, np.floor((1 - margin) * (head - 1)), 0)   # head rounded down to the bin's lower edge
            end[cs:ce] = np.where(ok, np.ceil((1 + margin) * tail), hist_range)
    return pw, end


def forecast_fallback(pw, end, recent_gap, oob_share, margin=0.15, cap=RANGE):
    """Stand-in for the ARIMA component of the hybrid policy, which we do not re-implement.

    The paper forecasts the next idle time with ARIMA for apps whose idle times mostly fall outside the histogram
    range, then pre-warms 15% before the forecast and keeps alive until 15% after it. Here the forecast is the median
    of the app's last ten gaps, applied when more than half of its past gaps were out of range.
    """
    use = (oob_share > 0.5) & ~np.isnan(recent_gap)
    f_pw = np.floor((1 - margin) * recent_gap)
    f_end = np.minimum(np.ceil((1 + margin) * recent_gap), f_pw + cap)
    return np.where(use, f_pw, pw).astype(np.float32), np.where(use, f_end, end).astype(np.float32)


def simulate(gap, remaining, pw, end):
    """Cold start flag for the next invocation and idle loaded minutes, for each decision."""
    has_next = ~np.isnan(gap)
    g = np.where(has_next, gap, np.inf)
    cold = has_next & ~((g >= pw) & (g <= end))
    horizon = np.where(has_next, gap, remaining)
    waste = np.clip(np.minimum(horizon, end) - pw, 0, None)
    return cold, waste


def evaluate(policies, app, gap, remaining, tier=None, tiers=(), baseline="Fixed 10 min"):
    """Summary table for {name: (prewarm, end)} over the decisions passed in.

    Cold starts are a share of invocation-minutes: overall, and per app (median and 75th percentile across apps).
    Wasted memory time is idle loaded minutes relative to `baseline`.
    """
    has_next = ~np.isnan(gap)
    out = []
    for name, (pw, end) in policies.items():
        cold, waste = simulate(gap, remaining, pw, end)
        per_app = pd.Series(cold[has_next]).groupby(app[has_next]).mean() * 100
        row = {"policy": name, "cold % of invocations": 100 * cold[has_next].mean(),
               "app cold % (median)": per_app.median(), "app cold % (p75)": per_app.quantile(0.75),
               "waste_minutes": waste.sum()}
        for t in tiers:
            m = has_next & (tier == t)
            row[f"cold % | {t}"] = 100 * cold[m].mean() if m.any() else np.nan
        out.append(row)
    sim = pd.DataFrame(out).set_index("policy")
    sim.insert(3, WASTE, 100 * sim.waste_minutes / sim.loc[baseline, "waste_minutes"])
    return sim.drop(columns="waste_minutes")


# --------------------------------------------------------------------------------------------------------------
# One call that runs the whole comparison on a trace, with history features only
# --------------------------------------------------------------------------------------------------------------

def sample_entities(active, max_decisions, seed=0):
    """Random subset of entities whose decisions total at most about `max_decisions`."""
    sizes = active.groupby("app").size()
    if sizes.sum() <= max_decisions:
        return active
    order = np.random.default_rng(seed).permutation(len(sizes))
    keep = sizes.index[order[np.cumsum(sizes.to_numpy()[order]) <= max_decisions]]
    return active[active.app.isin(keep)].reset_index(drop=True)


def run_trace(name, active, train_frac=0.7, source=None, max_decisions=8_000_000, max_train_rows=1_000_000,
              quantiles=(0.05, 0.5, 0.99), seed=0, keep_train=100_000, keep_test=300_000):
    """Features, chronological split, classifier, quantile models, baselines and simulation for one trace.

    `source` is the `models` entry returned for another trace; when given, its models are also applied here
    unchanged, which is the cross-provider transfer test. Random samples of the training and test decisions are
    returned as well (`train_sample`, `test_sample`) so that models can be exchanged between traces afterwards.
    """
    act = sample_entities(active, max_decisions, seed)
    A, M, NV, OE = (act[c].to_numpy() for c in ("app", "minute", "n", "obs_end"))
    days = np.unique(M // DAY)
    test_start = int(days[int(train_frac * len(days))]) * DAY
    ev = add_split(decision_table(A, M, NV, OE), test_start)
    tr, te = subsample(ev.train.to_numpy(), max_train_rows, seed), np.flatnonzero(ev.test.to_numpy())
    X_tr, X_te = ev.iloc[tr][HIST_FEATURES], ev.iloc[te][HIST_FEATURES]
    y_tr, y_te, gap_te = ev.long_idle.to_numpy()[tr], ev.long_idle.to_numpy()[te], ev.gap.to_numpy()[te]

    one_class = y_tr.min() == y_tr.max()
    clf = None if one_class else boosted_classifier(seed).fit(X_tr, y_tr)
    q_models = fit_quantiles(X_tr, ev.gap.to_numpy()[tr], quantiles, seed)
    models = {"name": name, "clf": clf, "quantiles": q_models}

    base = np.nanmean(y_tr)
    scores = {"Entity history rate (no model)": (1 - X_te.hist_rate_k).fillna(base).to_numpy()}
    if clf is not None:
        scores["Trained on this trace"] = clf.predict_proba(X_te)[:, 1]
    if source is not None and source["clf"] is not None:
        scores[f"Trained on {source['name']}"] = source["clf"].predict_proba(X_te)[:, 1]
    clf_table = pd.DataFrame({k: score_long_idle(y_te, p) for k, p in scores.items()}).T

    prev_gap, _ = gaps(A, M, OE)
    hy_pw, hy_end = hybrid_windows(A, prev_gap)
    zeros = np.zeros(len(te), np.float32)
    lo, mid, hi = sorted(quantiles)
    policies = {f"Fixed {w} min": (zeros, np.full(len(te), w, np.float32)) for w in (1, 10, 60)}
    policies["Hybrid histogram (pre-warm)"] = (hy_pw[te], hy_end[te])
    policies["Hybrid histogram (no pre-warm)"] = (zeros, hy_end[te])
    policies["Hybrid histogram + forecast"] = forecast_fallback(
        hy_pw[te], hy_end[te], np.expm1(ev.roll_median.to_numpy()[te]), ev.oob_share.to_numpy()[te])
    for label, m in [("trained here", models)] + ([(f"trained on {source['name']}", source)] if source else []):
        w = {q: window(m["quantiles"][q], X_te) for q in (lo, mid, hi)}
        policies[f"Learned pre-warm, cautious, {label}"] = prewarm_policy(w[lo], w[hi])
        policies[f"Learned pre-warm, aggressive, {label}"] = prewarm_policy(w[mid], w[hi])
    policies["Oracle keep-alive"] = (zeros, np.where(np.nan_to_num(gap_te, nan=np.inf) <= RANGE, gap_te, 0).astype(np.float32))
    sim = evaluate(policies, A[te], gap_te, ev.remaining.to_numpy()[te])

    known = ev.gap.to_numpy()[~np.isnan(ev.gap.to_numpy())]
    stats = {"entities": int(len(np.unique(A))), "entities in full trace": int(active.app.nunique()),
             "days": int(len(days)), "decisions": int(len(A)), "train rows": int(len(tr)), "test rows": int(len(te)),
             "gap = 1 min (%)": 100 * float((known == 1).mean()), f"gap > {K} min (%)": 100 * float((known > K).mean()),
             "gap > 240 min (%)": 100 * float((known > RANGE).mean())}
    keep_tr, keep_te = subsample(np.ones(len(tr), bool), keep_train, seed), subsample(np.ones(len(te), bool), keep_test, seed)
    train_sample = {"X": X_tr.iloc[keep_tr], "y": y_tr[keep_tr], "gap": ev.gap.to_numpy()[tr][keep_tr]}
    test_sample = {"X": X_te.iloc[keep_te], "y": y_te[keep_te], "gap": gap_te[keep_te], "app": A[te][keep_te],
                   "remaining": ev.remaining.to_numpy()[te][keep_te]}
    return {"name": name, "stats": stats, "clf": clf_table, "sim": sim, "models": models,
            "train_sample": train_sample, "test_sample": test_sample}


# --------------------------------------------------------------------------------------------------------------
# Cross-dataset: models from one trace applied to another
# --------------------------------------------------------------------------------------------------------------

def apply_models(models, test):
    """Classifier PR-AUC and the cautious pre-warm policy for `models` on another trace's test decisions."""
    X = test["X"]
    pr_auc = np.nan if models["clf"] is None else score_long_idle(test["y"], models["clf"].predict_proba(X)[:, 1])["PR-AUC"]
    lo, hi = min(models["quantiles"]), max(models["quantiles"])
    zeros = np.zeros(len(X), np.float32)
    policies = {"Fixed 10 min": (zeros, np.full(len(X), 10, np.float32)),
                "learned": prewarm_policy(window(models["quantiles"][lo], X), window(models["quantiles"][hi], X))}
    sim = evaluate(policies, test["app"], test["gap"], test["remaining"])
    return {"PR-AUC": pr_auc, "cold %": sim.loc["learned", "cold % of invocations"], "waste %": sim.loc["learned", WASTE]}


def fit_pooled(results, held_out, quantiles=(0.05, 0.99), seed=0):
    """Models trained on the pooled training samples of every trace except `held_out`."""
    parts = [r["train_sample"] for name, r in results.items() if name != held_out]
    X = pd.concat([p["X"] for p in parts], ignore_index=True)
    y, gap = np.concatenate([p["y"] for p in parts]), np.concatenate([p["gap"] for p in parts])
    return {"name": "all other traces", "clf": boosted_classifier(seed).fit(X, y),
            "quantiles": fit_quantiles(X, gap, quantiles, seed)}


def transfer_matrix(results, pooled_label="All other traces (pooled)", seed=0):
    """{metric: table} with one row per training trace and one column per test trace.

    The extra rows are the entity history rate (no model, PR-AUC only) and a model trained on the pooled samples of
    all traces other than the one being tested.
    """
    names = list(results)
    cells = {(a, b): apply_models(results[a]["models"], results[b]["test_sample"]) for a in names for b in names}
    for b in names:
        cells[(pooled_label, b)] = apply_models(fit_pooled(results, b, seed=seed), results[b]["test_sample"])
    rows = names + [pooled_label]
    tables = {m: pd.DataFrame({b: {a: cells[(a, b)][m] for a in rows} for b in names}) for m in ("PR-AUC", "cold %", "waste %")}
    history = {}
    for b in names:
        t = results[b]["test_sample"]
        base = np.nanmean(results[b]["train_sample"]["y"])
        history[b] = score_long_idle(t["y"], (1 - t["X"].hist_rate_k).fillna(base).to_numpy())["PR-AUC"]
    tables["PR-AUC"] = pd.concat([pd.DataFrame({"History rate (no model)": history}).T, tables["PR-AUC"]])
    for t in tables.values():
        t.index.name, t.columns.name = "trained on", "tested on"
    return tables


# --------------------------------------------------------------------------------------------------------------
# Helpers for the Laya side experiment (a general-purpose text decision model asked the classifier's question)
# --------------------------------------------------------------------------------------------------------------

LAYA_QUESTIONS = {
    "yes/no": {"type": "noul",
               "instructions": f"Will the next invocation of this serverless app arrive more than {K} minutes from now?"},
    "choice": {"type": "choice", "instructions": "When will this serverless app be invoked next?",
               "criteria": {"soon": f"within the next {K} minutes", "later": f"more than {K} minutes from now"}},
}


def laya_states(rows):
    """Two text descriptions of each decision: recent gaps only, and gaps plus summary statistics."""
    gaps_only, with_summary = [], []
    for r in rows.itertuples():
        recent = [int(round(np.expm1(v))) for v in (r.lag1, r.lag2, r.lag3, r.lag4, r.lag5) if not np.isnan(v)]
        gaps_only.append("Minutes between this app's recent invocations, most recent first: "
                         + ", ".join(map(str, recent)) + "." if recent else "This app has no earlier invocations.")
        with_summary.append({
            "recent_gaps_minutes": recent,
            f"share_of_past_gaps_longer_than_{K}_min": None if np.isnan(r.hist_rate_k) else round(1 - r.hist_rate_k, 3),
            "typical_gap_minutes": None if np.isnan(r.hist_mean) else round(float(np.expm1(r.hist_mean)), 1),
            "gaps_observed": int(r.n_hist), "active_minutes_last_hour": int(r.act_60),
            "active_minutes_last_day": int(r.act_1440), "consecutive_active_minutes": int(r.burst_len)})
    return {"recent gaps only": gaps_only, "gaps plus summary": with_summary}


def stratified_pick(y, per_class, seed=0):
    """Row positions for a sample with a fixed number of rows per class, and weights that restore the true balance."""
    rng = np.random.default_rng(seed)
    idx = {c: np.flatnonzero(y == c) for c in per_class}
    take = {c: min(n, len(idx[c])) for c, n in per_class.items()}
    picked = np.sort(np.concatenate([rng.choice(idx[c], take[c], replace=False) for c in per_class]))
    weights = np.zeros(len(picked))
    for c in per_class:
        weights[y[picked] == c] = len(idx[c]) / max(take[c], 1)
    return picked, weights


def weighted_metrics(y, p, w, reps=200, seed=0):
    """PR-AUC and ROC-AUC at the true class balance, with a stratified-bootstrap 95% interval for PR-AUC."""
    r = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = []
    for _ in range(reps):
        i = np.r_[r.choice(pos, len(pos)), r.choice(neg, len(neg))]
        boot.append(average_precision_score(y[i], p[i], sample_weight=w[i]))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"PR-AUC": average_precision_score(y, p, sample_weight=w), "PR-AUC 95% low": lo, "PR-AUC 95% high": hi,
            "ROC-AUC": roc_auc_score(y, p, sample_weight=w)}
