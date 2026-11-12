import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from keepalive.data import MINUTES_PER_DAY, Trace
from keepalive.features import FEATURES, history_features
from keepalive.policies import (AlwaysWarm, ClassifierPolicy, FixedKeepAlive, FunctionPolicy, HybridHistogram,
                                NeverWarm, Oracle, QuantilePolicy, RegressorPolicy)
from keepalive.simulator import Simulator, Windows, build_decisions, simulate


def make_trace(minutes_by_func: list[list[int]], n_days: int = 2, mem_mb: float = 1024.0) -> Trace:
    func = np.concatenate([np.full(len(m), i) for i, m in enumerate(minutes_by_func)]).astype(np.int32)
    minute = np.concatenate([np.asarray(m) for m in minutes_by_func]).astype(np.int32)
    funcs = pd.DataFrame({"raw_id": [f"f{i}" for i in range(len(minutes_by_func))], "trigger": "timer",
                          "mem_mb": mem_mb, "source_func": np.arange(len(minutes_by_func), dtype=np.int32)})
    return Trace("test", n_days, funcs, func, minute, np.ones(len(func), np.int64))


def every(period: int, n_days: int = 2, offset: int = 0) -> list[int]:
    return list(range(offset, n_days * MINUTES_PER_DAY, period))


# --- the core rule ---------------------------------------------------------------------------------------------

def test_window_semantics():
    idle = np.array([10, 11, 3, 3, 7, np.nan])
    left = np.array([0, 0, 0, 0, 0, 50])
    w = Windows(keep_until=np.array([10, 10, 10, 10, 10, 10.0]), prewarm=np.array([0, 0, 0, 3, 5, 0.0]))
    cold, waste = simulate(idle, left, w)
    # warm at exactly keep_until; cold one minute later; cold when it comes back before the reload
    assert cold.tolist() == [False, True, False, True, False, False]
    # loaded idle minutes before the next run; up to the end of the trace when there is none
    assert waste.tolist() == [10, 10, 3, 0, 2, 10]


def test_periodic_function():
    sim = Simulator(make_trace([every(5)]), train_frac=0.5)
    t = sim.run([FixedKeepAlive(10), FixedKeepAlive(1), NeverWarm(), AlwaysWarm(), Oracle(), Oracle(prewarm=True)]).table
    assert t.loc["Fixed 10 min", "cold %"] == 0
    assert t.loc["Fixed 1 min", "cold %"] == 100
    assert t.loc["Never keep warm", "wasted GB-min"] == 0
    assert t.loc["Always warm", "cold %"] == 0
    assert t.loc["Oracle (keep-alive)", "cold %"] == 0
    assert t.loc["Oracle (pre-warm)", "cold %"] == 0
    # Gaps are 4 minutes: fixed 10 wastes all 4, the pre-warm oracle 1; memory is 1 GB
    n = len(sim.test_rows)
    assert t.loc["Fixed 10 min", "wasted GB-min"] == pytest.approx(4 * (n - 1) + 4)  # the last one waits out the trace
    assert t.loc["Oracle (pre-warm)", "wasted GB-min"] == pytest.approx(n - 1)
    assert t.loc["Fixed 10 min", "waste vs fixed 10 %"] == pytest.approx(100)


def test_waste_is_memory_weighted():
    small = Simulator(make_trace([every(5)], mem_mb=512), train_frac=0.5).run([FixedKeepAlive(10)]).table
    big = Simulator(make_trace([every(5)], mem_mb=2048), train_frac=0.5).run([FixedKeepAlive(10)]).table
    assert big.loc["Fixed 10 min", "wasted GB-min"] == pytest.approx(4 * small.loc["Fixed 10 min", "wasted GB-min"])


def test_hybrid_histogram_learns_a_period():
    # Every 30 minutes: fixed 10 is always cold; the histogram pre-warms around the 29-minute gap
    sim = Simulator(make_trace([every(30)]), train_frac=0.5)
    t = sim.run([FixedKeepAlive(10), HybridHistogram()]).table
    assert t.loc["Fixed 10 min", "cold %"] == 100
    assert t.loc["Hybrid histogram", "cold %"] == 0
    w = sim.windows_for(HybridHistogram())
    assert (w.prewarm > 0).all() and (w.prewarm < 29).all() and (w.keep_until >= 29).all()


def test_runs_are_decisions():
    # Minutes 0-2 and 10-11 are two runs separated by 7 idle minutes
    d = build_decisions(make_trace([[0, 1, 2, 10, 11]], n_days=1))
    assert d["run_minutes"].tolist() == [3, 2]
    assert d["idle"].iloc[0] == 7 and np.isnan(d["idle"].iloc[1])
    assert np.isnan(d["prev_idle"].iloc[0]) and d["prev_idle"].iloc[1] == 7


# --- no peeking at the future ----------------------------------------------------------------------------------

def test_policies_cannot_see_outcomes():
    sim = Simulator(make_trace([every(5)]), train_frac=0.5)
    with pytest.raises(KeyError):
        sim.run([FunctionPolicy("cheat", lambda x: x["idle"])])


def test_training_rows_end_before_the_test_days():
    sim = Simulator(make_trace([every(7), every(400)]), train_frac=0.5)
    train = sim.train
    assert (train["end"] + train["idle"] + 1 < sim.test_start).all()
    assert (sim.test["end"] >= sim.test_start).all()


def test_features_use_only_the_past():
    a = every(5)[:200] + every(17, offset=1001)
    b = a[:150] + [m + 3 for m in a[150:]]  # the same function with a different future after its 150th minute
    fa = history_features(build_decisions(make_trace([a])))
    fb = history_features(build_decisions(make_trace([b])))
    # The 150th active minute is the last one both traces share; decisions up to the run ending there must match
    cut = 148
    pd.testing.assert_frame_equal(fa.iloc[:cut], fb.iloc[:cut])
    assert list(fa.columns) == FEATURES


# --- model adapters --------------------------------------------------------------------------------------------

def test_classifier_policy_trains_on_the_training_rows():
    # Function 0 comes back in 4 minutes, function 1 after 6 hours
    sim = Simulator(make_trace([every(5), every(360)]), train_frac=0.5)
    # A tree, because the rare function has only a handful of training rows (boosting's default leaves need 20)
    # Only the last gap, so the tree's answer does not depend on how it breaks ties between features
    out = sim.run([ClassifierPolicy(DecisionTreeClassifier(random_state=0), k=10, features=["lag1"], name="tree")]).outcomes["tree"]
    # the frequent function is kept 10 minutes, the rare one is unloaded at once
    assert out.loc[out.func == 0, "keep_until"].eq(10).all()
    assert out.loc[out.func == 1, "keep_until"].eq(0).all()


def test_fitted_models_are_not_refit():
    sim = Simulator(make_trace([every(5), every(360)]), train_frac=0.5)
    clf = DummyClassifier(strategy="constant", constant=1).fit(np.zeros((2, len(FEATURES))), [0, 1])
    curve = sim.sweep(lambda th: ClassifierPolicy(clf, threshold=th, name=f"t{th}"), [0.0, 1.0])
    # It always predicts "comes back" with probability 1, so both thresholds keep every function 10 minutes. Had the
    # sweep refit it on the training rows, the constant would still be 1, so also check the fitted state is unchanged.
    fixed = sim.run([FixedKeepAlive(10)]).table
    assert curve["cold %"].tolist() == [fixed["cold %"].iloc[0]] * 2
    assert clf.n_features_in_ == len(FEATURES) and not hasattr(clf, "feature_names_in_")


def test_regressor_and_quantile_policies_run():
    from sklearn.ensemble import HistGradientBoostingRegressor as R
    sim = Simulator(make_trace([every(5), every(30), every(360)]), train_frac=0.5)
    t = sim.run([RegressorPolicy(R(max_iter=20)), RegressorPolicy(R(max_iter=20), prewarm=True),
                 QuantilePolicy(R(loss="quantile", quantile=0.05, max_iter=20), R(loss="quantile", quantile=0.95, max_iter=20))],
                groups=sim.frequency_tier()).table
    assert t["cold %"].between(0, 100).all()
    assert any(c.startswith("cold % | ") for c in t.columns)


def test_bad_windows_are_rejected():
    sim = Simulator(make_trace([every(5)]), train_frac=0.5)
    with pytest.raises(ValueError, match="expected"):
        sim.run([FunctionPolicy("short", lambda x: np.zeros(3))])
    with pytest.raises(ValueError, match="NaN"):
        sim.run([FunctionPolicy("nan", lambda x: np.full(len(x), np.nan))])


# --- Huawei's recorded cold starts, clusters, transfer ---------------------------------------------------------

def test_recorded_cold_starts_line_up_with_decisions(tmp_path):
    from keepalive.coldstarts import cold_cost_seconds, load_cold_starts, recorded_policy_row
    trace = make_trace([every(5), every(30)])
    # The sample kept source functions 7 and 9 of the full trace; cold_starts.parquet uses those numbers
    trace.funcs["source_func"] = [7, 9]
    sim = Simulator(trace, train_frac=0.5)
    test = sim.test[sim.test["idle"].notna()]
    starts = (test["end"] + test["idle"] + 1).astype(int)
    rare = test["func"].to_numpy() == 1
    # Log every next run of function 1 as cold, one minute late, plus a function outside the sample
    pd.DataFrame({"func": np.r_[np.full(rare.sum(), 9), 3], "minute": np.r_[starts[rare] + 1, 0],
                  "count": 1, "avg_seconds": np.r_[np.full(rare.sum(), 4.0), 99.0]}
                 ).to_parquet(tmp_path / "cold_starts.parquet")
    cold = load_cold_starts(tmp_path, trace)
    assert set(cold["func"]) == {1}
    cost = cold_cost_seconds(cold, 2)
    assert cost.tolist() == [4.0, 4.0]  # function 0 has none and gets the median
    row = recorded_policy_row(sim, cold, groups=np.array(["frequent", "rare"]))
    assert row.loc["Recorded by Huawei", "cold % | rare"] == 100
    assert row.loc["Recorded by Huawei", "cold % | frequent"] == 0
    assert row.loc["Recorded by Huawei", "cold starts"] == rare.sum()


def test_cold_cost_weights_cold_starts():
    sim = Simulator(make_trace([every(5), every(30)]), train_frac=0.5, cold_cost_s=np.array([1.0, 10.0]))
    t = sim.run([FixedKeepAlive(10)]).table
    # only function 1 (every 30 minutes) is ever cold under fixed 10
    assert t.loc["Fixed 10 min", "cold-start seconds"] == pytest.approx(10 * t.loc["Fixed 10 min", "cold starts"])


def test_cluster_groups_split_rare_from_busy():
    busy = [every(1, offset=0)] * 3 + [every(2, offset=1)] * 3
    rare = [every(240, offset=o) for o in range(3, 30, 3)] + [every(720, offset=o) for o in range(5, 50, 5)]
    sim = Simulator(make_trace(busy + rare), train_frac=0.5)
    labels = sim.cluster_groups()
    assert len(labels) == len(busy) + len(rare)
    assert labels.iloc[len(busy):].eq("cluster 1").all()  # cluster 1 is the least invoked
    assert not labels.iloc[:len(busy)].eq("cluster 1").any()


def test_a_model_trained_on_one_trace_runs_on_another():
    source = Simulator(make_trace([every(5), every(360)]), train_frac=0.5)
    target = Simulator(make_trace([every(7), every(500), every(3)]), train_frac=0.5)
    policy = ClassifierPolicy(DecisionTreeClassifier(random_state=0), k=10, features=["lag1"], name="trained on source")
    source.run([policy])  # trains the model on the source's training days
    fitted_on = policy.model.tree_.node_count
    out = target.run([policy]).outcomes["trained on source"]  # the fitted model is used unchanged
    assert policy.model.tree_.node_count == fitted_on
    # What it learned carries over: keep the frequent functions 10 minutes, unload the rare one at once
    assert out.loc[out.func != 1, "keep_until"].eq(10).all()
    assert out.loc[out.func == 1, "keep_until"].eq(0).all()
