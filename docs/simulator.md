# Keep-alive simulator

The simulator replays a trace and scores a keep-alive policy: how many runs start cold, and how much memory sits loaded with nothing to do. Every policy, from a fixed window to a trained model, plugs in the same way, so results are directly comparable.

Code: `src/keepalive/simulator.py` (the simulator), `src/keepalive/policies.py` (baselines and model adapters), `src/keepalive/features.py` (default model inputs). Tests: `uv run --with pytest pytest`.

## Quick start

Baselines on 10% of the Azure functions (about a minute, 4.5 GB of memory). This writes `results/simulation_azure.csv` and `.png`:

    uv run python scripts/simulate.py --sample-frac 0.1

From Python or a notebook:

```python
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from keepalive.data import load_trace
from keepalive.policies import FixedKeepAlive, HybridHistogram, Oracle, ClassifierPolicy
from keepalive.simulator import Simulator, plot_tradeoff

trace = load_trace(Path("data/processed/azure2019"), "Azure 2019", n_days=14, sample_frac=0.1)
sim = Simulator(trace)                       # trains on days 0-8, scores days 9-13
gb = HistGradientBoostingClassifier(min_samples_leaf=500)
results = sim.run([FixedKeepAlive(10), HybridHistogram(), ClassifierPolicy(gb, k=60), Oracle()],
                  groups=sim.frequency_tier())
results.table                                # one row per policy
```

## How it works

A **decision** happens each time a function's run ends (a run is a stretch of consecutive active minutes, from `build_runs`). The policy answers with a window, `(prewarm, keep_until)` in idle minutes: the function is unloaded for the first `prewarm` minutes, then loaded until minute `keep_until`.

- The next run starts **warm** when `prewarm < idle <= keep_until`, and **cold** otherwise.
- **Wasted memory** = loaded idle minutes before the next run × the function's memory.
- A fixed 10-minute keep-alive is `(0, 10)`.

The trace is split in time (`train_frac=0.7` by default). Policies train on decisions whose outcome was known before the test days, and are scored on decisions in the test days. Earlier decisions stay available as history.

## Plugging in your model

Pass an **unfitted** scikit-learn model to an adapter and the simulator trains it on the training rows. Pass a **fitted** one and it is used as is. Each adapter turns predictions into windows:

| Adapter | Model predicts | Window |
|---|---|---|
| `ClassifierPolicy(model, k, threshold, otherwise=0)` | P(back within k minutes) | keep k minutes if p ≥ threshold, else `otherwise` |
| `RegressorPolicy(model, margin, prewarm=False)` | log1p(next idle time) | keep until prediction × (1 + margin); optionally unload until × (1 − margin) |
| `QuantilePolicy(low_model, high_model, margin)` | low and high quantile of log1p(idle) | reload at the low one, unload after the high one |
| `FunctionPolicy(name, fn)` | anything | `fn(inputs)` returns `keep_until`, or `(keep_until, prewarm)` |

The adapters use the columns in `features.FEATURES` by default; pass `features=[...]` to choose others. To train outside the simulator, use `sim.train`: it has every feature, the next idle time (`idle`) and the label `back_within_k`.

**Your own features.** Pass a function to `Simulator(trace, features=my_features)`. It receives the decision table and returns new columns, one row per decision. It may only use each function's past, meaning that row and earlier rows of the same function. `test_features_use_only_the_past` shows how to check this.

**Your own policy class.** Subclass `Policy` and implement `windows(ctx)`, plus `fit(train)` if it learns something. `ctx.inputs` holds the rows to decide for, and `ctx.history` holds every earlier decision. Neither contains outcomes, so a policy cannot see the future.

**Trade-off curves.** `sim.sweep(lambda t: ClassifierPolicy(gb, k=60, threshold=t, name=f"t={t}"), [0.1, 0.5, 0.9])` gives one row per value. Reuse one model object, so it is trained only once. To plot it: `plot_tradeoff(results, {"GB gate": curve})`.

## Metrics

| Column | Meaning |
|---|---|
| `cold %` | share of runs after an idle gap that start cold (**headline**) |
| `cold per 1k invocations` | the same cold starts per 1,000 invocations, comparable to Huawei's recorded rate |
| `function cold % (p75)` | 75th percentile across functions of each one's cold %: do a few functions suffer? |
| `wasted GB-min` | idle loaded memory-time |
| `waste vs fixed 10 %` | wasted GB-min relative to the fixed 10-minute policy (**headline**) |
| `cold % \| <group>` | cold % per group with `groups=`, e.g. `sim.frequency_tier()` or cluster labels |
| `cold-start seconds` | with `Simulator(..., cold_cost_s=...)`: cold starts weighted by each function's cold-start time |

The goal from the proposal is to land below and to the left of the fixed-window curve: fewer cold starts at equal or less waste. `results.outcomes[name]` keeps one row per decision for deeper analysis.

## Baselines on Azure (10% of functions, test days 9–13)

| Policy | cold % | waste vs fixed 10 % |
|---|---|---|
| Fixed 10 min | 11.46 | 100 |
| Fixed 60 min | 1.57 | 154 |
| Hybrid histogram | 1.31 | 111 |
| Hybrid histogram + forecast | 1.14 | 105 |
| Oracle (keep-alive, ≤ 240 min) | 0.70 | 154 |
| Oracle (pre-warm) | 0.00 | 28 |

Sanity check: fixed 10 min gives 11.46% cold, matching the 11.5% of idle gaps longer than 10 minutes found in `azure_eda.ipynb`.

## Assumptions and limits

- Keep-alive is per **function**. Azure actually keeps whole apps warm, so its cold starts are an upper bound.
- A function stays loaded for its whole run. Each function's first run is not a decision.
- The trace has minute resolution, so execution time is ignored and one cold start is counted per run.
- The hybrid histogram is per function, and its ARIMA part is replaced by the median of the last 10 gaps (`forecast=True`). `min_obs=5` is our assumption, since the paper gives no number.
- The fixed-window waste ratios are higher than the paper's (it reports about 30% more for 2 hours vs 10 minutes, against 71% here), because we count per function and weight by memory.
