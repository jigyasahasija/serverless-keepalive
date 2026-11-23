# Keep-alive simulator

The simulator replays a trace and scores a keep-alive policy: how many runs start cold, and how much memory sits loaded with nothing to do. Every policy, from a fixed window to a trained model, plugs in the same way, so results are directly comparable.

Code: `src/keepalive/simulator.py` (the simulator), `src/keepalive/policies.py` (baselines and model adapters), `src/keepalive/features.py` (default model inputs), `src/keepalive/coldstarts.py` (Huawei's recorded cold starts). Worked example: `notebooks/simulator_example.ipynb`, which covers the whole loop with outputs. Tests: `uv run --with pytest pytest`.

## Quick start

Baselines on 10% of the Azure functions (about a minute, 4.5 GB of memory). This writes `results/simulation_azure.csv` and `.png`:

    uv run python scripts/simulate.py --sample-frac 0.1
    uv run python scripts/simulate.py --dataset huawei --sample-frac 1   # all 2,393 functions, 20 seconds
    uv run python scripts/simulate.py --groups cluster                   # break results down by workload cluster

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

The adapters use the columns in `features.FEATURES` by default; pass `features=[...]` to choose others. To train outside the simulator, use `sim.train`: it has every feature, the next idle time (`idle`) and the label `back_within_k`. Adapters give the model a plain NumPy array with the columns in the order of `features`, so fit an outside model on `sim.train[features].to_numpy()` too.

**Your own features.** Pass a function to `Simulator(trace, features=my_features)`. It receives the decision table and returns new columns, one row per decision. It may only use each function's past, meaning that row and earlier rows of the same function. `test_features_use_only_the_past` shows how to check this.

**Your own policy class.** Subclass `Policy` and implement `windows(ctx)`, plus `fit(train)` if it learns something. `ctx.inputs` holds the rows to decide for, and `ctx.history` holds every earlier decision. Neither contains outcomes, so a policy cannot see the future.

**Trade-off curves.** `sim.sweep(lambda t: ClassifierPolicy(gb, k=60, threshold=t, name=f"t={t}"), [0.1, 0.5, 0.9])` gives one row per value. Reuse one model object, so it is trained only once. To plot it: `plot_tradeoff(results, {"GB gate": curve})`.

**Choosing a setting without touching the test days.** `sim.validation(days=2)` returns a simulator over the training days only. It trains on all but the last `days` of them and scores those last days. Choose a threshold, quantile pair or hyperparameter there, then run only the chosen policy on `sim`:

```python
val = sim.validation(days=2)
table = val.run([QuantilePolicy(Q(lo), Q(hi), name=f"q{lo}-{hi}") for lo, hi in pairs]).table
chosen = best_within(table, max_waste=100)   # fewest cold starts at no more memory than fixed 10 minutes
```

Settings chosen this way may not carry over. On Huawei, every policy's waste relative to fixed 10 is about 1.5 times higher on the test days than on the validation days, so compare policies chosen the same way, not against a fixed budget.

**Rare functions count as much as busy ones.** `weight="function"` on any adapter weights each training decision by one over its function's decision count. Busy functions otherwise dominate training, because they make most decisions.

**A different policy per group.** `ByGroup({"<= 1 per hour": policy_a, "> 1 per minute": policy_b}, sim.frequency_tier(), default=policy_c)` applies each policy to its own functions, e.g. a different quantile pair per frequency tier.

**Histogram features.** `features.HIST_FEATURES` adds the hybrid histogram policy's own statistics to the model inputs: the 5th, 50th and 99th percentile of the function's past gaps up to 4 hours, the histogram's coefficient of variation, and its number of gaps. Use `features=FEATURES + HIST_FEATURES`.

## Metrics

| Column | Meaning |
|---|---|
| `cold %` | share of runs after an idle gap that start cold (**headline**) |
| `cold per 1k invocations` | the same cold starts per 1,000 invocations, comparable to Huawei's recorded rate |
| `function cold % (p75)` | 75th percentile across functions of each one's cold %: do a few functions suffer? |
| `wasted GB-min` | idle loaded memory-time |
| `waste vs fixed 10 %` | wasted GB-min relative to the fixed 10-minute policy (**headline**) |
| `cold % \| <group>` | cold % per group with `groups=`: `sim.frequency_tier()` (invocations per minute) or `sim.cluster_groups()` (the team's clustering, fitted on the training days; cluster 1 is the rarely invoked one) |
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

## Huawei: checking against reality

Huawei logged its real cold starts, so on that trace the simulator can be checked against what the platform did:

```python
from keepalive.coldstarts import load_cold_starts, cold_cost_seconds, recorded_policy_row
trace = load_trace(Path("data/processed/huawei2025/R2"), "Huawei 2025 R2", n_days=31, sample_frac=1.0)
cold = load_cold_starts(Path("data/processed/huawei2025/R2"), trace)
sim = Simulator(trace, cold_cost_s=cold_cost_seconds(cold, len(trace.funcs)))
pd.concat([sim.run([FixedKeepAlive(10), HybridHistogram()]).table, recorded_policy_row(sim, cold)])
```

`recorded_policy_row` scores Huawei's own platform with the same `cold %` definition. A run counts as cold when a cold start is logged in its first minute or the next, because logs lag by up to a minute. `cold_cost_s` adds `cold-start seconds`, which weights each cold start by the function's recorded cold-start time.

Huawei R2, all functions, test days 21–30:

| Policy | cold % | waste vs fixed 10 % | cold-start seconds |
|---|---|---|---|
| Fixed 10 min | 27.66 | 100 | 98,128 |
| Fixed 60 min | 4.04 | 199 | 20,969 |
| Hybrid histogram | 3.68 | 163 | 17,436 |
| Hybrid histogram + forecast | 1.67 | 151 | 9,006 |
| Oracle (pre-warm) | 0.00 | 19 | 0 |
| Recorded by Huawei | 94.07 | – | 403,834 |

Sanity check: the recorded 94.07% matches the 93.9% of runs after a gap that start cold in `huawei_eda.ipynb`. Huawei's recorded cold starts also include new pods started to scale out while the function was already warm, which no keep-alive policy can prevent. Read the recorded row as "what the platform did", not as a keep-alive policy.

## Transfer between traces

A policy keeps its fitted model, so running it on a second simulator tests it there unchanged:

```python
policy = QuantilePolicy(low, high, name="trained on Azure")
azure_sim.run([policy])          # trains on Azure's training days
huawei_sim.run([policy]).table   # applies the Azure model to Huawei
```

The default features mean the same thing on both traces. Trigger groups are mostly `others` outside Huawei R2, so they are not in `FEATURES`.

## Assumptions and limits

- Keep-alive is per **function**. Azure actually keeps whole apps warm, so its cold starts are an upper bound.
- A function stays loaded for its whole run. Each function's first run is not a decision.
- The trace has minute resolution, so execution time is ignored and one cold start is counted per run.
- The hybrid histogram is per function, and its ARIMA part is replaced by the median of the last 10 gaps (`forecast=True`). `min_obs=5` is our assumption, since the paper gives no number.
- Memory grows with the number of functions: 10% of Azure peaks at about 4 GB. All of Azure needs roughly 10 times that, so run it on a PACE ICE node with 64 GB, not on a laptop.
- The fixed-window waste ratios are higher than the paper's (it reports about 30% more for 2 hours vs 10 minutes, against 71% here), because we count per function and weight by memory.
