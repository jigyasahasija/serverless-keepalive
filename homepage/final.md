---
layout: report
title: Final Report
order: 3
due: 2026-12-08
status: draft   # upcoming | draft | final
video:             # YouTube Unlisted link
summary: All models, their comparison, and conclusions.
math: true
---

{% comment %}
Course checklist for this report (comments are not published):
  Methods: 1+ data preprocessing methods; 3+ algorithms/models, with the choice of each justified;
           CS 7641 needs both an unsupervised and a supervised method implemented.
  Results: visualizations; quantitative metrics; analysis of 3+ algorithms/models;
           comparison of 3+ algorithms/models; next steps.
  Also:    Gantt chart, contribution table, updated repository README.md. No word limit.

Where every number comes from:
  results/midterm/          scripts/midterm_experiments.py   (clusters, classifiers, regressor, first policies)
  results/prewarm/          scripts/prewarm_experiments.py   (learned pre-warm variants, Azure and Huawei)
  results/decision_models/  scripts/decision_models/         (D3, see docs/decision_models.md)
  Laya                      notebooks/feasibility/01_feasibility.ipynb, section 9 (saved outputs)
  results/prewarm/tier_comparison.csv  scripts/frequency_tier_analysis.py  (both providers, all frequency tiers and validation budgets)
  assets/images/final/      scripts/final_figures.py and scripts/frequency_tier_analysis.py (comparison figures, from the tables above)
{% endcomment %}

**Summary.** We learned per-function keep-alive policies for serverless functions from two production traces and compared six models against two non-ML baselines in a trace-driven simulator. Predicting whether a function returns soon is easy: gradient boosting reaches PR-AUC 0.94 on Azure. But turning that prediction into a keep-alive window barely beats fixed windows. What works is predicting *when* the function returns and reloading it just before. Our learned pre-warm policy, trained with every function weighted equally, halves the cold starts of the fixed 10-minute window at the same memory on Azure: 5.15% against 11.46%. On Huawei the drop is from 10.44% to 3.02% against the unweighted policy. The hybrid histogram policy of Shahrad et al. \[1\], which needs no learning, is still the best policy on both traces. A general-purpose decision model (D3), even fine-tuned, matches gradient boosting but adds nothing to it.

## 1. Introduction / Background

Serverless platforms run user functions on demand. A request that finds an initialized environment gets a warm start. Otherwise the platform pays for a cold start, allocating a pod and loading code and dependencies. Providers have typically kept idle environments alive for a fixed window, trading memory for latency \[1\], \[2\].

### Literature review

Shahrad et al. found that most functions on Azure are rarely invoked, yet invocation rates span eight orders of magnitude. Their hybrid histogram policy sets per-application keep-alive windows from observed idle times \[1\]. FaasCache treats keep-alive as caching and evicts with Greedy-Dual-Size-Frequency \[2\]. Joosen et al. analyzed 85 billion Huawei Cloud requests and 11.9 million cold starts, and tied cold-start counts and durations to runtime, trigger type and pod size \[3\], following their earlier study of long-term workload trends \[4\]. A recent survey lists ML-based approaches among the main mitigations and still calls cold starts unresolved \[5\].

### Datasets

- [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) \[1\]: 14 days of per-minute invocation counts per function, with hashed owner, app and function IDs, one of seven trigger groups, daily execution-time percentiles, and app memory percentiles (12 of 14 days).
- [Huawei Public Cloud 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) \[3\]: 31 days across five regions, with per-minute series per function (requests, pods, cold starts, CPU, memory) plus per-event cold-start records with latency components. Runtime and trigger metadata cover one region.

We use a fixed 10% sample of Azure functions (7,301 functions) and all of Huawei Region 2, the region with trigger metadata. Huawei also records which minutes had a cold start and how long it took. We use that to check the simulator against the platform's own cold-start count, and to weight each simulated cold start by its real duration.

## 2. Problem Definition

When a function goes idle, the platform has to decide whether to keep its environment warm, and for how long. We make that decision each time a function stops running, and answer it in one of three ways:

1. **Classify** whether the function is invoked again within k minutes, and keep it warm k minutes if so.
2. **Regress** its next idle time, and keep it warm until then.
3. **Predict a range** for the next idle time (two quantiles), unload the function, and reload it at the start of the range. This is *pre-warming*.

Each answer becomes a keep-alive window. A trace-driven simulator scores that window by the two costs the platform trades: cold starts and memory held warm with nothing to do. The goal from the proposal is fewer cold starts than a fixed window at equal or lower memory.

A fixed window wastes memory on functions that aren't coming back soon and still misses functions with long but regular idle times \[1\]. Cold-start cost also varies by function \[3\], so some wrong evictions hurt more than others. Prior work sets windows with heuristics \[1\], \[2\]; we learn them per function from its history.

## 3. Methods

All code is in the [repository]({{ site.repo_url }}): `scripts/preprocess_data.py` (cleaning), `src/keepalive/` (features, clustering, simulator, policies), and one script per experiment (`scripts/midterm_experiments.py`, `scripts/prewarm_experiments.py`, `scripts/decision_models/`).

### Data preprocessing

1. **Data cleaning.** We collapse Azure's one-row-per-day function table to one row per function and map both traces' triggers to seven shared groups. Azure reports memory per application, so each function gets its app's average allocated memory split evenly among the app's functions, as in FaasCache \[2\]. On Huawei, a function whose pod size changes during the month appears under several IDs; we join them (45 IDs into 20 functions in Region 2) and read memory from the pod's pool name. Rows with negative execution times are dropped.
2. **Feature engineering.** We turn each function's per-minute counts into *runs*, stretches of consecutive active minutes. The end of a run is one keep-alive decision, and the label is the idle gap until the function's next run. Every decision gets features built only from that function's past:
   - its last five gaps, and their mean, standard deviation, minimum, maximum and median;
   - the share of all earlier gaps that were within k minutes or over 4 hours;
   - the length and invocation count of the run that just ended, and the function's age, memory and time of day.

   After the midterm we added the hybrid histogram policy's own statistics as optional features: the 5th, 50th and 99th percentiles of the function's past gaps up to 4 hours, their coefficient of variation, and their count. A unit test changes the future of the trace and checks that no feature changes.
3. **Data transformation.** Gaps, counts and memory are heavy-tailed, so they enter as `log1p` values. Time of day is sine/cosine encoded so 23:59 sits next to 00:00. Logistic regression gets median imputation (with missing-value indicators, for functions with fewer than five past gaps) and `StandardScaler`; gradient boosting handles missing values itself.
4. **Dimensionality reduction.** Clustering works on each function's 24-hour profile, its mean invocations in each of the 1,440 minutes of the day. We apply `log1p`, then `PCA` down to 20 components.
5. **Sampling data.** Every split is chronological. On Azure, models train on days 0 to 8 and are scored on days 9 to 13; on Huawei, they train on days 0 to 20 and are scored on days 21 to 30. A training decision counts only if its outcome was known before the test days start. Every setting (a threshold, a quantile pair, a fine-tuning checkpoint) is chosen on the last two training days, with models fitted on the days before them. The chosen model is then refitted on all training days and scored once on the test days.
6. **Imbalanced data.** The classifiers use `class_weight="balanced"`, and we report F1 and PR-AUC on the rare class. The second imbalance is between functions: a function invoked every minute makes thousands of decisions, while one invoked hourly makes a few dozen, so training is dominated by busy functions. Our fix is to weight each decision by one over its function's decision count, so every function counts equally.

### ML algorithms

We implemented six models, one unsupervised and five supervised.

1. **KMeans and Gaussian mixture (unsupervised).** We cluster the PCA-reduced 24-hour profiles, choosing k from 3 to 8 by silhouette score. KMeans assumes round clusters, so we fit a Gaussian mixture with full covariances on the same k for comparison. The cluster becomes a one-hot feature for the supervised models and a way to group results.
2. **Logistic regression (supervised).** The baseline classifier for "invoked again within k minutes". It is fast and interpretable, and its probability lets us set the cut-off between cold-start cost and idle memory.
3. **Gradient boosting classifier (supervised).** `HistGradientBoostingClassifier` on the same question. Ten idle minutes means something different for a timer than for a busy queue function. Trees can capture that interaction and a linear model can't, and they train in seconds on a million rows.
4. **Gradient boosting regressor (supervised).** `HistGradientBoostingRegressor` on `log1p` of the next gap: one number for how long to keep the function warm.
5. **Gradient boosting quantile regression (supervised): the learned pre-warm policy.** Two quantile models predict a low and a high quantile of the next gap. Each is trained with the pinball loss, which for quantile τ and residual r = y − ŷ is

   $$ L_\tau(r) = \max(\tau r,\ (\tau - 1)\, r). $$

   The policy unloads the function, reloads it at the low quantile less 10%, and keeps it until the high quantile plus 10%:

   $$ \text{reload} = \lfloor 0.9\, \hat q_{\text{low}} \rfloor, \qquad \text{unload} = \lceil 1.1\, \hat q_{\text{high}} \rceil. $$

   We try 12 pairs (low 0.05, 0.1, 0.25 or 0.5; high 0.9, 0.95 or 0.99) in five variants: A, the midterm features; B, plus the histogram features; C, the midterm features weighted per function; D, both; and E, the best of those with a separate pair per frequency tier.
6. **D3 decision models (supervised, pretrained).** D3 \[6\] is a family of pretrained language models (0.6B to 9B parameters) that answer a typed question with a probability for every answer. We describe each decision in words and ask two questions: "will the function stay idle for more than 10 minutes?" and "how long until the next invocation?", with seven length buckets. We use D3 as released, then fine-tune the 4B Mini model two ways on 30,000 training decisions: its answer readout only, and LoRA adapters of rank 16 on every layer \[7\].

**How each becomes a policy.** The classifiers keep the function k minutes if p ≥ threshold, and otherwise unload it. The regressor keeps it until the predicted gap plus 50%. The quantile models and D3's answer distribution give pre-warm windows as above.

**Baselines (no learning).**
- **Fixed keep-alive** windows from 1 to 240 minutes.
- **The hybrid histogram policy \[1\]**, which builds a histogram of the function's past gaps and reloads at its 5th percentile and unloads after its 99th. We apply it per function, with and without a forecast for functions whose gaps exceed 4 hours.
- **An oracle** that knows each gap and only keeps functions warm, as the best case for keep-alive-only policies.

### Evaluation

The simulator replays the test days one decision at a time. The next run starts warm when the gap falls inside the policy's window, and cold otherwise. Minutes loaded with no work are wasted memory, weighted by the function's memory (GB-minutes). We report:

- **Cold %:** the share of runs after an idle gap that start cold, overall and by how often the function is invoked.
- **Waste:** wasted GB-minutes as a percentage of the fixed 10-minute policy.
- **Cold-start seconds (Huawei):** each cold start weighted by that function's recorded cold-start time.
- **Prediction metrics:** F1, PR-AUC and ROC-AUC for the classifiers; MAE on `log1p` idle time for the regressor.
- **Clustering metrics:** silhouette score and Davies-Bouldin index.

As a check of the simulator, on Huawei R2 it counts 94.07% cold starts when replaying what the platform itself did. The exploratory analysis measured 93.9% from the same records.

### Changes since the proposal

- **Pre-warming became the main approach.** The proposal planned to classify and regress the next gap. The midterm showed that keep-only policies built on those predictions cannot do much better than fixed windows, so we added the quantile models that decide when to reload.
- **Function weighting instead of balanced classes only.** Class imbalance turned out to matter less than imbalance between functions. Busy functions make most decisions, so we weight training per function.
- **One chronological split, with validation on the last training days, instead of `TimeSeriesSplit` folds.** A deployed policy is trained on the past and used on the days after it, and the simulator scores whole test days. Every setting is chosen on the last two training days, never on the test days.
- **Cluster instead of trigger as the categorical feature.** The exploratory analysis found that triggers and clusters are nearly unrelated, and that idle times depend on the cluster.
- **Classifier metrics on the rare class.** 88.5% of Azure gaps are within 10 minutes, so F1 and PR-AUC on "back within k" are near 1 for any model. We score the long-gap class, which is the one that turns into cold starts.
- **Hybrid histogram per function, with a median forecast instead of ARIMA.** We apply the policy per function to match our decisions. Its ARIMA step for gaps over 4 hours is replaced by the median of the last 10 gaps.
- **D3 instead of Jev and Laya.** The proposal named Jev and Laya as decision models. On an early prototype, Laya \[8\] reached PR-AUC 0.69 at best as released, and fine-tuning did not beat that. Gradient boosting reached 0.92 on the same test sample (see [Early Laya experiment](#early-laya-experiment)), so we moved to D3. D3 offers several sizes, gives a probability for every answer, and can be served with vLLM on the course's PACE ICE cluster.
- **Cross-provider transfer was not completed.** The simulator can train on Azure and score on Huawei, but we spent the time on the pre-warm variants and D3 instead. It is listed under next steps.

## 4. Results and Discussion

All Azure results use test days 9 to 13: 1.68 million decisions. The training days hold 3.0 million decisions; the classifiers and regressor train on a random 1 million of them and the quantile models on 500,000. All Huawei results use test days 21 to 30.

### Visualizations

{% include figure.html src="midterm/clusters.png" alt="Left: functions on the first two principal components, colored by KMeans cluster, spreading out along PC 1. Right: the mean 24-hour invocation profile of each cluster on a log scale, about 0.2, 10 and 400 invocations per minute." caption="Figure 1. KMeans clusters of the Azure 24-hour invocation profiles (training days only). Left: PCA projection. Right: each cluster's mean profile, smoothed over 15 minutes." %}

{% include figure.html src="midterm/pr_curve.png" alt="Precision-recall curves for predicting a gap longer than 10 minutes. Gradient boosting stays near precision 1 up to recall 0.6; logistic regression sits lower; the last-gap rule is a single point at recall 0.81, precision 0.77." caption="Figure 2. Predicting an Azure gap longer than 10 minutes (a cold start under the fixed 10-minute policy). The two gradient boosting curves, with and without the cluster feature, overlap." %}

{% include figure.html src="final/comparison_azure.png" alt="Cold starts against wasted memory for every approach on Azure. Both classifier sweeps lie on or just below the fixed keep-alive curve, and the regressor lies above it. The learned pre-warm points lie well below it; the chosen pair is at 5.2% cold and 100% waste. Both hybrid histogram points sit lowest, near 1% cold at 105 to 111% waste." caption="Figure 3. Every approach on the Azure test days. Lines sweep a knob: the window for fixed keep-alive and the probability threshold for each classifier. Green dots are the 12 quantile pairs of the weighted pre-warm policy, scored on the test days only to draw the curve; the star is the pair chosen on the validation days. The dotted line marks the memory of the fixed 10-minute policy. Lower left is better." %}

{% include figure.html src="final/prewarm_azure.png" alt="Azure: all 12 quantile pairs of each pre-warm variant A to D lie below the fixed curve. The weighted variants C and D reach lower cold rates at the same waste than A and B. The per-tier variant E sits at 5.0% cold and 107% waste. The hybrid histogram points sit lowest." caption="Figure 4. Learned pre-warm variants on the Azure test days: A midterm features, B plus histogram features, C weighted per function, D both, E a pair per frequency tier." %}

{% include figure.html src="final/prewarm_huawei.png" alt="Huawei R2: all pre-warm pairs lie below the fixed curve, at 110 to 220% waste. The weighted variants C and D reach about 2 to 3% cold at 160 to 190% waste. The hybrid histogram with forecast sits lowest at 1.7% cold and 151% waste." caption="Figure 5. The same variants on the Huawei R2 test days." %}

{% include figure.html src="final/tiers_azure.png" alt="Grouped bars of cold % by invocation frequency. For functions invoked at most once an hour: fixed 10 minutes 65.9, gradient boosting classifier 52.7, weighted pre-warm 19.4, hybrid histogram with forecast 9.4. The busier tiers are all under 10%." caption="Figure 6. Cold starts on the Azure test days by how often each function was invoked on the training days." %}

### Quantitative metrics

**Clustering (Azure).** KMeans on 20 PCA components (95% of the variance) picks k = 3, the k with the highest silhouette score among 3 to 8.

| Model (k = 3) | Silhouette ↑ | Davies-Bouldin ↓ |
| --- | --- | --- |
| KMeans | **0.86** | **0.66** |
| Gaussian mixture | 0.33 | 2.68 |

| Cluster | Functions | Mean invocations/day | HTTP | Timer | Queue | Event |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6,357 (94.7%) | 417 | 42% | 30% | 14% | 2% |
| 2 | 266 | 18,033 | 26% | 21% | 31% | 10% |
| 3 | 87 | 560,216 | 32% | 9% | 26% | 22% |

**Predicting a long gap (Azure, full test days).** Scored on the rare class: a gap longer than k, which becomes a cold start if the function is kept k minutes. Long gaps are 11.5% of test decisions for k = 10 and 1.6% for k = 60.

| k | Model | F1 (long gap) | PR-AUC (long gap) | ROC-AUC |
| --- | --- | --- | --- | --- |
| 10 | Last gap > k (no learning) | 0.79 | – | – |
| 10 | Logistic regression | **0.81** | 0.88 | 0.987 |
| 10 | Gradient boosting | 0.80 | **0.94** | **0.991** |
| 10 | Gradient boosting + cluster | 0.80 | **0.94** | **0.991** |
| 60 | Last gap > k (no learning) | **0.54** | – | – |
| 60 | Logistic regression | 0.32 | 0.38 | 0.980 |
| 60 | Gradient boosting | 0.47 | **0.65** | **0.986** |
| 60 | Gradient boosting + cluster | 0.48 | **0.65** | **0.986** |

The gradient boosting regressor predicts `log1p` of the next gap with MAE 0.160, against 0.202 for repeating the last gap.

**Decision models against gradient boosting (Azure, 3,000 test decisions).** This uses a stratified sample of 1,000 long and 2,000 short gaps, weighted back to the true 11.5% rate. The numbers are therefore close to, but not the same as, the full-test table above.

| Model | Training on our data | PR-AUC "longer than 10 min" | ROC-AUC |
| --- | --- | --- | --- |
| Gradient boosting | 1 million training decisions, seconds | **0.948** | **0.991** |
| D3 Mini (4B), LoRA fine-tuned | 30,000 decisions, 3.7 GPU-hours | 0.944 | **0.991** |
| D3 Mini (4B), readout fine-tuned | 30,000 decisions, about 10 minutes | 0.933 | 0.989 |
| D3 Mini (4B) | none | 0.930 | 0.988 |
| D3 Lite (0.8B) | none | 0.913 | 0.973 |
| D3 Flash (9B) | none | 0.911 | 0.984 |
| D3 Edge (0.6B) | none | 0.710 | 0.966 |

We also tried combining D3 with gradient boosting, in two ways:
- **Stacking:** a logistic regression on both models' log-odds gives PR-AUC 0.948 with the LoRA model, against 0.948 for gradient boosting alone. The 95% bootstrap interval for the change is −0.002 to +0.003.
- **Cascade:** letting D3 decide inside gradient boosting's unsure band never raises PR-AUC above 0.948.

**Policies on Azure (test days).** Waste is relative to the fixed 10-minute policy. Every learned row was chosen on the validation days.

| Policy | Model | Cold % | Waste | Cold %, ≤ 1/hour | Cold %, > 1/minute |
| --- | --- | --- | --- | --- | --- |
| Fixed 10 min | none | 11.46 | 100% | 65.9 | 5.8 |
| Fixed 60 min | none | 1.57 | 154% | 22.1 | 0.7 |
| Hybrid histogram \[1\] | none | 1.31 | 111% | 13.7 | 0.8 |
| Hybrid histogram + forecast | none | **1.14** | 105% | **9.4** | 0.8 |
| Keep 60 min if p ≥ 0.5 | logistic regression | 7.54 | 109% | 75.0 | 5.1 |
| Keep 60 min if p ≥ 0.5 | gradient boosting classifier | 5.26 | 126% | 52.7 | 2.9 |
| Keep until predicted gap + 50% | gradient boosting regressor | 5.24 | 158% | 22.2 | 8.9 |
| Pre-warm A (midterm features), q0.5–0.99 | quantile gradient boosting | 10.67 | 88% | 31.0 | 16.2 |
| Pre-warm B (+ histogram features), q0.5–0.99 | quantile gradient boosting | 10.58 | 89% | 30.2 | 15.8 |
| Pre-warm C (weighted per function), q0.25–0.9 | quantile gradient boosting | 5.89 | 93% | 20.2 | 6.9 |
| Pre-warm C (weighted per function), q0.25–0.95 | quantile gradient boosting | 5.15 | 100% | 19.4 | 5.1 |
| Pre-warm D (both), q0.5–0.99 | quantile gradient boosting | 13.96 | 89% | 29.1 | 21.8 |
| Pre-warm D (both), q0.25–0.95 | quantile gradient boosting | 5.42 | 100% | 23.3 | 4.9 |
| Pre-warm E (C with a pair per tier) | quantile gradient boosting | 5.00 | 107% | 32.9 | 22.3 |
| Oracle, keep-alive only (≤ 240 min) | knows the future | 0.70 | 154% | 12.4 | 0.2 |

The two rows each for C and D come from two memory budgets on the validation days: no more than the fixed 10-minute policy, and no more than the hybrid histogram (106.9%).

**Policies on Huawei R2 (test days).** Waste is relative to the fixed 10-minute policy.

| Policy | Cold % | Waste | Cold-start seconds | Cold %, ≤ 1/hour |
| --- | --- | --- | --- | --- |
| Fixed 10 min | 27.66 | 100% | 98,128 | 92.4 |
| Fixed 60 min | 4.04 | 199% | 20,969 | 61.3 |
| Hybrid histogram \[1\] | 3.68 | 163% | 17,436 | 52.0 |
| Hybrid histogram + forecast | **1.67** | **151%** | **9,006** | **15.1** |
| Pre-warm A (midterm features), q0.5–0.99 | 10.44 | 132% | 64,403 | 24.5 |
| Pre-warm B (+ histogram features), q0.5–0.99 | 10.65 | 132% | 64,844 | 29.1 |
| Pre-warm C (weighted per function), q0.1–0.9 | 3.19 | 161% | 18,440 | 16.7 |
| Pre-warm D (both), q0.1–0.9 | 3.02 | 160% | 17,329 | 16.0 |
| Pre-warm E (D with a pair per tier) | 5.02 | 157% | 29,058 | 26.0 |

### Analysis

**Clustering separates functions by volume, not by trigger.** Each cluster has 30 to 45 times the mean invocations of the one before, and KMeans' silhouette of 0.86 says they are well separated. On the PCA plot they spread out along PC 1, which tracks overall volume (Figure 1). Cluster 1 holds 95% of functions, and its profile shows hourly and daily timer spikes. The Gaussian mixture scores far worse (silhouette 0.33): many functions fire on the exact same schedule and collapse onto one point, so full covariances fit those tight groups and split the rest badly. Every trigger group appears in every cluster. The cluster label did not help the classifiers, because the history features already carry each function's volume.

**Predicting whether a function returns is easy, and gradient boosting does it best.** At k = 10, gradient boosting reaches PR-AUC 0.94 against a chance level of 0.11. It beats logistic regression across the whole precision-recall curve (Figure 2). At k = 60, where long gaps are only 1.6% of decisions, the difference grows to 0.65 against 0.38. This supports the proposal's argument that a linear model misses interactions between recency and volume. At the default 0.5 threshold, though, both models barely beat the no-learning rule "a long gap follows a long gap" in F1. Most of the signal is recency, and learning helps by ranking decisions better, not at the default cut-off.

**A good prediction of "back soon" does not make a good policy.** Both classifier sweeps sit on or just below the fixed-window curve, and the regressor sits above it (Figure 3). Two things limit them:
- **They can only keep a function warm or unload it.** Every warm decision holds memory from the end of the run until the function returns or the window ends. Even the oracle that knows every gap but only keeps functions warm needs 154% waste for 0.70% cold.
- **They cannot reload.** The hybrid histogram's advantage is that it unloads the function and reloads it shortly before the expected return. Without that, it needs 187% waste for 0.9% cold, roughly on the fixed curve.

**Predicting when to reload beats fixed windows, and weighting functions equally is what makes it work.** All 48 pre-warm points on Azure (4 variants × 12 pairs) lie below the fixed-window curve (Figure 4). On Huawei all do too, except a few unweighted pairs at 200% waste or more, which sit on it (Figure 5).
- **Unweighted (A):** the pair chosen on validation gets 10.67% cold at 88% waste on Azure. That is better than fixed 10 minutes on both axes, but only slightly.
- **Weighted per function (C):** on Azure it gets 5.15% at 100%, half the cold starts of the fixed 10-minute window at the same memory. On Huawei, D (weighted, with histogram features) cuts cold starts from 10.44% to 3.02%, and cold-start seconds from 64,403 to 17,329.

The reason is the imbalance between functions. Functions invoked at most once an hour are 55% of the Azure sample but only 3.9% of decisions, so an unweighted model mostly learns busy functions, whose gaps are a few minutes. Weighting teaches it the long, regular gaps of rare functions, which is where fixed windows fail. It also helps busy functions on Azure (6.9% cold for C against 16.2% for A), because the reload quantile the weighted model picks is lower.

**Histogram features and per-tier pairs did not consistently improve test performance.** Adding the histogram's own percentiles (B and D) changes cold % by less than half a point against A and C on Azure at the hybrid budget, and slightly helps on Huawei. At the fixed-10 budget, validation picked a narrow pair for D (13.96% cold, against 5.89% for C), so the histogram features also made the choice less stable. Gradient boosting already recovers that information from the last five gaps and the running shares. E reaches 5.00% cold at 107% waste on Azure and 5.02% at 157% on Huawei. The global pairs chosen under the hybrid validation budget reach 5.15% at 100% and 3.02% at 160%, respectively, but E uses the fixed-10-minute target per tier. These different validation choices need to be identified when comparing policies. The expanded frequency-tier analysis below compares both global budget choices and shows that E's aggregate gains under the fixed-10-minute target coexist with higher cold rates for rare, busy and unseen functions.

**The hybrid histogram is still the best policy on both traces.** It gets 1.14% cold at 105% waste on Azure and 1.67% at 151% on Huawei, with no learning. It also serves rarely invoked functions best: 9.4% cold on Azure, against 19.4% for our best learned policy (Figure 6). It has two advantages over our models:
- **It is per function.** Its histogram is that function's own gap distribution, so it never trades one function's accuracy for another's. Our models share one set of trees across 7,301 functions, and even with weighting the rare functions' gaps are underrepresented.
- **It falls back safely.** When a function's histogram is unreliable, it keeps the function for the full 4 hours; our policy always trusts the model.

Our learned policy comes closest at the low end of the curve. Some unchosen pairs reach about 1% cold (D q0.05–0.99: 0.98% at 130%), but at 130 to 140% waste, against the hybrid's 1.14% at 105%.

**General-purpose decision models know what gradient boosting knows.** D3 Mini as released reaches PR-AUC 0.930, close to gradient boosting's 0.948, from a text description of each decision and no training on our data. Fine-tuning closes most of the remaining gap: 0.944 with LoRA, with the same ROC-AUC. But it never passes gradient boosting, and combining the two adds nothing (stacked 0.948, interval −0.002 to +0.003). The two models make the same mistakes. Larger is not better: the 9B Flash model scores 0.911, below the 4B Mini.

As a pre-warm policy, D3's gap distribution is worse than the quantile models at similar memory. Mini gets 9.3% cold at 125% waste, while gradient boosting gets 6.0% at 97%. Fine-tuning sharpens D3's distribution but costs memory: head-only and LoRA reach 4.3% and 4.5% cold at 138% and 133% waste. At similar waste, gradient boosting q0.05–0.99 reaches 1.4% at 125%. Its answers come in coarse buckets such as "1 to 4 hours", which cannot place a reload to the minute. D3 also costs far more: 3.7 GPU-hours to fine-tune and a GPU to serve at 43 decisions per second, while gradient boosting trains in seconds on a laptop CPU.

**The simulator agrees with the platform where it can be checked.** Replaying Huawei's own behavior gives 94.07% cold against 93.9% counted directly from its records. On Azure, the fixed 10-minute policy gives 11.46% cold, matching the 11.5% of gaps longer than 10 minutes in the exploratory analysis.

{% include frequency_tier_analysis.md %}

### Early Laya experiment

Before D3, we tested Laya \[8\], a 421M-parameter text encoder that answers typed questions with probabilities. We asked it whether an app's next invocation would arrive more than 10 minutes later. We described each decision in two ways: the recent gaps alone, or the gaps plus summary statistics of the app's history. We scored Laya as released, then fine-tuned one copy per description on the same 3,000 training decisions (1,000 long gaps and 2,000 short) for 3 epochs. Fine-tuning and scoring both copies took 38 minutes on a laptop.

**These scores cannot be compared directly with the D3 table.** This was our first prototype. It makes decisions per app instead of per function, on a sample of 5,000 of Azure's 24,274 apps. It trains on the trace's first 10 days and tests on its last 4. Long gaps are 2.2% of its test decisions, against 11.5% in the D3 test, and D3 was fine-tuned on 10 times as many decisions. Compare Laya only with the gradient boosting rows below. Every row is scored on the same 3,000 test decisions, weighted back to the true long-gap rate.

| Model | PR-AUC "longer than 10 min" (95% interval) | ROC-AUC |
| --- | --- | --- |
| Gradient boosting, 2 million training decisions | **0.921** (0.886–0.953) | **0.997** |
| Gradient boosting, the same 3,000 decisions as Laya | 0.888 (0.848–0.927) | 0.996 |
| Laya as released, recent gaps only | 0.687 (0.619–0.742) | 0.934 |
| Laya fine-tuned, recent gaps only | 0.645 (0.551–0.732) | 0.965 |
| Laya as released, gaps plus summary | 0.299 (0.238–0.397) | 0.811 |
| Laya fine-tuned, gaps plus summary | 0.484 (0.421–0.565) | 0.985 |

Fine-tuning raised ROC-AUC for both descriptions, so Laya ranked decisions better overall. PR-AUC depends more on the decisions it rates most likely to be long gaps, and there the results were mixed. With the summary, PR-AUC rose from 0.299 to 0.484. With the gaps alone, it went from 0.687 to 0.645, but the intervals overlap, so that is not a clear drop. Neither fine-tuned copy beat the best released result, and gradient boosting trained on the same 3,000 decisions reached 0.888. We also asked the released model the question as a choice between "soon" and "later", which did no better than its best result (0.070 with the gaps alone, 0.316 with the summary).

We did not try longer training or more data, so this doesn't show that Laya could never do better. We also did not run Laya in the simulator.

### Model comparison

| Model | What it decides | Best result | Strengths | Limitations |
| --- | --- | --- | --- | --- |
| KMeans (vs Gaussian mixture) | workload group | silhouette 0.86 (0.33) | finds three clean volume tiers; cheap | groups by volume only; adds nothing to supervised models that already see history |
| Logistic regression | back within k? | PR-AUC 0.88 (k = 10) | fast, interpretable | misses interactions; weak on rare long gaps (PR-AUC 0.38 at k = 60) |
| Gradient boosting classifier | back within k? | PR-AUC 0.94 | best predictor of long gaps | as a keep-only policy, close to fixed windows |
| Gradient boosting regressor | next gap length | MAE 0.160 (log) | one number per decision | keep-only; 5.24% cold at 158% waste, worse than fixed 60 minutes |
| Quantile gradient boosting (pre-warm) | when to reload and unload | Azure 5.15% at 100%; Huawei 3.02% at 160% | beats fixed windows on both traces; trains in seconds | needs per-function weighting; behind the hybrid histogram; validation budgets drift on Huawei |
| D3 decision model | back within 10 min?; gap bucket | PR-AUC 0.944 (LoRA) | strong with no training; reads a text description | never beats gradient boosting; 3.7 GPU-hours to fine-tune; coarse buckets |
| Hybrid histogram \[1\] (baseline) | when to reload and unload | Azure 1.14% at 105%; Huawei 1.67% at 151% | best on both traces; per-function; no training | needs a few gaps per function; ARIMA forecast replaced by a median |

**Trade-offs.** If a platform can only keep functions warm or unload them, a model adds little over choosing a good fixed window. Once it can reload functions ahead of time, prediction pays off, but only if training weights every function equally. A per-function histogram does the same job better and cheaper for the functions it has data on. A learned model's remaining advantages are elsewhere:
- **New functions.** It can generalize to functions with too few gaps for a histogram; the hybrid policy falls back to a 4-hour window for them.
- **Features beyond the gap history.** It can use signals a histogram ignores, such as time of day and memory.

### Limitations

- **Memory budgets chosen on validation days don't hold on Huawei.** Every policy wastes about 1.5 times more memory, relative to fixed 10 minutes, on the Huawei test days than on its validation days. A pair chosen at 103% of fixed 10 on validation lands at 160% on test. We therefore compare policies chosen the same way, not against a fixed budget.
- **One seed and lightly tuned models.** The quantile models use one setting (learning rate 0.05, 200 trees, leaves of at least 500 decisions), and each result is from one run.
- **Different samples for different experiments.** The D3 comparison uses a stratified, weighted 3,000-decision sample, not the full test days. Its stacking result is cross-validated within that sample, so it estimates the gain but is not a deployable model.
- **The simulator's assumptions.**
  - Keep-alive is per function, while Azure keeps whole applications warm, so Azure cold counts are an upper bound.
  - The traces have minute resolution, so execution time inside a minute is ignored.
  - Azure memory is an application average split across its functions.

### Next steps

1. **Combine the histogram and the model per function.** Use the hybrid histogram where a function has enough gaps, and the learned policy for new and irregular functions, choosing the switch point on validation days.
2. **Make validation days representative.** Choose budgets on more than two days, or as a share of each day's fixed-window waste, so they carry over to Huawei's test days.
3. **Cross-provider transfer.** Train on Azure and test on Huawei, as the proposal planned, to see whether the weighted quantile models generalize across platforms.
4. **Cost-aware training.** Weight each decision by the function's recorded cold-start time on Huawei, so the model avoids the expensive cold starts first.
5. **Application-level keep-alive.** Simulate Azure at the application level, as the platform actually works, to remove the upper-bound caveat.

## 5. References

&#91;1\] M. Shahrad *et al.*, "[Serverless in the wild: Characterizing and optimizing the serverless workload at a large cloud provider](https://www.microsoft.com/en-us/research/uploads/prod/2020/05/serverless-ATC20.pdf)," in *Proc. USENIX Annu. Tech. Conf. (USENIX ATC)*, Jul. 2020, pp. 205-218.

&#91;2\] A. Fuerst and P. Sharma, "[FaasCache: Keeping serverless computing alive with greedy-dual caching](https://dl.acm.org/doi/10.1145/3445814.3446757)," in *Proc. 26th ACM Int. Conf. Archit. Support Program. Lang. Oper. Syst. (ASPLOS)*, Apr. 2021, pp. 386-400, doi: 10.1145/3445814.3446757.

&#91;3\] A. Joosen *et al.*, "[Serverless cold starts and where to find them](https://dl.acm.org/doi/10.1145/3689031.3696073)," in *Proc. 20th Eur. Conf. Comput. Syst. (EuroSys)*, Mar. 2025, pp. 938-953, doi: 10.1145/3689031.3696073.

&#91;4\] A. Joosen *et al.*, "[How does it function? Characterizing long-term trends in production serverless workloads](https://dl.acm.org/doi/10.1145/3620678.3624783)," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, Oct. 2023, pp. 443-458, doi: 10.1145/3620678.3624783.

&#91;5\] M. Golec, G. K. Walia, M. Kumar, F. Cuadrado, S. S. Gill, and S. Uhlig, "[Cold start latency in serverless computing: A systematic review, taxonomy, and future directions](https://dl.acm.org/doi/10.1145/3700875)," *ACM Comput. Surv.*, vol. 57, no. 3, pp. 1-36, Mar. 2025, doi: 10.1145/3700875.

&#91;6\] vLLM Semantic Router Team, "[D3: Decision models](https://huggingface.co/vllm-sr/d3)," Hugging Face, 2026. \[Online\]. Available: <https://huggingface.co/vllm-sr/d3>

&#91;7\] E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.

&#91;8\] N. M, "[Laya: A System 1 decision engine](https://github.com/NandhaKishorM/laya)," Convai Innovations, Sep. 2026. \[Online\]. Available: <https://github.com/NandhaKishorM/laya>

## Gantt Chart

{% include gantt.html %}

## Contribution Table

| Name            | Final Contributions |
| --------------- | ------------------- |
| Arav Chadha     | Huawei R2 evaluation of the pre-warm policies (Figure 5, Huawei table), simulator check against Huawei's recorded cold starts, Datasets section |
| Jigyasa Hasija  | Results by frequency tier (Figure 6, per-tier columns and expanded Azure/Huawei comparisons), fixed-10-minute validation-budget comparison, per-tier pre-warm variant E, Limitations section |
| Noella Wang     | D3 decision-model comparison (prediction, cascade, stacking, pre-warm from D3's distribution), decision-model analysis |
| Jerry Chen      | Quantile gradient boosting models and per-function weighting (variants A to D), histogram features, idle-time regressor |
| Harsh Gujarathi | Simulator extensions (validation split, per-group policies), early Laya experiment (testing and fine-tuning), D3 serving and fine-tuning on PACE ICE, comparison figures, Model comparison section, GitHub Pages site |
