---
layout: report
title: Midterm Checkpoint
order: 2
due: 2026-11-13
status: draft   # upcoming | draft | final
summary: First implemented preprocessing and models, with initial results and next steps.
math: true
---

{% comment %}
Course checklist for this report (comments are not published):
  Methods: 1+ data preprocessing method implemented; 1+ ML algorithm/model implemented;
           CS 7641 needs both an unsupervised and a supervised method implemented.
  Results: visualizations; quantitative metrics; analysis of 1+ algorithm/model; next steps.
  Also:    Gantt chart, contribution table, and a README.md in the repository that
           describes every directory and file.

Every number in section 4 comes from scripts/midterm_experiments.py (results/midterm/).
{% endcomment %}

## 1. Introduction / Background

Serverless platforms run user functions on demand. A request that finds an initialized environment gets a warm start. Otherwise the platform pays for a cold start, allocating a pod and loading code and dependencies. Providers have typically kept idle environments alive for a fixed window, trading memory for latency \[1\], \[2\].

### Literature review

Shahrad et al. found that most functions on Azure are rarely invoked, yet invocation rates span eight orders of magnitude. Their hybrid histogram policy sets per-application keep-alive windows from observed idle times \[1\]. FaasCache treats keep-alive as caching and evicts with Greedy-Dual-Size-Frequency \[2\]. Joosen et al. analyzed 85 billion Huawei Cloud requests and 11.9 million cold starts, and tied cold-start counts and durations to runtime, trigger type and pod size \[3\], following their earlier study of long-term workload trends \[4\]. A recent survey lists ML-based approaches among the main mitigations and still calls cold starts unresolved \[5\].

### Datasets

- [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) \[1\]: 14 days of per-minute invocation counts per function, with hashed owner, app and function IDs, one of seven trigger groups, daily execution-time percentiles, and app memory percentiles (12 of 14 days).
- [Huawei Public Cloud 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) \[3\]: 31 days across five regions, with per-minute series per function (requests, pods, cold starts, CPU, memory) plus per-event cold-start records with latency components. Runtime and trigger metadata cover one region.

The results in this report use Azure. The Huawei trace is downloaded and preprocessed, and it is the subject of the second half of the project.

## 2. Problem Definition

When a function goes idle, the platform has to decide whether to keep its environment warm, and for how long. We frame this as two prediction tasks made each time a function stops running: (a) classify whether it is invoked again within k minutes, and (b) regress its next idle time. Either prediction becomes a keep-alive window, and a trace-driven simulator scores that window by the two costs the platform trades: cold starts and memory held warm with nothing to do.

A fixed window wastes memory on functions that aren't coming back soon and still misses functions with long but regular idle times \[1\]. Cold-start cost also varies by function \[3\], so some wrong evictions hurt more than others. Prior work sets windows with heuristics \[1\], \[2\]; we learn them per function from its history.

## 3. Methods

All code is in the [repository]({{ site.repo_url }}): `scripts/preprocess_data.py` (cleaning), `src/keepalive/` (features, clustering, simulator, policies) and `scripts/midterm_experiments.py` (every number below).

### Data preprocessing

1. **Data cleaning.** We collapse Azure's one-row-per-day function table to one row per function and map triggers to seven groups shared with Huawei. Azure reports memory per application, so each function gets its app's average allocated memory split evenly among the app's functions, as in FaasCache \[2\]. Function-days with negative execution times are dropped.
2. **Feature engineering.** We turn each function's per-minute counts into *runs*, stretches of consecutive active minutes. The end of a run is one keep-alive decision, and the label is the idle gap until the function's next run. Every decision gets features built only from that function's past: its last five gaps, their mean, standard deviation, minimum, maximum and median, the share of all earlier gaps that were within k minutes or over 4 hours, the length and invocation count of the run that just ended, the function's age, its memory, and the time of day. A unit test changes the future of the trace and checks that no feature changes.
3. **Data transformation.** Gaps, counts and memory are heavy-tailed, so they enter as `log1p` values. Time of day is sine/cosine encoded so 23:59 sits next to 00:00. Logistic regression gets median imputation (with missing-value indicators, for functions with fewer than five past gaps) and `StandardScaler`; gradient boosting handles missing values itself.
4. **Dimensionality reduction.** Clustering works on each function's 24-hour profile, its mean invocations in each of the 1,440 minutes of the day. We apply `log1p`, then `PCA` down to 20 components.
5. **Sampling data.** The split is chronological: models train on decisions from days 0 to 8 whose outcome was known before day 9, and are scored on days 9 to 13. Cluster labels are also fitted on days 0 to 8 only. Where a policy has a setting to choose, we choose it on days 7 and 8 with models fitted on days 0 to 6, then refit on days 0 to 8 and score once on the test days. Experiments use a fixed, hash-based 10% sample of functions, and training subsamples to 1 million decisions.
6. **Imbalanced data.** Both classifiers use `class_weight="balanced"`, and we report F1 and PR-AUC rather than accuracy.

### ML algorithms

- **KMeans and Gaussian mixture (unsupervised).** We cluster the PCA-reduced 24-hour profiles, choosing k from 3 to 8 by silhouette score. KMeans assumes round clusters, so we fit a Gaussian mixture with full covariances on the same k for comparison. The cluster becomes a one-hot feature for the supervised models.
- **Logistic regression (supervised).** The baseline classifier for "invoked again within k minutes". Its probability lets us set the cut-off between cold-start cost and idle memory.
- **Histogram gradient boosting (supervised).** Our main classifier (`HistGradientBoostingClassifier`) and the idle-time regressor (`HistGradientBoostingRegressor` on `log1p` of the gap). Ten idle minutes means something different for a timer than for a busy queue function, which trees can capture and a linear model can't.

A classifier becomes a policy as "keep the function k minutes if p ≥ threshold, otherwise unload it". The regressor becomes "keep it until the predicted gap plus a margin". Two quantile regressors (`HistGradientBoostingRegressor` with quantile loss on `log1p` of the gap) give a **learned pre-warm** policy: unload the function when the run ends, reload it at the low predicted quantile of the gap less 10%, and keep it until the high quantile plus 10%. We try 12 quantile pairs (low 0.05 to 0.5, high 0.9 to 0.99) and pick the one with the fewest cold starts, among those wasting no more memory than the fixed 10-minute policy, on the validation days. Non-ML baselines in the same simulator: fixed keep-alive windows from 1 to 240 minutes and our re-implementation of the hybrid histogram policy \[1\], applied per function, with its ARIMA step replaced by the median of the last 10 gaps.

### Evaluation

The simulator replays the test days one decision at a time. The next run starts warm when the gap falls inside the policy's window and cold otherwise; minutes loaded with no work are wasted memory, weighted by the function's memory (GB-minutes). We report:

- **Cold %:** the share of runs after an idle gap that start cold.
- **Waste:** wasted GB-minutes as a percentage of the fixed 10-minute policy.
- **Prediction metrics:** F1 and PR-AUC for the classifiers, MAE on `log1p` idle time for the regressor.
- **Clustering metrics:** silhouette score and Davies-Bouldin index.

### Changes since the proposal

- **One decision per idle gap.** The proposal left open when a prediction is made. We make one at the end of each run, because that is when a platform decides whether to unload a function. It also gives exactly one label per idle gap.
- **One chronological split instead of `TimeSeriesSplit` folds.** A deployed policy is trained on the past and then used on the days after it, and the simulator scores whole test days, so we hold out days 9 to 13 as a single test period. Days 7 and 8 already serve as a validation period for choosing the pre-warm quantiles. Folds inside days 0 to 8 will come back for tuning thresholds and hyperparameters.
- **Cluster instead of trigger as the categorical feature.** The EDA found that trigger groups and clusters are nearly unrelated, and that idle times depend on the cluster. The one-hot cluster went in first; trigger and runtime one-hots are still planned.
- **Classifier metrics on the rare class.** Most gaps are short (88.5% within 10 minutes), so F1 and PR-AUC on "back within k" are near 1 for any model. We score the long-gap class instead, which is the one that turns into cold starts.
- **Hybrid histogram per function, without ARIMA.** We apply the policy per function rather than per application, to match our decisions. Its ARIMA step for out-of-range gaps is replaced by the median of the last 10 gaps, a simpler stand-in we report as a separate variant.
- **An idle-time regressor, a learned pre-warm policy and an oracle added now.** The regressor was planned for after the midterm. It was cheap to add, and it shows what a single-number prediction gives as a policy. The classifier policies showed that keeping a function warm is not enough, so we also added quantile regressors that decide when to reload it. The oracle knows each gap in advance and bounds what any keep-alive-only policy can reach.
- **Huawei results moved to the final report.** The Huawei trace is downloaded and preprocessed, and the simulator already reads its recorded cold starts. Model results on it, and the Azure-to-Huawei transfer test, come after the midterm.

## 4. Results and Discussion

All results use a fixed 10% sample of Azure functions (7,301 functions). Models train on 3.0 million decisions from days 0 to 8 and are scored on 1.68 million decisions from days 9 to 13.

### Visualizations

{% include figure.html src="midterm/clusters.png" alt="Left: functions on the first two principal components, colored by KMeans cluster, spreading out along PC 1. Right: the mean 24-hour invocation profile of each cluster on a log scale, about 0.2, 10 and 400 invocations per minute." caption="Figure 1. KMeans clusters of the 24-hour invocation profiles (training days only). Left: PCA projection. Right: each cluster's mean profile, smoothed over 15 minutes." %}

{% include figure.html src="midterm/pr_curve.png" alt="Precision-recall curves for predicting a gap longer than 10 minutes. Gradient boosting stays near precision 1 up to recall 0.6; logistic regression sits lower; the last-gap rule is a single point at recall 0.81, precision 0.77." caption="Figure 2. Predicting a gap longer than 10 minutes (a cold start under the fixed 10-minute policy) on the test days. The two gradient boosting curves overlap." %}

{% include figure.html src="midterm/tradeoff.png" alt="Cold starts against wasted memory. The classifier policies' threshold sweeps lie on or just below the fixed keep-alive curve. All 12 learned pre-warm points lie below it, the chosen one at 10.6% cold and 89% waste. Both hybrid histogram points sit lower still, near 1% cold at about 105 to 111% waste." caption="Figure 3. Each policy in the simulator. Lines sweep a knob: the window for fixed keep-alive and the probability threshold for the two classifiers (keep 60 minutes if p ≥ threshold, else unload). Green dots are the 12 quantile pairs of the learned pre-warm policy; the star is the pair chosen on the validation days. Lower left is better." %}

### Quantitative metrics

**Clustering.** KMeans on 20 PCA components (95% of the variance) picks k = 3, the k with the highest silhouette score among 3 to 8 (0.86 at k = 3, falling to 0.70 at k = 8).

| Model (k = 3) | Silhouette ↑ | Davies-Bouldin ↓ |
| --- | --- | --- |
| KMeans | 0.86 | 0.66 |
| Gaussian mixture | 0.33 | 2.68 |

| Cluster | Functions | Mean invocations/day | HTTP | Timer | Queue | Event |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6,357 (94.7%) | 417 | 42% | 30% | 14% | 2% |
| 2 | 266 | 18,033 | 26% | 21% | 31% | 10% |
| 3 | 87 | 560,216 | 32% | 9% | 26% | 22% |

**Classifiers.** These are scored on the rare class: a gap longer than k, which becomes a cold start if the function is kept for k minutes. It is 11.5% of test decisions for k = 10 and 1.6% for k = 60.

| k | Model | F1 (long gap) | PR-AUC (long gap) | ROC-AUC |
| --- | --- | --- | --- | --- |
| 10 | Last gap > k (no learning) | 0.79 | – | – |
| 10 | Logistic regression | 0.81 | 0.88 | 0.987 |
| 10 | Gradient boosting | 0.80 | **0.94** | **0.991** |
| 10 | Gradient boosting + cluster | 0.80 | **0.94** | **0.991** |
| 60 | Last gap > k (no learning) | **0.54** | – | – |
| 60 | Logistic regression | 0.32 | 0.38 | 0.980 |
| 60 | Gradient boosting | 0.47 | **0.65** | **0.986** |
| 60 | Gradient boosting + cluster | 0.48 | **0.65** | **0.986** |

**Idle-time regressor.** Gradient boosting predicts `log1p` of the next gap with MAE 0.160, against 0.202 for repeating the last gap.

**Policies in the simulator** (test days; waste relative to the fixed 10-minute policy):

| Policy | Cold % | Waste | Cold %, functions invoked ≤ 1/hour |
| --- | --- | --- | --- |
| Fixed 10 min | 11.46 | 100% | 65.9 |
| Fixed 60 min | 1.57 | 154% | 22.1 |
| Hybrid histogram \[1\] | 1.31 | 111% | 13.7 |
| Hybrid histogram + forecast | **1.14** | **105%** | **9.4** |
| Logistic regression, keep 60 min if p ≥ 0.5 | 7.54 | 109% | 75.0 |
| Gradient boosting, keep 60 min if p ≥ 0.5 | 5.26 | 126% | 52.7 |
| Gradient boosting, keep 10 min if p ≥ 0.5 | 16.62 | 72% | 81.5 |
| Gradient boosting idle-time regressor, +50% margin | 5.24 | 158% | 22.2 |
| Learned pre-warm, quantiles 0.5–0.99 (chosen on validation days) | **10.60** | **89%** | 31.0 |
| Oracle, keep-alive only (best case, ≤ 240 min) | 0.70 | 154% | 12.4 |

### Analysis

**Clustering separates functions by volume, not by trigger.** Each cluster has 30 to 45 times the mean invocations of the one before, and KMeans' silhouette of 0.86 says they are well separated. On the PCA plot they spread out along PC 1, which tracks overall volume. Cluster 1 holds 95% of functions, and its profile shows the hourly and daily timer spikes. The Gaussian mixture scores far worse (silhouette 0.33). Many functions fire on the exact same schedule and collapse onto one point, so full covariances fit those tight groups and split the rest badly. Every trigger group appears in every cluster, so the cluster label adds information the trigger does not. It did not help the classifiers, though: the history features already carry the function's volume.

**The classifiers predict well.** At k = 10, gradient boosting reaches PR-AUC 0.94 against a chance level of 0.11, and it beats logistic regression across the whole precision-recall curve (Figure 2). At the default 0.5 threshold, though, F1 barely beats the no-learning rule "a long gap follows a long gap" (0.80 against 0.79). Most of the signal is recency, and the gain from learning comes from ranking, not from the default cut-off. At k = 60 long gaps are rare (1.6%) and harder to predict. Gradient boosting's PR-AUC of 0.65 is well above logistic regression's 0.38, which supports the proposal's argument that a linear model misses interactions between recency and volume. At threshold 0.5 its F1 still trails the simple rule. `class_weight="balanced"` moves the probabilities, so the threshold has to be tuned, not left at 0.5.

**Keeping functions warm longer does not beat fixed windows; predicting when to reload does.** In the simulator, the classifier policies trace a curve that sits on or just below the fixed-window curve (Figure 3). For example, logistic regression at threshold 0.7 gets 9.7% cold at 97% waste, against 11.5% at 100% for the fixed 10-minute policy. Both hybrid histogram variants sit far below that curve: 1.1 to 1.3% cold at 105 to 111% waste. Two things explain the gap:

- **Pre-warming.** The histogram policy can unload a function and reload it just before its next expected invocation. Our classifier policies can only keep a function warm or unload it. Without pre-warming the histogram policy needs 187% waste for 0.9% cold (the simulator run in `results/simulation_azure.csv`), roughly on the fixed curve. Most of its advantage is that it schedules the reload.
- **Window length.** The classifiers answer one fixed question, "back within 60 minutes?", so every warm decision holds memory for up to 60 minutes. Even the oracle that knows each gap but only keeps functions warm needs 154% waste for 0.7% cold. A keep-only policy cannot do much better than the fixed curve.

The learned pre-warm policy tests this directly: it gets the same history features but predicts a reload time. All 12 of its quantile pairs land below the fixed-window curve. The pair chosen on the validation days (0.5 and 0.99) gets **10.60% cold at 89% waste against 11.46% at 100% for the fixed 10-minute policy**: fewer cold starts with 11% less memory. Other pairs trade along the same line, for example 4.64% cold at 118% waste, where a fixed window gets 6.12%. It does not yet reach the hybrid histogram (1.14% at 105% with the forecast). Its pairs reach 1.2% cold only at 140% waste, so the histogram's reload times are still better than our models'. These numbers come from one seed and untuned models.

**Rare functions suffer most.** Functions invoked at most once an hour are 55% of the sample but make only 3.9% of decisions. They have far higher cold rates under every policy: 65.9% under the fixed 10-minute window, and 52.7 to 81.5% under the classifier policies. Training rows come from decisions, so the models mostly learn the busy functions, which is the fairness concern from the proposal. The forecast variant of the histogram brings this tier down to 9.4%. The learned pre-warm policy halves it against the fixed 10-minute window (31.0% against 65.9%), but it is worse for functions invoked more than once a minute (16.1% against 5.8%). A median reload time is often too late when gaps are only a few minutes, so busy functions need tighter low quantiles or no unloading at all.

### Next steps

1. **Close the gap to the hybrid histogram.** Learned pre-warm already beats fixed windows. Next we tune its quantile models, choose quantiles per frequency tier (busy functions need a lower reload quantile), and add the histogram's own head and tail percentiles as features.
2. **Tune thresholds and windows per decision.** Choose the threshold on held-out training days by the cost of a cold start against a GB-minute of waste, instead of using 0.5. Let the window length come from the predicted gap.
3. **Weight training by function.** Weight each decision by one over its function's decision count so rarely invoked functions count as much as busy ones. Report results per frequency tier.
4. **Huawei.** Run the same experiments on Huawei Region 2. It records real cold starts and their durations, so we can weight each cold start by its cost and test whether a model trained on Azure transfers.
5. **Decision models (stretch).** Ask Jev \[6\] and Laya \[7\] the classifier's question through the simulator's `FunctionPolicy` adapter.

## 5. References

&#91;1\] M. Shahrad *et al.*, "[Serverless in the wild: Characterizing and optimizing the serverless workload at a large cloud provider](https://www.microsoft.com/en-us/research/uploads/prod/2020/05/serverless-ATC20.pdf)," in *Proc. USENIX Annu. Tech. Conf. (USENIX ATC)*, Jul. 2020, pp. 205-218.

&#91;2\] A. Fuerst and P. Sharma, "[FaasCache: Keeping serverless computing alive with greedy-dual caching](https://dl.acm.org/doi/10.1145/3445814.3446757)," in *Proc. 26th ACM Int. Conf. Archit. Support Program. Lang. Oper. Syst. (ASPLOS)*, Apr. 2021, pp. 386-400, doi: 10.1145/3445814.3446757.

&#91;3\] A. Joosen *et al.*, "[Serverless cold starts and where to find them](https://dl.acm.org/doi/10.1145/3689031.3696073)," in *Proc. 20th Eur. Conf. Comput. Syst. (EuroSys)*, Mar. 2025, pp. 938-953, doi: 10.1145/3689031.3696073.

&#91;4\] A. Joosen *et al.*, "[How does it function? Characterizing long-term trends in production serverless workloads](https://dl.acm.org/doi/10.1145/3620678.3624783)," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, Oct. 2023, pp. 443-458, doi: 10.1145/3620678.3624783.

&#91;5\] M. Golec, G. K. Walia, M. Kumar, F. Cuadrado, S. S. Gill, and S. Uhlig, "[Cold start latency in serverless computing: A systematic review, taxonomy, and future directions](https://dl.acm.org/doi/10.1145/3700875)," *ACM Comput. Surv.*, vol. 57, no. 3, pp. 1-36, Mar. 2025, doi: 10.1145/3700875.

&#91;6\] D. Almeida, "[Introducing System One models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)," TypeSafe AI, Sep. 15, 2026. \[Online\]. Available: <https://typesafe.ai/blog/introducing-system-one-models-and-jev>

&#91;7\] N. M, "[Laya: A System 1 decision engine](https://github.com/NandhaKishorM/laya)," Convai Innovations, Sep. 2026. \[Online\]. Available: <https://github.com/NandhaKishorM/laya>

## Gantt Chart

{% include gantt.html %}

## Contribution Table

| Name            | Midterm Contributions |
| --------------- | --------------------- |
| Arav Chadha     | Exploratory analysis notebooks for Azure and Huawei (execution time, daily load, triggers, idle gaps), Introduction and Datasets sections |
| Jigyasa Hasija  | Supervised models (logistic regression, gradient boosting classifier and idle-time regressor), classifier metrics and precision-recall analysis |
| Noella Wang     | PCA, KMeans and Gaussian mixture clustering of 24-hour profiles, cluster metrics and figure, clustering analysis |
| Jerry Chen      | Download and preprocessing scripts for both traces, trace loader, dataset column notes, Data preprocessing section |
| Harsh Gujarathi | Trace-driven keep-alive simulator, non-ML baselines (fixed windows, hybrid histogram, oracle), model-to-policy adapters, learned pre-warm policy and its validation, policy comparison, GitHub Pages site |
