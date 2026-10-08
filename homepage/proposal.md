---
layout: report
title: Proposal
order: 1
due: 2026-10-09
status: draft      # upcoming | draft | final
video:             # YouTube Unlisted link
summary: Background, problem definition, planned methods and expected results.
math: true
---

## 1. Introduction / Background

Serverless (FaaS) platforms run user functions on demand inside sandboxed execution environments. A request that finds an initialized environment gets a warm start; otherwise the platform pays a cold start to allocate a pod and load code and dependencies. Providers keep idle environments alive for a fixed window, trading memory for latency.

**Literature review.** Shahrad et al. characterized Azure Functions and found that most functions are invoked rarely while invocation rates span eight orders of magnitude, so one fixed window fits few workloads. Their hybrid histogram policy sets per-application pre-warm and keep-alive windows from observed idle times, with ARIMA for out-of-range cases \[1\]. FaasCache recasts keep-alive as cache eviction using Greedy-Dual-Size-Frequency \[2\]. Joosen et al. analyzed 85 billion requests and 11.9 million cold starts on Huawei Cloud, relating cold-start counts and durations to runtime, trigger type and pod size \[3\], building on an earlier characterization of long-term trends in those workloads \[4\]. A recent survey lists ML-based prediction among the main mitigation families and calls cold starts an unresolved problem \[5\].

**Datasets.**

- [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) \[1\]: 14 days of per-minute invocation counts per function, with hashed owner, app and function IDs, one of seven trigger groups, daily execution-time percentiles and app memory percentiles.
- [Huawei Public Cloud 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) \[3\]: 31 days across five regions. Per-minute, per-function series (requests, pods, cold starts, CPU, memory), per-event cold-start records with latency components, and runtime and trigger metadata for one region.

## 2. Problem Definition

**Problem.** When a function goes idle, the platform must decide whether to keep its environment warm and for how long. We cast this as (a) classifying whether a function will be invoked again within the next k minutes and (b) regressing its next idle time, using recent invocation history and function metadata.

**Motivation.** Fixed windows waste memory on functions that will not return soon and still miss functions with long but regular idle times \[1\]. Cold-start cost varies with runtime, trigger and pod size \[3\], so a mistaken eviction hurts some functions more than others. Per-function predictions could cut both costs, and public traces from two providers let us test whether a model trained on one transfers to the other.

## 3. Methods

**Data preprocessing**

1. Reshape and window: melt Azure's 1,440-column daily files into long per-function series, then build lag features and idle-time statistics over sliding windows (pandas `melt`, `rolling`).
2. Transform and scale: `log1p` on heavy-tailed counts and durations, `StandardScaler`, and sine/cosine encoding of minute-of-day and day-of-week.
3. Encode: `OneHotEncoder` for trigger group and runtime.
4. Reduce: `PCA` on each function's normalized 24-hour invocation profile before clustering.
5. Split and balance: chronological folds with `TimeSeriesSplit` to prevent leakage, and `class_weight="balanced"` for the rare positive class.

**ML algorithms**

- Unsupervised, `KMeans` and `GaussianMixture`: cluster PCA-reduced profiles into workload archetypes (periodic, bursty, sparse). Timer triggers produce regular patterns \[1\], so clusters should be separable; the cluster ID becomes a supervised feature.
- Supervised, `LogisticRegression`: an interpretable baseline for the warm-within-k classifier.
- Supervised, `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`: capture nonlinear interactions between recency, periodicity and metadata, and train quickly on millions of tabular rows.
- Supervised (stretch), LSTM in PyTorch: tests whether learned sequence features beat hand-built ones.

Non-ML baselines: a fixed 10-minute keep-alive and a re-implementation of the hybrid histogram policy \[1\].

## 4. (Potential) Results and Discussion

**Metrics**

- Prediction: F1 and PR-AUC (`average_precision_score`) for the classifier; MAE on log idle time for the regressor.
- Clustering: silhouette score and Davies-Bouldin index.
- System, by trace-driven simulation: cold-start rate (percent of invocations) and wasted memory-time (idle warm GB-minutes).

**Goals.** Beat the fixed 10-minute policy on cold-start rate at equal or lower wasted memory-time, and approach the hybrid histogram policy \[1\]. Sustainability: idle warm environments hold memory that does no work, so less waste means fewer servers and less energy for the same load. Ethics: both traces are anonymized, and we will report results by invocation-frequency tier so gains for heavy users do not hide worse latency for small, rarely invoked tenants.

**Expected results.** We expect gradient boosting to outperform logistic regression, clusters to separate timer-driven from HTTP-driven functions, rarely invoked functions to remain the hardest, and cross-provider transfer to degrade without retraining.

## 5. References

&#91;1\] M. Shahrad *et al.*, "[Serverless in the wild: Characterizing and optimizing the serverless workload at a large cloud provider](https://www.microsoft.com/en-us/research/uploads/prod/2020/05/serverless-ATC20.pdf)," in *Proc. USENIX Annu. Tech. Conf. (USENIX ATC)*, Jul. 2020, pp. 205–218.

&#91;2\] A. Fuerst and P. Sharma, "FaasCache: Keeping serverless computing alive with greedy-dual caching," in *Proc. 26th ACM Int. Conf. Archit. Support Program. Lang. Oper. Syst. (ASPLOS)*, Apr. 2021, pp. 386–400.

&#91;3\] A. Joosen *et al.*, "[Serverless cold starts and where to find them](https://dl.acm.org/doi/10.1145/3689031.3696073)," in *Proc. 20th Eur. Conf. Comput. Syst. (EuroSys)*, 2025, doi: 10.1145/3689031.3696073.

&#91;4\] A. Joosen *et al.*, "[How does it function? Characterizing long-term trends in production serverless workloads](https://dl.acm.org/doi/10.1145/3620678.3624783)," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, 2023, doi: 10.1145/3620678.3624783.

&#91;5\] M. Golec, G. K. Walia, M. Kumar, F. Cuadrado, S. S. Gill, and S. Uhlig, "[Cold start latency in serverless computing: A systematic review, taxonomy, and future directions](https://arxiv.org/abs/2310.08437)," *ACM Comput. Surv.*, vol. 57, no. 3, 2024.

## Gantt Chart

The plan works back from the [course schedule](https://mahdi-roozbahani.github.io/CS46417641-fall2026/docs/course-info/course-schedule-mahdi/): proposal Oct 9, midterm checkpoint Nov 13, final report Dec 8.

{% comment %} TODO: owners in _data/gantt.yml are still "Member N" placeholders. {% endcomment %}
{% include gantt.html %}

## Contribution Table

{% comment %} TODO: suggested split from the draft, not a record. Replace with real names and what each person did. {% endcomment %}

| Name     | Proposal Contributions                           |
| -------- | ------------------------------------------------ |
| Member 1 | Introduction and literature review               |
| Member 2 | Dataset description, problem definition          |
| Member 3 | Methods                                          |
| Member 4 | Results and discussion, references               |
| Member 5 | Gantt chart, GitHub Pages site, slides and video |
