---
layout: report
title: Proposal
order: 1
due: 2026-10-09
status: final      # upcoming | draft | final
video:             # YouTube Unlisted link
summary: Background, problem definition, planned methods and expected results.
math: true
---

## 1. Introduction / Background

Serverless platforms run user functions on demand. A request that finds an initialized environment gets a warm start. Otherwise the platform pays for a cold start, allocating a pod and loading code and dependencies. Providers have typically kept idle environments alive for a fixed window, trading memory for latency \[1\], \[2\].

### Literature review

Shahrad et al. found that most functions on Azure are rarely invoked, yet invocation rates span eight orders of magnitude. Their hybrid histogram policy sets per-application keep-alive windows from observed idle times \[1\]. FaasCache treats keep-alive as caching and evicts with Greedy-Dual-Size-Frequency \[2\]. Joosen et al. analyzed 85 billion Huawei Cloud requests and 11.9 million cold starts, and tied cold-start counts and durations to runtime, trigger type and pod size \[3\], following their earlier study of long-term workload trends \[4\]. A recent survey lists ML-based approaches among the main mitigations and still calls cold starts unresolved \[5\].

### Datasets

- [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md) \[1\]: 14 days of per-minute invocation counts per function, with hashed owner, app and function IDs, one of seven trigger groups, daily execution-time percentiles, and app memory percentiles (12 of 14 days).
- [Huawei Public Cloud 2025](https://github.com/sir-lab/data-release/blob/main/README_data_release_2025.md) \[3\]: 31 days across five regions, with per-minute series per function (requests, pods, cold starts, CPU, memory) plus per-event cold-start records with latency components. Runtime and trigger metadata cover one region.

## 2. Problem Definition

### Problem

When a function goes idle, the platform has to decide whether to keep its environment warm, and for how long. We frame this as two prediction tasks: (a) classify whether the function is invoked again within k minutes, and (b) regress its next idle time. Azure allocates memory per application \[1\], so we split it evenly across each app's functions, as FaasCache did \[2\].

### Motivation

A fixed window wastes memory on functions that aren't coming back soon and still misses functions with long but regular idle times \[1\]. Cold-start cost also varies by function \[3\], so some wrong evictions hurt more than others. Prior work sets windows with heuristics \[1\], \[2\]. We learn the decision per function instead, and two providers' traces let us test whether a model trained on one transfers to the other.

## 3. Methods

### Data preprocessing

1. Feature Engineering: the models need each function's recent history, so we melt Azure's 1,440 minute columns into one series per function and compute lag features and idle-time statistics over sliding windows (`pd.melt()`, `DataFrame.rolling()`).
2. Data Transformation: counts and durations are heavy-tailed, so we apply `np.log1p()` then `sklearn.preprocessing.StandardScaler`. Sine/cosine encoding keeps 23:59 close to 00:00, and `sklearn.preprocessing.OneHotEncoder` turns trigger group (and runtime, where available) into numeric columns.
3. Dimensionality Reduction: a 24-hour invocation profile has 1,440 dimensions, too many to cluster well, so we apply `sklearn.decomposition.PCA` first.
4. Sampling Data: `sklearn.model_selection.TimeSeriesSplit` keeps folds in time order to avoid leakage.
5. Imbalanced Data: `class_weight="balanced"` handles class imbalance.

### ML algorithms

- `sklearn.cluster.KMeans` and `sklearn.mixture.GaussianMixture` (unsupervised): we group functions into workload types (periodic, bursty, sparse) and add the cluster as a feature. This should help most for functions with few past invocations. KMeans assumes round clusters, so we also try a mixture model.
- `sklearn.linear_model.LogisticRegression` (supervised): whether a function is invoked again within k minutes is a binary classification task, so this is our baseline. It's easy to interpret, and its probability lets us set the cutoff from cold-start cost versus idle memory.
- `sklearn.ensemble.HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` (supervised): our main models. Ten idle minutes means something different for a timer than for an HTTP function, which a linear model can't capture but trees can. They also train quickly on millions of rows. The regressor's idle-time prediction tells us how long to keep a function warm.
- Decision models (Jev \[6\], Laya \[7\]; stretch): pretrained models that answer a typed yes/no question with a probability. We ask them our classifier's question and compare.

Non-ML baselines: a fixed 10-minute keep-alive and a re-implemented hybrid histogram policy \[1\].

## 4. (Potential) Results and Discussion

### Metrics

- Prediction: F1 and PR-AUC (`sklearn.metrics.average_precision_score()`) for the classifier, since plain accuracy would reward always predicting "evict". MAE on log idle time for the regressor.
- Clustering: silhouette score and Davies-Bouldin index.
- System, from a trace-driven simulator: cold-start rate and wasted memory-time (idle warm GB-minutes). False negatives become cold starts; false positives become wasted memory.

### Goals

Beat the fixed 10-minute policy on cold-start rate at equal or lower wasted memory-time, and get close to the hybrid histogram policy \[1\]. Sustainability: less idle memory means fewer servers and less energy. Ethics: both traces are anonymized, and we'll report results by invocation-frequency tier so gains for heavy users don't hide worse latency for small tenants.

### Expected results

We expect gradient boosting to beat logistic regression, with periodic functions the easiest to predict and rarely invoked ones the hardest. Accuracy should drop when a model moves to the other provider without retraining.

## 5. References

&#91;1\] M. Shahrad *et al.*, "[Serverless in the wild: Characterizing and optimizing the serverless workload at a large cloud provider](https://www.microsoft.com/en-us/research/uploads/prod/2020/05/serverless-ATC20.pdf)," in *Proc. USENIX Annu. Tech. Conf. (USENIX ATC)*, Jul. 2020, pp. 205-218.

&#91;2\] A. Fuerst and P. Sharma, "[FaasCache: Keeping serverless computing alive with greedy-dual caching](https://dl.acm.org/doi/10.1145/3445814.3446757)," in *Proc. 26th ACM Int. Conf. Archit. Support Program. Lang. Oper. Syst. (ASPLOS)*, Apr. 2021, pp. 386-400, doi: 10.1145/3445814.3446757.

&#91;3\] A. Joosen *et al.*, "[Serverless cold starts and where to find them](https://dl.acm.org/doi/10.1145/3689031.3696073)," in *Proc. 20th Eur. Conf. Comput. Syst. (EuroSys)*, Mar. 2025, pp. 938-953, doi: 10.1145/3689031.3696073.

&#91;4\] A. Joosen *et al.*, "[How does it function? Characterizing long-term trends in production serverless workloads](https://dl.acm.org/doi/10.1145/3620678.3624783)," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, Oct. 2023, pp. 443-458, doi: 10.1145/3620678.3624783.

&#91;5\] M. Golec, G. K. Walia, M. Kumar, F. Cuadrado, S. S. Gill, and S. Uhlig, "[Cold start latency in serverless computing: A systematic review, taxonomy, and future directions](https://dl.acm.org/doi/10.1145/3700875)," *ACM Comput. Surv.*, vol. 57, no. 3, pp. 1-36, Mar. 2025, doi: 10.1145/3700875.

&#91;6\] D. Almeida, "[Introducing System One models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)," TypeSafe AI, Sep. 15, 2026. \[Online\]. Available: <https://typesafe.ai/blog/introducing-system-one-models-and-jev>

&#91;7\] N. M, "[Laya: A System 1 decision engine](https://github.com/NandhaKishorM/laya)," Convai Innovations, Sep. 2026. \[Online\]. Available: <https://github.com/NandhaKishorM/laya>

## Gantt Chart

The plan works back from the [course schedule](https://mahdi-roozbahani.github.io/CS46417641-fall2026/docs/course-info/course-schedule-mahdi/): proposal Oct 9, midterm checkpoint Nov 13, final report Dec 8.

{% include gantt.html %}

## Contribution Table

| Name            | Proposal Contributions                                           |
| --------------- | ---------------------------------------------------------------- |
| Arav Chadha     | Introduction and literature review                               |
| Jigyasa Hasija  | Dataset description, problem definition                          |
| Noella Wang     | Methods                                                          |
| Jerry Chen      | Results and discussion, references, revision and source check    |
| Harsh Gujarathi | Gantt chart, GitHub Pages site, slides and video                 |
