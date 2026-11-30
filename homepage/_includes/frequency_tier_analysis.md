#### Results by invocation-frequency tier

The proposal calls for reporting results by frequency tier so an aggregate gain does not hide worse outcomes for less frequent users. We group functions using their **training-period invocation counts divided by training minutes**: at most once an hour, over once an hour up to once a minute, and over once a minute. A fourth group contains functions with no training-period invocations. This group measures performance without observed training activity; it does not establish when those functions were deployed.

The tables and figures below are rebuilt from the saved experiment outputs with `uv run python scripts/frequency_tier_analysis.py`. No models are retrained or selected on test scores. The global policy uses the model family recorded in `results/prewarm/summary.json` (C for Azure, D for Huawei), with its single quantile pair chosen under the hybrid-histogram memory budget on validation days. C uses history features with training weighted equally per function; D adds histogram statistics to those inputs. Both predict a pre-warm interval for each decision. Variant E uses the same family with separate pairs chosen per tier under the fixed-10-minute validation budget. Since these selection rules differ, this is a comparison of the existing policies, not a controlled comparison at equal memory.

**Reading the results.** Every cold-start column is a percentage of runs following an idle gap, pooled over eligible decisions in that group. These are not averages with equal weight per function, and the overall rate cannot be recovered by averaging the four tier percentages. Waste is the whole-trace idle memory-time as a percentage of fixed 10 minutes, not memory usage within the individual tier. The saved aggregate tables do not contain tier sample sizes or uncertainty intervals.

**Azure, test days 9–13 (10% sample).** The global pair is C q0.25–0.95. Tier membership uses days 0–8.

| Policy | ≤ 1/hour | > 1/hour to ≤ 1/min | > 1/min | Unseen in training | Overall cold % | Waste % |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed 10 min | 65.87 | 9.93 | 5.79 | 8.20 | 11.46 | 100.00 |
| Fixed 60 min | 22.10 | 0.74 | 0.70 | 1.99 | 1.57 | 154.28 |
| Global pair (C) | 19.36 | 4.46 | 5.10 | 6.60 | 5.15 | 100.04 |
| Per-tier pairs (E) | 32.87 | 0.72 | 22.33 | 15.49 | 5.00 | 106.96 |
| Histogram + forecast | 9.44 | 0.79 | 0.82 | 1.68 | 1.14 | 104.98 |

{% include figure.html src="final/tiers_azure_comparison.png" alt="Four Azure frequency-tier panels comparing fixed 10 and 60 minutes, global pair C, per-tier pairs E and histogram plus forecast. E lowers cold starts in the middle-frequency group, but raises them for rare, busy and unseen functions compared with C. Policy labels include overall memory costs." caption="Azure cold starts by training-period invocation frequency, including functions unseen in training. Each panel uses the same 0–100% tick scale; values in policy labels are overall idle memory costs relative to fixed 10 minutes." %}

**Huawei Region 2, test days 21–30.** The global pair is D q0.1–0.9. Tier membership uses days 0–20.

| Policy | ≤ 1/hour | > 1/hour to ≤ 1/min | > 1/min | Unseen in training | Overall cold % | Waste % |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed 10 min | 92.35 | 26.16 | 8.77 | 28.06 | 27.66 | 100.00 |
| Fixed 60 min | 61.29 | 0.70 | 1.24 | 23.23 | 4.04 | 199.32 |
| Global pair (D) | 15.97 | 1.88 | 4.47 | 18.96 | 3.02 | 159.74 |
| Per-tier pairs (E) | 25.97 | 0.63 | 26.66 | 31.34 | 5.02 | 156.56 |
| Histogram + forecast | 15.08 | 0.82 | 1.05 | 13.15 | 1.67 | 150.88 |

{% include figure.html src="final/tiers_huawei_comparison.png" alt="Four Huawei frequency-tier panels comparing the same policies, using global pair D. E lowers cold starts for the middle-frequency group to 0.63%, but raises them to 25.97% for rare, 26.66% for busy and 31.34% for unseen functions. Policy labels include overall memory costs." caption="Huawei Region 2 cold starts by training-period invocation frequency. The scale, policy colors and definition of memory costs match the Azure figure; the global learned policy is variant D." %}

**Aggregate improvement can hide regressions in several groups.** On Azure, E lowers overall cold starts from 5.15% to 5.00% compared with the global pair, while waste rises from 100.04% to 106.96%. Its middle-frequency cold rate falls from 4.46% to 0.72%, but rare-function cold starts rise by 13.51 percentage points, busy-function cold starts by 17.23 points, and unseen-function cold starts by 8.89 points. On Huawei, the same pattern appears across tiers, but the overall rate also worsens, from 3.02% to 5.02%, while waste falls slightly from 159.74% to 156.56%. Per-tier selection therefore does not consistently improve service across workloads in these saved experiments.

**The histogram remains a strong reference for rare and unseen functions.** Histogram plus forecast has lower cold rates than both learned policies for those groups on both traces. The global learned policy also improves every tier over fixed 10 minutes, although Huawei uses substantially more idle memory. These comparisons show why tier rates and memory costs should accompany aggregate cold rates; they do not establish that a policy meets the same memory budget within every group.

**Follow-up experiment.** Evaluate per-tier pair selection across several chronological validation periods, and fall back to a global pair when tier evidence is sparse or inconsistent. The saved summaries alone cannot determine whether a regression comes from limited tier samples, changes over time, or another cause; assessing that requires decision-level outputs and a fresh validation experiment before scoring on untouched test days.
