#### Results by invocation-frequency tier

The proposal calls for reporting results by frequency tier so an aggregate gain does not hide worse outcomes for less frequent users. We group functions using their **training-period invocation counts divided by training minutes**: at most once an hour, over once an hour up to once a minute, and over once a minute. A fourth group contains functions with no training-period invocations. This group measures performance without observed training activity; it does not establish when those functions were deployed.

The tables and figures below are rebuilt from the saved experiment outputs with `uv run python scripts/frequency_tier_analysis.py`. No models are retrained or selected on test scores. The global policy uses the model family recorded in `results/prewarm/summary.json` (C for Azure, D for Huawei). C uses history features with training weighted equally per function; D adds histogram statistics to those inputs. Both predict a pre-warm interval for each decision.

The primary comparison uses the proposal's **fixed-10-minute validation memory target** for both learned policies: the global policy chooses one quantile pair using total validation waste, while variant E chooses separate pairs using each tier's own fixed-10-minute waste. The reference budget is now aligned, but the aggregate and per-tier constraints differ, and actual test memory costs can exceed the validation target. We therefore report those costs explicitly rather than treating this as a comparison at equal test memory. The previously compared global pair chosen under the hybrid-histogram validation budget is retained as context and labeled separately.

**Reading the results.** Every cold-start column is a percentage of runs following an idle gap, pooled over eligible decisions in that group. These are not averages with equal weight per function, and the overall rate cannot be recovered by averaging the four tier percentages. Waste is the whole-trace idle memory-time as a percentage of fixed 10 minutes, not memory usage within the individual tier. The saved aggregate tables do not contain tier sample sizes or uncertainty intervals.

**Azure, test days 9–13 (10% sample).** The fixed-10-budget global pair is C q0.25–0.9; the hybrid-budget global pair is C q0.25–0.95. Tier membership uses days 0–8.

| Policy | ≤ 1/hour | > 1/hour to ≤ 1/min | > 1/min | Unseen in training | Overall cold % | Waste % |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed 10 min | 65.87 | 9.93 | 5.79 | 8.20 | 11.46 | 100.00 |
| Fixed 60 min | 22.10 | 0.74 | 0.70 | 1.99 | 1.57 | 154.28 |
| Global pair (C, fixed 10) | 20.21 | 5.03 | 6.91 | 7.26 | 5.89 | 93.02 |
| Per-tier pairs (E) | 32.87 | 0.72 | 22.33 | 15.49 | 5.00 | 106.96 |
| Global pair (C, hybrid) | 19.36 | 4.46 | 5.10 | 6.60 | 5.15 | 100.04 |
| Histogram + forecast | 9.44 | 0.79 | 0.82 | 1.68 | 1.14 | 104.98 |

{% include figure.html src="final/tiers_azure_comparison.png" alt="Four Azure frequency-tier panels comparing fixed windows, global pair C at fixed-10 and hybrid validation budgets, per-tier pairs E and histogram plus forecast. Relative to the fixed-10-budget global pair, E lowers cold starts in the middle-frequency group but raises them for rare, busy and unseen functions, while using 107% versus 93% overall memory." caption="Azure cold starts by training-period invocation frequency, including functions unseen in training. Fixed 10 and hybrid identify the global policy's validation budget. Each panel uses the same 0–100% tick scale; values in policy labels are actual test idle memory costs relative to fixed 10 minutes." %}

**Huawei Region 2, test days 21–30.** The fixed-10-budget global pair is D q0.25–0.99; the hybrid-budget global pair is D q0.1–0.9. Tier membership uses days 0–20.

| Policy | ≤ 1/hour | > 1/hour to ≤ 1/min | > 1/min | Unseen in training | Overall cold % | Waste % |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed 10 min | 92.35 | 26.16 | 8.77 | 28.06 | 27.66 | 100.00 |
| Fixed 60 min | 61.29 | 0.70 | 1.24 | 23.23 | 4.04 | 199.32 |
| Global pair (D, fixed 10) | 17.25 | 4.09 | 6.71 | 22.00 | 5.19 | 157.62 |
| Per-tier pairs (E) | 25.97 | 0.63 | 26.66 | 31.34 | 5.02 | 156.56 |
| Global pair (D, hybrid) | 15.97 | 1.88 | 4.47 | 18.96 | 3.02 | 159.74 |
| Histogram + forecast | 15.08 | 0.82 | 1.05 | 13.15 | 1.67 | 150.88 |

{% include figure.html src="final/tiers_huawei_comparison.png" alt="Four Huawei frequency-tier panels comparing both validation-budget choices for global pair D with per-tier pairs E and the baselines. Relative to the fixed-10-budget global pair, E improves the middle-frequency group but worsens the other three, at 157% versus 158% overall memory." caption="Huawei Region 2 cold starts by training-period invocation frequency. The scale, policy colors, validation-budget labels and definition of test memory costs match the Azure figure; the global learned policy is variant D." %}

**Aggregate improvement can hide regressions in several groups.** Comparing the learned policies with the fixed-10-minute validation target on Azure, E lowers overall cold starts from 5.89% to 5.00%, while waste rises from 93.02% to 106.96%. Its middle-frequency cold rate falls from 5.03% to 0.72%, but rare-function cold starts rise by 12.66 percentage points, busy-function cold starts by 15.41 points, and unseen-function cold starts by 8.23 points. On Huawei, E also lowers the overall rate slightly (5.19% to 5.02%) at slightly lower waste (157.62% to 156.56%), yet raises the rare, busy and unseen cold rates by 8.73, 19.95 and 9.33 percentage points. Its advantage is concentrated in the middle-frequency group. The hybrid-budget global row has a different outcome on Huawei (3.02% cold), showing why the validation budget must be identified when discussing which policy performs better.

**Checking the proposal's performance goal on the test days.** Azure's fixed-10-budget global policy meets the goal overall: 5.89% cold starts versus the baseline's 11.46%, at 93.02% of its waste. E reduces cold starts further but exceeds that memory target (106.96%). Even the global policy's overall success does not benefit every group: busy Azure functions have 6.91% cold starts versus fixed 10 minutes' 5.79%. On Huawei, both learned policies with the fixed-10-minute validation target reduce overall cold starts relative to fixed 10 minutes, but neither meets the test memory goal. Budget selection on validation days does not guarantee the same relative memory cost on later days.

**The histogram remains a strong reference for rare and unseen functions.** Histogram plus forecast has lower cold rates than the global and per-tier learned policies for those groups on both traces, at the overall memory costs shown in the tables. These comparisons fulfill the proposal's tier-reporting goal using existing results. The saved summaries do not establish why particular groups regress or whether any difference is statistically significant; they support descriptive comparisons of cold-start rates and memory costs.
