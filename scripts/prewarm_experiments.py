# Next steps 1, 3 and 4 of the midterm report: can the learned pre-warm policy close the gap to the hybrid histogram?
#
# For each trace, quantile models of the next gap give pre-warm windows (reload at the low quantile, keep until the
# high one). Variants: the midterm's features; plus the hybrid histogram's own percentiles as features; training
# weighted per function; both; and the best of those with a quantile pair chosen per frequency tier. Every choice is
# made on the last two training days (Simulator.validation) and each variant is scored once on the test days, at two
# memory budgets: no more than the fixed 10-minute policy, and no more than the hybrid histogram + forecast.
#
#   uv run python scripts/prewarm_experiments.py            # Azure 10% and Huawei R2, about 30 minutes
#   uv run python scripts/prewarm_experiments.py --dataset huawei
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from keepalive.coldstarts import cold_cost_seconds, load_cold_starts  # noqa: E402
from keepalive.data import load_trace  # noqa: E402
from keepalive.features import FEATURES, HIST_FEATURES  # noqa: E402
from keepalive.policies import ByGroup, FixedKeepAlive, HybridHistogram, QuantilePolicy  # noqa: E402
from keepalive.simulator import Results, Simulator, best_within  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACES = {"azure": ("azure2019", "Azure 2019", 14, 0.1), "huawei": ("huawei2025/R2", "Huawei 2025 R2", 31, 1.0)}
LOWS, HIGHS = (0.05, 0.1, 0.25, 0.5), (0.9, 0.95, 0.99)
PAIRS = [(lo, hi) for lo in LOWS for hi in HIGHS]
MAX_TRAIN = 500_000
VARIANTS = {  # name: (features, training weight)
    "A. midterm features": (FEATURES, None),
    "B. + histogram features": (FEATURES + HIST_FEATURES, None),
    "C. midterm features, weighted per function": (FEATURES, "function"),
    "D. + histogram features, weighted per function": (FEATURES + HIST_FEATURES, "function"),
}
WASTE, COLD = "waste vs fixed 10 %", "cold %"


def quantile_models(seed: int) -> dict:
    return {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, learning_rate=0.05, max_iter=200,
                                             min_samples_leaf=500, random_state=seed) for q in LOWS + HIGHS}


def pair_policies(models: dict, features, weight, prefix: str) -> list[QuantilePolicy]:
    return [QuantilePolicy(models[lo], models[hi], features=features, weight=weight, max_train_rows=MAX_TRAIN,
                           name=f"{prefix} q{lo:g}-{hi:g}") for lo, hi in PAIRS]


def pair_of(name: str) -> tuple[float, float]:
    lo, hi = name.rsplit(" q", 1)[1].split("-")
    return float(lo), float(hi)


def per_tier_choice(res: Results, ref: Results, tiers: np.ndarray) -> dict[str, str]:
    """Per tier, the pair with the fewest cold starts among those wasting no more than fixed 10 minutes in that tier."""
    ref_out = next(iter(ref.outcomes.values()))
    ref_waste = pd.Series(ref_out["waste_gb_min"].to_numpy()).groupby(tiers[ref_out["func"].to_numpy()]).sum()
    rows = []
    for name, out in res.outcomes.items():
        g = tiers[out["func"].to_numpy()]
        known = out["has_next"].to_numpy()
        cold = pd.Series(out["cold"].to_numpy()[known]).groupby(g[known]).mean()
        waste = pd.Series(out["waste_gb_min"].to_numpy()).groupby(g).sum()
        for t in waste.index:
            rows.append({"policy": name, "tier": t, COLD: cold.get(t, 0.0), "waste": waste[t]})
    df = pd.DataFrame(rows)
    choice = {}
    for t, d in df.groupby("tier"):
        ok = d[d["waste"] <= ref_waste.get(t, np.inf)]
        pick = ok.sort_values(COLD) if len(ok) else d.sort_values("waste")
        choice[str(t)] = str(pick["policy"].iloc[0])
    return choice


def run_trace(key: str, seed: int, out: Path, log) -> dict:
    sub, name, n_days, frac = TRACES[key]
    trace_dir = ROOT / "data/processed" / sub
    trace = load_trace(trace_dir, name, n_days, frac)
    cost = None
    if (trace_dir / "cold_starts.parquet").exists():
        cost = cold_cost_seconds(load_cold_starts(trace_dir, trace), len(trace.funcs))
    sim = Simulator(trace, cold_cost_s=cost)
    val = sim.validation(days=2)
    log(f"{name}: {len(sim.train_rows):,} train / {len(sim.test_rows):,} test decisions; validation scores days "
        f"{val.test_start // 1440}-{sim.test_start // 1440 - 1}")
    baselines = [FixedKeepAlive(10), FixedKeepAlive(60), HybridHistogram(), HybridHistogram(forecast=True)]
    val_base = val.run(baselines).table
    hybrid_budget = float(val_base[WASTE].astype(float)["Hybrid histogram + forecast"])
    budgets = {"fixed 10 budget": 100.0, "hybrid budget": hybrid_budget}
    log(f"validation: hybrid + forecast wastes {hybrid_budget:.1f}% of fixed 10")

    rows, val_tables, val_results, test_sweeps, best = [], {}, {}, {}, None
    for vname, (features, weight) in VARIANTS.items():
        tag = vname.split(".")[0]
        val_results[vname] = val.run(pair_policies(quantile_models(seed), features, weight, tag))
        vt = val_tables[vname] = val_results[vname].table
        test_models = quantile_models(seed)
        sweep = sim.run(pair_policies(test_models, features, weight, tag), groups=sim.frequency_tier())
        test_sweeps[vname] = sweep.table
        for bname, budget in budgets.items():
            pick = best_within(vt, budget)
            r = sweep.table.loc[pick]
            rows.append({"variant": vname, "budget": bname, "pair": pick.split(" ", 1)[1],
                         "validation cold %": vt.loc[pick, COLD], "validation waste %": vt.loc[pick, WASTE],
                         **r.to_dict()})
        log(f"{vname}: " + "; ".join(f"{r['budget']} {r['pair']} -> {r[COLD]:.2f}% @ {r[WASTE]:.1f}%" for r in rows[-2:]))
        # The best variant at the fixed-10 budget, judged on validation only
        score = vt.loc[best_within(vt, 100.0), COLD]
        if best is None or score < best[0]:
            best = (score, vname, test_models, features, weight)

    # E: the best variant, with the pair chosen per frequency tier on validation
    assert best is not None
    _, bname, models, features, weight = best
    tag = bname.split(".")[0]  # policy names carry the variant's letter, e.g. "D q0.1-0.9"
    choice = per_tier_choice(val_results[bname], val.run([FixedKeepAlive(10)]), val.frequency_tier().to_numpy())
    test_by_name = {p.name: p for p in pair_policies(models, features, weight, tag)}  # models already fitted
    tiered = ByGroup({t: test_by_name[p] for t, p in choice.items()}, sim.frequency_tier(),
                     default=test_by_name[best_within(val_tables[bname], 100.0)], name=f"E. {bname[3:]}, pair per tier")
    ref = sim.run(baselines + [tiered], groups=sim.frequency_tier()).table
    log(f"E. pair per tier (validation): {choice} -> {ref.loc[tiered.name, COLD]:.2f}% @ {ref.loc[tiered.name, WASTE]:.1f}%")

    table = pd.DataFrame(rows)
    table.to_csv(out / f"{key}_variants.csv", index=False)
    ref.to_csv(out / f"{key}_reference.csv")
    pd.concat(val_tables, names=["variant"]).to_csv(out / f"{key}_validation.csv")
    pd.concat(test_sweeps, names=["variant"]).to_csv(out / f"{key}_test_sweeps.csv")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fixed = sim.sweep(FixedKeepAlive, [1, 2, 5, 10, 20, 30, 60, 120, 240])
    ax.plot(fixed[WASTE], fixed[COLD], marker="o", ms=4, color="grey", label="Fixed keep-alive, 1 to 240 min")
    for vname, sweep in test_sweeps.items():
        ax.scatter(sweep[WASTE], sweep[COLD], s=14, alpha=0.6, label=f"{vname} (12 pairs)")
    for pname, mk in [("Hybrid histogram", "D"), ("Hybrid histogram + forecast", "P"), (tiered.name, "*")]:
        ax.scatter(ref.loc[pname, WASTE], ref.loc[pname, COLD], marker=mk, s=90, edgecolor="black", zorder=4, label=pname)
    ax.set_yscale("log")
    ax.set_xlim(right=min(220, ax.get_xlim()[1]))
    ax.set_xlabel("wasted memory, % of the fixed 10-minute policy")
    ax.set_ylabel("cold starts, % of runs after an idle gap (log)")
    ax.set_title(f"{name}, test days {sim.test_start // 1440}-{n_days - 1}: lower left is better")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / f"{key}_tradeoff.png", dpi=150)
    plt.close()
    return {"trace": name, "hybrid_budget_validation": hybrid_budget, "best_variant": bname, "tier_pairs": choice}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=[*TRACES, "both"], default="both")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = ROOT / "results/prewarm"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731
    keys = list(TRACES) if args.dataset == "both" else [args.dataset]
    path = out / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}  # keep the other trace's entry
    for k in keys:
        summary[k] = run_trace(k, args.seed, out, log)
        path.write_text(json.dumps(summary, indent=2, default=str))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
