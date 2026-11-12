# Runs the keep-alive simulator with the non-ML baselines on one processed trace, prints the results and writes them
# to results/: a table (CSV) and a trade-off figure (PNG). Models are plugged in from Python; see docs/simulator.md.
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from keepalive.data import load_trace  # noqa: E402
from keepalive.policies import FixedKeepAlive, HybridHistogram, NeverWarm, Oracle  # noqa: E402
from keepalive.simulator import Simulator, plot_tradeoff  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRACES = {"azure": ("azure2019", "Azure 2019", 14), "huawei": ("huawei2025/{region}", "Huawei 2025 {region}", 31)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=TRACES, default="azure")
    p.add_argument("--huawei-region", default="R2")
    p.add_argument("--sample-frac", type=float, default=0.1, help="share of functions to keep (1 = all)")
    p.add_argument("--train-frac", type=float, default=0.7, help="share of days used for training and history only")
    args = p.parse_args()

    sub, name, n_days = TRACES[args.dataset]
    sub, name = sub.format(region=args.huawei_region), name.format(region=args.huawei_region)
    t0 = time.time()
    trace = load_trace(ROOT / "data/processed" / sub, name, n_days, args.sample_frac)
    sim = Simulator(trace, train_frac=args.train_frac)
    print(f"{name}: {len(trace.funcs):,} functions, {len(sim.decisions):,} decisions, "
          f"{len(sim.test_rows):,} scored from day {sim.test_start // 1440} ({time.time() - t0:.0f}s)")

    policies = [NeverWarm(), *(FixedKeepAlive(m) for m in (1, 5, 10, 20, 60, 120, 240)), HybridHistogram(),
                HybridHistogram(prewarm=False), HybridHistogram(forecast=True), Oracle(), Oracle(prewarm=True)]
    results = sim.run(policies, groups=sim.frequency_tier())
    fixed = sim.sweep(FixedKeepAlive, [1, 2, 5, 10, 20, 30, 60, 120, 240])
    print(f"({time.time() - t0:.0f}s)\n")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print(results.table)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"simulation_{args.dataset}" + (f"_{args.huawei_region}" if args.dataset == "huawei" else "")
    results.table.to_csv(out / f"{stem}.csv")
    points = results.table[~results.table.index.str.startswith(("Fixed", "Never"))]  # the fixed windows are the curve
    ax = plot_tradeoff(points, {"Fixed keep-alive (1-240 min)": fixed})
    ax.set_title(f"{name}, {args.sample_frac:g} of functions, test days {sim.test_start // 1440}-{n_days - 1}")
    plt.tight_layout()
    plt.savefig(out / f"{stem}.png", dpi=150)
    print(f"\nWrote {out / stem}.csv and .png")


if __name__ == "__main__":
    main()
