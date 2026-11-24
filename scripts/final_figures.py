# Figures for the final report that compare every approach. Reads only saved tables (results/midterm/ and
# results/prewarm/), so it retrains nothing and runs in seconds. Writes homepage/assets/images/final/.
#   uv run python scripts/final_figures.py
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MID, PRE = ROOT / "results/midterm", ROOT / "results/prewarm"
OUT = ROOT / "homepage/assets/images/final"
X, Y = "waste vs fixed 10 %", "cold %"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = pd.read_csv(MID / "sweep_fixed.csv")
    lr = pd.read_csv(MID / "sweep_lr60.csv")
    gb = pd.read_csv(MID / "sweep_gb60.csv")
    mid = pd.read_csv(MID / "policies.csv", index_col=0)
    sweeps = pd.read_csv(PRE / "azure_test_sweeps.csv")
    variants = pd.read_csv(PRE / "azure_variants.csv")
    ref = pd.read_csv(PRE / "azure_reference.csv", index_col=0)

    # Figure: every approach on the Azure test days. Grey = no learning, colour = one model family each.
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(fixed[X], fixed[Y], marker="o", ms=4, color="grey", label="Fixed keep-alive, 1 to 240 min (no learning)")
    for _, r in fixed.iterrows():
        if r["value"] in (10, 60, 240):
            ax.annotate(f"{r['value']:g} min", (r[X], r[Y]), textcoords="offset points", xytext=(5, 4), fontsize=8,
                        color="grey")
    ax.plot(lr[X], lr[Y], marker="s", ms=4, color="C0", label="Logistic regression classifier (threshold sweep)")
    ax.plot(gb[X], gb[Y], marker="^", ms=5, color="C1", label="Gradient boosting classifier (threshold sweep)")
    reg = mid.loc["GB idle-time regressor, margin 50%"]
    ax.scatter(reg[X], reg[Y], marker="v", s=60, color="C4", zorder=3, label="Gradient boosting idle-time regressor")
    c = sweeps[sweeps["variant"] == "C. midterm features, weighted per function"]
    ax.scatter(c[X], c[Y], s=16, color="C2", alpha=0.45, label="Learned pre-warm, weighted (12 quantile pairs)")
    pick = variants[(variants["variant"] == "C. midterm features, weighted per function")
                    & (variants["budget"] == "hybrid budget")].iloc[0]
    ax.scatter(pick[X], pick[Y], marker="*", s=220, color="C2", edgecolor="black", zorder=4,
               label=f"Learned pre-warm, pair chosen on validation ({pick['pair']})")
    for name, mk, col in [("Hybrid histogram", "D", "dimgrey"), ("Hybrid histogram + forecast", "P", "black")]:
        ax.scatter(ref.loc[name, X], ref.loc[name, Y], marker=mk, s=80, color=col, zorder=4, label=f"{name} (no learning)")
    ax.axvline(100, color="grey", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlim(20, 205)
    ax.set_xlabel("wasted memory, % of the fixed 10-minute policy")
    ax.set_ylabel("cold starts, % of runs after an idle gap (log)")
    ax.set_title("Azure 2019, 10% of functions, test days 9-13: lower left is better")
    ax.legend(fontsize=7.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(OUT / "comparison_azure.png", dpi=150)
    plt.close()

    # Per-tier cold %: does each policy serve rarely invoked functions?
    tiers = ["<= 1 per hour", "1 per hour to 1 per minute", "> 1 per minute"]
    rows = {
        "Fixed 10 min": ref.loc["Fixed 10 min"],
        "Gradient boosting classifier, keep 60 if p≥0.5": mid.loc["Gradient boosting, keep 60 if p>=0.5"],
        f"Learned pre-warm, weighted ({pick['pair']})": pick,
        "Hybrid histogram + forecast": ref.loc["Hybrid histogram + forecast"],
    }
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.2
    for i, (name, r) in enumerate(rows.items()):
        vals = [float(r[f"cold % | {t}"]) for t in tiers]
        xs = [j + (i - 1.5) * width for j in range(len(tiers))]
        bars = ax.bar(xs, vals, width, label=name, color=["grey", "C1", "C2", "black"][i])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels(["invoked at most once an hour", "once an hour to once a minute", "more than once a minute"])
    ax.set_ylabel("cold starts, % of runs after a gap")
    ax.set_title("Azure test days: cold starts by how often a function is invoked")
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(OUT / "tiers_azure.png", dpi=150)
    plt.close()

    # The per-trace pre-warm figures written by prewarm_experiments.py
    for key in ("azure", "huawei"):
        shutil.copy(PRE / f"{key}_tradeoff.png", OUT / f"prewarm_{key}.png")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
