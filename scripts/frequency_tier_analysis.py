"""Compare saved policy results across all frequency tiers on Azure and Huawei.

Reads results/prewarm/{azure,huawei}_{reference,variants}.csv and summary.json;
no traces or model training are needed. Writes a comparison CSV to results/prewarm/
and two figures to homepage/assets/images/final/.

Run: uv run python scripts/frequency_tier_analysis.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "results/prewarm"
OUT = ROOT / "homepage/assets/images/final"
COLD, WASTE = "cold %", "waste vs fixed 10 %"
TIERS = {
    "<= 1 per hour": "At most 1 invocation/hour",
    "1 per hour to 1 per minute": "Over 1/hour, at most 1/minute",
    "> 1 per minute": "Over 1 invocation/minute",
    "not seen in training": "No invocations during training",
}


def comparison_rows(key: str, summary: dict) -> pd.DataFrame:
    """Use the saved validation choice of model family, never the best test score.

    Show that family's fixed-10-budget pair alongside E's fixed-10-budget choices
    per tier. Retain the hybrid-budget pair as context. Matching the validation
    budget does not guarantee equal test memory costs.
    """
    ref = pd.read_csv(PRE / f"{key}_reference.csv", index_col=0)
    variants = pd.read_csv(PRE / f"{key}_variants.csv")
    variant = summary["best_variant"]
    chosen = {}
    for budget in ("fixed 10 budget", "hybrid budget"):
        rows = variants[(variants["variant"] == variant) & (variants["budget"] == budget)]
        if len(rows) != 1:
            raise ValueError(f"{key}: expected one {budget} row for {variant}, got {len(rows)}")
        chosen[budget] = rows.iloc[0]
    tiered = ref[ref.index.str.startswith("E. ")]
    if len(tiered) != 1:
        raise ValueError(f"{key}: expected one saved per-tier policy, got {len(tiered)}")

    tag = variant.split(".", 1)[0]
    policies = [
        ("Fixed 10 min", ref.loc["Fixed 10 min"], "", "none", f"{key}_reference.csv"),
        ("Fixed 60 min", ref.loc["Fixed 60 min"], "", "none", f"{key}_reference.csv"),
        (f"Global pair ({tag}, fixed 10)", chosen["fixed 10 budget"], variant, "fixed 10 budget", f"{key}_variants.csv"),
        ("Per-tier pairs (E)", tiered.iloc[0], variant, "fixed 10 budget per tier", f"{key}_reference.csv"),
        (f"Global pair ({tag}, hybrid)", chosen["hybrid budget"], variant, "hybrid budget", f"{key}_variants.csv"),
        ("Histogram + forecast", ref.loc["Hybrid histogram + forecast"], "", "none", f"{key}_reference.csv"),
    ]
    rows = []
    for policy, result, family, budget, source in policies:
        for tier in TIERS:
            pair = (summary["tier_pairs"][tier] if policy == "Per-tier pairs (E)"
                    else f"{tag} {result['pair']}" if policy.startswith("Global pair") else "")
            cold = float(result[f"cold % | {tier}"])
            rows.append({
                "dataset": key,
                "policy": policy,
                "variant": family,
                "selection budget": budget,
                "quantile pair": pair,
                "source": source,
                "tier": tier,
                COLD: cold,
                "cold reduction vs fixed 10 (pp)": float(ref.loc["Fixed 10 min", f"cold % | {tier}"]) - cold,
                "overall cold %": float(result[COLD]),
                WASTE: float(result[WASTE]),
            })
    return pd.DataFrame(rows)


def plot_tiers(table: pd.DataFrame, trace: str, test_days: str, output: Path) -> None:
    """Same percentage scale in every panel; memory labels are whole-trace costs."""
    policies = table["policy"].drop_duplicates().tolist()
    costs = table.drop_duplicates("policy").set_index("policy")[WASTE]
    labels = [f"{p} ({costs[p]:.0f}%)" for p in policies]
    colors = ["#999999", "#c5c5c5", "#228833", "#4477aa", "#66aa88", "#222222"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), layout="constrained")
    for ax, (tier, title) in zip(axes.flat, TIERS.items()):
        values = table[table["tier"] == tier].set_index("policy").loc[policies, COLD].to_numpy()
        bars = ax.barh(np.arange(len(policies)), values, color=colors, height=0.65)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=9)
            else:
                ax.text(1, bar.get_y() + bar.get_height() / 2, "N/A", va="center", fontsize=9)
        ax.set_yticks(range(len(policies)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Cold starts (% of runs after a gap)")
        ax.set_title(title, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{trace}: test days {test_days}; fixed-10 validation-budget comparison + hybrid context\n"
                 "Policy labels show overall idle memory cost (% of fixed 10 min); lower cold % is better",
                 fontsize=12)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    summary = json.loads((PRE / "summary.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    tables = []
    for key, days in (("azure", "9-13"), ("huawei", "21-30")):
        table = comparison_rows(key, summary[key])
        plot_tiers(table, summary[key]["trace"], days, OUT / f"tiers_{key}_comparison.png")
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(PRE / "tier_comparison.csv", index=False)
    print(f"Wrote {PRE / 'tier_comparison.csv'} and {OUT}/tiers_{{azure,huawei}}_comparison.png")


if __name__ == "__main__":
    main()
