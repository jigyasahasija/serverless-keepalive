# Step 3 of the decision-model test (local): compare each D3 size with gradient boosting on the same 3,000 decisions.
#
#   1. Prediction: weighted PR-AUC and ROC-AUC of "gap longer than 10 minutes".
#   2. Cascade (go/no-go): within each band of gradient boosting's confidence, which model orders the gaps better,
#      and the PR-AUC of letting D3 decide inside gradient boosting's unsure band.
#   3. Pre-warm from D3's distribution over the next gap (the "next_gap" choice question), against the per-function
#      weighted quantile models, scored with the simulator's window rule on the same decisions.
#
#   uv run python scripts/decision_models/analyze.py      # reads data/decision_models/azure_d3*.jsonl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from keepalive.simulator import Windows, simulate

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data/decision_models"
OUT = ROOT / "results/decision_models"
BUCKETS = {"1 minute": (1, 1), "2 to 5 minutes": (2, 5), "6 to 10 minutes": (6, 10), "11 to 30 minutes": (11, 30),
           "31 to 60 minutes": (31, 60), "1 to 4 hours": (61, 240), "more than 4 hours": (241, np.inf)}
BANDS = [(0, .02), (.02, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)]
PAIRS = [(0.5, 0.99), (0.25, 0.95), (0.05, 0.99)]
MARGIN, CAP = 0.10, 240


def metrics(y, p, w, m=None):
    m = np.ones(len(y), bool) if m is None else m
    if m.sum() < 10 or y[m].min() == y[m].max():
        return np.nan, np.nan
    return average_precision_score(y[m], p[m], sample_weight=w[m]), roc_auc_score(y[m], p[m], sample_weight=w[m])


def window_from(lo_min: np.ndarray, hi_min: np.ndarray) -> Windows:
    """The QuantilePolicy rule: unload until the low prediction less the margin, keep until the high one plus it."""
    pre = np.floor((1 - MARGIN) * lo_min)
    keep = np.minimum(np.maximum(np.ceil((1 + MARGIN) * hi_min), pre + 1), pre + CAP)
    return Windows(keep, pre)


def bucket_quantile(dist: pd.DataFrame, q: float, edge: int) -> np.ndarray:
    """Per decision, the low (edge=0) or high (edge=1) end of the bucket holding quantile q of D3's distribution."""
    names = list(BUCKETS)
    p = dist[names].to_numpy()
    p = p / p.sum(axis=1, keepdims=True)
    idx = (np.cumsum(p, axis=1) >= q - 1e-9).argmax(axis=1)
    ends = np.array([BUCKETS[n][edge] for n in names], dtype=float)
    return ends[idx]


def score_windows(s: pd.DataFrame, w: Windows, ref_waste: float) -> dict:
    cold, waste = simulate(s["idle"].to_numpy(np.float64), s["minutes_left"].to_numpy(np.float64), w)
    wt = s["weight"].to_numpy()
    gb_min = waste * s["mem_mb"].to_numpy() / 1024
    return {"cold %": 100 * np.average(cold, weights=wt), "waste vs fixed 10 %": 100 * np.average(gb_min, weights=wt) / ref_waste}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(DIR / "azure_sample.parquet")
    y, w, gb = s["long_gap"].to_numpy(), s["weight"].to_numpy(), s["gb_p_long"].to_numpy()
    files = sorted(DIR.glob("azure_d3*.jsonl"))
    if not files:
        raise SystemExit(f"no D3 answers in {DIR}; run scripts/pace/d3.sbatch first")
    d3 = {}
    for f in files:
        a = pd.DataFrame([json.loads(line) for line in open(f)]).set_index("decision").loc[s["decision"]]
        name = a["model"].iloc[0].split("/")[-1]
        d3[name] = a
    probs = {"gradient boosting": gb, **{n: a["p_long"].to_numpy(np.float64) for n, a in d3.items()}}

    # 1. Prediction
    pred = pd.DataFrame({n: dict(zip(["PR-AUC", "ROC-AUC"], metrics(y, p, w))) for n, p in probs.items()}).T
    # 2. Cascade: ROC within each band of gradient boosting's confidence, then D3 deciding inside the unsure band
    bands = []
    for lo, hi in BANDS:
        m = (gb >= lo) & (gb < hi)
        row = {"gb p(long) band": f"{lo:g}-{min(hi, 1):g}", "decisions": int(m.sum()),
               "share of decisions %": 100 * w[m].sum() / w.sum()}
        row.update({f"ROC {n}": metrics(y, p, w, m)[1] for n, p in probs.items()})
        bands.append(row)
    cascade = []
    for lo, hi in [(.3, .7), (.1, .9), (.05, .95)]:
        mid = (gb >= lo) & (gb <= hi)
        for n, p in probs.items():
            if n == "gradient boosting":
                continue
            c = gb.copy()
            c[mid] = lo + (hi - lo) * pd.Series(p[mid]).rank(pct=True).to_numpy()
            cascade.append({"unsure band": f"{lo:g}-{hi:g}", "decision model": n, "PR-AUC": metrics(y, c, w)[0],
                            "gradient boosting alone": pred.loc["gradient boosting", "PR-AUC"]})
    # 3. Pre-warm windows on the same decisions
    ref_cold, ref_waste = simulate(s["idle"].to_numpy(np.float64), s["minutes_left"].to_numpy(np.float64),
                                   Windows(np.full(len(s), 10.0)))
    ref = float(np.average(ref_waste * s["mem_mb"].to_numpy() / 1024, weights=w))
    pw = [{"policy": "Fixed 10 min", **score_windows(s, Windows(np.full(len(s), 10.0)), ref)}]
    for lo, hi in PAIRS:
        pw.append({"policy": f"gradient boosting quantiles q{lo:g}-{hi:g}",
                   **score_windows(s, window_from(np.rint(s[f"gb_q{lo:g}"].to_numpy()), np.rint(s[f"gb_q{hi:g}"].to_numpy())), ref)})
        for n, a in d3.items():
            dist = pd.DataFrame(list(a["next_gap"]))
            win = window_from(bucket_quantile(dist, lo, 0), bucket_quantile(dist, hi, 1))
            pw.append({"policy": f"{n} distribution q{lo:g}-{hi:g}", **score_windows(s, win, ref)})

    tables = {"prediction": pred, "bands": pd.DataFrame(bands), "cascade": pd.DataFrame(cascade),
              "prewarm": pd.DataFrame(pw)}
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        for k, t in tables.items():
            print(f"\n== {k}\n{t.to_string()}")
            t.to_csv(OUT / f"azure_{k}.csv")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
