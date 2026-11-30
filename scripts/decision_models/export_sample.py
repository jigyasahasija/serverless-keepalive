# Step 1 of the decision-model test (run locally or on any CPU node): pick 3,000 test decisions from 10% of Azure,
# describe each one in words, and write the requests a decision model (D3 via vLLM) answers in step 2.
#
# Also trains the gradient boosting classifier of "gap longer than 10 minutes" and the quantile models of the next
# gap on the training days, and stores their predictions for the same decisions, so step 3 can compare them.
#
#   uv run python scripts/decision_models/export_sample.py
# Writes data/decision_models/azure_sample.parquet (labels, weights, model predictions) and azure_requests.jsonl.
#
#   uv run python scripts/decision_models/export_sample.py --finetune
# Instead writes the fine-tuning data, with the answers: azure_finetune_train.jsonl (decisions from training days 0-6)
# and azure_finetune_val.jsonl (days 7-8, for choosing when to stop). Neither touches the test days.
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from keepalive.data import MINUTES_PER_DAY, load_trace
from keepalive.features import FEATURES
from keepalive.policies import function_weights
from keepalive.simulator import Simulator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/decision_models"
K = 10
N_LONG, N_SHORT = 1000, 2000
SEED = 0
# The answers of the "next gap" question, as idle-minute ranges [low, high]
BUCKETS = {"1 minute": (1, 1), "2 to 5 minutes": (2, 5), "6 to 10 minutes": (6, 10), "11 to 30 minutes": (11, 30),
           "31 to 60 minutes": (31, 60), "1 to 4 hours": (61, 240), "more than 4 hours": (241, np.inf)}
QUESTIONS = {
    "long_gap": {"type": "noul",
                 "instructions": f"Will this function stay idle for more than {K} minutes before it is invoked again?"},
    "next_gap": {"type": "choice",
                 "instructions": "How long will this function stay idle before it is invoked again?",
                 "criteria": {name: None for name in BUCKETS}},
}


def minutes(x: float) -> str:
    x = int(round(x))
    return f"{x} minute" + ("" if x == 1 else "s") if x < 120 else f"{x / 60:.1f} hours"


def describe(r: pd.Series, gaps: list[float]) -> str:
    """One decision in plain words: what the function is, the run that just ended, and its past idle gaps."""
    end = int(r["end"])
    day, tod = end // MINUTES_PER_DAY, end % MINUTES_PER_DAY
    lines = [
        f"A serverless function (trigger: {r['trigger']}, memory: {r['mem_mb']:.0f} MB) has just finished running.",
        f"It is day {day} of the trace, {tod // 60:02d}:{tod % 60:02d} UTC.",
        f"The run that just ended lasted {minutes(r['run_minutes'])} with {int(r['run_invocations'])} invocation"
        + ("." if int(r["run_invocations"]) == 1 else "s."),
    ]
    if gaps:
        recent = ", ".join(minutes(g) for g in gaps[:5])
        lines.append(f"Its most recent idle gaps, newest first: {recent}.")
        n = len(gaps)
        within = 100 * np.mean(np.asarray(gaps) <= K)
        lines.append(f"It has had {n} idle gaps so far; {within:.0f}% of them lasted {K} minutes or less, and the "
                     f"median gap was {minutes(float(np.median(gaps)))}.")
    else:
        lines.append("This is its first run in the trace, so it has no idle gaps yet.")
    return " ".join(lines)


def states_for(decisions: pd.DataFrame, rows: pd.DataFrame) -> list[str]:
    """The description of each row of `rows` (a subset of `decisions`), using only that function's earlier gaps."""
    prev = decisions["prev_idle"].to_numpy()
    func = decisions["func"].to_numpy()
    first = np.r_[True, func[1:] != func[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(decisions)), 0))
    pos = {idx: i for i, idx in enumerate(decisions.index)}
    states = []
    for idx, r in rows.iterrows():
        i = pos[idx]
        g = prev[start[i]:i + 1]
        states.append(describe(r, [float(x) for x in g[~np.isnan(g)][::-1]]))
    return states


def bucket_of(idle: float) -> str:
    return next(name for name, (lo, hi) in BUCKETS.items() if lo <= idle <= hi)


def export_finetune(sim: Simulator, n_train: int = 30_000, n_val: int = 3_000) -> None:
    """Random decisions (their natural mix of short and long gaps) from the training days only, with their answers."""
    val = sim.validation(days=2)
    rng = np.random.default_rng(SEED)
    for name, table, n in [("train", val.train, n_train), ("val", val.test[val.test["idle"].notna()], n_val)]:
        rows = table.iloc[np.sort(rng.choice(len(table), min(n, len(table)), replace=False))]
        states = states_for(val.decisions, rows)
        with open(OUT / f"azure_finetune_{name}.jsonl", "w") as f:
            for (idx, r), state in zip(rows.iterrows(), states):
                answers = {"long_gap": "yes" if r["idle"] > K else "no", "next_gap": bucket_of(r["idle"])}
                f.write(json.dumps({"decision": int(idx), "state": state, "questions": QUESTIONS, "answers": answers}) + "\n")
        print(f"{name}: {len(rows):,} decisions from days {int(rows['end'].min()) // MINUTES_PER_DAY}-"
              f"{int(rows['end'].max()) // MINUTES_PER_DAY}, {100 * (rows['idle'] > K).mean():.1f}% long gaps")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--finetune", action="store_true", help="write the fine-tuning data instead of the test sample")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sim = Simulator(load_trace(ROOT / "data/processed/azure2019", "Azure 2019", 14, 0.1))
    if args.finetune:
        export_finetune(sim)
        return
    train, test = sim.train, sim.test
    test = test[test["idle"].notna()]
    y_long = (test["idle"] > K).to_numpy()

    # Stratified sample: as many long gaps as short ones would be useless for PR-AUC, so weights restore the true rate
    rng = np.random.default_rng(SEED)
    long_rows = rng.choice(np.flatnonzero(y_long), N_LONG, replace=False)
    short_rows = rng.choice(np.flatnonzero(~y_long), N_SHORT, replace=False)
    pick = np.sort(np.r_[long_rows, short_rows])
    s = test.iloc[pick].copy()
    w_long, w_short = y_long.mean() / (N_LONG / len(pick)), (1 - y_long.mean()) / (N_SHORT / len(pick))
    s["weight"] = np.where(s["idle"] > K, w_long, w_short)
    s["long_gap"] = (s["idle"] > K).astype(int)

    # Models trained on the training days, as in the simulator experiments
    sub = train.sample(min(len(train), 1_000_000), random_state=SEED)
    gb = HistGradientBoostingClassifier(min_samples_leaf=500, class_weight="balanced", random_state=SEED)
    gb.fit(sub[FEATURES].to_numpy(), (sub["idle"] > K).to_numpy().astype(int))
    s["gb_p_long"] = gb.predict_proba(s[FEATURES].to_numpy())[:, 1]
    w = function_weights(train)
    sub_w = pd.Series(w, index=train.index).loc[sub.index].to_numpy()
    for q in (0.05, 0.25, 0.5, 0.95, 0.99):  # weighted per function: the best variant in results/prewarm
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=500, random_state=SEED)
        jitter = np.random.default_rng(SEED).uniform(-0.5, 0.5, len(sub))
        m.fit(sub[FEATURES].to_numpy(), np.log1p(sub["idle"].to_numpy() + jitter), sample_weight=sub_w)
        s[f"gb_q{q:g}"] = np.clip(np.expm1(m.predict(s[FEATURES].to_numpy())), 0, None)

    # Each decision's past gaps, newest first, from the full decision table (history only: rows up to this one)
    s["state"] = states_for(sim.decisions, s)

    s = s.reset_index(names="decision")
    keep = ["decision", "func", "end", "idle", "minutes_left", "mem_mb", "long_gap", "weight", "gb_p_long"]
    keep += [c for c in s.columns if c.startswith("gb_q")] + ["state"]
    s[keep].to_parquet(OUT / "azure_sample.parquet", index=False)
    with open(OUT / "azure_requests.jsonl", "w") as f:
        for _, r in s.iterrows():
            f.write(json.dumps({"decision": int(r["decision"]), "state": r["state"], "questions": QUESTIONS}) + "\n")
    print(f"wrote {len(s):,} decisions ({N_LONG} long gaps, {N_SHORT} short) to {OUT}")
    print("example state:\n" + s["state"].iloc[0])


if __name__ == "__main__":
    main()
