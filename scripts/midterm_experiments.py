# Experiments for the midterm report: clustering (PCA + KMeans / GaussianMixture), the two supervised classifiers
# (logistic regression, gradient boosting) of "invoked again within k minutes", an idle-time regressor, and all of
# them run as keep-alive policies in the simulator next to the baselines, plus learned pre-warm windows from quantile
# models of the next gap, with the quantile pair chosen on a validation split inside the training days.
#
# Writes results/midterm/*.json and *.csv, and the report's figures to homepage/assets/images/midterm/.
#   uv run python scripts/midterm_experiments.py --sample-frac 0.1
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from keepalive.clustering import assign_clusters, fit_clusters  # noqa: E402
from keepalive.data import MINUTES_PER_DAY, Trace, build_daily_profiles, load_trace  # noqa: E402
from keepalive.features import FEATURES  # noqa: E402
from keepalive.policies import (ClassifierPolicy, FixedKeepAlive, HybridHistogram, Oracle,  # noqa: E402
                                QuantilePolicy, RegressorPolicy)
from keepalive.simulator import Simulator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_TRAIN = 1_000_000
VALIDATION_DAYS = 2  # the last training days, used to choose the pre-warm quantile pair
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.9, 0.95, 0.99)
PAIRS = [(lo, hi) for lo in (0.05, 0.1, 0.25, 0.5) for hi in (0.9, 0.95, 0.99)]


def logreg():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=500))


def gboost(seed):
    return HistGradientBoostingClassifier(min_samples_leaf=500, class_weight="balanced", random_state=seed)


def quantile_models(seed):
    # One model per quantile of log1p(next gap), shared by every pair that uses it so each is trained once
    return {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, learning_rate=0.05, max_iter=200,
                                             min_samples_leaf=500, random_state=seed) for q in QUANTILES}


def prewarm_policies(models, name=lambda lo, hi: f"pre-warm q{lo:g}-{hi:g}"):
    return [QuantilePolicy(models[lo], models[hi], max_train_rows=MAX_TRAIN, name=name(lo, hi)) for lo, hi in PAIRS]


def first_days(trace: Trace, n_days: int) -> Trace:
    keep = trace.minute < n_days * MINUTES_PER_DAY
    return Trace(trace.name, n_days, trace.funcs, trace.func[keep], trace.minute[keep], trace.count[keep])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sample-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = ROOT / "results/midterm"
    fig_dir = ROOT / "homepage/assets/images/midterm"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731

    trace = load_trace(ROOT / "data/processed/azure2019", "Azure 2019", 14, args.sample_frac)
    sim = Simulator(trace)
    train_days = sim.test_start // MINUTES_PER_DAY
    log(f"{len(trace.funcs):,} functions, {len(sim.train_rows):,} train / {len(sim.test_rows):,} test decisions")
    summary = {"sample_frac": args.sample_frac, "n_functions": len(trace.funcs), "train_days": train_days,
               "n_train_decisions": int(len(sim.train_rows)), "n_test_decisions": int(len(sim.test_rows))}

    # ---- Unsupervised: clusters of 24-hour profiles, fitted on the training days only ----
    profiles = build_daily_profiles(trace, train_days)
    cm = fit_clusters(profiles, args.seed)
    labels = assign_clusters(cm, profiles)
    summary["clustering"] = cm.metrics
    log(f"clustering: {json.dumps(cm.metrics)}")
    active = labels >= 0
    volume = pd.Series(profiles[active].sum(1)).groupby(labels[active]).mean().sort_values()
    order = {c: i for i, c in enumerate(volume.index)}  # cluster 1 = least invoked
    ranked = np.array([order[c] + 1 if c >= 0 else 0 for c in labels])
    triggers = trace.funcs["trigger"].to_numpy()
    comp = (pd.crosstab(ranked[active], triggers[active], normalize="index") * 100).round(1)
    comp.index = [f"cluster {i}" for i in comp.index]
    comp.insert(0, "functions", pd.Series(ranked[active]).value_counts().sort_index().to_numpy())
    comp.insert(1, "mean invocations/day", (volume.to_numpy() * 1).round(1))
    comp.to_csv(out / "clusters.csv")
    summary["clusters"] = comp.reset_index(names="cluster").to_dict(orient="records")

    z = cm.pca.transform(np.log1p(profiles[active]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(z), size=min(len(z), 8000), replace=False)
    for c in range(1, cm.metrics["k"] + 1):
        m = ranked[active][pick] == c
        axes[0].scatter(z[pick][m, 0], z[pick][m, 1], s=3, alpha=0.5, label=f"cluster {c}")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].set_title("Functions on the first two principal components")
    axes[0].legend(markerscale=4, fontsize=8)
    hours = np.arange(MINUTES_PER_DAY) / 60
    for c in range(1, cm.metrics["k"] + 1):
        mean = profiles[active][ranked[active] == c].mean(0)
        smooth = pd.Series(mean).rolling(15, center=True, min_periods=1).mean()
        axes[1].plot(hours, smooth, label=f"cluster {c}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("hour of day (UTC)")
    axes[1].set_ylabel("mean invocations per minute")
    axes[1].set_title("Mean 24-hour profile of each cluster")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "clusters.png", dpi=150)
    plt.close()

    # Cluster one-hot as features on every decision (labels come from the training days only)
    cluster_cols = [f"cluster_{c}" for c in range(1, cm.metrics["k"] + 1)]
    dec_rank = ranked[sim.decisions["func"].to_numpy()]
    for i, col in enumerate(cluster_cols, start=1):
        v = (dec_rank == i).astype(np.float32)
        sim.decisions[col] = v
        sim.history[col] = v
    feats_c = FEATURES + cluster_cols

    # ---- Supervised: back within k minutes, scored on the test days' decisions ----
    train = sim.train
    test = sim.test
    test = test[test["idle"].notna()]
    rows = []
    curves = {}
    for k in (10, 60):
        y_tr = (train["idle"] <= k).to_numpy().astype(int)
        sub = train.sample(min(len(train), MAX_TRAIN), random_state=args.seed)
        y_sub = (sub["idle"] <= k).to_numpy().astype(int)
        y_te = (test["idle"] <= k).to_numpy().astype(int)
        for name, make, feats in [("Logistic regression", logreg, FEATURES),
                                  ("Gradient boosting", lambda: gboost(args.seed), FEATURES),
                                  ("Gradient boosting + cluster", lambda: gboost(args.seed), feats_c)]:
            model = make().fit(sub[feats], y_sub)
            prob = model.predict_proba(test[feats])[:, 1]
            # Scored on the rare class, "gap longer than k" (a would-be cold start): most gaps are short, so the
            # common class would score near 1 whatever the model does
            p_long, y_long = 1 - prob, 1 - y_te
            rows.append({"k (min)": k, "model": name, "long-gap rate (test) %": 100 * y_long.mean(),
                         "F1 (long gap)": f1_score(y_long, p_long >= 0.5),
                         "PR-AUC (long gap)": average_precision_score(y_long, p_long),
                         "ROC-AUC": roc_auc_score(y_te, prob)})
            if k == 10:
                pr, rc, _ = precision_recall_curve(y_long, p_long)
                curves[name] = (rc, pr)
            log(f"k={k} {name}: {rows[-1]}")
        # A rule with no learning: predict a long gap when the last gap was longer than k (or there is none)
        last = np.expm1(test["lag1"].to_numpy())
        pred_long = np.nan_to_num(last, nan=np.inf) > k
        rows.append({"k (min)": k, "model": "Last gap > k (no learning)", "long-gap rate (test) %": 100 * (1 - y_te).mean(),
                     "F1 (long gap)": f1_score(1 - y_te, pred_long), "PR-AUC (long gap)": np.nan, "ROC-AUC": np.nan})
        if k == 10:
            curves["rule"] = (recall_score(1 - y_te, pred_long), precision_score(1 - y_te, pred_long))
        summary[f"train_positive_rate_k{k}"] = float(y_tr.mean())
    clf = pd.DataFrame(rows)
    clf.to_csv(out / "classifiers.csv", index=False)
    summary["classifiers"] = clf.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    rule = curves.pop("rule")
    for name, (rc, pr) in curves.items():
        ax.plot(rc, pr, label=name)
    ax.scatter([rule[0]], [rule[1]], color="black", zorder=3, label="Last gap > 10 min (no learning)")
    ax.axhline((test["idle"] > 10).mean(), color="grey", ls="--", lw=1, label="chance (long-gap rate)")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Gap longer than 10 minutes: precision-recall, test days")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "pr_curve.png", dpi=150)
    plt.close()

    # Idle-time regressor, MAE on log1p(idle)
    reg = HistGradientBoostingRegressor(min_samples_leaf=500, random_state=args.seed)
    sub = train.sample(min(len(train), MAX_TRAIN), random_state=args.seed)
    reg.fit(sub[feats_c], np.log1p(sub["idle"].to_numpy()))
    y_log = np.log1p(test["idle"].to_numpy())
    naive = np.nan_to_num(test["lag1"].to_numpy(), nan=np.nanmedian(np.log1p(sub["idle"])))
    summary["regressor"] = {"MAE log1p idle (gradient boosting)": float(mean_absolute_error(y_log, reg.predict(test[feats_c]))),
                            "MAE log1p idle (last gap)": float(mean_absolute_error(y_log, naive))}
    log(f"regressor: {summary['regressor']}")

    # ---- Policies in the simulator ----
    gb10 = gboost(args.seed)
    gb60 = gboost(args.seed)
    lr60 = logreg()
    policies = [FixedKeepAlive(10), FixedKeepAlive(60), HybridHistogram(), HybridHistogram(forecast=True),
                ClassifierPolicy(lr60, k=60, features=feats_c, name="Logistic regression, keep 60 if p>=0.5"),
                ClassifierPolicy(gb60, k=60, features=feats_c, name="Gradient boosting, keep 60 if p>=0.5"),
                ClassifierPolicy(gb10, k=10, features=feats_c, name="Gradient boosting, keep 10 if p>=0.5"),
                RegressorPolicy(reg, margin=0.5, features=feats_c, name="GB idle-time regressor, margin 50%"),
                Oracle()]
    groups = sim.frequency_tier()
    res = sim.run(policies, groups=groups)
    res.table.to_csv(out / "policies.csv")
    log("\n" + res.table.round(2).to_string())
    fixed = sim.sweep(FixedKeepAlive, [1, 2, 5, 10, 20, 30, 60, 120, 240])
    sweep_lr = sim.sweep(lambda t: ClassifierPolicy(lr60, k=60, threshold=t, features=feats_c, name=f"lr t={t}"),
                         [0.1, 0.3, 0.5, 0.7, 0.9])
    sweep_gb = sim.sweep(lambda t: ClassifierPolicy(gb60, k=60, threshold=t, features=feats_c, name=f"gb t={t}"),
                         [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    for n, s in [("fixed", fixed), ("lr60", sweep_lr), ("gb60", sweep_gb)]:
        s.to_csv(out / f"sweep_{n}.csv")

    # ---- Learned pre-warm: unload, reload at the low quantile of the predicted gap, keep until the high one ----
    # The pair is chosen without the test days: fit on training days 0 to 6, score every pair on days 7 and 8, keep
    # the pair with the fewest cold starts among those that waste no more memory than the fixed 10-minute policy (the
    # proposal's goal), then refit on days 0 to 8 and score once on the test days.
    val = Simulator(first_days(trace, train_days), train_frac=(train_days - VALIDATION_DAYS) / train_days)
    val_table = val.run(prewarm_policies(quantile_models(args.seed))).table
    val_table.insert(0, "pair", [f"{lo:g}-{hi:g}" for lo, hi in PAIRS])
    val_table.to_csv(out / "prewarm_validation.csv")
    ok = val_table[val_table["waste vs fixed 10 %"] <= 100]
    pick = (ok if len(ok) else val_table).sort_values("cold %" if len(ok) else "waste vs fixed 10 %").index[0]
    lo, hi = PAIRS[list(val_table.index).index(pick)]
    summary["prewarm_choice"] = {"pair": [lo, hi], "validation_days": [train_days - VALIDATION_DAYS, train_days - 1],
                                 "validation": val_table.loc[pick, ["cold %", "waste vs fixed 10 %"]].to_dict()}
    log(f"pre-warm validation (days {train_days - VALIDATION_DAYS}-{train_days - 1}):\n"
        f"{val_table[['pair', 'cold %', 'waste vs fixed 10 %']].round(2).to_string()}\nchosen: q{lo:g}-{hi:g}")
    qm = quantile_models(args.seed)
    sweep_pw = sim.run(prewarm_policies(qm)).table
    sweep_pw.insert(0, "pair", [f"{a:g}-{b:g}" for a, b in PAIRS])
    sweep_pw.to_csv(out / "sweep_prewarm.csv")
    chosen = f"Learned pre-warm q{lo:g}-{hi:g} (chosen on validation days)"
    pw = sim.run([QuantilePolicy(qm[lo], qm[hi], max_train_rows=MAX_TRAIN, name=chosen)], groups=groups)
    res.table = pd.concat([res.table, pw.table])
    res.table.to_csv(out / "policies.csv")
    log("\n" + pw.table.round(2).to_string())

    x, y = "waste vs fixed 10 %", "cold %"
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(fixed[x], fixed[y], marker="o", ms=4, color="grey", label="Fixed keep-alive, 1 to 240 min")
    for _, r in fixed.iterrows():
        if r["value"] in (10, 60, 240):
            ax.annotate(f"{r['value']:g} min", (r[x], r[y]), textcoords="offset points", xytext=(5, 4), fontsize=8,
                        color="grey")
    ax.plot(sweep_lr[x], sweep_lr[y], marker="s", ms=4, label="Logistic regression, threshold 0.1 to 0.9")
    ax.plot(sweep_gb[x], sweep_gb[y], marker="^", ms=5, label="Gradient boosting, threshold 0.05 to 0.9")
    ax.scatter(sweep_pw[x], sweep_pw[y], marker="o", s=18, color="tab:green", alpha=0.6,
               label="Learned pre-warm, 12 quantile pairs")
    t = res.table
    for name, mk in [("Hybrid histogram", "D"), ("Hybrid histogram + forecast", "P")]:
        ax.scatter(t.loc[name, x], t.loc[name, y], marker=mk, s=50, zorder=3, label=name)
    ax.scatter(t.loc[chosen, x], t.loc[chosen, y], marker="*", s=160, color="tab:green", edgecolor="black", zorder=4,
               label=f"Learned pre-warm q{lo:g}-{hi:g}, chosen on validation days")
    ax.set_yscale("log")
    ax.set_xlabel("wasted memory, % of the fixed 10-minute policy")
    ax.set_ylabel("cold starts, % of runs after an idle gap (log)")
    ax.set_title(f"Azure 2019, {args.sample_frac:g} of functions, test days {train_days}-13: lower left is better")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "tradeoff.png", dpi=150)
    plt.close()

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"wrote {out} and {fig_dir}")


if __name__ == "__main__":
    main()
