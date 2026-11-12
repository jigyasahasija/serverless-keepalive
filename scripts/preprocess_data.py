# Step 2 of the data pipeline: reads data/raw (written by scripts/download_data.py) and writes data/processed, the only data the experiments read.
# Each trace becomes the same two files: functions.parquet (func, raw_id, trigger, mem_mb) and invocations.parquet (func, minute, count). Both also get durations.parquet (func, day, count, avg_ms; Azure adds min_ms and max_ms), and Huawei gets cold_starts.parquet (func, minute, count, avg_seconds).
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def choose_azure_triggers(function_days: pd.DataFrame) -> pd.Series:
    # Trigger: some functions are listed under two triggers on different days, nearly always a specific one and "others". Each function keeps the specific trigger it has on the most days, and the earlier one on a tie.
    specific = function_days[function_days["Trigger"] != "others"]
    days_listed = specific.groupby(["func", "Trigger"])["day"].agg(["size", "min"]).reset_index()
    trigger = days_listed.sort_values(["func", "size", "min"], ascending=[True, False, True]).drop_duplicates("func").set_index("func")["Trigger"]
    n_two_triggers = (function_days.groupby("func")["Trigger"].nunique() > 1).sum()
    print(f"Azure 2019: {n_two_triggers:,} functions were listed under two triggers and keep the specific one")
    return trigger.reindex(np.sort(function_days["func"].unique())).fillna("others")


def split_azure_app_memory(raw_dir: Path, function_apps: pd.Series) -> pd.Series:
    # Memory: Azure logs it per app and per day, for days 0 to 11 only. Weighting each row by SampleCount gives the mean of every 5-second sample the app logged, and it also merges the few app-days that are listed twice.
    memory = pd.read_parquet(raw_dir / "app_memory.parquet", columns=["HashApp", "SampleCount", "AverageAllocatedMb"])
    memory["sample_mb"] = memory["AverageAllocatedMb"] * memory["SampleCount"]
    per_app = memory.groupby("HashApp")[["sample_mb", "SampleCount"]].sum()
    app_mb = per_app["sample_mb"] / per_app["SampleCount"]
    # The trace has no per-function memory, so each function gets an even share of its app's
    mem_mb = function_apps.map(app_mb) / function_apps.groupby(function_apps).transform("size")
    no_memory = mem_mb.isna()
    median_mb = mem_mb.median()
    print(f"Azure 2019: {no_memory.sum():,} functions ({no_memory.mean():.1%}) are in an app with no memory rows and get the median, {median_mb:.1f} MB")
    return mem_mb.fillna(median_mb)


def clean_azure_durations(raw_dir: Path, func_of_hash: pd.Series) -> pd.DataFrame:
    # Execution time: one raw row per function per day. A row is dropped when its function has no invocation records, so it has no func id, or when its average or minimum is negative, which no execution time can be. An average of 0 ms stays: the raw values are whole milliseconds, so it is a real average under half a millisecond.
    durations = pd.read_parquet(raw_dir / "function_durations.parquet", columns=["HashFunction", "day", "Count", "Average", "Minimum", "Maximum"])
    durations["func"] = durations["HashFunction"].map(func_of_hash)
    no_invocations = durations["func"].isna()
    negative = ~no_invocations & ((durations["Average"] < 0) | (durations["Minimum"] < 0))
    valid = durations[~no_invocations & ~negative].astype({"func": np.int32})
    # A few function-days are listed twice with different counts, so their rows are combined: counts add up and the average is weighted by count
    valid["total_ms"] = valid["Average"] * valid["Count"]
    cleaned = valid.groupby(["func", "day"]).agg(count=("Count", "sum"), total_ms=("total_ms", "sum"), min_ms=("Minimum", "min"), max_ms=("Maximum", "max")).reset_index()
    cleaned["avg_ms"] = cleaned["total_ms"] / cleaned["count"]
    print(f"Azure 2019: execution times kept for {len(cleaned):,} function-days of {len(durations):,}; dropped {no_invocations.sum():,} rows of functions with no invocation records and {negative.sum():,} with a negative average or minimum, and combined {len(valid) - len(cleaned):,} repeated rows")
    return cleaned[["func", "day", "count", "avg_ms", "min_ms", "max_ms"]]


def preprocess_azure(raw_dir: Path, processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Left behind in data/raw because no experiment reads them: the duration and memory percentile columns, and the owner and app hashes
    # The raw table has one row per function per day; func numbers the functions from 0 in order of first appearance
    function_days = pd.read_parquet(raw_dir / "functions.parquet")
    functions = function_days.drop_duplicates("func").set_index("func").sort_index()
    print(f"Azure 2019: {len(functions):,} functions from {len(function_days):,} function-day rows")
    functions["trigger"] = choose_azure_triggers(function_days)
    functions["mem_mb"] = split_azure_app_memory(raw_dir, functions["HashApp"])
    durations = clean_azure_durations(raw_dir, pd.Series(functions.index, index=functions["HashFunction"]))

    functions.rename(columns={"HashFunction": "raw_id"})[["raw_id", "trigger", "mem_mb"]].reset_index().to_parquet(processed_dir / "functions.parquet", index=False, compression="zstd")
    durations.to_parquet(processed_dir / "durations.parquet", index=False, compression="zstd")
    # The download step already wrote one row per active (func, minute), sorted by func then minute, and a check of the full trace on 2026-11-11 found no negative count and no repeated cell, so the file is copied unchanged
    shutil.copyfile(raw_dir / "invocations.parquet", processed_dir / "invocations.parquet")
    print(f"Azure 2019: wrote functions.parquet, invocations.parquet and durations.parquet to {processed_dir}")


def sum_huawei_invocations(requests: pd.DataFrame, func_of_pool_id: np.ndarray, region: str) -> pd.DataFrame:
    # A check of all five regions on 2026-11-12 found only whole positive request counts and no repeated cell, so the counts are summed where two pools of one function share a minute and otherwise only cast to integers
    invocations = pd.DataFrame({
        "func": func_of_pool_id[requests["func"].to_numpy()].astype(np.int32),
        "minute": requests["minute"],
        "count": requests["value"].astype(np.int64),
    }).groupby(["func", "minute"], as_index=False).sum()
    print(f"Huawei 2025 {region}: {len(invocations):,} active (function, minute) cells from {len(requests):,} request rows")
    return invocations


def clean_huawei_durations(raw_dir: Path, requests: pd.DataFrame, func_of_pool_id: np.ndarray, region: str) -> pd.DataFrame:
    # Execution time: runtimeCost_avg is the average time a funcID's requests spent in the runtime, in seconds, for each minute it has requests. A cell is dropped when it has no request count to weight it by or when the time is negative; 0 stays, as a time under the log's resolution. Like the Azure table, the result has one row per function and day: count is the requests that day, and the average is weighted by each minute's requests.
    runtime = pd.read_parquet(raw_dir / "runtimeCost_avg.parquet").merge(requests, on=["func", "minute"], how="left", suffixes=("_seconds", "_requests"))
    valid = runtime[runtime["value_requests"].notna() & (runtime["value_seconds"] >= 0)]
    durations = pd.DataFrame({
        "func": func_of_pool_id[valid["func"].to_numpy()].astype(np.int32),
        "day": valid["minute"].to_numpy() // 1440,
        "count": valid["value_requests"].to_numpy(np.int64),
        "total_ms": 1000 * (valid["value_seconds"] * valid["value_requests"]).to_numpy(),
    }).groupby(["func", "day"], as_index=False).sum()
    durations["avg_ms"] = durations.pop("total_ms") / durations["count"]
    print(f"Huawei 2025 {region}: execution times kept for {len(durations):,} function-days; dropped {len(runtime) - len(valid):,} of {len(runtime):,} runtime cells with no request count or a negative time")
    return durations


def clean_huawei_cold_starts(raw_dir: Path, func_of_pool_id: np.ndarray, region: str) -> pd.DataFrame:
    # Cold starts: the platform logs how many cold starts a funcID had in a minute and their average time in seconds, in two files. A cell is kept when both files have it with a positive value. The pools of one function are combined: counts add up and the time is weighted by count. A check of all five regions on 2026-11-12 found only whole counts, so the cast to integers loses nothing.
    cold = pd.read_parquet(raw_dir / "num_cold_starts.parquet").merge(pd.read_parquet(raw_dir / "totalCost_cold_start_avg.parquet"), on=["func", "minute"], how="outer", suffixes=("_count", "_seconds"))
    valid = cold[(cold["value_count"] > 0) & (cold["value_seconds"] > 0)]
    cold_starts = pd.DataFrame({
        "func": func_of_pool_id[valid["func"].to_numpy()].astype(np.int32),
        "minute": valid["minute"].to_numpy(),
        "count": valid["value_count"].to_numpy(np.int64),
        "total_seconds": (valid["value_count"] * valid["value_seconds"]).to_numpy(),
    }).groupby(["func", "minute"], as_index=False).sum()
    cold_starts["avg_seconds"] = cold_starts.pop("total_seconds") / cold_starts["count"]
    print(f"Huawei 2025 {region}: {cold_starts['count'].sum():,} cold starts kept in {len(cold_starts):,} (function, minute) cells; dropped {len(cold) - len(valid):,} of {len(cold):,} raw cells without a positive count and time")
    return cold_starts


def describe_huawei_functions(raw_dir: Path, pool_ids: pd.Series, requests: pd.DataFrame, func_of_pool_id: np.ndarray, raw_ids: pd.Index, region: str) -> pd.DataFrame:
    pools = pd.DataFrame({"func": func_of_pool_id, "active_minutes": np.bincount(requests["func"], minlength=len(pool_ids))})
    # Memory: the last number of the pool name, e.g. pool22-300-128 is 300 millicores and 128 MB
    pools["mem_mb"] = pool_ids.str.rsplit("-", n=1).str[-1].astype(float)
    # Trigger: the trigger table covers Region 2 only, so every function of another region is "others"
    pools["trigger"] = "others"
    if region == "R2":
        # Huawei trigger tokens mapped onto the seven Azure trigger groups, so one model can read both traces; "unknown" and any unlisted token become "others"
        trigger_groups = {
            "TIMER": "timer",
            "APIG": "http",
            "OBS": "storage",
            "workflow": "orchestration",
            "KAFKA": "queue",
            "DIS": "queue",
            "SMN": "event",
            "LTS": "event",
            "CTS": "event",
        }
        # A function can list several triggers, in alphabetical order, each with its invocation type, e.g. "APIG-S TIMER-A". One that lists a timer is a timer function: of the 283 functions listing APIG and TIMER that are active in 20 minutes or more, 94% are invoked on a fixed period (over 90% of their gaps between active minutes have the same length), against 65% of the timer-only and 15% of the APIG-only functions. Any other function keeps its first listed trigger.
        listed = pd.read_parquet(raw_dir / "function_metadata.parquet").set_index("funcID")["triggerType-invocationType"]
        token = listed.str.split().str[0].str.split("-").str[0].where(~listed.str.contains("TIMER"), "TIMER")
        pools["trigger"] = token.map(trigger_groups).reindex(pool_ids).fillna("others").to_numpy()
    # A function listed under several pools takes its memory and trigger from the pool it is active in for the most minutes
    table = pools.sort_values("active_minutes", ascending=False, kind="stable").drop_duplicates("func").sort_values("func")
    table = table.assign(func=table["func"].astype(np.int32), raw_id=raw_ids)[["func", "raw_id", "trigger", "mem_mb"]]
    print(f"Huawei 2025 {region}: {len(table):,} functions from {len(pool_ids):,} funcIDs, {(table['trigger'] == 'others').sum():,} with trigger group \"others\"")
    return table


def preprocess_huawei(raw_dir: Path, processed_dir: Path, region: str) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Left behind in data/raw because no experiment reads them: every metric file except the four read here, and the cpu_request and runtime columns
    # The raw files number each funcID, which is functionName---userID---poolName, and row i of functions.parquet is funcID number i
    pool_ids = pd.read_parquet(raw_dir / "functions.parquet")["funcID"]
    requests = pd.read_parquet(raw_dir / "requests.parquet")
    # Function: the pool name ends in the pod's size, and a function whose size is changed during the month carries on under a new pool name. Over the five regions 74 functions have more than one pool name, with different memory limits and rarely used in the same minute (32 of their 60,332 active minutes), so the funcIDs that share a name and user become one function, numbered from 0 in order of first appearance.
    func_of_pool_id, raw_ids = pd.factorize(pool_ids.str.rsplit("---", n=1).str[0])

    sum_huawei_invocations(requests, func_of_pool_id, region).to_parquet(processed_dir / "invocations.parquet", index=False, compression="zstd")
    # runtimeCost_avg joined the default download on 2026-11-12, and Google Drive's download quota can leave a region without it, so durations.parquet is written only for a region that has the metric
    if (raw_dir / "runtimeCost_avg.parquet").exists():
        clean_huawei_durations(raw_dir, requests, func_of_pool_id, region).to_parquet(processed_dir / "durations.parquet", index=False, compression="zstd")
    else:
        print(f"Huawei 2025 {region}: runtimeCost_avg.parquet is not in {raw_dir}, so durations.parquet was not written")
    clean_huawei_cold_starts(raw_dir, func_of_pool_id, region).to_parquet(processed_dir / "cold_starts.parquet", index=False, compression="zstd")
    describe_huawei_functions(raw_dir, pool_ids, requests, func_of_pool_id, raw_ids, region).to_parquet(processed_dir / "functions.parquet", index=False, compression="zstd")
    print(f"Huawei 2025 {region}: wrote the tables to {processed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the downloaded traces in data/raw into the per-function tables in data/processed that the experiments read")
    parser.add_argument("--dataset", choices=["azure", "huawei", "both"], default="both")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--huawei-regions", nargs="+", default=["R2"], choices=["R1", "R2", "R3", "R4", "R5"])
    args = parser.parse_args()
    if args.dataset in ("azure", "both"):
        preprocess_azure(args.raw_dir / "azure2019", args.processed_dir / "azure2019")
    if args.dataset in ("huawei", "both"):
        for region in args.huawei_regions:
            preprocess_huawei(args.raw_dir / "huawei2025" / region, args.processed_dir / "huawei2025" / region, region)


if __name__ == "__main__":
    main()
