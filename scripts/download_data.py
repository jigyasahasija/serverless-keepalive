# Step 1 of the data pipeline: fetches both traces into data/raw and stores them as Parquet instead of CSV, without dropping anything. scripts/preprocess_data.py is step 2.
import argparse
import http.client
import io
import lzma
import shutil
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

AZURE_URL = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
HUAWEI_METADATA_ID = "1dUg_yxeLR5OyldivPZGW5djYF31166EG"
# Per-region time-series archives (about 2.7 GB each); only the requested metric folders are fetched from them
HUAWEI_TIMESERIES_IDS = {
    "R1": "1XMSCDTRSEhJRSHA2gLuRM_WEYuuXVyWJ",
    "R2": "1iZk-n_5IT7j3M_pHpRzhwSPTuJ2vxvlR",
    "R3": "1xDPmacasZqVB_lM5UwJSiRKRNjg-ImvD",
    "R4": "1KNDZ1rHEvcfdp92xklmJFlLUPxFbQ75N",
    "R5": "1BxLz8ETUHZXbxr8PkDRFDwnBjLtCfidR",
}


def download_azure(out_dir: Path) -> None:
    if (out_dir / "invocations.parquet").exists() or len(list(out_dir.glob("invocations_per_function_md.anon.d*.csv"))) == 14:
        print("Azure 2019: already present")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "azurefunctions-dataset2019.tar.xz"
    print("Azure 2019: downloading 143 MB")
    with urllib.request.urlopen(AZURE_URL, timeout=600) as response, archive.open("wb") as f:
        shutil.copyfileobj(response, f)
    with lzma.open(archive) as xz, tarfile.open(fileobj=xz) as tar:
        for member in tar.getmembers():
            # Flatten the archive and refuse anything that is not a plain CSV file
            if member.isfile() and member.name.endswith(".csv"):
                member.name = Path(member.name).name
                tar.extract(member, out_dir)
    archive.unlink()


def convert_azure(out_dir: Path) -> None:
    if (out_dir / "invocations.parquet").exists():
        print("Azure 2019: already in Parquet")
        return
    # The day CSVs are wide (one column per minute) and 85% zeros, so invocations become one long table of the
    # nonzero (func, minute, count) cells, sorted by func then minute. Minutes run from 0 across all 14 days.
    ids: dict[str, int] = {}
    function_days, funcs, minutes, counts = [], [], [], []
    for day in range(14):
        df = pd.read_csv(out_dir / f"invocations_per_function_md.anon.d{day + 1:02d}.csv")
        keys = df["HashOwner"] + df["HashApp"] + df["HashFunction"]
        for key in keys:
            ids.setdefault(key, len(ids))
        row_ids = keys.map(ids).to_numpy(np.int32)
        function_days.append(df.iloc[:, :4].assign(func=row_ids, day=day))
        grid = df.iloc[:, 4:].to_numpy(np.int32)
        rows, cols = np.nonzero(grid)
        funcs.append(row_ids[rows])
        minutes.append((day * 1440 + cols).astype(np.int32))
        counts.append(grid[rows, cols])
        print(f"Azure 2019: read day {day + 1} of 14")

    # One row per function per day file it appears in, keeping each day's trigger
    pd.concat(function_days).to_parquet(out_dir / "functions.parquet", index=False, compression="zstd")
    # Days are numbered from 0 to match the minute index; the memory files cover only the first 12 days
    for stem, name in [("function_durations_percentiles", "function_durations"), ("app_memory_percentiles", "app_memory")]:
        paths = sorted(out_dir.glob(f"{stem}.anon.d*.csv"))
        table = pd.concat(pd.read_csv(path).assign(day=int(path.stem[-2:]) - 1) for path in paths)
        table.to_parquet(out_dir / f"{name}.parquet", index=False, compression="zstd")

    func = np.concatenate(funcs)
    minute = np.concatenate(minutes)
    count = np.concatenate(counts)
    order = np.lexsort((minute, func))
    # invocations.parquet marks a finished conversion, so it is written last and renamed into place
    partial = out_dir / "invocations.parquet.partial"
    pd.DataFrame({"func": func[order], "minute": minute[order], "count": count[order]}).to_parquet(partial, index=False, compression="zstd")
    partial.rename(out_dir / "invocations.parquet")
    for path in out_dir.glob("*.csv"):
        path.unlink()
    print(f"Azure 2019: wrote Parquet ({len(ids):,} functions, {len(func):,} nonzero minutes) and removed the CSVs")


def fetch_range(url: str, byte_range: str) -> tuple[bytes, int]:
    # Google Drive answers a throttled request with an HTML page instead of the bytes
    for attempt in range(5):
        request = urllib.request.Request(url, headers={"Range": f"bytes={byte_range}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                blob = response.read()
                if not blob.startswith(b"<!DOCTYPE html"):
                    # Content-Range reads "bytes 0-99/5000"; the number after the slash is the size of the whole file
                    return blob, int(response.headers["Content-Range"].rsplit("/", 1)[1])
        except (OSError, http.client.HTTPException) as error:
            print(f"Google Drive: {error}; trying again", flush=True)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError("Google Drive did not return the bytes in 5 tries (usually quota exceeded); retry in a few hours")


# A read-only file object over one Google Drive file. Each read becomes a byte-range request, so zipfile can take single CSVs out of a region archive without downloading the rest of it.
class DriveFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        self.url = url
        self.position = 0
        self.size = fetch_range(url, "0-0")[1]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        blob = fetch_range(self.url, f"{self.position}-{min(self.position + len(buffer), self.size) - 1}")[0]
        buffer[:len(blob)] = blob
        self.position += len(blob)
        return len(blob)


def download_huawei(out_dir: Path, region: str, metrics: list[str]) -> None:
    region_dir = out_dir / region
    region_dir.mkdir(parents=True, exist_ok=True)
    # The runtime and trigger table covers Region 2 only
    metadata = region_dir / "function_metadata.parquet"
    if region == "R2" and not metadata.exists():
        table = pd.read_csv(io.BytesIO(fetch_range(DRIVE_URL.format(HUAWEI_METADATA_ID), "0-")[0]))
        table.to_parquet(metadata, index=False, compression="zstd")

    # A rerun with every wanted metric in place makes no request, so it cannot fail on Google Drive's download quota
    if "all" not in metrics and all((region_dir / f"{metric}.parquet").exists() for metric in metrics):
        return
    # zipfile reads the file list from the archive tail and then each wanted CSV. The 8 MB buffer turns its many small reads into fewer large requests, because one metric's 31 day files sit next to each other in the archive.
    archive = zipfile.ZipFile(io.BufferedReader(DriveFile(DRIVE_URL.format(HUAWEI_TIMESERIES_IDS[region])), 8 * 2**20))
    day_files: dict[str, list[str]] = {}
    for name in archive.namelist():
        # A member is named like R2/requests/day_07.csv
        if name.endswith(".csv"):
            day_files.setdefault(name.split("/")[-2], []).append(name)
    if unknown := set(metrics) - set(day_files) - {"all"}:
        raise ValueError(f"Huawei {region} has no metric folder named {sorted(unknown)}; it has {sorted(day_files)}")

    # func numbers a region's funcIDs from 0 in order of first appearance, and functions.parquet keeps the numbering for later runs that add metrics
    functions_path = region_dir / "functions.parquet"
    ids: dict[str, int] = {}
    if functions_path.exists():
        ids = {func_id: i for i, func_id in enumerate(pd.read_parquet(functions_path)["funcID"])}
    n_saved = len(ids)
    for metric, names in day_files.items():
        target = region_dir / f"{metric}.parquet"
        if ("all" not in metrics and metric not in metrics) or target.exists():
            continue
        # A day file is wide (one row per minute, one column per funcID) and mostly empty, so each metric becomes one long table of the filled (func, minute, value) cells, sorted by func then minute. Minutes run from 0 across all 31 days.
        funcs, minutes, values = [], [], []
        for name in sorted(names):
            with archive.open(name) as f:
                df = pd.read_csv(f)
            # `time` is in seconds from the start of day 0. The Parquet table keeps only the minute, which loses nothing while `time` is a whole minute and `day` is the day that minute falls in.
            if (df["time"] % 60).any() or (df["day"] != df["time"] // 86400).any():
                raise RuntimeError(f"{name}: `time` is not a whole minute of `day`")
            column_ids = np.array([ids.setdefault(func_id, len(ids)) for func_id in df.columns[2:]], np.int32)
            grid = df.iloc[:, 2:].to_numpy(np.float64)
            rows, cols = np.nonzero(~np.isnan(grid))
            funcs.append(column_ids[cols])
            minutes.append((df["time"].to_numpy()[rows] // 60).astype(np.int32))
            values.append(grid[rows, cols])
        func = np.concatenate(funcs)
        minute = np.concatenate(minutes)
        value = np.concatenate(values)
        order = np.lexsort((minute, func))
        # A Parquet file under its final name is complete: each is written as .partial and renamed, and functions.parquet goes first so no metric file holds a func it lacks
        if len(ids) > n_saved:
            partial = functions_path.with_suffix(".partial")
            pd.DataFrame({"func": np.arange(len(ids), dtype=np.int32), "funcID": list(ids)}).to_parquet(partial, index=False, compression="zstd")
            partial.rename(functions_path)
            n_saved = len(ids)
        partial = target.with_suffix(".partial")
        pd.DataFrame({"func": func[order], "minute": minute[order], "value": value[order]}).to_parquet(partial, index=False, compression="zstd")
        partial.rename(target)
        print(f"Huawei 2025 {region}: wrote {metric}.parquet ({len(func):,} filled cells, {target.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Azure Functions 2019 trace and selected Huawei Cloud 2025 time series")
    parser.add_argument("--dataset", choices=["azure", "huawei", "both"], default="both")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--huawei-regions", nargs="+", default=["R2"], choices=sorted(HUAWEI_TIMESERIES_IDS))
    parser.add_argument("--huawei-metrics", nargs="+", default=["requests", "runtimeCost_avg", "num_cold_starts", "totalCost_cold_start_avg"], help="metric folders of the region archive to fetch, or `all` for every one")
    args = parser.parse_args()
    if args.dataset in ("azure", "both"):
        download_azure(args.raw_dir / "azure2019")
        convert_azure(args.raw_dir / "azure2019")
    if args.dataset in ("huawei", "both"):
        for region in args.huawei_regions:
            download_huawei(args.raw_dir / "huawei2025", region, args.huawei_metrics)


if __name__ == "__main__":
    main()
