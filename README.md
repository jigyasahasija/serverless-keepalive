# CS7641-Group-23

CS 7641 (Fall 2026) project: learning keep-alive policies for serverless functions.

Site: https://github.gatech.edu/pages/hgujarathi3/CS7641-Group-23/

## Repository layout

- `src/keepalive/`: the Python package.
  - `__init__.py`: empty; marks the folder as a package.
  - `data.py`: loads a preprocessed trace (Azure Functions 2019 or one region of Huawei Cloud 2025) from `data/processed/`, splits each function's activity into busy runs, and builds 24-hour invocation profiles.
  - `clustering.py`: PCA on the 24-hour profiles, then KMeans and a Gaussian mixture, scored with silhouette and Davies-Bouldin.
  - `simulator.py`: the trace-driven keep-alive simulator. It replays a trace one decision (end of a run) at a time and scores a policy by cold starts and wasted memory. `docs/simulator.md` explains how to plug in a model.
  - `policies.py`: the baselines (fixed windows, the hybrid histogram policy, an oracle), adapters that turn a scikit-learn model into a policy (optionally trained with every function weighted equally), and `ByGroup`, which applies a different policy to each group of functions.
  - `features.py`: the default model inputs for each decision, built only from the function's past, including the hybrid histogram policy's own statistics (`HIST_FEATURES`).
  - `coldstarts.py`: Huawei's recorded cold starts, to compare the simulator with what the platform did and to weight cold starts by their time.
- `scripts/download_data.py`: step 1 of the data pipeline. It downloads the Azure trace and the needed Huawei folders into `data/raw/` (git-ignored) and drops nothing. `--dataset azure`, `huawei` or `both` (the default) picks the trace. It rewrites the Azure CSVs as Parquet in `data/raw/azure2019/`:
  - `invocations.parquet`: one row per function and minute with at least one invocation (`func`, `minute` counted from the start of day 0, `count`), sorted by function then minute.
  - `functions.parquet`: one row per function per day file it appears in (owner, app and function hashes, trigger, `func`, `day`).
  - `function_durations.parquet` and `app_memory.parquet`: the duration and memory percentile files with a `day` column (memory covers days 0 to 11).
  - It rewrites the Huawei CSVs as Parquet in `data/raw/huawei2025/<region>/`. The trace has five regions and 163 metrics per region: `--huawei-regions` takes any of `R1` to `R5` (default `R2`), and `--huawei-metrics` takes metric names or `all` (default `requests`, `runtimeCost_avg`, `num_cold_starts` and `totalCost_cold_start_avg`, the four that step 2 reads). A rerun fetches only the metrics that are missing.
    - `functions.parquet`: one row per `funcID` (`func`, `funcID`). `func` numbers the region's `funcID`s from 0.
    - `<metric>.parquet`, for example `requests.parquet`: one row per `funcID` and minute that has a value (`func`, `minute` counted from the start of day 0, `value`), sorted by `func` then minute. The source is 31 day files per metric with one column per `funcID`, mostly empty.
    - `function_metadata.parquet`, in `R2/` only because Huawei published it for Region 2 alone: `funcID`, `cpu_request`, `runtime`, `triggerType-invocationType`.
- `scripts/preprocess_data.py`: step 2 of the data pipeline. It reads `data/raw/`, keeps only what the experiments use, and writes `data/processed/azure2019/` and `data/processed/huawei2025/<region>/`. It takes the same `--dataset` and `--huawei-regions` arguments as step 1. Nothing else reads `data/raw/` except the notebooks. Both traces get the same two files:
  - `functions.parquet`: one row per function.
    - `func`: the function's number, counted from 0.
    - `raw_id`: its id in the raw files (`HashFunction` for Azure, the `funcID` without its pool name for Huawei).
    - `trigger`: one of seven groups shared by both traces (`http`, `timer`, `queue`, `event`, `storage`, `orchestration`, `others`).
    - `mem_mb`: the memory charged while the function is kept loaded.
  - `invocations.parquet`: one row per function and minute with at least one invocation (`func`, `minute` counted from the start of the trace, `count`), sorted by function then minute.
  - What it does to the Azure trace:
    - Collapses the one-row-per-day function table to one row per function. A function listed under two triggers on different days keeps the specific trigger it has on the most days instead of `others`.
    - Reduces the app memory file to one number per function: the app's average allocated memory over all its 5-second samples, split evenly among the app's functions. A function whose app has no memory rows gets the median.
    - Copies the invocation counts unchanged. They have no negative counts and no repeated rows.
    - Writes a third file, `durations.parquet`, with one row per function and day: `func`, `day`, `count` (executions), and `avg_ms`, `min_ms`, `max_ms` (execution time in milliseconds). It drops a row when the function has no invocation records or when the average or minimum is negative, and it combines the few function-days that are listed twice. An average of 0 ms is kept, because raw values are whole milliseconds and 0 means under half a millisecond.
    - Leaves out the duration and memory percentile columns, and the owner and app hashes.
  - What it does to each region of the Huawei trace:
    - Joins the `funcID`s of one function. A `funcID` is `functionName---userID---poolName`, and a function whose pod size changes during the month carries on under a new pool name, so the `funcID`s that share a name and user become one function. This joins 103 `funcID`s into 48 functions in Region 1, 45 into 20 in Region 2 and 15 into 6 in Region 4.
    - Turns the request counts into whole numbers and adds them up in the few minutes where two pools of one function are both active. The raw counts have no zeros, negative or fractional values, or repeated rows.
    - Reads the function's memory from the end of the pool name (`pool22-300-128` is 300 millicores and 128 MB). A function with several pools takes the pool it is active in for the most minutes.
    - Maps each function's trigger onto the seven groups. A function that lists a timer among several triggers counts as `timer`: 94% of the functions that list both an API gateway and a timer trigger are invoked on a fixed period, against 15% of those that list the API gateway alone. Any other function takes its first listed trigger, and an unknown trigger becomes `others`. Only Region 2 has a trigger table, so every function of the other regions is `others`.
    - Writes `durations.parquet`, with one row per function and day: `func`, `day`, `count` (requests) and `avg_ms` (execution time in milliseconds). It comes from `runtimeCost_avg`, the average time a function's requests spent in the runtime each minute, weighted by that minute's requests. A cell with no request count or a negative time is dropped. A region whose `runtimeCost_avg` has not been downloaded gets no `durations.parquet`.
    - Writes `cold_starts.parquet`, with one row per function and minute that has a cold start: `func`, `minute`, `count` and `avg_seconds` (the average cold start time). A cell is kept when it has a positive count and a positive time, and the pools of one function are combined.
    - Leaves out every other metric, and the `cpu_request` and `runtime` columns.
- `scripts/simulate.py`: runs the simulator with the baselines on one processed trace and writes a table and a trade-off figure to `results/` (`uv run python scripts/simulate.py --sample-frac 0.1`).
- `scripts/midterm_experiments.py`: every number and figure in the midterm report. On a 10% sample of Azure it fits the clusters, trains logistic regression and gradient boosting ("invoked again within k minutes") and an idle-time regressor, and runs them as policies in the simulator next to the baselines. It also trains quantile models of the next gap for the learned pre-warm policy, choosing the quantile pair on the last two training days. It writes tables to `results/midterm/` and figures to `homepage/assets/images/midterm/` (`uv run python scripts/midterm_experiments.py --sample-frac 0.1`, about 7 minutes).
- `scripts/prewarm_experiments.py`: next steps 1, 3 and 4 of the midterm report. On Azure (10%) and Huawei R2 it compares variants of the learned pre-warm policy (histogram features, per-function weights, a quantile pair per frequency tier), each chosen on the last two training days and scored once on the test days. Writes `results/prewarm/` (`uv run python scripts/prewarm_experiments.py`, about 25 minutes).
- `scripts/frequency_tier_analysis.py`: compares fixed windows, global learned pairs, per-tier pairs and the hybrid histogram + forecast across all four frequency groups on Azure and Huawei R2, including functions unseen during training. The primary comparison uses global and per-tier policies chosen under the fixed-10-minute validation budget; the global hybrid-budget pair is retained as context, and actual test memory costs are reported. Reads only saved `results/prewarm/` tables and their validation choices; writes `results/prewarm/tier_comparison.csv` and `homepage/assets/images/final/tiers_*_comparison.png`. Run `uv run python scripts/frequency_tier_analysis.py`; no trace download or retraining is needed. The tables and interpretation are included in the final report from `homepage/_includes/frequency_tier_analysis.md`.
- `scripts/final_figures.py`: the final report's comparison figures, built from the saved tables in `results/midterm/` and `results/prewarm/` without retraining anything. Writes `homepage/assets/images/final/` (`uv run python scripts/final_figures.py`, seconds).
- `scripts/decision_models/`: the decision-model test (next step 5), run partly on PACE ICE; see `docs/decision_models.md`.
  - `export_sample.py`: picks 3,000 Azure test decisions, describes each in words, and writes the requests and the gradient boosting predictions for them to `data/decision_models/`.
  - `score_d3.py`: sends the requests to a D3 model served by vLLM and saves its answers.
  - `finetune_d3.py`: fine-tunes D3 Mini on our questions (readout only, or LoRA) on a PACE GPU, then answers the same requests. `export_sample.py --finetune` writes its training data.
  - `analyze.py`: compares D3 with gradient boosting on those decisions and writes `results/decision_models/`.
- `scripts/pace/d3.sbatch`: the PACE ICE GPU job that serves each D3 size with vLLM and runs `score_d3.py`.
- `scripts/pace/d3_finetune.sbatch`: the PACE ICE GPU job that runs `finetune_d3.py`.
- `tests/`: unit tests (`uv run --with pytest pytest`).
  - `test_simulator.py`: checks the simulator's warm/cold and waste counting, that features use only each function's past, the baselines, the model adapters, the Huawei cold-start join and the cluster groups.
- `notebooks/`: `azure_eda.ipynb` and `huawei_eda.ipynb`, the exploratory analysis of each trace; `simulator_example.ipynb`, a worked example of the simulator from baselines to a model and Azure-to-Huawei transfer; `notes_on_dataset.md`, what each column of the raw files means; and `README.md`, how to run the notebooks on a laptop or on PACE ICE.
  - `feasibility/`: the early per-app prototype, kept as the record of the Laya results in the final report. It is separate from the `src/keepalive/` pipeline.
    - `01_feasibility.ipynb`: the prototype's Azure analysis; section 9 tests and fine-tunes Laya. Its outputs are kept because the report quotes them. A rerun needs the original Azure CSVs in `data/azure/` (not the Parquet files from the data pipeline), and section 9 also needs `uv pip install laya==0.4.0`. The draft proposal and the `02_other_traces.ipynb` notebook it mentions are not in this repository.
    - `keepalive.py`: the prototype's helper functions. Keep it in this folder: in `notebooks/` it would be imported instead of the `keepalive` package and break the other notebooks.
- `results/`: `azure_eda.pdf` and `huawei_eda.pdf`, the two notebooks with their outputs (these two notebooks have their outputs cleared in git); `simulation_*.csv` and `.png`, from `scripts/simulate.py`; and `midterm/`, from `scripts/midterm_experiments.py`.
  - `midterm/`: the tables behind the midterm report, written by `scripts/midterm_experiments.py`:
    - `summary.json`: sample size, train/test decision counts, clustering metrics, classifier and regressor scores.
    - `clusters.csv`: per cluster, the number of functions, mean invocations per day and trigger mix (%).
    - `classifiers.csv`: F1, PR-AUC and ROC-AUC of each classifier for k = 10 and 60, scored on the long-gap class.
    - `policies.csv`: every policy's simulator results (cold %, wasted memory, cold % per frequency tier).
    - `sweep_fixed.csv`, `sweep_lr60.csv`, `sweep_gb60.csv`: the trade-off curves of Figure 3 (fixed window, and the probability threshold of each classifier).
    - `prewarm_validation.csv`: the 12 quantile pairs of the learned pre-warm policy on the validation days (fitted on days 0 to 6, scored on days 7 and 8), from which the report's pair is chosen.
    - `sweep_prewarm.csv`: the same 12 pairs refitted on days 0 to 8 and scored on the test days (the green dots of Figure 3).
  - `prewarm/`: written by `scripts/prewarm_experiments.py`, one set per trace (`azure_*`, `huawei_*`):
    - `*_variants.csv`: each variant's pair chosen on the validation days at two memory budgets (no more than fixed 10 minutes, and no more than the hybrid histogram + forecast), with its test-day results.
    - `*_validation.csv` and `*_test_sweeps.csv`: all 12 quantile pairs of every variant on the validation days and on the test days.
    - `*_reference.csv`: fixed windows, the hybrid histogram and the per-tier variant on the test days, with cold % per frequency tier.
    - `*_tradeoff.png`: every variant's pairs against the fixed-window curve and the hybrid histogram.
    - `summary.json`: the chosen variant and per-tier pairs for each trace.
    - `tier_comparison.csv`: derived by `scripts/frequency_tier_analysis.py`, one row per trace, policy and tier, with source table, validation budget, quantile pair, cold rate, percentage-point reduction versus fixed 10 minutes, overall cold rate and overall relative memory cost. Positive reductions mean fewer cold starts. Memory costs are whole-trace values repeated per tier, not additive tier costs.
  - `decision_models/`: written by `scripts/decision_models/analyze.py`: D3 against gradient boosting on 3,000 Azure test decisions (`azure_prediction.csv`, `azure_bands.csv`, `azure_cascade.csv`, `azure_stacking.csv`, `azure_prewarm.csv`).
- `homepage/`: the Jekyll project site (see below).
  - `index.md`, `proposal.md`, `midterm.md`, `final.md`: the overview page and the three reports.
  - `_config.yml`, `Gemfile`: site settings and the Ruby gems that build it.
  - `_layouts/`: page templates (`default.html`, `home.html` for the overview, `report.html` for the reports).
  - `_includes/`: `figure.html` (an image with a caption) and `gantt.html` (draws the Gantt chart).
  - `_data/`: `gantt.yml`, the Gantt chart's tasks, owners and dates; `team.yml`, the optional team list.
  - `assets/`: `css/style.css`, `js/toc.js` (the reports' table of contents) and `images/` (`midterm/` and `final/` hold each report's figures).
- `publish.sh`: publishes `homepage/` to the `gh-pages` branch (see below).
- `.github/workflows/publish-site.yml`: the same publish step as a manually started Actions job.
- `.gitignore`: keeps `data/`, virtual environments, caches and the built site out of git.
- `data/` (git-ignored, created by the pipeline): `raw/` from step 1 and `processed/` from step 2.
- `pyproject.toml`, `uv.lock`: Python dependencies, managed with [uv](https://docs.astral.sh/uv/).
- `docs/simulator.md`: how the simulator works, how to plug in a model, and what each metric means.
- `docs/decision_models.md`: how to run the D3 decision-model test on PACE ICE and read its result.
- `pyrightconfig.json`: type-checker settings (`uv run --group dev pyright`).

## Running the data pipeline

    uv sync
    uv run python scripts/download_data.py
    uv run python scripts/preprocess_data.py

The Huawei files come from Google Drive, which sometimes answers "quota exceeded"; the script stops with that message, and a rerun later resumes where it stopped.

Both steps take `--dataset azure`, `huawei` or `both` (the default), so each one can run on a single trace. The Huawei trace has five regions, and both steps default to Region 2: they take `--huawei-regions` with one or more of `R1` to `R5`. For example, for Region 4 alone:

    uv run python scripts/download_data.py --dataset huawei --huawei-regions R4
    uv run python scripts/preprocess_data.py --dataset huawei --huawei-regions R4

`notebooks/README.md` explains how to run the notebooks, on a laptop or on PACE ICE.

## Updating the site

The site source is in `homepage/`. GitHub Pages builds from the `gh-pages` branch, which holds a copy of that folder as its root.

After committing a change under `homepage/` on `main`, run this from the repo:

    ./publish.sh

It pushes `main`, then pushes `homepage/` to `gh-pages`. The page updates about a minute later.

Pushing to `main` alone does not update the site. The Actions workflow in `.github/workflows/publish-site.yml` does the same `gh-pages` push, but jobs for this repo sit in the queue on GT GitHub without a runner, so it is set to manual start only.
