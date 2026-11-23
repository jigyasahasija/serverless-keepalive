# Decision models (D3) on PACE ICE

This tests whether a general-purpose decision model adds anything to our gradient boosting models. The model is [D3](https://huggingface.co/vllm-sr/d3) from the vLLM Semantic Router team: it answers typed questions with a probability for every answer. This is next step 5 of the midterm report.

The test uses the same 3,000 test decisions from 10% of Azure for every model. That is 1,000 long gaps and 2,000 short ones, weighted back to the true 11.5% long-gap rate. Each decision is described in words, and D3 is asked two questions:

- `long_gap` (yes/no): will the function stay idle for more than 10 minutes?
- `next_gap` (choice): how long until the next invocation? The answers are 1 minute, 2–5, 6–10, 11–30 or 31–60 minutes, 1–4 hours, or more than 4 hours.

`scripts/decision_models/analyze.py` then checks three things:
1. **Prediction:** PR-AUC and ROC-AUC against gradient boosting.
2. **Cascade, the go/no-go test:** does D3 order the gaps better than gradient boosting where gradient boosting is unsure? If it doesn't, no hybrid can help.
3. **Pre-warm from D3's distribution:** windows built from the `next_gap` answer, scored with the simulator's rule against the weighted quantile models.

## Steps

**1. Export the requests (laptop, about 2 minutes).** This writes `data/decision_models/azure_requests.jsonl` (2.6 MB) and `azure_sample.parquet`.

    uv run python scripts/decision_models/export_sample.py

**2. One-time setup on PACE ICE.** D3 needs a vLLM nightly build. Install it on a GPU node, so vLLM picks the CUDA build of PyTorch. The environment and model weights go on scratch, which has room for them. This assumes the repository and `~/scratch` setup from `notebooks/README.md`.

    ssh pace
    cd ~/projects/CS7641-Group-23 && git fetch && git switch next-steps && git pull
    sinfo -o "%P %G %l" | grep -i gpu          # GPU partitions and types you can use
    salloc -p coc-gpu -q coc-ice --gres=gpu:l40s:1 -c 8 --mem=32G -t 1:00:00
    # on the GPU node:
    mkdir -p ~/scratch/vllm-d3 && cd ~/scratch/vllm-d3
    uv venv --python 3.12 --seed && source .venv/bin/activate
    uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
    python -c "import vllm, torch; print(vllm.__version__, torch.cuda.is_available())"   # needs True
    export HF_HOME=~/scratch/hf-cache
    for m in d3-edge d3-lite d3-mini; do hf download vllm-sr/$m; done   # older hub versions: huggingface-cli download
    exit

If `sinfo` shows other partition or GPU names, change the `#SBATCH` lines at the top of `scripts/pace/d3.sbatch` to match. Any GPU with 24 GB or more runs Edge, Lite and Mini. Flash (9B) wants 40 GB or more. The 27B model needs an 80 GB GPU.

**3. Copy the requests to PACE and submit (laptop, then PACE).** The job serves each model in turn and writes `data/decision_models/azure_d3-<size>.jsonl`. Its log is `d3-<job id>.log` in the folder you submit from.

    scp data/decision_models/azure_requests.jsonl pace:~/projects/CS7641-Group-23/data/decision_models/
    ssh pace 'cd ~/projects/CS7641-Group-23 && sbatch scripts/pace/d3.sbatch'
    # larger sizes later, one job each:  MODELS="vllm-sr/d3-flash" sbatch scripts/pace/d3.sbatch

**4. Copy the answers back and analyze (laptop, seconds).** This writes `results/decision_models/azure_*.csv`.

    scp 'pace:~/projects/CS7641-Group-23/data/decision_models/azure_d3*.jsonl' data/decision_models/
    uv run python scripts/decision_models/analyze.py

## Reading the result

- **Cascade table:** if D3's PR-AUC with D3 deciding inside the unsure band is not above gradient boosting alone, D3 does not help as a second opinion. The `bands` table shows where each model orders gaps better. Laya, an earlier decision model we tested, lost in every band.
- **Pre-warm table:** compare `d3-* distribution` rows with `gradient boosting quantiles` rows at similar waste. Lower cold % at equal waste is better.

## Result (Azure, 3,000 decisions, PACE ICE L40S, 2026-11-23)

D3 Edge, Lite and Mini were asked as released, with no training on our data. All three answered every request; Mini ran at 43 decisions per second. Tables are in `results/decision_models/`.

| Model | PR-AUC "longer than 10 min" | ROC-AUC |
|---|---|---|
| Gradient boosting (trained on our decisions) | **0.948** | **0.991** |
| D3 Mini (4B), as released | 0.930 | 0.988 |
| D3 Lite (0.8B), as released | 0.913 | 0.973 |
| D3 Edge (0.6B), as released | 0.710 | 0.966 |

- **D3 Mini comes close to gradient boosting with no training at all.** It reaches 0.930 against 0.948. Laya reached 0.69 on the earlier prototype's sample.
- **It adds nothing to gradient boosting.**
  - Cascade: inside gradient boosting's unsure bands, gradient boosting still orders gaps better, and letting D3 decide there lowers PR-AUC to 0.930–0.948.
  - Stacking: combining both models' log-odds gives 0.947 against 0.948, with a 95% bootstrap interval for the change of −0.001 to 0.000.
- **Its gap distribution makes worse pre-warm windows** than the weighted quantile models at similar memory. For example, Mini q0.25–0.95 gets 9.3% cold at 125% waste, where gradient boosting q0.05–0.99 gets 1.4% at 125%.

The two models make the same mistakes, so for this task a general decision model doesn't replace or improve a tabular model trained on the trace. Untested: D3 Flash and 27B, and fine-tuning, which D3's docs don't cover.

## Notes

- The response format matched the vLLM docs on vLLM 0.34.0rc1 nightly (`noul` and `probabilities` for yes/no; `probabilities` per option for choice). `score_d3.py` still saves each raw answer.
- Throughput on one L40S: Lite answered 209 decisions per second and Mini 43. The whole job, including each model's first start, took 13 minutes.
- Fine-tuning D3 is not documented.
