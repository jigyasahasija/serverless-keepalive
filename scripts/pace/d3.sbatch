#!/bin/bash
# Step 2 of the decision-model test on PACE ICE: serve each D3 size with vLLM on one GPU and score the 3,000 requests.
# See docs/decision_models.md for the one-time setup (vLLM environment, model download) and how to submit.
#
#   sbatch scripts/pace/d3.sbatch                       # D3 Edge, Lite and Mini
#   MODELS="vllm-sr/d3-flash" sbatch scripts/pace/d3.sbatch
#
# Check which GPU partitions and types your account can use with:  sinfo -o "%P %G %l" | grep -i gpu
# and change the three #SBATCH lines below to match (an L40S, A100 or A40 runs every size up to Flash).
#SBATCH --job-name=d3-score
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=d3-%j.log
set -euo pipefail

REPO="${REPO:-$HOME/projects/CS7641-Group-23}"
VENV="${VENV:-$HOME/scratch/vllm-d3/.venv}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
MODELS="${MODELS:-vllm-sr/d3-edge vllm-sr/d3-lite vllm-sr/d3-mini}"
REQUESTS="$REPO/data/decision_models/azure_requests.jsonl"

source "$VENV/bin/activate"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import vllm; print('vLLM', vllm.__version__)"

for MODEL in $MODELS; do
  NAME="${MODEL##*/}"
  OUT="data/decision_models/azure_${NAME}.jsonl"
  if [[ -s "$OUT" ]]; then echo "$OUT exists, skipping $MODEL"; continue; fi
  echo "=== $MODEL"
  # Prompts are about 200 tokens, so a short context leaves the rest of the GPU for batching
  vllm serve "$MODEL" --max-model-len 4096 --port 8000 > "vllm-$NAME-$SLURM_JOB_ID.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 120); do  # the first start compiles and can take a few minutes
    if curl -sf localhost:8000/health > /dev/null; then break; fi
    if ! kill -0 $SERVER 2> /dev/null; then echo "vLLM exited; see vllm-$NAME-$SLURM_JOB_ID.log"; exit 1; fi
    sleep 5
  done
  python scripts/decision_models/score_d3.py --model "$MODEL" --requests "$REQUESTS" --out "$OUT"
  kill $SERVER; wait $SERVER 2> /dev/null || true
done
echo "done: $(ls data/decision_models/azure_d3*.jsonl)"
