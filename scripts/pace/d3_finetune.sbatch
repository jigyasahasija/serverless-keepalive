#!/bin/bash
# Fine-tune D3 Mini on our two questions, then answer the 3,000 test requests (scripts/decision_models/finetune_d3.py).
# Runs, in order: the unmodified model through the same code (the base), the readout-only fine-tune, and LoRA.
# See docs/decision_models.md for the one-time environment setup.
#
#   sbatch scripts/pace/d3_finetune.sbatch
#   MODES="lora" LORA_ARGS="--max-train 15000" sbatch scripts/pace/d3_finetune.sbatch
#SBATCH --job-name=d3-finetune
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=d3-finetune-%j.log
set -euo pipefail

REPO="${REPO:-$HOME/projects/CS7641-Group-23}"
VENV="${VENV:-$HOME/scratch/d3-ft/.venv}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL="${MODEL:-vllm-sr/d3-mini}"
MODES="${MODES:-none head lora}"
NAME="${MODEL##*/}"
SNAPSHOT=$(ls -d "$HF_HOME/hub/models--${MODEL/\//--}/snapshots/"* | head -1)

if [[ ! -x "$VENV/bin/python" ]] || ! "$VENV/bin/python" -c "import transformers, peft, fla" 2> /dev/null; then
  # First run: build the environment here, on the GPU node, so PyTorch gets its CUDA build. It survives a dropped
  # SSH connection, unlike an interactive srun. transformers 5.17.0 is the version D3's runtime was validated with.
  echo "building $VENV"
  export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$HOME/scratch/.uv-cache" UV_LINK_MODE=copy
  rm -rf "$VENV" && uv venv --python 3.12 --seed -q "$VENV"
  VIRTUAL_ENV="$VENV" uv pip install -q --torch-backend=auto torch torchvision "transformers==5.17.0" "accelerate>=1.10" \
    "safetensors>=0.6" "huggingface_hub>=1.0" "flash-linear-attention==0.5.2" einops pillow peft numpy
fi
source "$VENV/bin/activate"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
for MODE in $MODES; do
  case $MODE in
    none) OUT="$NAME-hf"; EXTRA="" ;;
    head) OUT="$NAME-ft-head"; EXTRA="${HEAD_ARGS:-}" ;;
    lora) OUT="$NAME-ft-lora"; EXTRA="${LORA_ARGS:-} --save $HOME/scratch/d3-ft/$NAME-lora.pt" ;;
  esac
  echo "=== $MODE -> $OUT"
  python scripts/decision_models/finetune_d3.py --model-dir "$SNAPSHOT" --mode "$MODE" --name "$OUT" $EXTRA
done
