#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GR00T_QWEN3_INIT_CONFIG_PATH="$PWD/assets/shared/Cosmos-Reason2-2B-qwen3vl-files"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=disabled
unset GROOT_SKIP_HF_MODEL_WEIGHTS
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#devices[@]} > 1 )); then
    exec .venv/bin/torchrun --standalone --nnodes=1 --nproc-per-node="${#devices[@]}" scripts/train_dagger.py "$@"
fi
exec .venv/bin/python scripts/train_dagger.py "$@"
