#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# pi0.5 fine-tune on the joint robochallenge-wbc datasets
#   - /workspace/aether_vla/data/robochallenge-wbc/grasp_the_drink
#   - /workspace/aether_vla/data/robochallenge-wbc/grasp_the_drink_with_both_hands
# Uses a single shared norm_stats under asset_id=robochallenge_wbc.
# ---------------------------------------------------------------------------

CONFIG=pi05_g2_wbc_multi
EXP_NAME="${EXP_NAME:-wbc_multi_run_1}"

# Optional: enable wandb logging. Leave empty to disable (config.wandb_enabled
# still needs to be true).
export WANDB_API_KEY="${WANDB_API_KEY:-}"

# JAX / XLA: avoid pre-allocating all GPU memory so dataloader workers can
# initialise jax-internal state without OOM. (workers are spawned as
# subprocesses and re-import jax.)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform

cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# Step 1 (one-off): compute norm stats. Skip if assets/<config>/robochallenge_wbc/norm_stats.json
# already exists.
# ---------------------------------------------------------------------------
NORM_STATS="assets/${CONFIG}/robochallenge_wbc/norm_stats.json"
if [[ ! -f "${NORM_STATS}" ]]; then
    echo "[run] computing norm stats -> ${NORM_STATS}"
    uv run scripts/compute_norm_stats_fast.py --config-name "${CONFIG}"
else
    echo "[run] reusing existing norm stats at ${NORM_STATS}"
fi

# ---------------------------------------------------------------------------
# Step 2: training. batch_size=256 across 8 H100 = 32 / GPU (data-parallel,
# fsdp_devices=1 by default). To shard the model across GPUs (e.g. if OOM),
# pass --fsdp-devices N.
# ---------------------------------------------------------------------------
echo "[run] launching training: config=${CONFIG} exp_name=${EXP_NAME}"
uv run scripts/train.py "${CONFIG}" \
    --exp-name "${EXP_NAME}" \
    "$@"
