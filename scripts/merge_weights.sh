#!/usr/bin/env bash
# Merge the FSDP sharded actor checkpoint produced by verl training into a
# single HuggingFace-format model directory.
#
# Usage:
#   bash scripts/merge_weights.sh <actor_checkpoint_dir> <output_dir>
# Example:
#   bash scripts/merge_weights.sh \
#       checkpoints/rapo_virl39k/rapo_qwen3_vl_2b/global_step_100/actor \
#       checkpoints/rapo_qwen3_vl_2b_merged_step100

set -euo pipefail

ACTOR_DIR=${1:?actor checkpoint dir required}
OUTPUT_DIR=${2:?output dir required}

python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${ACTOR_DIR}" \
    --target_dir "${OUTPUT_DIR}"
