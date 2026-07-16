#!/bin/bash
# One-click launch for Mixtral-8x2B pretraining on a SINGLE node (non-docker, torchrun).
#
# Mirrors run_mixtral_8x22B.sh but sized for the small 8x2B model: with EP=8 and
# TP=PP=CP=1 it fits on one 8-GPU node (the NNODES=8 in runtime.conf is a
# benchmarking-scale default, not required for a functional run).
#
# Fill in DATA_PATH and TOKENIZER_MODEL below (or export them beforehand), then:
#   bash best_practice/mixtral/run_mixtral_8x2b.sh
# Preview without launching:
#   DRY_RUN=1 bash best_practice/mixtral/run_mixtral_8x2b.sh
set -euo pipefail

# Resolve the modelzoo root (examples/moe-modelzoo), two levels up from this script.
MZ_ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

# --- Model selection ---
export MODEL=Mixtral-8x2B

# --- Data / tokenizer (REQUIRED: set these for your machine) ---
export DATA_PATH=${DATA_PATH:-""}              # Megatron-preprocessed data prefix
export TOKENIZER_MODEL=${TOKENIZER_MODEL:-""}  # Llama2Tokenizer .model file

# --- Paths / logging ---
# MEGATRON_PATH defaults to the repo root inside interactive_benchmarking.sh, so it
# is intentionally left unset here.
export CLUSTER=${CLUSTER:-template}
export OUTPUT_PATH=${OUTPUT_PATH:-"${MZ_ROOT}/outputs/${MODEL}"}
export WANDB_PROJECT=${WANDB_PROJECT:-"mixtral-8x2b"}
export WANDB_API_KEY=${WANDB_API_KEY:-""}      # empty -> WandB disabled

# --- Training params (single node) ---
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export NNODES=${NNODES:-1}                     # 8x2B fits on 1 node (EP8 = 8 GPUs)
export PRETRAIN=1                              # train from scratch
export MBS=${MBS:-2}
export GBS=${GBS:-256}
export SEQ_LEN=${SEQ_LEN:-4096}
export MOE_GROUPED_GEMM=${MOE_GROUPED_GEMM:-false}
export COMMENT=${COMMENT:-baseline}

if [[ -z "${DATA_PATH}" || -z "${TOKENIZER_MODEL}" ]]; then
    echo "Error: set DATA_PATH and TOKENIZER_MODEL (edit this script or export them) before launching." >&2
    exit 1
fi

# Hand off to the generic single-node launcher; extra CLI args pass through to Megatron.
cd "${MZ_ROOT}"
bash ./interactive_benchmarking.sh "$@"
