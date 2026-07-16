#!/bin/bash
# One-click launch for Mixtral-8x2B pretraining on a SINGLE node (non-docker, torchrun).
#
# Mirrors run_mixtral_8x22B.sh but sized for the small 8x2B model: with EP=8 and
# TP=PP=CP=1 it fits on one 8-GPU node (the NNODES=8 in runtime.conf is a
# benchmarking-scale default, not required for a functional run).
#
# Defaults train on the full OLMoE-mix-0924 blend (same weights as the 8x247M runs).
# Launch:
#   bash best_practice/mixtral/run_mixtral_8x2b.sh
# Preview the command without launching:
#   DRY_RUN=1 bash best_practice/mixtral/run_mixtral_8x2b.sh
# Quick single-source smoke test (fast index build), e.g.:
#   DATA_PATH=$DATA_DIR/dclm_0000_0019_text_document SEQ_LEN=1024 GBS=16 \
#     CUDA_VISIBLE_DEVICES=2,6 GPUS_PER_NODE=2 EP=2 \
#     bash best_practice/mixtral/run_mixtral_8x2b.sh --exit-interval 5 --eval-iters 0
set -euo pipefail

# Resolve the modelzoo root (examples/moe-modelzoo), two levels up from this script.
MZ_ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

# --- Model selection ---
export MODEL=Mixtral-8x2B

# --- Data / tokenizer ---
# Directory holding the Megatron-preprocessed OLMoE-mix shards (*_text_document.{bin,idx}).
DATA_DIR=${DATA_DIR:-/home/jiru/data/olmoe_mix/megatron}
# Full OLMoE-mix-0924 blend ("weight prefix ..."), matching the 8x247M runs.
export DATA_PATH=${DATA_PATH:-"0.3796 ${DATA_DIR}/dclm_0000_0019_text_document \
    0.3796 ${DATA_DIR}/dclm_0020_0039_text_document \
    0.1898 ${DATA_DIR}/dclm_0040_0049_text_document \
    0.0248 ${DATA_DIR}/starcoder_text_document \
    0.014 ${DATA_DIR}/pes2o_text_document \
    0.0031 ${DATA_DIR}/open_web_math_text_document \
    0.0031 ${DATA_DIR}/algebraic_stack_text_document \
    0.0009 ${DATA_DIR}/wiki_text_document"}
export TOKENIZER_MODEL=${TOKENIZER_MODEL:-"/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"}

# --- Paths / logging ---
# MEGATRON_PATH defaults to the repo root inside interactive_benchmarking.sh (left unset).
export CLUSTER=${CLUSTER:-template}
export OUTPUT_PATH=${OUTPUT_PATH:-"${MZ_ROOT}/outputs/${MODEL}"}
# Writable sample-index cache (the yaml default ${WORKSPACE}/data_cache expands to an
# unwritable /data_cache because WORKSPACE is not exported, so override it here).
DATA_CACHE_PATH=${DATA_CACHE_PATH:-"${OUTPUT_PATH}/data_cache"}
export WANDB_PROJECT=${WANDB_PROJECT:-"mixtral-8x2b"}
# WandB logs online when WANDB_API_KEY is set (e.g. exported in ~/.bashrc); otherwise
# disable it explicitly, since the launcher would otherwise fall back to a bad placeholder key.
if [[ -z "${WANDB_API_KEY:-}" ]]; then
    export WANDB_MODE=${WANDB_MODE:-disabled}
fi

# --- Training params (single node) ---
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export NNODES=${NNODES:-1}                     # 8x2B fits on 1 node (EP8 = 8 GPUs)
export PRETRAIN=1                              # train from scratch
export MBS=${MBS:-2}
export GBS=${GBS:-256}
export SEQ_LEN=${SEQ_LEN:-4096}
export MOE_GROUPED_GEMM=${MOE_GROUPED_GEMM:-false}
export COMMENT=${COMMENT:-baseline}

mkdir -p "${OUTPUT_PATH}" "${DATA_CACHE_PATH}"

# Hand off to the generic single-node launcher. Our --data-cache-path overrides the
# yaml default; extra CLI args ("$@") come last so callers can override anything.
cd "${MZ_ROOT}"
bash ./interactive_benchmarking.sh --data-cache-path "${DATA_CACHE_PATH}" "$@"
