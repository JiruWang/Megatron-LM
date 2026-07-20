#!/bin/bash
# One-click launch for Mixtral-Base-247M pretraining on a SINGLE node (non-docker, torchrun).
#
# A DENSE model: each MLP has a single expert FFN (ffn 2048 = 1/8 of the 8x247M MoE) that runs on 2 GPUs
# with EP=2 (TP=PP=CP=1, 4 experts/GPU). Batch/layers come from runtime.conf's row.
#
# Defaults train on the full OLMoE-mix-0924 blend (same weights as the reference runs).
# Launch:
#   bash best_practice/mixtral/run_mixtral_8x247m.sh
# Preview the command without launching:
#   DRY_RUN=1 bash best_practice/mixtral/run_mixtral_8x247m.sh
set -euo pipefail

# Resolve the modelzoo root (examples/moe-modelzoo), two levels up from this script.
MZ_ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

# --- Model selection ---
export MODEL=Mixtral-Base-247M

# --- Data / tokenizer ---
# Directory holding the Megatron-preprocessed OLMoE-mix shards (*_text_document.{bin,idx}).
DATA_DIR=${DATA_DIR:-/home/jiru/data/olmoe_mix/megatron}
# Full OLMoE-mix-0924 blend ("weight prefix ..."), matching the reference 8x247M runs.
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
export WANDB_PROJECT=${WANDB_PROJECT:-"mixtral-base-247m"}
# WandB logs online when WANDB_API_KEY is set (e.g. exported in ~/.bashrc); otherwise
# disable it explicitly, since the launcher would otherwise fall back to a bad placeholder key.
if [[ -z "${WANDB_API_KEY:-}" ]]; then
    export WANDB_MODE=${WANDB_MODE:-disabled}
fi

# --- Training params (single node, 2 GPUs, EP=2) ---
export GPUS_PER_NODE=${GPUS_PER_NODE:-2}
export NNODES=${NNODES:-1}
export PRETRAIN=1                              # train from scratch
export SEQ_LEN=${SEQ_LEN:-4096}
export COMMENT=${COMMENT:-baseline}
# EP/MBS/GBS/layers come from runtime.conf's Mixtral-Base-247M row (EP=2, MBS=4, GBS=768).

mkdir -p "${OUTPUT_PATH}" "${DATA_CACHE_PATH}"

# Hand off to the generic single-node launcher. Our --data-cache-path overrides the
# yaml default; extra CLI args ("$@") come last so callers can override anything.
cd "${MZ_ROOT}"
bash ./interactive_benchmarking.sh --data-cache-path "${DATA_CACHE_PATH}" "$@"
