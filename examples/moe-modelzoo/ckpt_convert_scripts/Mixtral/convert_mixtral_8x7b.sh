#!/usr/bin/env bash
# HF Mixtral-8x7B -> Megatron-Core (TP1/PP1/EP1 release checkpoint).
# Reads weights directly from safetensors (no from_pretrained), so the installed
# transformers version is irrelevant. Re-shard to EP2/torch_dist afterwards for
# training. Mirrors ckpt_convert_scripts/DeepSeek-V2 layout.
set -e

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export NVTE_FUSED_ATTN=1

WORKSPACE=$(dirname "$(readlink -f "$0")")
# repo root = .../examples/moe-modelzoo/ckpt_convert_scripts/Mixtral -> up 4
MEGATRON_PATH=${MEGATRON_PATH:-$(readlink -f "${WORKSPACE}/../../../..")}
export PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH}
PY=${PY:-python}

# HuggingFace Mixtral-8x7B-v0.1 checkpoint dir (config.json + *.safetensors + tokenizer.model)
SOURCE_CKPT_PATH=${SOURCE_CKPT_PATH:?"set SOURCE_CKPT_PATH to the HF Mixtral-8x7B dir"}
TARGET_CKPT_PATH=${TARGET_CKPT_PATH:?"set TARGET_CKPT_PATH for the mcore checkpoint"}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-${SOURCE_CKPT_PATH}/tokenizer.model}

mkdir -p "$TARGET_CKPT_PATH"

# ---- Mixtral-8x7B architecture ----
NUM_LAYERS=32
HIDDEN_SIZE=4096
FFN_HIDDEN_SIZE=14336
NUM_ATTN_HEADS=32
NUM_QUERY_GROUPS=8          # GQA
KV_CHANNELS=128             # 4096/32
NUM_EXPERTS=8
ROUTER_TOPK=2
ROPE_THETA=1000000          # Mixtral uses theta=1e6, FULL rotary
SEQ_LEN=4096
MAX_POS=32768

$PY ${WORKSPACE}/mixtral_hf_to_mg.py \
  --target-tensor-model-parallel-size 1 \
  --target-pipeline-model-parallel-size 1 \
  --target-expert-model-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --use-mcore-models \
  --use-cpu-initialization \
  --micro-batch-size 1 \
  --disable-bias-linear \
  --no-bias-swiglu-fusion \
  --no-rope-fusion \
  --transformer-impl transformer_engine \
  --num-layers ${NUM_LAYERS} \
  --hidden-size ${HIDDEN_SIZE} \
  --ffn-hidden-size ${FFN_HIDDEN_SIZE} \
  --num-attention-heads ${NUM_ATTN_HEADS} \
  --group-query-attention \
  --num-query-groups ${NUM_QUERY_GROUPS} \
  --kv-channels ${KV_CHANNELS} \
  --seq-length ${SEQ_LEN} \
  --max-position-embeddings ${MAX_POS} \
  --position-embedding-type rope \
  --rotary-base ${ROPE_THETA} \
  --normalization RMSNorm \
  --norm-epsilon 1e-5 \
  --swiglu \
  --untie-embeddings-and-output-weights \
  --make-vocab-size-divisible-by 128 \
  --num-experts ${NUM_EXPERTS} \
  --moe-router-topk ${ROUTER_TOPK} \
  --moe-router-load-balancing-type aux_loss \
  --moe-token-dispatcher-type alltoall \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --tokenizer-type Llama2Tokenizer \
  --tokenizer-model ${TOKENIZER_MODEL} \
  --load ${SOURCE_CKPT_PATH} \
  --save ${TARGET_CKPT_PATH} \
  --save-interval 1 \
  --bf16
