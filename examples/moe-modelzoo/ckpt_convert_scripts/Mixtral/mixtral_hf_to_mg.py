"""
HF Mixtral-8x7B  ->  Megatron-Core (mcore) checkpoint.

Dev-branch-compatible converter, modelled on ModelZoo's deepseek_v2_hf_to_mg.py
(which properly initialises the distributed / process-group state that the
dev-branch GPTModel requires — the thing the legacy tools/checkpoint/convert.py
did NOT do, giving "Intra partial data parallel group is not initialized").

Reads HF weights directly from safetensors by weight_map (NO from_pretrained),
so the installed transformers version is irrelevant (fused-vs-classic module
layout does not matter — we read the on-disk classic keys directly).

Mixtral weight layout (classic HF keys, verified on disk):
  model.embed_tokens.weight
  model.layers.{i}.input_layernorm.weight
  model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
  model.layers.{i}.post_attention_layernorm.weight
  model.layers.{i}.block_sparse_moe.gate.weight
  model.layers.{i}.block_sparse_moe.experts.{e}.{w1,w2,w3}.weight   # w1=gate w3=up w2=down
  model.norm.weight ; lm_head.weight

mcore target paths (transformer_engine impl, from loader_mixtral_hf.py):
  embedding.word_embeddings.weight
  decoder.layers[i].self_attention.linear_qkv.layer_norm_weight   <- input_layernorm  (fused)
  decoder.layers[i].self_attention.linear_qkv.weight              <- GQA-fused [q;k;v]
  decoder.layers[i].self_attention.linear_proj.weight             <- o_proj
  decoder.layers[i].pre_mlp_layernorm.weight                      <- post_attention_layernorm
  decoder.layers[i].mlp.router.weight                             <- block_sparse_moe.gate
  decoder.layers[i].mlp.experts.local_experts[e].linear_fc1.weight <- cat[w1,w3]
  decoder.layers[i].mlp.experts.local_experts[e].linear_fc2.weight <- w2
  decoder.final_layernorm.weight ; output_layer.weight

Target parallelism: TP1/PP1/EP1 (single release checkpoint). Re-shard to any
TP/PP/EP (e.g. EP2 for 2-GPU router-only CPT) afterwards via the benchmarking
--ckpt-convert-save torch_dist step.
"""

import json
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from megatron.training import get_args
from megatron.training.arguments import parse_args, validate_args
from megatron.training.global_vars import set_global_variables
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.initialize import initialize_megatron
from model_provider import model_provider
from gpt_builders import gpt_builder

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def set_single_process_env(port="12355"):
    torch.manual_seed(1234)
    torch.cuda.manual_seed(1234)
    random.seed(1234)
    np.random.seed(1234)
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", port)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")


def add_extra_args(parser):
    parser.add_argument("--target-tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--target-pipeline-model-parallel-size", type=int, default=1)
    parser.add_argument("--target-expert-model-parallel-size", type=int, default=1)
    return parser


def load_tensor(key, weight_map, args):
    ckpt_file_path = os.path.join(args.load, weight_map[key])
    with safe_open(ckpt_file_path, framework="pt", device=0) as f:
        weight = f.get_tensor(key)
    return weight.bfloat16() if args.bf16 else (weight.half() if args.fp16 else weight)


def convert_ckpt_from_hf_to_megatron(mg_model, hf_index_path, args):
    print("Start copying weights (HF Mixtral -> mcore)")
    if args.bf16:
        mg_model = mg_model.bfloat16()
    elif args.fp16:
        mg_model = mg_model.half()

    with open(hf_index_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    # GQA qkv fuse dims
    tp = 1
    num_heads = args.num_attention_heads // tp
    num_query_groups = args.num_query_groups // tp
    num_q_per_group = num_heads // num_query_groups
    dim = args.kv_channels
    assert num_heads % num_query_groups == 0, (num_heads, num_query_groups)

    with torch.no_grad():
        mg_model.embedding.word_embeddings.weight.copy_(
            load_tensor("model.embed_tokens.weight", weight_map, args)
        )

        for i, mg_layer in enumerate(mg_model.decoder.layers):
            hf = f"model.layers.{i}"

            # ---- attention (fused qkv, TE input layernorm fused into linear_qkv) ----
            q = load_tensor(f"{hf}.self_attn.q_proj.weight", weight_map, args)
            k = load_tensor(f"{hf}.self_attn.k_proj.weight", weight_map, args)
            v = load_tensor(f"{hf}.self_attn.v_proj.weight", weight_map, args)
            qkv = torch.cat([
                q.reshape(num_query_groups, num_q_per_group * dim, -1),
                k.reshape(num_query_groups, dim, -1),
                v.reshape(num_query_groups, dim, -1),
            ], dim=1).reshape(-1, args.hidden_size)
            mg_layer.self_attention.linear_qkv.weight.copy_(qkv)
            mg_layer.self_attention.linear_qkv.layer_norm_weight.copy_(
                load_tensor(f"{hf}.input_layernorm.weight", weight_map, args)
            )
            mg_layer.self_attention.linear_proj.weight.copy_(
                load_tensor(f"{hf}.self_attn.o_proj.weight", weight_map, args)
            )

            # ---- MoE (all Mixtral layers are MoE; no dense, no shared experts) ----
            mg_layer.pre_mlp_layernorm.weight.copy_(
                load_tensor(f"{hf}.post_attention_layernorm.weight", weight_map, args)
            )
            mg_layer.mlp.router.weight.copy_(
                load_tensor(f"{hf}.block_sparse_moe.gate.weight", weight_map, args)
            )
            for e in range(args.num_experts):
                be = f"{hf}.block_sparse_moe.experts.{e}"
                w1 = load_tensor(f"{be}.w1.weight", weight_map, args)  # gate
                w3 = load_tensor(f"{be}.w3.weight", weight_map, args)  # up
                w2 = load_tensor(f"{be}.w2.weight", weight_map, args)  # down
                fc1 = torch.cat([w1, w3], dim=0)
                if args.moe_grouped_gemm:
                    getattr(mg_layer.mlp.experts.linear_fc1, f"weight{e}").copy_(fc1)
                    getattr(mg_layer.mlp.experts.linear_fc2, f"weight{e}").copy_(w2)
                else:
                    expert = getattr(mg_layer.mlp.experts.local_experts, str(e))
                    expert.linear_fc1.weight.copy_(fc1)
                    expert.linear_fc2.weight.copy_(w2)

        mg_model.decoder.final_layernorm.weight.copy_(
            load_tensor("model.norm.weight", weight_map, args)
        )
        mg_model.output_layer.weight.copy_(
            load_tensor("lm_head.weight", weight_map, args)
        )
    print("Done copying weights")


def save_state_dict(args, model, checkpoint_name):
    state_dict = {"args": args, "checkpoint_version": 3.0, "iteration": 0, "model": model}
    os.makedirs(os.path.dirname(checkpoint_name), exist_ok=True)
    print(f"Saving model checkpoint to: {checkpoint_name}")
    torch.save(state_dict, checkpoint_name)


def save_mg_model(mg_model, args):
    print("Start saving (TP1/PP1/EP1 release checkpoint)")
    args.tensor_model_parallel_size = args.target_tensor_model_parallel_size
    args.pipeline_model_parallel_size = args.target_pipeline_model_parallel_size
    args.expert_model_parallel_size = args.target_expert_model_parallel_size
    assert (args.tensor_model_parallel_size == 1
            and args.pipeline_model_parallel_size == 1
            and args.expert_model_parallel_size == 1), \
        "This converter only writes TP1/PP1/EP1; re-shard to EP2 with the torch_dist step."

    os.makedirs(args.save, exist_ok=True)
    os.system("cp -rf " + args.load + "/config*.json " + args.save)
    os.system("cp -rf " + args.load + "/tokenizer* " + args.save)
    with open(os.path.join(args.save, "latest_checkpointed_iteration.txt"), "w") as f:
        f.write("release")

    full_model = mg_model.state_dict_for_save_checkpoint()
    for key in list(full_model.keys()):
        if full_model[key] is None:
            full_model.pop(key)

    checkpoint_name = get_checkpoint_name(args.save, iteration=0, release=True)
    save_state_dict(args, full_model, checkpoint_name)
    print(f"Megatron model saved to {args.save}")


def main():
    # dev-branch: parse args + set globals BEFORE initialize_megatron (which
    # only does distributed/mpu init and expects globals via get_args()).
    args = parse_args(add_extra_args)
    validate_args(args)
    set_global_variables(args)
    initialize_megatron()  # sets up process groups -> fixes "partial DP group not initialized"
    args = get_args()
    mg_model = model_provider(gpt_builder, pre_process=True, post_process=True)
    hf_index_path = os.path.join(args.load, "model.safetensors.index.json")
    convert_ckpt_from_hf_to_megatron(mg_model, hf_index_path, args)
    save_mg_model(mg_model, args)


if __name__ == "__main__":
    set_single_process_env()
    main()
