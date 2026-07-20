#!/usr/bin/env python
"""Probe last-layer router gradients of OLMoE-1B-7B-0924 (step25000-tokens104B).

Pipeline:
  1. Draw random document(s) from the OLMoE-mix Megatron blend, decode them back to
     text with the Mixtral/Llama2 tokenizer they were built with, then re-tokenize
     with OLMoE's own tokenizer and take a 4096-token segment (correct OLMoE input).
  2. Run a full forward + backward (pure LM cross-entropy loss, no optimizer).
  3. Record the per-token gradient on the LAST layer's router (gate) logits: [4096, 64].
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never hit the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import numpy as np, torch
import sentencepiece as spm
from transformers import AutoTokenizer, AutoModelForCausalLM
from megatron.core.datasets.indexed_dataset import IndexedDataset

SNAP = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/9a1652621aead9261ed960984cedc57544566828"
# The step25000 snapshot ships weights only; the tokenizer lives in the `main` snapshot
# (identical across all OLMoE-0924 revisions).
TOK_SNAP = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MIX_SPM = "/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"
DATA = "/home/jiru/data/olmoe_mix/megatron/dclm_0000_0019_text_document"
SEQ, SEED = 4096, 1234
OUT = "/home/jiru/Megatron-LM-base/analysis/olmoe_step25000_last_router_grad.pt"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# --- 1. Build a 4096-token OLMoE input from blend text ---
sp = spm.SentencePieceProcessor(model_file=MIX_SPM)
otok = AutoTokenizer.from_pretrained(TOK_SNAP)
ds = IndexedDataset(DATA)

olmoe_ids, docs_used = [], []
while len(olmoe_ids) < SEQ + 1:
    i = random.randrange(len(ds))
    text = sp.decode([int(x) for x in ds[i]])
    ids = otok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < 16:
        continue
    olmoe_ids.extend(ids)
    docs_used.append(i)
input_ids = torch.tensor(olmoe_ids[:SEQ], dtype=torch.long).unsqueeze(0).cuda()
print(f"[data] built {SEQ} OLMoE tokens from {len(docs_used)} blend doc(s): {docs_used[:8]}")

# --- 2. Load model (bf16) ---
try:
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2").cuda()
    attn = "flash_attention_2"
except Exception as e:
    print("[warn] flash_attention_2 failed -> sdpa:", str(e)[:120])
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    attn = "sdpa"
model.eval()  # dropout is 0 anyway; gradients still flow through weights
L = model.config.num_hidden_layers
print(f"[model] loaded, attn={attn}, layers={L}, experts={model.config.num_experts}, topk={model.config.num_experts_per_tok}")

# --- 3. Hook the last layer's router (gate) to capture per-token router weights + grad ---
# OlmoeTopKRouter.forward returns (router_logits[T,64], router_scores[T,top_k], router_indices[T,top_k]);
# router_scores are the actual per-token weights applied to the selected experts.
cap = {}
def hook(_m, inp, out):
    logits, scores, idx = out
    logits.retain_grad(); scores.retain_grad()
    # inp[0] is x: the hidden state fed into the router linear (z = x @ W.T), shape [T, d].
    cap.update(logits=logits, scores=scores, idx=idx, x=inp[0].detach())
h = model.model.layers[-1].mlp.gate.register_forward_hook(hook)

torch.cuda.reset_peak_memory_stats()
loss = model(input_ids, labels=input_ids).loss
loss.backward()
h.remove()

logits = cap["logits"]                              # [T, E=64] router logits z (last layer)
scores = cap["scores"]                              # [T, 8]  router weights (top-k), per token
idx = cap["idx"]                                    # [T, 8]  selected expert ids
grad_z = logits.grad.detach().float().cpu()         # [T, E]  dL/d(router_logits)  <-- record this
x = cap["x"].float().cpu()                           # [T, d]  router input          <-- record this
scores_grad = scores.grad.detach().float().cpu()    # [T, 8]  (activation grad, for reference)
peak = torch.cuda.max_memory_allocated() / 1e9

# Per-token router-weight-matrix gradient is reconstructable as outer(grad_z[t], x[t]) -> [E, d];
# summing over tokens gives the fused dL/dW that the backward kernel accumulates.
print(f"[run] loss={loss.item():.4f}  grad_z={tuple(grad_z.shape)}  x={tuple(x.shape)}")
print(f"[run] PEAK CUDA MEM = {peak:.1f} GB")
print(f"[chk] full dL/dW = grad_z.T @ x -> {tuple((grad_z.T @ x).shape)} (per-token: outer(grad_z[t], x[t]))")
gzn = grad_z.norm(dim=-1)
print(f"[grad_z] per-token L2 norm: mean={gzn.mean():.3e} min={gzn.min():.3e} max={gzn.max():.3e}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.save({
    "checkpoint": "OLMoE-1B-7B-0924 step25000-tokens104B",
    "snapshot": os.path.basename(SNAP),
    "layer_index": L - 1,
    "attn_impl": attn,
    "input_ids": input_ids.cpu(),                       # [1, T]
    # --- the two quantities to reconstruct per-token router-weight gradients ---
    "grad_z": grad_z,                                   # [T, E]  dL/d(router_logits)
    "x": x,                                             # [T, d]  router input hidden state
    # per-token dL/dW[t] = outer(grad_z[t], x[t]) -> [E, d];  total dL/dW = grad_z.T @ x
    # --- extras for reference ---
    "router_weights_topk": scores.detach().float().cpu(),  # [T, 8]
    "router_weights_grad_topk": scores_grad,               # [T, 8]
    "selected_experts": idx.cpu(),                         # [T, 8]
    "router_logits": logits.detach().float().cpu(),        # [T, E]
    "loss": loss.item(),
    "docs_used": docs_used,
    "peak_mem_GB": peak,
}, OUT)
print("[save] ->", OUT)
