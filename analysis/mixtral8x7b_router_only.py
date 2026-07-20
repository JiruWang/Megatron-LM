#!/usr/bin/env python
"""Router-only headroom probe on the PUBLIC Mixtral-8x7B-v0.1.

Freeze every parameter except the MoE routers (block_sparse_moe.gate) and train only the
routers on text. If the LM loss keeps dropping with experts frozen, even a well-trained
public MoE has routing headroom.
"""
import os, json, sys, itertools
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2,3")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "mistralai/Mixtral-8x7B-v0.1"
DATA = "/home/jiru/data/slimpajama/raw/slimpajama.jsonl"   # generic web text (unseen-ish)
SEQ = 2048
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
LR = 3e-5

tok = AutoTokenizer.from_pretrained(MODEL)
print("[load] loading Mixtral-8x7B across GPUs (bf16)...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="auto", attn_implementation="flash_attention_2")
model.config.use_cache = False
model.gradient_checkpointing_enable()

# Freeze everything except the routers (gates).
n_router, n_frozen = 0, 0
router_params = []
for name, p in model.named_parameters():
    if "mlp.gate." in name:   # MixtralSparseMoeBlock router (transformers names the block ".mlp")
        p.requires_grad = True; router_params.append(p); n_router += p.numel()
    else:
        p.requires_grad = False; n_frozen += p.numel()
print(f"[freeze] trainable router params={n_router}  frozen={n_frozen}", flush=True)
model.train()

# Build a stream of SEQ-length token windows from the jsonl.
def token_stream():
    buf = []
    with open(DATA) as f:
        for line in f:
            try:
                txt = json.loads(line).get("text", "")
            except Exception:
                continue
            if not txt:
                continue
            buf.extend(tok(txt, add_special_tokens=False)["input_ids"])
            while len(buf) >= SEQ + 1:
                yield buf[:SEQ + 1]
                buf = buf[SEQ + 1:]

stream = token_stream()
opt = torch.optim.Adam(router_params, lr=LR)
dev0 = next(model.parameters()).device

losses = []
for step in range(STEPS):
    ids = torch.tensor([next(stream)], dtype=torch.long, device=dev0)
    # HF CausalLM shifts labels internally; pass the same sequence for input and labels.
    out = model(input_ids=ids, labels=ids)
    loss = out.loss
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    losses.append(loss.item())
    if step < 5 or (step + 1) % 5 == 0:
        print(f"[step {step+1:3d}] lm_loss={loss.item():.4f}", flush=True)

import statistics as s
k = min(10, len(losses) // 2)
print(f"\n=== Mixtral-8x7B router-only ({STEPS} steps) ===")
print(f"first-{k} avg = {s.mean(losses[:k]):.4f}   last-{k} avg = {s.mean(losses[-k:]):.4f}   "
      f"drop = {s.mean(losses[:k]) - s.mean(losses[-k:]):+.4f}")
torch.save({"losses": losses, "n_router": n_router, "steps": STEPS, "lr": LR, "seq": SEQ},
           "/home/jiru/Megatron-LM-base/analysis/mixtral8x7b_router_only.pt")
print("[save] -> analysis/mixtral8x7b_router_only.pt")
