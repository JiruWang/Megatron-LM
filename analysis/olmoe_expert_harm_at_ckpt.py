#!/usr/bin/env python
"""Per-expert harmed ratio H_e at a given OLMoE-0924 checkpoint (last layer).

Same blend-derived 4096-token input (fixed seed) as the step25000 run, so results
are directly comparable across checkpoints.

Usage: python olmoe_expert_harm_at_ckpt.py <snapshot_hash> <tag>
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import numpy as np, torch
import sentencepiece as spm
from transformers import AutoTokenizer, AutoModelForCausalLM
from megatron.core.datasets.indexed_dataset import IndexedDataset

HASH = sys.argv[1] if len(sys.argv) > 1 else "3e1d4f9bf5de6e853f27dd82d68db205d231dfab"
TAG  = sys.argv[2] if len(sys.argv) > 2 else "step1100000-tokens4613B"
HUB = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots"
SNAP = f"{HUB}/{HASH}"
TOK_SNAP = f"{HUB}/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MIX_SPM = "/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"
DATA = "/home/jiru/data/olmoe_mix/megatron/dclm_0000_0019_text_document"
SEQ, SEED = 4096, 1234
OUT = f"/home/jiru/Megatron-LM-base/analysis/olmoe_{TAG}_expert_harmed.pt"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
sp = spm.SentencePieceProcessor(model_file=MIX_SPM)
otok = AutoTokenizer.from_pretrained(TOK_SNAP)
ds = IndexedDataset(DATA)
ids_all, docs = [], []
while len(ids_all) < SEQ + 1:
    i = random.randrange(len(ds))
    t = otok(sp.decode([int(v) for v in ds[i]]), add_special_tokens=False)["input_ids"]
    if len(t) < 16: continue
    ids_all.extend(t); docs.append(i)
input_ids = torch.tensor(ids_all[:SEQ], dtype=torch.long).unsqueeze(0).cuda()
print(f"[data] {SEQ} tokens from {len(docs)} docs (same seed as step25000)")

model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda()
model.eval()
L = model.config.num_hidden_layers

cap = {}
def hook(_m, inp, out):
    out[0].retain_grad()
    cap.update(logits=out[0], sel=out[2], x=inp[0].detach())
h = model.model.layers[-1].mlp.gate.register_forward_hook(hook)
loss = model(input_ids, labels=input_ids).loss
loss.backward(); h.remove()
print(f"[run] ckpt={TAG}  loss={loss.item():.4f}")

gz  = cap["logits"].grad.detach().float().cpu()   # [T,64]
x   = cap["x"].float().cpu()                        # [T,2048]
sel = cap["sel"].cpu()                              # [T,8]
T, E = gz.shape
M = torch.zeros(T, E); M.scatter_(1, sel, 1.0)
G_e_sum = (M * gz).T @ x                             # [64,2048]

xn = x.norm(dim=1, keepdim=True); Gn = G_e_sum.norm(dim=1, keepdim=True)
cos_xG = (x @ G_e_sum.T) / (xn * Gn.T + 1e-12)      # [T,64]
a = torch.sign(gz) * cos_xG                          # a_{t,e}
harmed = (a < 0).float() * M
He = harmed.sum(0) / M.sum(0).clamp(min=1)          # [64]
load = M.sum(0)

print(f"[H_e] min={He.min():.3f} max={He.max():.3f} mean={He.mean():.3f} median={He.median():.3f}")
print(f"[H_e] load-weighted mean={(He*load).sum()/load.sum():.3f}")
print(f"[global] harmed assignment pairs = {harmed.sum().item()/M.sum().item():.4f} "
      f"({int(harmed.sum())}/{int(M.sum())})")
torch.save({"tag": TAG, "H_e": He, "expert_load": load, "G_e_sum_norm": G_e_sum.norm(dim=1),
            "loss": loss.item(), "docs_used": docs}, OUT)
print("[save] ->", OUT)
