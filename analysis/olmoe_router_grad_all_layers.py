#!/usr/bin/env python
"""Per-layer router gradient conflict for OLMoE-1B-7B-0924 (step25000-tokens104B).

For EVERY layer's router linear (z = x @ W.T), the per-token weight-matrix gradient is
G_t = outer(grad_z_t, x_t) in [E, d]; the actual update is G_sum = sum_t G_t = grad_z.T @ x.
The per-token alignment a_t = cos(G_t, G_sum) is computed WITHOUT materialising [T,E,d],
using  <G_t, G_sum> = grad_z_t . G_sum . x_t  and  ||G_t|| = ||grad_z_t|| * ||x_t||.
Reports, per layer, the fraction of tokens with a_t < 0 (harmed by the batch update).
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import numpy as np, torch
import sentencepiece as spm
from transformers import AutoTokenizer, AutoModelForCausalLM
from megatron.core.datasets.indexed_dataset import IndexedDataset

SNAP = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/9a1652621aead9261ed960984cedc57544566828"
TOK_SNAP = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MIX_SPM = "/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"
DATA = "/home/jiru/data/olmoe_mix/megatron/dclm_0000_0019_text_document"
SEQ, SEED = 4096, 1234
OUT = "/home/jiru/Megatron-LM-base/analysis/olmoe_step25000_all_layers_alignment.pt"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# --- 1. Same 4096-token input from blend (seed-reproducible) ---
sp = spm.SentencePieceProcessor(model_file=MIX_SPM)
otok = AutoTokenizer.from_pretrained(TOK_SNAP)
ds = IndexedDataset(DATA)
ids_all, docs = [], []
while len(ids_all) < SEQ + 1:
    i = random.randrange(len(ds))
    t = otok(sp.decode([int(x) for x in ds[i]]), add_special_tokens=False)["input_ids"]
    if len(t) < 16:
        continue
    ids_all.extend(t); docs.append(i)
input_ids = torch.tensor(ids_all[:SEQ], dtype=torch.long).unsqueeze(0).cuda()
print(f"[data] {SEQ} tokens from {len(docs)} docs")

# --- 2. Model ---
model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda()
model.eval()
L = model.config.num_hidden_layers
print(f"[model] layers={L}, experts={model.config.num_experts}, topk={model.config.num_experts_per_tok}")

# --- 3. Hook EVERY layer's router: capture logits (retain grad) + input x ---
cap = [dict() for _ in range(L)]
hs = []
def make_hook(l):
    def hook(_m, inp, out):
        logits = out[0]
        logits.retain_grad()
        cap[l]["logits"] = logits
        cap[l]["x"] = inp[0].detach()
    return hook
for l in range(L):
    hs.append(model.model.layers[l].mlp.gate.register_forward_hook(make_hook(l)))

torch.cuda.reset_peak_memory_stats()
loss = model(input_ids, labels=input_ids).loss
loss.backward()
for h in hs: h.remove()
peak = torch.cuda.max_memory_allocated() / 1e9
print(f"[run] loss={loss.item():.4f}  peak={peak:.1f} GB\n")

# --- 4. Per-layer alignment (factorised, no [T,E,d] materialisation) ---
rows = []
print(f"{'layer':>5} {'valid':>6} {'harmed%':>8} {'mean_a':>9} {'median_a':>9} {'|G_sum|':>9}")
for l in range(L):
    gz = cap[l]["logits"].grad.detach().float().cpu()   # [T, E]
    x  = cap[l]["x"].float().cpu()                       # [T, d]
    tok_norm = gz.norm(dim=1) * x.norm(dim=1)            # ||G_t||_F  [T]
    valid = tok_norm > 1e-12
    G_sum = gz.T @ x                                     # [E, d]
    G_sum_norm = G_sum.norm()
    num = ((gz @ G_sum) * x).sum(dim=1)                 # <G_t, G_sum>  [T]
    align = num / (tok_norm * G_sum_norm + 1e-12)
    av = align[valid]
    harmed = (av < 0).float().mean().item()
    rows.append(dict(layer=l, valid=int(valid.sum()), harmed=harmed,
                     mean=av.mean().item(), median=av.median().item(),
                     gsum_norm=G_sum_norm.item()))
    print(f"{l:>5} {int(valid.sum()):>6} {harmed*100:>7.2f}% {av.mean().item():>9.4f} "
          f"{av.median().item():>9.4f} {G_sum_norm.item():>9.4f}")

hr = [r["harmed"] for r in rows]
print(f"\n[summary] harmed ratio across layers: min={min(hr)*100:.2f}% "
      f"max={max(hr)*100:.2f}% mean={sum(hr)/len(hr)*100:.2f}%")
torch.save({"rows": rows, "checkpoint": "OLMoE-1B-7B-0924 step25000-tokens104B",
            "docs_used": docs, "loss": loss.item(), "peak_mem_GB": peak}, OUT)
print("[save] ->", OUT)
