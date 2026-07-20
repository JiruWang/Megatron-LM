#!/usr/bin/env python
"""Compare router token->expert selection between two OLMoE-0924 checkpoints.

Same blend-derived 4096-token input (fixed seed). Forward-only; captures every
layer's top-8 selected experts at both checkpoints and reports per-layer overlap.
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import numpy as np, torch
import sentencepiece as spm
from transformers import AutoTokenizer, AutoModelForCausalLM
from megatron.core.datasets.indexed_dataset import IndexedDataset

HUB = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots"
CKPTS = [("step25000-104B", "9a1652621aead9261ed960984cedc57544566828"),
         ("step1100000-4613B", "3e1d4f9bf5de6e853f27dd82d68db205d231dfab")]
TOK_SNAP = f"{HUB}/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MIX_SPM = "/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"
DATA = "/home/jiru/data/olmoe_mix/megatron/dclm_0000_0019_text_document"
SEQ, SEED = 4096, 1234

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
print(f"[data] {SEQ} tokens from {len(docs)} docs")

def get_selections(snap):
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16,
                                                 attn_implementation="flash_attention_2").cuda()
    model.eval()
    L = model.config.num_hidden_layers
    sel = [None]*L; hs=[]
    def mk(l):
        def hook(_m,_i,out): sel[l] = out[2].detach().cpu()   # top-8 indices [T,8]
        return hook
    for l in range(L): hs.append(model.model.layers[l].mlp.gate.register_forward_hook(mk(l)))
    with torch.no_grad():
        model(input_ids)
    for h in hs: h.remove()
    del model; torch.cuda.empty_cache()
    return sel  # list of [T,8]

selA = get_selections(f"{HUB}/{CKPTS[0][1]}"); print(f"[ok] captured {CKPTS[0][0]}")
selB = get_selections(f"{HUB}/{CKPTS[1][1]}"); print(f"[ok] captured {CKPTS[1][0]}\n")

L = len(selA); T = SEQ
print(f"comparing {CKPTS[0][0]}  vs  {CKPTS[1][0]}")
print(f"{'layer':>5} {'top8_overlap':>13} {'top1_same':>10} {'set_changed%':>12}")
rows=[]
for l in range(L):
    A, B = selA[l], selB[l]                      # [T,8]
    # per-token overlap = |setA ∩ setB| / 8
    ov = torch.zeros(T)
    for t in range(T):
        ov[t] = len(set(A[t].tolist()) & set(B[t].tolist()))
    overlap = (ov/8).mean().item()
    top1 = (A[:,0]==B[:,0]).float().mean().item()          # top-1 (highest weight) same
    set_changed = (ov<8).float().mean().item()             # token whose top-8 set changed at all
    rows.append((l, overlap, top1, set_changed))
    print(f"{l:>5} {overlap:>12.3f} {top1:>10.3f} {set_changed*100:>11.1f}%")

ov_all = np.mean([r[1] for r in rows]); t1=np.mean([r[2] for r in rows])
print(f"\n[avg over layers] top8 overlap={ov_all:.3f}  top1 same={t1:.3f}")
torch.save({"ckptA":CKPTS[0][0],"ckptB":CKPTS[1][0],"rows":rows,"docs":docs},
           "/home/jiru/Megatron-LM-base/analysis/olmoe_routing_change_25k_vs_1100k.pt")
print("[save] -> analysis/olmoe_routing_change_25k_vs_1100k.pt")
