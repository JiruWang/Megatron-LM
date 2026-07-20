#!/usr/bin/env python
"""Loss-projection router at OLMoE-0924 step25000, last layer.

For each token, replace the last layer's MoE output with a single expert e (weight 1),
replay the tail (final norm + lm_head), and measure that token's next-token CE loss
l_{t,e}. The loss-projection router selects, per token, the top-8 experts with the
LOWEST l_{t,e} (the experts that give better loss). Then, using the actual LM-loss
gradient (grad_z, x), recompute each expert's per-token-set gradient and harmed ratio
H'_e under this loss-projection assignment, and compare to the real router.
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import numpy as np, torch, torch.nn.functional as F
import sentencepiece as spm
from transformers import AutoTokenizer, AutoModelForCausalLM
from megatron.core.datasets.indexed_dataset import IndexedDataset

HUB = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots"
SNAP = f"{HUB}/9a1652621aead9261ed960984cedc57544566828"   # step25000-104B
TOK_SNAP = f"{HUB}/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MIX_SPM = "/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model"
DATA = "/home/jiru/data/olmoe_mix/megatron/dclm_0000_0019_text_document"
SEQ, SEED = 4096, 1234
OUT = "/home/jiru/Megatron-LM-base/analysis/olmoe_step25000_loss_projection.pt"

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

model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda()
model.eval()
last = model.model.layers[-1]

# hooks: capture grad_z + actual selection (gate), and residual/moe_in (post_attention_layernorm)
cap = {}
def gate_hook(_m, _i, out):
    out[0].retain_grad(); cap["logits"] = out[0]; cap["sel"] = out[2]
def pln_hook(_m, inp, out):
    cap["residual"] = inp[0].detach(); cap["moe_in"] = out.detach()
h1 = last.mlp.gate.register_forward_hook(gate_hook)
h2 = last.post_attention_layernorm.register_forward_hook(pln_hook)
loss = model(input_ids, labels=input_ids).loss
loss.backward(); h1.remove(); h2.remove()
print(f"[fwd] actual model loss = {loss.item():.4f}")

grad_z = cap["logits"].grad.detach().float().cpu()   # [T,64]
sel_act = cap["sel"].cpu()                             # [T,8] actual top-8
residual = cap["residual"][0]                          # [T,2048]
moe_in   = cap["moe_in"][0]                            # [T,2048] = x
x = moe_in.float().cpu()
T, E = grad_z.shape
labels = input_ids[0, 1:]                              # next-token labels for pos 0..T-2
Tv = T - 1

# --- per-expert single-expert loss l_{t,e} via tail replay (no grad) ---
experts = last.mlp.experts
norm = model.model.norm; lm_head = model.lm_head
ell = torch.empty(Tv, E)
with torch.no_grad():
    for e in range(E):
        gu = F.linear(moe_in, experts.gate_up_proj[e])          # [T, 2*inter]
        gate, up = gu.chunk(2, dim=-1)
        eo = F.linear(experts.act_fn(gate) * up, experts.down_proj[e])   # [T,2048]
        hid = residual + eo                                      # weight-1 single expert
        logit = lm_head(norm(hid))                              # [T, vocab]
        ell[:, e] = F.cross_entropy(logit[:-1].float(), labels, reduction="none").cpu()
        if e % 16 == 0: print(f"  [replay] expert {e}/{E}")

# --- loss-projection router: top-8 lowest-loss experts per token ---
sel_proj = ell.topk(8, dim=1, largest=False).indices      # [Tv,8]
best1 = ell.min(dim=1).values                              # best single-expert loss
# single-expert loss averaged over selected experts (actual vs projection)
def mean_sel_loss(sel):
    return ell.gather(1, sel[:Tv]).mean().item()
print(f"\n[loss] actual model (8-expert combo) loss = {loss.item():.4f}")
print(f"[loss] mean best single-expert loss        = {best1.mean().item():.4f}")
print(f"[loss] mean l over ACTUAL top-8 experts    = {mean_sel_loss(sel_act):.4f}")
print(f"[loss] mean l over PROJ   top-8 experts    = {mean_sel_loss(sel_proj):.4f}")
# overlap between actual and loss-projection selection
ov = torch.tensor([len(set(sel_act[t].tolist()) & set(sel_proj[t].tolist())) for t in range(Tv)]).float()
print(f"[sel]  actual vs proj top-8 overlap = {(ov/8).mean().item():.3f}")

# --- per-expert gradient + harmed ratio under BOTH assignments ---
def per_expert(sel, tag):
    gz = grad_z[:Tv]; xv = x[:Tv]
    M = torch.zeros(Tv, E); M.scatter_(1, sel[:Tv], 1.0)
    G = (M * gz).T @ xv                                    # [E,2048]
    xn = xv.norm(dim=1, keepdim=True); Gn = G.norm(dim=1, keepdim=True)
    a = torch.sign(gz) * ((xv @ G.T) / (xn * Gn.T + 1e-12))
    harmed = (a < 0).float() * M
    He = harmed.sum(0) / M.sum(0).clamp(min=1)
    load = M.sum(0)
    print(f"[{tag}] H_e mean={He.mean():.3f} median={He.median():.3f} "
          f"load-wt={(He*load).sum()/load.sum():.3f} | global harmed={harmed.sum().item()/M.sum().item():.4f}")
    return dict(He=He, load=load, G_e_sum=G)

print()
res_act  = per_expert(sel_act,  "actual-router")
res_proj = per_expert(sel_proj, "loss-proj-router")

torch.save({"ell": ell, "sel_actual": sel_act, "sel_projection": sel_proj,
            "grad_z": grad_z, "x": x, "model_loss": loss.item(),
            "actual": res_act, "projection": res_proj, "docs": docs}, OUT)
print("\n[save] ->", OUT)
