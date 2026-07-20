#!/usr/bin/env python
"""Oracle (loss-projection) routing vs normal routing on PIQA (common-sense).

Multiple-choice loglikelihood eval. For each candidate continuation we score
log P(continuation | context). Two routings at the LAST layer:
  - normal:  the model's own top-8 experts.
  - oracle:  per continuation position, the top-8 experts (by single-expert CE on the
             GOLD next token) -- a hindsight upper bound -- combined with the router's
             own softmax weights. Only the scored continuation positions are rerouted.
Reports acc / acc_norm for both.
"""
import os, sys, random
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
sys.path.insert(0, "/home/jiru/Megatron-LM-base")
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

HUB = "/home/jiru/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots"
SNAP = f"{HUB}/9a1652621aead9261ed960984cedc57544566828"      # step25000-104B
TOK_SNAP = f"{HUB}/6d84c48581ece794365f2b8e9cfb043c68ade9c5"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1838
TOPK = 8

tok = AutoTokenizer.from_pretrained(TOK_SNAP)
model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16,
                                             attn_implementation="flash_attention_2").cuda().eval()
last = model.model.layers[-1]; experts = last.mlp.experts
norm = model.model.norm; lm_head = model.lm_head
E = model.config.num_experts

cap = {}
def gate_hook(_m,_i,out): cap["logits"] = out[0].detach()
def pln_hook(_m,inp,out): cap["residual"] = inp[0].detach(); cap["moe_in"] = out.detach()
last.mlp.gate.register_forward_hook(gate_hook)
last.post_attention_layernorm.register_forward_hook(pln_hook)

@torch.no_grad()
def all_expert_out(moe_in):                                   # moe_in [n,2048] -> [E,n,2048]
    gu = torch.einsum('nd,ekd->enk', moe_in, experts.gate_up_proj)   # [E,n,2*inter]
    gate, up = gu.chunk(2, dim=-1)
    h = experts.act_fn(gate) * up
    return torch.einsum('eni,edi->end', h, experts.down_proj)        # [E,n,2048]

@torch.no_grad()
def score(ctx_ids, cont_ids):
    ids = torch.tensor(ctx_ids + cont_ids, dtype=torch.long, device="cuda").unsqueeze(0)
    out = model(ids)                                          # fills cap; normal logits
    T = ids.shape[1]; c0 = len(ctx_ids)
    pos = torch.arange(c0-1, T-1, device="cuda")              # positions predicting cont tokens
    gold = ids[0, c0:T]                                       # [n] gold continuation tokens
    # --- normal LL ---
    nl = model.model.norm  # already applied inside model; use model output logits
    logits_n = out.logits[0, pos].float()                    # [n, vocab]
    ll_normal = torch.log_softmax(logits_n, -1).gather(1, gold[:,None]).sum().item()
    # --- oracle: reroute only the scored positions at last layer ---
    resid = cap["residual"][0, pos]                          # [n,2048]
    moe_in = cap["moe_in"][0, pos]                           # [n,2048]
    w = torch.softmax(cap["logits"][pos].float(), -1)        # [n,E] router weights
    Eo = all_expert_out(moe_in)                              # [E,n,2048]
    # single-expert loss l[n,E] on gold next token
    hid = resid.unsqueeze(0) + Eo                            # [E,n,2048]
    lg = lm_head(norm(hid)).float()                          # [E,n,vocab]
    ll_e = torch.log_softmax(lg, -1).gather(2, gold.view(1,-1,1).expand(E,-1,1)).squeeze(-1)  # [E,n]
    ell = -ll_e.T                                            # [n,E] CE loss
    top = ell.topk(TOPK, dim=1, largest=False).indices       # [n,TOPK] oracle experts
    mask = torch.zeros(len(pos), E, device="cuda").scatter_(1, top, 1.0)
    wsel = (w * mask).to(Eo.dtype)                           # keep router weights on oracle experts
    oracle_out = torch.einsum('ne,end->nd', wsel, Eo)        # [n,2048]
    logits_o = lm_head(norm(resid + oracle_out)).float()     # [n,vocab]
    ll_oracle = torch.log_softmax(logits_o, -1).gather(1, gold[:,None]).sum().item()
    return ll_normal, ll_oracle, len(cont_ids)

ds = load_dataset("baber/piqa", split="validation")
random.seed(0); idxs = list(range(len(ds)))[:N]
cn=cnn=co=con=0
for j,i in enumerate(idxs):
    d = ds[i]; goal=d["goal"]; sols=[d["sol1"], d["sol2"]]; y=int(d["label"])
    ctx = tok(goal, add_special_tokens=False)["input_ids"]
    lln=[]; llo=[]; ln=[]
    for s in sols:
        cont = tok(" "+s, add_special_tokens=False)["input_ids"]
        a,b,L = score(ctx, cont); lln.append(a); llo.append(b); ln.append(L)
    # acc (raw LL) and acc_norm (per-token)
    cn  += int(max(range(2), key=lambda k: lln[k])==y)
    cnn += int(max(range(2), key=lambda k: lln[k]/ln[k])==y)
    co  += int(max(range(2), key=lambda k: llo[k])==y)
    con += int(max(range(2), key=lambda k: llo[k]/ln[k])==y)
    if (j+1)%200==0: print(f"  {j+1}/{len(idxs)}  normal_acc={cn/(j+1):.3f} oracle_acc={co/(j+1):.3f}")

n=len(idxs)
print(f"\n=== PIQA (n={n}), OLMoE-0924 step25000-104B, oracle=last-layer loss-projection ===")
print(f"normal  : acc={cn/n:.4f}  acc_norm={cnn/n:.4f}")
print(f"oracle  : acc={co/n:.4f}  acc_norm={con/n:.4f}")
print(f"delta   : acc {(co-cn)/n:+.4f}  acc_norm {(con-cnn)/n:+.4f}")
