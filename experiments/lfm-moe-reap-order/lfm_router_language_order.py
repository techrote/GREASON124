"""Matched pretrained LFM MoE REAP ordering experiment. One arm per process."""
import hashlib, math, statistics, argparse, itertools, json, os, random, resource, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lfm_hooks import blocks, calibrate, compact
from reap_kernel import retain
from lfm_prune_language_probe import DOCS, mem
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"perturbation-riddle-lab"))
import lfm_clause_v5 as clauses
from train import metrics,summarize

REPO="LiquidAI/LFM2.5-8B-A1B-Base"
REV="6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8"
ARMS=("stock","prune_only","prune_train","train_prune_fixed","train_prune_recalibrated","train_only")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--mask-file",type=Path,required=True)
    p.add_argument("--drop",type=float,default=.25,choices=(0,.25,.5,.75))
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--tune",choices=("norms","router"),default="norms")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert a.model_dir.name==REV
    assert a.arm in ("prune_train","train_prune_fixed")
    t0=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(a.model_dir,local_files_only=True,dtype=torch.bfloat16,
            trust_remote_code=False,low_cpu_mem_usage=True).eval()
    load_time=time.perf_counter()-t0;load_mem=mem()
    m.set_experts_implementation("eager")
    # Keep activation memory and updates comparable across arms. This is
    # narrow task post-training of the model's final output RMSNorm and last feed-forward RMSNorm, not full FT.
    for t in m.parameters(): t.requires_grad_(False)
    for t in m.model.embedding_norm.parameters(): t.requires_grad_(True)
    if a.tune == "router":
        # The two deepest selected routers see gradients; earlier experts stay frozen.
        for block in blocks(m)[-2:]:
            block.gate.weight.requires_grad_(True)
    else:
        for t in m.model.layers[-1].ffn_norm.parameters(): t.requires_grad_(True)
    if not any(t.requires_grad for t in m.parameters()):
        raise RuntimeError("Trainable norm absent")
    source=clauses.training()
    development=sorted(source)
    order=list(range(len(development)))
    random.Random(a.seed).shuffle(order)
    cal_lines={development[i] for i in order[:32]}
    train_lines=[development[i] for i in order[32:]]
    assert len(train_lines)>0
    suite=clauses.test_rows(a.n)
    cases={k:[[(w,clauses.extract(w["prompt"])) for w in q["worlds"]] for q in rows]
           for k,rows in suite.items() if k in ("match","compound","independent_A","independent_B")}
    eval_lines=sorted({c[0] for s in cases.values() for q in s for _,w in q for c in w[1]})
    # Previous V5 development texts may appear in reference (not blind) splits.
    independent={c[0] for k,s in cases.items() if k.startswith("independent") for q in s for _,w in q for c in w[1]}
    overlap=sorted(set(source)&independent)
    if overlap:
        train_lines=[s for s in train_lines if s not in independent]
        cal_lines-=independent
    enc,label_ids=clauses.make_encoder(tok,sorted(set(development)|set(eval_lines)))
    pad=tok.pad_token_id or tok.eos_token_id
    if pad is None: raise ValueError("No padding token")
    base=sum(t.numel() for t in m.parameters())
    def mask():
        evidence=calibrate(m,[torch.tensor([enc[s]]) for s in sorted(cal_lines)])
        return [retain(np.asarray(r["score"]),a.drop,m.config.num_experts_per_tok).tolist() for r in evidence],evidence
    masks=evidence=None
    payload=a.mask_file.read_bytes()
    mask_hash=hashlib.sha256(payload).hexdigest()
    spec=json.loads(payload)
    assert spec["revision"]==REV and spec["model"]==REPO and spec["drop"]==a.drop
    masks=spec["masks"]
    if a.arm in ("prune_only","prune_train") and a.drop:
        compact(m,masks)
    def forward(lines):
        return clauses.run_batch(m,enc,lines,label_ids,pad)
    losses=[]
    tuned_params=sum(t.numel() for t in m.parameters() if t.requires_grad)
    if a.arm in ("prune_train","train_prune_fixed","train_prune_recalibrated","train_only"):
        params=[w for w in m.parameters() if w.requires_grad]
        # Keep FP32 master optimization for a small BF16 norm.
        master=[torch.nn.Parameter(w.detach().float()) for w in params]
        opt=torch.optim.AdamW(master,lr=.003)
        for s in itertools.islice(itertools.cycle(train_lines),a.steps):
            opt.zero_grad(set_to_none=True)
            for w in params: w.grad=None
            y=torch.tensor([source[s]])
            loss=torch.nn.functional.cross_entropy(forward([s]),y)
            loss.backward()
            for w,p in zip(params,master): p.grad=w.grad.float()
            opt.step()
            with torch.no_grad():
                for w,p in zip(params,master): w.copy_(p)
            losses.append(float(loss.detach()))
            if len(losses)%4==0: print(json.dumps(dict(step=len(losses),loss=losses[-1])),flush=True)
    if a.arm=="train_prune_recalibrated":
        masks,evidence=mask()
    if a.arm.startswith("train_prune") and a.drop:
        compact(m,masks)
    import torch.nn.functional as F
    compact_mem=mem()
    retained=sum(t.numel() for t in m.parameters())
    times=[];detail=[]
    with torch.inference_mode():
        # Warm both arms using identical shapes. No decode claim from prefill timing.
        for _ in range(2):
            x=torch.tensor([tok.encode(DOCS[0][1],add_special_tokens=False)])
            m.model(input_ids=x,use_cache=False)
        warm_mem=mem()
        for k,doc in DOCS:
            ids=torch.tensor([tok.encode(doc,add_special_tokens=False)])
            lt=time.perf_counter()
            h=m.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
            elapsed=time.perf_counter()-lt
            # Score literal next tokens, no multiple-choice format and no floor.
            loss=[]
            for i in range(0,len(h),8):
                hd=h[i:i+8]
                logits=m.lm_head(hd).float()
                loss.extend(F.cross_entropy(logits,ids[0,i+1:i+1+len(hd)],reduction="none").tolist())
            detail.append(dict(id=k,tokens=len(loss),nll=sum(loss),prefill_seconds=elapsed))
            times.append(elapsed)
            print(json.dumps({"arm":a.arm,"doc":detail[-1]}),flush=True)
    nll=sum(r["nll"] for r in detail); tokens=sum(r["tokens"] for r in detail)
    report=dict(seed=a.seed,drop=a.drop,training_losses=losses,tuned_parameter_count=tuned_params, masked_calibration_sha256=mask_hash,arm=a.arm,revision=REV,base_params=base,retained_params=retained,
                nominal_bf16_bytes=retained*2,active_top_k=m.config.num_experts_per_tok,
                load_seconds=load_time,
                load_memory=load_mem,post_compact_memory=compact_mem,warm_memory=warm_mem,end_memory=mem(),
                warm_prefill_p50_s=statistics.median(times),heldout_mean_nll=nll/tokens,
                perplexity=math.exp(nll/tokens),scored_tokens=tokens,documents=detail)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="documents"},indent=2))
if __name__=="__main__":main()
