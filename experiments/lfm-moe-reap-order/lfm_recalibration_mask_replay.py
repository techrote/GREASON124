"""Matched pretrained LFM MoE REAP ordering experiment. One arm per process."""
import gc, hashlib, math, statistics, argparse, itertools, json, os, random, resource, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lfm_hooks import blocks, calibrate, compact
from reap_kernel import retain
from lfm_recalibration_language import DOCS, FRESH
from lfm_prune_language_probe import mem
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
    p.add_argument("--drop",type=float,default=.25,choices=(0,.25,.5,.75))
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--tune",choices=("norms","router"),default="norms")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archived-control",type=Path,required=True)
    a=p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert a.model_dir.name==REV
    assert a.arm=="train_prune_fixed" and a.tune=="router"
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
    batches=[torch.tensor([enc[s]]) for s in sorted(cal_lines)]
    token_digest=hashlib.sha256(json.dumps([t.tolist() for t in batches]).encode()).hexdigest()
    trace=[]
    handles=[b.register_forward_pre_hook(lambda *_args,i=i:trace.append(i)) for i,b in enumerate(blocks(m))]
    handles.append(m.model.embedding_norm.register_forward_pre_hook(lambda *_args:trace.append("output_norm")))
    with torch.inference_mode():
        m.model(input_ids=batches[0],use_cache=False)
    for hook in handles: hook.remove()
    assert trace==list(range(len(blocks(m))))+["output_norm"], trace
    def measure():
        evidence=calibrate(m,batches)
        keep=[retain(np.asarray(d["score"]),a.drop,m.config.num_experts_per_tok).tolist() for d in evidence]
        return dict(evidence=evidence,keep=keep)
    archival=json.loads(a.archived_control.read_text())
    assert token_digest==archival["summary"]["token_ids_sha256"]
    assert trace==archival["summary"]["route_order"]
    initial,repeat,after=(archival[k] for k in ("initial","repeat","after"))
    assert initial==repeat
    assert len(initial["keep"])==len(after["keep"])==22
    assert all(len(k)==16 for entry in (initial,after) for k in entry["keep"])
    print(json.dumps(dict(stage="archived_masks_validated",control_sha256=hashlib.sha256(a.archived_control.read_bytes()).hexdigest(),token_ids_sha256=token_digest)),flush=True)
    def forward(lines):
        return clauses.run_batch(m,enc,lines,label_ids,pad)
    before_train={n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad}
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
    six=[1.3219538927078247,1.228813886642456,1.317393183708191,0.9580200910568237,0.9729161858558655,1.2398200035095215]
    assert len(losses)==24 and all(abs(x-y)<1e-5 for x,y in zip(losses[3::4],six)), losses
    del params,master,opt
    def delta(before,after):
        return [dict(routed_block=i, keep_swaps=len(set(b)^set(c))//2,
                     hits_changed=sum(x!=y for x,y in zip(a0["hits"],a1["hits"])),
                     max_abs_score_delta=max(abs(x-y) for x,y in zip(a0["score"],a1["score"])))
                 for i,(a0,a1,b,c) in enumerate(zip(before["evidence"],after["evidence"],before["keep"],after["keep"]))]
    summary=dict(token_ids_sha256=token_digest,route_order=trace,calibration_rows=len(batches),updates=len(losses),
        paired_no_update=delta(initial,repeat),same_process_post_update=delta(repeat,after))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summary,initial=initial,repeat=repeat,after=after),indent=2)+"\n")
    print(json.dumps(dict(mask_scores=summary, mask_provenance='archived-matched-control', matched_training_checkpoints=losses[3::4]),indent=2))
    from torch.nn import functional as F
    def evaluate():
        details=[]
        with torch.inference_mode():
            for key,doc in DOCS+FRESH:
                ids=torch.tensor([tok.encode(doc,add_special_tokens=False)])
                h=m.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
                losses=[]
                for k in range(0,len(h),8):
                    hd=h[k:k+8]
                    losses.extend(F.cross_entropy(m.lm_head(hd).float(),ids[0,k+1:k+1+len(hd)],reduction="none").tolist())
                details.append(dict(id=key,tokens=len(losses),nll=sum(losses)))
                print(json.dumps(details[-1]),flush=True)
        core={k for k,_ in DOCS}
        def panel(d):
            n=sum(r["tokens"] for r in d)
            score=sum(r["nll"] for r in d)/n
            return dict(tokens=n,documents=len(d),nll=score,perplexity=math.exp(score))
        return dict(original=panel([d for d in details if d["id"] in core]),
                    fresh=panel([d for d in details if d["id"] not in core]),details=details)
    def snapshot():
        keep=[]
        for b in blocks(m):
            e=b.experts
            for obj,k in ((e,"gate_up_proj"),(e,"down_proj"),(b.gate,"weight"),
                          (b,"expert_bias"),(e,"num_experts"),(b.gate,"num_experts")):
                if hasattr(obj,k):keep.append((obj,k,getattr(obj,k)))
        return keep
    stable=snapshot()
    old_count=m.config.num_experts
    def one(label,mask):
        with torch.no_grad():compact(m,mask)
        try:
            print(json.dumps(dict(stage="compacted",label=label)),flush=True)
            receipt=evaluate()
            receipt["retained_params"]=sum(t.numel() for t in m.parameters())
            assert receipt["retained_params"]==4591598336
            receipt["mask_sha256"]=hashlib.sha256(json.dumps(mask).encode()).hexdigest()
            a.out.with_name(label+".json").write_text(json.dumps(receipt,indent=2)+"\n")
            print(json.dumps(dict(label=label,original=receipt["original"],fresh=receipt["fresh"],mask_sha256=receipt["mask_sha256"])),flush=True)
            return receipt
        finally:
            for obj,k,v in stable:setattr(obj,k,v)
            m.config.num_experts=old_count
            gc.collect()
    fixed=one("fixed",initial["keep"])
    recal=one("recalibrated",after["keep"])
    with torch.no_grad():
        for n,p in m.named_parameters():
            if n in before_train:p.copy_(before_train[n])
    base_result=one("prune-only",initial["keep"])
    assert fixed["mask_sha256"]==base_result["mask_sha256"]!=recal["mask_sha256"]
    assert all(fixed[k]["tokens"]==recal[k]["tokens"]==base_result[k]["tokens"] for k in ("original","fresh"))

if __name__=="__main__":main()
