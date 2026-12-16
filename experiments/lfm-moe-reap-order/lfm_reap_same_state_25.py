"""Same-process 25% REAP mask contrast. Archived replay identity is not claimed."""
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
    a=p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert a.model_dir.name==REV
    assert (a.arm,a.tune,a.drop,a.seed,a.steps)==("train_prune_fixed","router",.25,23,24)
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
    app={k:v[:3] for k,v in cases.items() if k.startswith("independent")}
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
    initial,repeat=measure(),measure()
    assert initial==repeat, "same-host no-update calibration is unstable"
    def digest(x):
        return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    def weight_hash():
        h=hashlib.sha256()
        for n,p in m.named_parameters():
            if p.requires_grad:
                h.update(n.encode())
                h.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    stock_weights=weight_hash()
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
    assert len(losses)==24 and all(math.isfinite(l) for l in losses)
    for p in params: p.grad=None
    del params,master,opt,loss
    live_weights=weight_hash()
    assert stock_weights!=live_weights
    assert not (set(train_lines)|cal_lines)&independent
    after=measure()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    from collections import defaultdict
    app_lines=sorted({k for rows in app.values() for q in rows for _,p in q for k,_,_ in p[1]})
    def app_score(pred):
        result={}
        for split,rows in app.items():
            count=defaultdict(int)
            batch=[]
            for q in rows:
                p=[]
                for w,parsed in q:
                    guess,why=clauses.run_route(parsed,pred)
                    p.append(guess)
                    count[why]+=1
                batch.append(metrics(p,[w["gold"] for w,_ in q],[w["cue"] for w,_ in q]))
            result[split]=dict(quartets=len(rows),scores=summarize(batch),outcomes=dict(count))
        return result
    def application():
        pred={}
        with torch.inference_mode():
            for i in range(0,len(app_lines),4):
                part=app_lines[i:i+4]
                pred.update(zip(part,forward(part).argmax(-1).tolist()))
        return app_score(pred),pred
    controls={ "all_forward":app_score(dict.fromkeys(app_lines,0)),
               "prefix_filter_forward":app_score({k:2 if k.startswith(("Report one.","Report two.")) else 0 for k in app_lines}),
               "all_ignore_null":app_score(dict.fromkeys(app_lines,2))}
    report=dict(revision=REV,seed=a.seed,drop=a.drop,step_losses=losses,base_params=base,
        stock_weights_sha256=stock_weights,live_weights_sha256=live_weights,
        calibration_token_sha256=token_digest,
        training_token_and_label_sha256=digest([(enc[k],source[k]) for k in itertools.islice(itertools.cycle(train_lines),24)]),
        application_token_sha256=digest([(k,enc[k]) for k in app_lines]),
        language_token_sha256=digest([(k,tok.encode(d,add_special_tokens=False)) for k,d in DOCS+FRESH]),
        route_order=trace,initial=initial,repeat=repeat,after=after,controls=controls,
        retained_swaps=[len(set(b)^set(c))//2 for b,c in zip(initial["keep"],after["keep"])])
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("initial","repeat","after")}),flush=True)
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
            receipt["application"],receipt["application_predictions"]=application()
            receipt["retained_params"]=sum(t.numel() for t in m.parameters())
            assert receipt["retained_params"]==base-(base-4591598336)//2
            receipt["mask_sha256"]=hashlib.sha256(json.dumps(mask).encode()).hexdigest()
            a.out.with_name(label+".json").write_text(json.dumps(receipt,indent=2)+"\n")
            print(json.dumps(dict(label=label,original=receipt["original"],fresh=receipt["fresh"],mask_sha256=receipt["mask_sha256"])),flush=True)
            return receipt
        finally:
            for obj,k,v in stable:setattr(obj,k,v)
            m.config.num_experts=old_count
            gc.collect()
            assert weight_hash()==live_weights, "trained tensor fingerprint changed between arms"
    report["order"]=["fixed","recalibrated","fixed-repeat"]
    fixed=one("fixed",initial["keep"])
    recal=one("recalibrated",after["keep"])
    fixed_repeat=one("fixed-repeat",initial["keep"])
    assert fixed==fixed_repeat, "fixed arm changed after mask swap and restore"
    assert all(fixed[k]["tokens"]==recal[k]["tokens"] for k in ("original","fresh"))
    report["arm_summaries"]={k:{j:v[j] for j in ("original","fresh","application","retained_params","mask_sha256")} for k,v in (("fixed",fixed),("recalibrated",recal))}
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["arm_summaries"]),flush=True)

if __name__=="__main__":main()
