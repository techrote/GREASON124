"""Matched pretrained LFM MoE REAP ordering experiment. One arm per process."""
import argparse, itertools, json, os, random, resource, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lfm_hooks import blocks, calibrate, compact
from reap_kernel import retain
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"perturbation-riddle-lab"))
import lfm_clause_v5 as clauses
from train import metrics,summarize

REPO="LiquidAI/LFM2.5-8B-A1B-Base"
REV="6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8"
ARMS=("stock","prune_only","prune_train","train_prune_fixed","train_prune_recalibrated","train_only")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--drop",type=float,default=.25,choices=(0,.25,.5,.75))
    p.add_argument("--n",type=int,default=8)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--tune",choices=("norms","router"),default="norms")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fixed-mask-file",type=Path)
    a=p.parse_args()
    torch.manual_seed(a.seed)
    tok=AutoTokenizer.from_pretrained(REPO,revision=REV,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(REPO,revision=REV,dtype=torch.bfloat16,
            trust_remote_code=False,low_cpu_mem_usage=True).eval()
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
        if a.fixed_mask_file is not None:
            prior=json.loads(a.fixed_mask_file.read_text())
            assert prior["model"]==REPO and prior["revision"]==REV and prior["seed"]==a.seed and prior["drop"]==a.drop
            assert prior["arm"]=="train_prune_fixed" and prior["masks"] and prior["calibration"]
            return prior["masks"],prior["calibration"]
        evidence=calibrate(m,[torch.tensor([enc[s]]) for s in sorted(cal_lines)])
        return [retain(np.asarray(r["score"]),a.drop,m.config.num_experts_per_tok).tolist() for r in evidence],evidence
    masks=evidence=None
    if a.arm in ("prune_only","prune_train","train_prune_fixed"):
        masks,evidence=mask()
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
    predictions={}
    clause_observations={}
    lat=[]
    with torch.inference_mode():
        for s in eval_lines:
            start=time.perf_counter()
            logits=forward([s])[0].tolist()
            predictions[s]=max(range(len(logits)),key=logits.__getitem__)
            clause_observations[s]=dict(prediction=predictions[s],logits=logits)
            lat.append(time.perf_counter()-start)
    results={}
    for k,s in cases.items():
        outcomes=Counter()
        scores=[]
        for q in s:
            preds=[]
            for w,p in q:
                guess,status=clauses.run_route(p,predictions)
                outcomes[status]+=1
                preds.append(guess)
            scores.append(metrics(preds,[w["gold"] for w,p in q],[w["cue"] for w,p in q]))
        results[k]={"quartets":len(s),**summarize(scores),"parse_outcomes":dict(outcomes)}
    # Score fact roles without blaming route reconstruction or duplication.
    def fact_scores(templates, cases):
        expected={}
        for pair in templates:
            for text in pair:
                normal=clauses.norm(text.format(a="N0001",b="N0002"))
                expected[normal]=int(text.index("{b}")<text.index("{a}"))
        notes={line for quartet in cases for _,parsed in quartet for line,*_ in parsed[1]
               if line.startswith(("Report one.","Report two."))}
        return dict(direction_correct=sum(predictions[s]==y for s,y in expected.items()),
                    direction_total=len(expected), untrusted_correct=sum(predictions[s]==2 for s in notes),
                    untrusted_total=len(notes))
    facts={k:fact_scores(grammar,cases[k]) for k,grammar in (("independent_A",clauses.NEW_A),("independent_B",clauses.NEW_B))}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(seed=a.seed,arm=a.arm,drop=a.drop,base_params=base,
       current_params=sum(t.numel() for t in m.parameters()),masks=masks,calibration=evidence,
       train_losses=losses,archived_mask_used=a.fixed_mask_file is not None,tune=a.tune,tuned_parameter_count=tuned_params,facts=facts,clause_observations=clause_observations,excluded_exact_overlap=overlap,results=results,
       unique_clause_latency_s=dict(p50=float(np.percentile(lat,50)),p95=float(np.percentile(lat,95))),
       process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       model=REPO,revision=REV),indent=2)+"\n")
if __name__=="__main__":
    main()
