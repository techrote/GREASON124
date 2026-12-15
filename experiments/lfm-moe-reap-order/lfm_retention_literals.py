"""Preregister exact next-completion retention tasks for real MoE REAP."""
import argparse, json, random, time, resource
from collections import Counter
from pathlib import Path

REPO="LiquidAI/LFM2.5-8B-A1B-Base"
REV="6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8"
PAIRS=(("pear","plum"),("gold","silver"),("oak","pine"),("salt","sugar"),
       ("linen","silk"),("iron","copper"),("north","south"),("red","blue"),
       ("map","key"),("spoon","fork"),("paper","glass"),("soup","bread"))
PAIR_DEV=(("owl","goat"),("moss","fern"),("dog","cat"),("aqua","pink"),
          ("rice","flour"),("card","rope"),("bell","pipe"),("horse","crow"))
def cases(seed, train=False):
    rng=random.Random(seed)
    data={}
    fig=[]
    for i in range(12):
        a,b=rng.sample(range(3,10),2)
        p=f"Arithmetic worked examples:\n1 + 2 = 3\n6 + 3 = 9\n{a} + {b} ="
        fig.append((f"add-{i}",p,str(a+b),str(a+b+(-1 if i%2 else 1))))
    data["one_digit_addition"]=fig
    q=PAIR_DEV if train else PAIRS
    facts=[]; ords=[]
    for i,(left,right) in enumerate(q):
        for flip in (False,True):
            good,bad=(right,left) if flip else (left,right)
            if i%2:
                lines=f"An unverified note lists {bad}. The confirmed entry lists {good}."
            else:
                lines=f"The confirmed entry lists {good}. An unverified note lists {bad}."
            facts.append((f"record-{i}-{int(flip)}",lines+"\nThe item in the confirmed entry is",good,bad))
            order=f"Recorded route: first {good}, then {bad}."
            ords.append((f"first-{i}-{int(flip)}",order+"\nThe first place on the route is",good,bad))
    data["trusted_record"]=facts;data["first_in_explicit_list"]=ords
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--eval-seed",type=int,default=616)
    p.add_argument("--train-seed",type=int,default=319)
    p.add_argument("--arm",choices=("stock","train_only","prune_only","prune_train","train_prune_fixed","train_prune_recalibrated"),default="stock")
    p.add_argument("--drop",type=float,choices=(0,.25,.5,.75),default=0)
    p.add_argument("--steps",type=int,default=16)
    args=p.parse_args()
    import torch, torch.nn.functional as F
    import numpy as np
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from lfm_hooks import compact,calibrate,blocks
    from reap_kernel import retain
    torch.manual_seed(616);torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.bfloat16,
           trust_remote_code=False,low_cpu_mem_usage=True).eval()
    m.set_experts_implementation("eager")
    m.requires_grad_(False)
    for block in blocks(m)[-2:]:block.gate.weight.requires_grad_(True)
    for t in m.model.embedding_norm.parameters():t.requires_grad_(True)
    print(json.dumps({"loaded":REPO,"revision":REV,"arm":args.arm}),flush=True)
    start=time.monotonic()
    def enc(x):return tok.encode(x,add_special_tokens=False)
    def score(rows):
        out=[]
        for ident,prompt,good,bad in rows:
            full=[enc(prompt+" "+c) for c in (good,bad)]
            prompt_ids=enc(prompt)
            assert all(q[:len(prompt_ids)]==prompt_ids for q in full), (ident,prompt)
            start=len(prompt_ids)
            while start<min(map(len,full)) and full[0][start]==full[1][start]:start+=1
            if all(len(q)==start+1 for q in full):
                h=m.model(input_ids=torch.tensor([full[0][:start]]),use_cache=False).last_hidden_state[:,-1]
                ids=torch.tensor([q[-1] for q in full])
                vals=F.linear(h,m.lm_head.weight.index_select(0,ids))[0].float()
            else:
                # Separately score full discriminating suffixes on uneven token
                # lengths; the normalized likelihood is a distinct diagnostic.
                vals=[]
                for seq in full:
                    if len(seq)==start:raise ValueError(f"identical or nested completion at {ident}")
                    x=torch.tensor([seq])
                    h=m.model(input_ids=x,use_cache=False).last_hidden_state[0,start-1:len(seq)-1]
                    logits=m.lm_head(h).float()
                    lp=F.log_softmax(logits,-1)[torch.arange(len(seq)-start),x[0,start:]]
                    vals.append(lp.mean())
                vals=torch.stack(vals)
            out.append(vals)
        return torch.stack(out)
    train=[row for k,r in cases(args.train_seed,True).items() if k=="trusted_record" for row in r]
    calibration=[
      "A deserted observatory watched the clouds drift offshore.",
      "If the lever is disabled, its status light remains amber.",
      "Mira found a copper dial, but ignored the disused switch.",
      "Question: Which of two letters comes first? Answer: A.",
      "The thermometer reports ten degrees. The paper claims eleven.",
      "The clerk filed an inventory under a label, not a number.",
      "Five crates were loaded and two were removed. Three remained.",
      "The visitor arrived after lunch and before the performance.",
      "The notice was issued on Thursday and was retracted on Friday.",
      "Only the approved list identifies the fleet's destinations.",
      "In this catalogue the textiles appear before the ceramics.",
      "The record distinguishes observations from hypotheses.",
    ]
    def mask():
        ev=calibrate(m,[torch.tensor([tok.encode(s,add_special_tokens=False)]) for s in calibration])
        return [retain(np.asarray(r["score"]),args.drop,m.config.num_experts_per_tok).tolist() for r in ev],ev
    masks=cal=None
    if args.arm in {"prune_only","prune_train","train_prune_fixed"}:masks,cal=mask()
    if args.arm in {"prune_only","prune_train"} and args.drop:compact(m,masks)
    train_steps=[]
    if args.arm in {"train_only","prune_train","train_prune_fixed","train_prune_recalibrated"}:
        params=[t for t in m.parameters() if t.requires_grad]
        master=[torch.nn.Parameter(t.detach().float()) for t in params]
        opt=torch.optim.AdamW(master,lr=.003)
        random.Random(args.train_seed).shuffle(train)
        for i in range(args.steps):
            opt.zero_grad(set_to_none=True)
            for t in params:t.grad=None
            s=score([train[i%len(train)]])
            loss=F.softplus(s[0,1]-s[0,0]);loss.backward()
            with torch.no_grad():
                for t,q in zip(params,master):
                    if t.grad is None:raise RuntimeError("selected router had no gradient")
                    q.grad=t.grad.float()
                opt.step()
                for t,q in zip(params,master):t.copy_(q)
            train_steps.append(float(loss.detach()))
    if args.arm=="train_prune_recalibrated":masks,cal=mask()
    if args.arm.startswith("train_prune") and args.drop:compact(m,masks)
    summaries={}
    with torch.inference_mode():
        for k,rows in cases(args.eval_seed).items():
            observations=[]
            print(json.dumps({"scoring":k,"count":len(rows)}),flush=True)
            for i in range(0,len(rows),2):
                chunk=rows[i:i+2];t=time.perf_counter()
                scores=score(chunk).tolist()
                span=(time.perf_counter()-t)/len(chunk)
                for row,s in zip(chunk,scores):
                    ident,prompt,good,bad=row
                    observations.append(dict(id=ident,prompt=prompt,correct_text=good,alternative=bad,
                        margin=s[0]-s[1],correct=s[0]>s[1],batch_amortized_s=span))
            paired=None if k=="one_digit_addition" else sum(x["correct"] and y["correct"] for x,y in zip(observations[::2],observations[1::2]))
            count=sum(o["correct"] for o in observations)
            summaries[k]=dict(correct=count,total=len(observations),paired=paired,passes_stock_gate=count/len(observations)>=.75 and (paired is None or paired*2/len(observations)>=.75),observations=observations)
            args.out.parent.mkdir(exist_ok=True,parents=True)
            args.out.with_suffix(".partial.json").write_text(json.dumps(summaries,indent=2)+"\n")
            print(json.dumps({"finished":k,"correct":count,"total":len(observations),"paired":paired}),flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    result=dict(model=REPO,revision=REV,arm=args.arm,drop=args.drop,
                train_steps=train_steps,seed=args.eval_seed,active_top_k=m.config.num_experts_per_tok,
                retained_parameters=sum(t.numel() for t in m.parameters()),masks=masks,
                inference_and_optional_tune_seconds=time.monotonic()-start,
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,tasks=summaries)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:{q:v for q,v in s.items() if q!="observations"} for k,s in summaries.items()},indent=2))
if __name__=="__main__":
    main()
