"""Matched answer-only and paired-objective GPT-2 experiments."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from riddles import LABELS, read_rows, validate

BASE = "openai-community/gpt2"
REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SPLITS = ("train","dev","lexical","transfer")

def metrics(p, y, cue):
    ok = [a == b for a,b in zip(p,y)]
    proof = sum(ok[i] and ok[j] and p[i] != p[j] for i,j in ((0,2),(1,3)))
    hold = sum(ok[i] and ok[j] and p[i] == p[j] for i,j in ((0,1),(2,3)))
    return dict(accuracy=sum(ok)/4, strict_flip=proof/2, strict_hold=hold/2, quartet=float(all(ok)),
                cue_conflict=sum(ok[i] for i in range(4) if y[i]!=cue[i])/2,
                follows_cue=sum(a==b for a,b in zip(p,cue))/4,
                spurious_flip=sum(p[i]!=p[j] for i,j in ((0,1),(2,3)))/2)

def summarize(rows):
    keys = rows[0].keys()
    return {k:round(sum(r[k] for r in rows)/len(rows),6) for k in keys}

def pair_terms(z, labels, margin):
    # z = [quartet, proof×nuisance cell, answer choice], labels in matching order.
    preferred = z.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    counterpart = labels[:, [2,3,0,1]]
    opposed = z.gather(-1,counterpart.unsqueeze(-1)).squeeze(-1)
    flip = F.relu(margin - (preferred - opposed)).mean()
    p = F.softmax(z, dim=-1)
    hold = (p[:,[0,2]] - p[:,[1,3]]).square().sum(-1).mean()
    return flip, hold

def encode(rows, tok, limit):
    for row in rows:
        for world in row["worlds"]:
            prompt = world["prompt"]
            ids = tok.encode(prompt,add_special_tokens=False)
            if not ids or len(ids) > limit:
                raise ValueError(f"{row['id']} has {len(ids)} tokens, limit is {limit}; refusing truncation")
            world["ids"] = ids

def answer_tokens(tok):
    prefix = tok.encode("Answer:",add_special_tokens=False)
    ids = []
    for letter in LABELS:
        seq = tok.encode("Answer: " + letter,add_special_tokens=False)
        if seq[:-1] != prefix:
            raise ValueError(f"' {letter}' is not a single answer token on this tokenizer")
        ids.append(seq[-1])
    if len(set(ids)) != 4:
        raise ValueError("answer tokens must be distinct")
    return ids

def forward(model, rows, device, pad, ans_ids):
    examples = [w for row in rows for w in row["worlds"]]
    lens = [len(w["ids"]) for w in examples]
    maxlen = max(lens)
    x = torch.tensor([w["ids"] + [pad]*(maxlen-n) for w,n in zip(examples,lens)],device=device)
    lengths = torch.tensor(lens,device=device)
    mask = torch.arange(maxlen,device=device).unsqueeze(0) < lengths.unsqueeze(1)
    # Call GPT-2's transformer directly so the vocabulary head only runs at the
    # answer position; no [batch,time,vocab] tensor is needed.
    states = model.transformer(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    h = states[torch.arange(len(lens),device=device), lengths-1]
    ix = torch.tensor(ans_ids,device=device)
    z = F.linear(h, model.lm_head.weight.index_select(0,ix)).float().reshape(-1,4,4)
    y = torch.tensor([LABELS.index(w["answer"]) for w in examples],device=device).reshape(-1,4)
    return z,y

def evaluate(model, rows, device, pad, ans_ids, batch):
    model.eval()
    with torch.inference_mode():
        return [v for i in range(0,len(rows),batch)
                for v in forward(model,rows[i:i+batch],device,pad,ans_ids)[0].argmax(-1).cpu().tolist()]

def score(rows, predictions, path):
    if len(rows) != len(predictions):
        raise ValueError("incomplete predictions")
    grouped = defaultdict(list)
    records = []
    for row,p in zip(rows,predictions):
        y = [LABELS.index(w["answer"]) for w in row["worlds"]]
        cue = [LABELS.index(w["cue"]) for w in row["worlds"]]
        s = metrics(p,y,cue)
        grouped["all"].append(s)
        grouped["depth_"+str(row["depth"])].append(s)
        grouped["skin_"+row["skin"]].append(s)
        records.append(dict(id=row["id"], pred="".join(LABELS[j] for j in p),
                            gold="".join(LABELS[j] for j in y), cue="".join(LABELS[j] for j in cue), **s))
    Path(path).write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in records))
    return {k:{"quartets":len(v), **summarize(v)} for k,v in sorted(grouped.items())}

def bootstrap_delta(out, split, key):
    left=read_rows(out/f"answer_only-{split}.jsonl")
    right=read_rows(out/f"paired-{split}.jsonl")
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("prediction files do not align")
    diff=[b[key]-a[key] for a,b in zip(left,right)]
    rng=random.Random(997)
    draws=sorted(sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(1200))
    return [round(draws[i],6) for i in (30,1169)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--model",default=BASE,help="GPT-2-compatible stock or approved local fine-tune")
    p.add_argument("--revision",help="required for other remote models; use the exact commit SHA")
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--batch",type=int,default=2,help="quartets per step")
    p.add_argument("--max-tokens",type=int,default=256)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--lr",type=float,default=4e-5)
    p.add_argument("--flip-weight",type=float,default=.5)
    p.add_argument("--hold-weight",type=float,default=.5)
    p.add_argument("--margin",type=float,default=1.)
    p.add_argument("--last-blocks",type=int,default=0,help="0 trains all; otherwise train just last N GPT-2 blocks, final LN and readout (tied embeddings remain frozen)")
    p.add_argument("--device",default="auto")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--smoke-random-tiny",action="store_true",help="random tiny GPT-2 with the same tokenizer; plumbing only")
    p.add_argument("--save-checkpoints",action="store_true")
    a=p.parse_args()
    if min(a.steps,a.batch,a.max_tokens,a.threads)<1 or a.last_blocks<0:
        p.error("steps, batch, max-tokens and threads must be positive; last-blocks must not be negative")
    if any(not math.isfinite(x) for x in [a.lr,a.flip_weight,a.hold_weight,a.margin]) or min(a.flip_weight,a.hold_weight,a.margin)<0 or a.lr<=0:
        p.error("invalid loss weights, margin or learning rate")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("output must be empty (refusing to overwrite runs)")
    local = Path(a.model).is_dir()
    if not local and a.model != BASE and not a.revision:
        p.error("pin the full commit for another remote GPT-2 model")
    if a.revision and not local and (len(a.revision)!=40 or any(c not in '0123456789abcdef' for c in a.revision.lower())):
        p.error("remote revision must be a full 40-character commit SHA")
    revision = a.revision or (REV if a.model==BASE else None)
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    tok=AutoTokenizer.from_pretrained(a.model,revision=revision,trust_remote_code=False)
    cfg=AutoConfig.from_pretrained(a.model,revision=revision,trust_remote_code=False)
    if cfg.model_type!="gpt2":
        p.error("only GPT-2 is supported; other models can still generate candidate prose")
    if a.max_tokens > cfg.n_positions:
        p.error("max-tokens exceeds model context")
    ans=answer_tokens(tok)
    pad=tok.eos_token_id
    if pad is None:
        p.error("tokenizer must provide eos_token_id for masked padding")
    data={s:read_rows(a.data/f"{s}.jsonl") for s in SPLITS}
    seen=set()
    dataset_seeds=set()
    for s,rows in data.items():
        if not rows:
            raise ValueError(f"empty split {s}")
        for row in rows:
            validate(row)
            if row["split"]!=s or row["id"] in seen or (s!="train" and "editorial" in row):
                raise ValueError("cross-split quartet identity or editorial leakage")
            seen.add(row["id"])
            dataset_seeds.add(row["seed"])
    if len(dataset_seeds)!=1:
        raise ValueError("splits were not generated from one seed")
    # Re-generate all rows to enforce policy at the training boundary too.
    # Never ingest hand-edited prompt JSON that bypassed the overlay interface.
    from riddles import make, validate_overlay
    for s,rows in data.items():
        for row in rows:
            base=make(row["seed"],s,row["ordinal"])
            if "editorial" in row:
                editorial=row["editorial"]
                prose=validate_overlay(editorial,base)
                if editorial["id"] != base["id"]:
                    raise ValueError("overlay id does not match quartet")
                base=make(row["seed"],s,row["ordinal"],prose)
                base["editorial"]=editorial
            if base!=row:
                raise ValueError(f"quartet differs from oracle generator: {row['id']}")
        encode(rows,tok,a.max_tokens)
    local_hashes = {}
    if local:
        for f in sorted(x for x in Path(a.model).iterdir() if x.is_file() and x.suffix in {".json",".txt",".safetensors"}):
            with f.open("rb") as stream:
                local_hashes[f.name]=hashlib.file_digest(stream,"sha256").hexdigest()

    def model_at_start():
        torch.manual_seed(a.seed)
        if a.smoke_random_tiny:
            cfg.n_embd=48
            cfg.n_head=3
            cfg.n_layer=2
            m=AutoModelForCausalLM.from_config(cfg)
        else:
            m=AutoModelForCausalLM.from_pretrained(a.model,revision=revision,trust_remote_code=False,use_safetensors=True)
        return m.to(device)

    report={"setup":{**vars(a),"revision":revision,"device":device,"torch":torch.__version__,
                      "answer_token_ids":ans,"local_checkpoint_sha256":local_hashes,
                      "dataset_sha256":{s:hashlib.sha256((a.data/f"{s}.jsonl").read_bytes()).hexdigest() for s in SPLITS}},
            "arms":{},"difference_vs_answer_only":{}}
    rng=random.Random(a.seed)
    order=[]
    while len(order)<a.steps*a.batch:
        sequence=list(range(len(data["train"])))
        rng.shuffle(sequence)
        order.extend(sequence)
    plan=[order[i:i+a.batch] for i in range(0,a.steps*a.batch,a.batch)]
    eval_splits=SPLITS[1:]
    for arm in ("oracle","prop_list","fixed_A","starting_checkpoint","answer_only","paired"):
        started=time.monotonic()
        model = None
        if arm in {"starting_checkpoint","answer_only","paired"}:
            model=model_at_start()
        step_log=[]
        if arm in {"answer_only","paired"}:
            if a.last_blocks:
                if a.last_blocks>len(model.transformer.h):
                    p.error("last-blocks exceeds transformer depth")
                model.requires_grad_(False)
                for layer in model.transformer.h[-a.last_blocks:]:
                    layer.requires_grad_(True)
                model.transformer.ln_f.requires_grad_(True)
                if model.lm_head.weight is not model.transformer.wte.weight:
                    model.lm_head.requires_grad_(True)
            params=[v for v in model.parameters() if v.requires_grad]
            opt=torch.optim.AdamW(params,lr=a.lr)
            model.train()
            for step,idx in enumerate(plan,1):
                opt.zero_grad(set_to_none=True)
                z,y=forward(model,[data["train"][i] for i in idx],device,pad,ans)
                ce=F.cross_entropy(z.flatten(0,1),y.flatten())
                flip,hold=pair_terms(z,y,a.margin)
                total=ce if arm=="answer_only" else ce + a.flip_weight*flip + a.hold_weight*hold
                if not torch.isfinite(total):
                    raise RuntimeError(f"{arm} encountered nonfinite loss at step {step}")
                total.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                if step==1 or step%10==0 or step==a.steps:
                    log=dict(step=step,total=total.item(),ce=ce.item(),flip=flip.item(),hold=hold.item())
                    step_log.append(log)
                    print(json.dumps({"arm":arm,**log}),flush=True)
            del opt,params,z,ce,total,flip,hold
            if a.save_checkpoints:
                model.save_pretrained(a.out/arm,safe_serialization=True)
                tok.save_pretrained(a.out/arm)
        results={}
        for s in eval_splits:
            rows=data[s]
            if model is not None:
                pred=evaluate(model,rows,device,pad,ans,a.batch)
            elif arm=="oracle":
                # Recompute from formal worlds, do not copy saved evaluation labels.
                from riddles import solve
                pred=[[w["choices"].index(solve(w["start"],w["edges"],w["items"])[0])
                       for w in row["worlds"]] for row in rows]
            elif arm=="prop_list":
                pred=[[LABELS.index(w["cue"]) for w in row["worlds"]] for row in rows]
            else:
                pred=[[0]*4 for _ in rows]
            results[s]=score(rows,pred,a.out/f"{arm}-{s}.jsonl")
        report["arms"][arm]={"evaluation":results,"loss":step_log,"seconds":round(time.monotonic()-started,2)}
        if model is not None:
            del model
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        (a.out/"summary.json").write_text(json.dumps(report,indent=2,default=str)+"\n")
    for s in eval_splits:
        base=report["arms"]["answer_only"]["evaluation"][s]["all"]
        other=report["arms"]["paired"]["evaluation"][s]["all"]
        report["difference_vs_answer_only"][s]={"delta":{k:round(other[k]-base[k],6) for k in other if k!="quartets"},
                                                "quartet_bootstrap_95":{key:bootstrap_delta(a.out,s,key) for key in ("strict_flip","strict_hold","quartet","cue_conflict")}}
    (a.out/"summary.json").write_text(json.dumps(report,indent=2,default=str)+"\n")

if __name__=="__main__":
    main()
