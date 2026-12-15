"""Fine-tune separate LFM2 copies on exactly matched perturbation quartets."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from directional_text import STORY, scenario
from riddles import LABELS, digest
from train import metrics, pair_terms, summarize

REPO="LiquidAI/LFM2-350M"
REV="7212ba35e776fbd3375be66b8f51fcfe80d7a569"
WEIGHT="387638dc889ff1a1395c3c2ab9605211e4c7e16f2d375361dd4e423b909a254e"

def make_formats(tok, all_sets, max_tokens):
    # Do not assume GPT-2's answer token IDs or even its spacing convention.
    suffixes=(" ", "", "\n")
    end="Answer:"
    prefix=tok.encode(end,add_special_tokens=False)
    ids=None
    for sep in suffixes:
        tested=[tok.encode(end+sep+c,add_special_tokens=False) for c in LABELS]
        if all(item[:-1]==prefix for item in tested) and len({x[-1] for x in tested})==4:
            ids=[x[-1] for x in tested]
            break
    if ids is None:
        raise ValueError("no one-token choice marker for pinned tokenizer")
    for rows in all_sets.values():
        for row in rows:
            for world in row["worlds"]:
                prompt=world["prompt"]
                inp=tok.encode(prompt,add_special_tokens=False)
                if not inp or len(inp)>max_tokens:
                    raise ValueError(f"{row['id']} would require truncation ({len(inp)} tokens)")
                for letter,j in zip(LABELS,ids):
                    if tok.encode(prompt+sep+letter,add_special_tokens=False) != inp+[j]:
                        raise ValueError(f"tokenizer merges answer boundary for {row['id']}")
                world["ids"]=inp
    return ids,sep

def first_token(m, rows, pad, labels):
    w=[w for r in rows for w in r["worlds"]]
    lengths=torch.tensor([len(v["ids"]) for v in w])
    width=int(lengths.max())
    inputs=torch.tensor([v["ids"]+[pad]*(width-len(v["ids"])) for v in w])
    mask=torch.arange(width)[None,:] < lengths[:,None]
    # Left side of each sequence is unpadded. Only project the four labels at
    # the last real position instead of computing [batch,tokens,vocabulary].
    h=m.model(input_ids=inputs,attention_mask=mask.long(),use_cache=False).last_hidden_state
    h=h[torch.arange(len(w)),lengths-1]
    logits=F.linear(h,m.lm_head.weight.index_select(0,labels)).float()
    gold=torch.tensor([v["gold"] for v in w]).reshape(-1,4)
    return logits.reshape(-1,4,4),gold

def assess(m, rows, pad, labels, n):
    m.eval()
    out=[]
    with torch.inference_mode():
        for i in range(0,len(rows),n):
            part=rows[i:i+n]
            z,y=first_token(m,part,pad,labels)
            for row,p,g in zip(part,z.argmax(-1).tolist(),y.tolist()):
                out.append(dict(id=row["id"],pred=p,gold=g,cue=[v["cue"] for v in row["worlds"]]))
    scores=[metrics(v["pred"],v["gold"],v["cue"]) for v in out]
    return dict(quartets=len(out),**summarize(scores)),out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=36)
    p.add_argument("--train",type=int,default=128)
    p.add_argument("--eval",type=int,default=8)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--seed",type=int,default=717)
    a=p.parse_args()
    if min(a.steps,a.train,a.eval,a.threads,a.batch)<1:
        p.error("counts must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("directory must be empty")
    with (a.model_dir/"model.safetensors").open("rb") as f:
        got=hashlib.file_digest(f,"sha256").hexdigest()
    if got!=WEIGHT:
        raise ValueError("LFM2 source digest mismatch")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads)
    sets={s:[scenario(s,i,102,True) for i in range(a.train if s=="train" else a.eval)] for s in ("train",*STORY)}
    set_hash={k:digest(v) for k,v in sets.items()}
    tok=AutoTokenizer.from_pretrained(a.model_dir,trust_remote_code=False,local_files_only=True)
    label_ids,separator=make_formats(tok,sets,4096)
    pad=tok.pad_token_id
    if pad is None:
        raise ValueError("no padding token")
    labels=torch.tensor(label_ids)
    rng=random.Random(a.seed)
    plan=[rng.sample(range(a.train),min(a.batch,a.train)) for _ in range(a.steps)]
    report=dict(repo=REPO,revision=REV,sha256=got,settings=vars(a),data_sha256=set_hash,
                id_map=dict(zip(LABELS,label_ids)),separator=separator,arms={})
    for arm in ("stock","answer_only","paired"):
        started=time.monotonic()
        torch.manual_seed(a.seed)
        m=AutoModelForCausalLM.from_pretrained(a.model_dir,trust_remote_code=False,local_files_only=True,
                                               use_safetensors=True,torch_dtype=torch.float32)
        if m.config.model_type!="lfm2":
            raise ValueError("wrong source family")
        m.requires_grad_(False)
        m.model.layers[-1].requires_grad_(True)
        # Keep all other blocks, embeddings and vocabulary readout identical.
        params={k:v for k,v in m.named_parameters() if v.requires_grad}
        losses=[]
        if arm!="stock":
            m.train()
            opt=torch.optim.AdamW(params.values(),lr=4e-5)
            for step,idx in enumerate(plan,1):
                opt.zero_grad(set_to_none=True)
                z,y=first_token(m,[sets["train"][i] for i in idx],pad,labels)
                ce=F.cross_entropy(z.flatten(0,1),y.flatten())
                flip,hold=pair_terms(z,y,1.)
                loss=ce if arm=="answer_only" else ce+.5*flip+.5*hold
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
                opt.step()
                if step%5==0 or step in (1,a.steps):
                    losses.append(dict(step=step,loss=loss.item(),ce=ce.item(),flip=flip.item(),hold=hold.item()))
                    print(json.dumps({"arm":arm,**losses[-1]}),flush=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in params.items()},
                      a.out/(arm+"-last-layer.safetensors"),
                      metadata={"base":REPO,"revision":REV,"base_sha256":WEIGHT,"modified":"last transformer block replaced by riddle fine-tune"})
            del opt
        evals={}
        for s in STORY:
            result,raw=assess(m,sets[s],pad,labels,a.batch)
            evals[s]=result
            (a.out/f"{arm}-{s}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in raw))
            print(json.dumps({"arm":arm,"split":s,**result}),flush=True)
        report["arms"][arm]=dict(trainable=sum(v.numel() for v in params.values()) if arm!="stock" else 0,
                                 eval=evals,loss=losses,seconds=time.monotonic()-started)
        (a.out/"summary.json").write_text(json.dumps(report,indent=2,default=str)+"\n")
        del m,params

if __name__=="__main__":
    main()
