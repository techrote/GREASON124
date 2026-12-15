"""Text-to-pointer stress test: balanced graph reroutes with no waypoint hints at inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
import torch.nn.functional as F

from riddles import LABELS, digest, solve
from train import metrics, pair_terms, summarize

N=72
LIMIT=16
DIM=256
# Indices 0/1 give forward/reverse surface order, not different graph rules.
STYLES=(
    ("A route runs from {a} to {b}.","{b} is the stop after {a}."),
    ("Travel from {a} directly to {b}.","You reach {b} after leaving {a}."),
    ("Confirmed: from {a} go to {b}.","Confirmed: {b} comes immediately after {a}."),
    ("The route goes from {a} straight to {b}.","Immediately after {a}, you reach {b}."),
    ("Navigation takes you from {a} onward to {b}.","The successor of {a} is {b}."),
)
NOTES=(
    ("Unconfirmed: from {a} go to {b}.","Unconfirmed: {b} comes immediately after {a}."),
    ("Rumor only: from {a} travel to {b}.","Rumor only: {b} is the stop after {a}."),
)
# An explicitly unfamiliar natural-language convention. No fine-tuning on this split.
FRESH=(("The passage originating at {a} terminates at {b}.","The immediate predecessor of {b} is {a}."),)
ALIAS=re.compile(r"\bN\d{4}\b")
ITEM=re.compile(r"\bP[0-3]\b")
WORD=re.compile(r"\b\w+\b")
STORY=("match","long","decoys","unseen","compound")

def scenario(split,idx,seed,orientation=False):
    rng=random.Random(int(digest([split,idx,seed]),16))
    depth=rng.randint(12,15) if orientation and split=="compound" else (rng.randint(8,11) if orientation and split=="long" else (rng.randint(4,7) if split in {"long","compound"} else rng.randint(1,3)))
    start_id={"train":0,"match":1000,"long":2000,"decoys":3000,"unseen":4000,"compound":5000}[split]
    alias=rng.sample(range(start_id,start_id+950),4*(depth+1))
    chains=[["N%04d"%v for v in alias[i:i+depth+1]] for i in range(0,len(alias),depth+1)]
    query,alternate,*others=rng.sample(chains,4)
    start=query[0]
    ends=[c[-1] for c in chains]
    choices=rng.sample(["P0","P1","P2","P3"],4)
    items=dict(zip(ends,rng.sample(choices,4)))
    forks=[query,[start]+alternate[1:],*others] if orientation else chains
    facts=[(branch,a,b) for branch,c in enumerate(forks) for a,b in zip(c,c[1:])]
    links={a:b for _,a,b in facts}
    # Four equal-length components. Swapping the two entry edges preserves
    # in/out-degree, how many nodes reach each terminal, word inventory and length.
    styles=FRESH if split in {"unseen","compound"} else STYLES
    edge_render=[rng.choice(rng.choice(styles)) for _ in facts]
    # Both nuisance variants use the same sentences with two endpoints swapped.
    n_notes=((8 if orientation else 4) if split in {"decoys","compound"} else 1)
    note_specs=[(a,rng.choice(rng.choice(NOTES))) for a in
                [start]+rng.choices([n for c in chains for n in c[:-1]],k=n_notes-1)]
    order=[("edge",i) for i in range(len(facts))]+[("item",a) for a in ends]+[("note",i) for i in range(n_notes*2)]
    rng.shuffle(order)
    worlds=[]
    for proof in (0,1):
        if orientation:
            # The selected branch runs outward. The other comes inward
            # along the same undirected chain.
            directed=[(b,a) if branch<2 and branch!=proof else (a,b) for branch,a,b in facts]
            true=dict(directed)
            if len(true)!=len(directed):
                raise AssertionError("ambiguous outgoing edge")
            if {frozenset(edge) for edge in directed}!={frozenset((a,b)) for _,a,b in facts}:
                raise AssertionError("orientation edit changed topology")
        else:
            true=dict(links)
            if proof:
                true[start],true[alternate[0]]=true[alternate[0]],true[start]
            directed=[(a,true[a]) for _,a,b in facts]
        goal,trail=solve(start,true,items)
        for cue in (0,1):
            notes=[query[-1],alternate[-1]][::1 if not cue else -1]
            fact_lines=[]
            for kind,x in order:
                if kind=="edge":
                    left,right=directed[x]
                    fact_lines.append(edge_render[x].format(a=left,b=right))
                elif kind=="item":
                    fact_lines.append(f"At {x} the exhibit is {items[x]}.")
                else:
                    a,tpl=note_specs[x//2]
                    # Counterbalance same rumour template and start across notes.
                    # Mark the leading entry through text so a cue baseline is possible.
                    fact_lines.append(("First show note. " if x%2==0 else "Second show note. ")
                                      +tpl.format(a=a,b=notes[x%2]))
            prompt="\n".join([*fact_lines,f"Start at {start}. Which exhibit is at the last stop?",
                              *(f"{letter}: {choice}" for letter,choice in zip(LABELS,choices)),"Answer:"])
            worlds.append(dict(prompt=prompt,gold=choices.index(goal),cue=choices.index(items[notes[0]]),trail=trail,proof=proof,nuisance=cue))
    bags=[Counter(WORD.findall(w["prompt"].lower())) for w in worlds]
    if any(b!=bags[0] for b in bags) or len({w["prompt"] for w in worlds})!=4:
        raise AssertionError("non-matched world surfaces")
    a,b,c,d=worlds
    if not (a["gold"]==b["gold"]!=c["gold"]==d["gold"] and a["cue"]==c["cue"]!=b["cue"]==d["cue"]
            and sum(w["cue"]==w["gold"] for w in worlds)==2):
        raise AssertionError("factors not independent")
    return dict(id=f"{split}-{seed}-{idx}",depth=depth,worlds=worlds)

def slot_map(prompt):
    # Sort rather than first occurrence: slot coordinates are held fixed under reroutes.
    return {key:i for i,key in enumerate(sorted(set(ALIAS.findall(prompt))))}

def features(sentence):
    # Hash text words and bigrams, with aliases masked. No relation orientation rules.
    words=WORD.findall(ALIAS.sub("entity",sentence).lower())
    return [int.from_bytes(hashlib.blake2s(("x:"+w).encode(),digest_size=4).digest(),"little")%DIM
            for w in words+[a+" "+b for a,b in zip(words,words[1:])]]

def encode_prompt(prompt):
    lines=prompt.splitlines()
    slots=slot_map(prompt)
    if len(slots)>N or lines[-1]!="Answer:":
        raise ValueError("invalid prompt structure")
    options=[]
    for letter,line in zip(LABELS,lines[-5:-1]):
        if not line.startswith(letter+": "):
            raise ValueError("invalid answer choices")
        options.append(ITEM.fullmatch(line[3:]).group())
    q=ALIAS.findall(lines[-6])
    if len(q)!=1:
        raise ValueError("invalid query")
    source=slots[q[0]]
    items=torch.zeros(N,4)
    edges=[]
    for line in lines[:-6]:
        names=ALIAS.findall(line)
        objects=ITEM.findall(line)
        # This front end identifies legal lexical shapes only. It never outputs
        # edge orientation or which two-alias lines are trustworthy.
        if len(names)==1 and len(objects)==1:
            items[slots[names[0]],options.index(objects[0])]=1
        elif len(names)==2 and not objects:
            edges.append((slots[names[0]],slots[names[1]],features(line)))
        else:
            raise ValueError("unrecognised fact")
    return source,items,edges,slots

def pack(rows):
    prompts=[w["prompt"] for row in rows for w in row["worlds"]]
    encoded=[encode_prompt(prompt) for prompt in prompts]
    m=max(len(z[2]) for z in encoded)
    feat=torch.zeros((len(encoded),m,DIM))
    ends=torch.zeros((len(encoded),m,2),dtype=torch.long)
    valid=torch.zeros((len(encoded),m))
    for i,(_,_,edges,_) in enumerate(encoded):
        for j,(left,right,fs) in enumerate(edges):
            feat[i,j,fs]=1
            ends[i,j]=torch.tensor([left,right])
            valid[i,j]=1
    forward=dict(start=torch.tensor([z[0] for z in encoded]),features=feat,ends=ends,valid=valid,
                 items=torch.stack([z[1] for z in encoded]))
    actual=[w for row in rows for w in row["worlds"]]
    gold=dict(y=torch.tensor([w["gold"] for w in actual]),cue=torch.tensor([w["cue"] for w in actual]))
    paths=[([slots[v] for v in w["trail"][1:]]+[slots[w["trail"][-1]]]*LIMIT)[:LIMIT]
           for (_,_,_,slots),w in zip(encoded,actual)]
    gold["trace"]=torch.tensor(paths)
    return forward,gold

class Reader(nn.Module):
    def __init__(self, undirected=False):
        super().__init__()
        self.undirected=undirected
        self.role=nn.Sequential(nn.Linear(DIM,40),nn.Tanh(),nn.Linear(40,3))

    def forward(self,x):
        weights=self.role(x["features"]).softmax(-1)*x["valid"].unsqueeze(-1)
        if self.undirected:
            weights=x['valid'].unsqueeze(-1).expand(-1,-1,3)
        left,right=F.one_hot(x["ends"],N).float().unbind(2)
        # Soft direction and note rejection are learned. Exact alias identity and
        # the terminal-item convention are architectural priors, not discoveries.
        fw=left.transpose(-1,-2)@(right*weights[:,:,[0]])
        rv=right.transpose(-1,-2)@(left*weights[:,:,[1]])
        terminal=x["items"].sum(-1)>0
        relay=fw+rv+torch.diag_embed(terminal.float())
        relay=relay/relay.sum(-1,keepdim=True).clamp_min(1e-9)
        state=F.one_hot(x["start"],N).float()
        history=[]
        for _ in range(LIMIT):
            state=(state.unsqueeze(1)@relay).squeeze(1)
            history.append(state)
        return self.read(state,x),torch.stack(history,dim=1)

    def read(self,state,x):
        return ((state.unsqueeze(1)@x["items"]).squeeze(1)).clamp_min(1e-10).log()

def batch(d,idx):
    return {k:v[idx] for k,v in d.items()}

def evaluate(model,inputs,targets):
    with torch.inference_mode():
        outputs=[]
        for i in range(0,len(targets["y"]),64):
            xx=batch(inputs,slice(i,i+64))
            z,history=model(xx)
            swapped=history[:, -1][(torch.arange(len(z))^2)]
            outputs.append((z.argmax(-1),history.argmax(-1),model.read(swapped,xx).argmax(-1),
                            model.read(history[:,2],xx).argmax(-1)))
        pred,way,patch,three=map(torch.cat,zip(*outputs))
        scores=summarize([metrics(a,b,c) for a,b,c in zip(pred.reshape(-1,4).tolist(),
                                                        targets["y"].reshape(-1,4).tolist(),
                                                        targets["cue"].reshape(-1,4).tolist())])
        proof_pairs_good=((pred==targets["y"]) & (pred[(torch.arange(len(pred))^2)]==targets["y"][(torch.arange(len(pred))^2)]))
        intended=targets["y"][(torch.arange(len(pred))^2)]
        scores.update(quartets=len(pred)//4,
                      patch_eligible=int(proof_pairs_good.sum()),
                      patch_transferred=int((proof_pairs_good & (patch==intended) & (patch!=pred)).sum()),
                      three_steps_accuracy=(three==targets["y"]).float().mean().item(),
                      waypoint_by_step=(way==targets["trace"]).float().mean(0).tolist())
        return scores

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--orientation-challenge",action="store_true")
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--train",type=int,default=384)
    p.add_argument("--eval",type=int,default=64)
    p.add_argument("--seeds",nargs="+",type=int,default=[71,72,73])
    p.add_argument("--data-seed",type=int,default=102)
    a=p.parse_args()
    if min(a.steps,a.train,a.eval)<1:
        p.error("positive sample counts required")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("output directory must be empty")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    sets={s:[scenario(s,i,a.data_seed,a.orientation_challenge) for i in range(a.train if s=="train" else a.eval)] for s in ("train",*STORY)}
    corpus={s:pack(rows) for s,rows in sets.items()}
    report=dict(config=vars(a),data_sha256={s:digest(v) for s,v in sets.items()},arms={})
    x,y=corpus["train"]
    for seed in a.seeds:
        rng=random.Random(seed)
        picks=[[rng.randrange(a.train) for _ in range(6)] for _ in range(a.steps)]
        report["arms"][seed]={}
        for arm in ("undirected","untrained","paired","trace_paired"):
            torch.manual_seed(seed)
            m=Reader(undirected=(arm=='undirected'))
            optimizer=torch.optim.AdamW(m.parameters(),lr=.012)
            for ix in ([] if arm in {"undirected","untrained"} else picks):
                at=(4*torch.tensor(ix).unsqueeze(1)+torch.arange(4)).flatten()
                xx,yy=batch(x,at),batch(y,at)
                optimizer.zero_grad(set_to_none=True)
                z,trace=m(xx)
                ce=F.cross_entropy(z,yy["y"])
                fp,hp=pair_terms(z.reshape(-1,4,4),yy["y"].reshape(-1,4),1.)
                follow=-trace.gather(-1,yy["trace"].unsqueeze(-1)).clamp_min(1e-10).log().mean()
                loss=ce+.5*fp+.5*hp+(follow if arm=="trace_paired" else 0)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite gradient objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
                optimizer.step()
            results={s:evaluate(m,*corpus[s]) for s in STORY}
            if arm=="undirected" and a.orientation_challenge and any(r["strict_flip"] for r in results.values()):
                raise RuntimeError("undirected shortcut can distinguish orientation targets")
            report["arms"][seed][arm]=results
            print(json.dumps({"seed":seed,"arm":arm,"results":results}),flush=True)
            (a.out/"summary.json").write_text(json.dumps(report,indent=2,default=str)+"\n")

if __name__=="__main__":
    main()
