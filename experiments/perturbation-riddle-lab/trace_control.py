"""Train a structured positive control and test causal transfer of its route state."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from riddles import LABELS, build, digest, solve
from train import metrics, pair_terms, summarize

N = 20                    # slots are remapped independently per quartet
STEPS = 6                 # fixed inference budget; never receives the gold route length
ROLES = 2                 # directed edge, terminal self-loop

def vectorize(rows):
    columns = defaultdict(list)
    for row in rows:
        worlds = row["worlds"]
        first = worlds[0]
        names = sorted(set(first["edges"]) | set(first["edges"].values()) | set(first["items"]) | {first["start"]})
        rng = random.Random(int(digest(["role-slots-v1", row["id"]]),16))
        if len(names)>N:
            raise ValueError("too many entities")
        ids = dict(zip(names, rng.sample(range(N), len(names))))
        for w in worlds:
            # Only facts and the non-authoritative cue enter the forward input.
            # Answers and traces are stored separately as supervision/metrics.
            records = [(ids[a],ids[b],0) for a,b in sorted(w["edges"].items())]
            records += [(ids[a],ids[a],1) for a in sorted(w["items"])]
            rng.shuffle(records)
            pad = N-len(records)
            src,dst,role = zip(*(records+[(0,0,0)]*pad))
            columns["src"].append(src)
            columns["dst"].append(dst)
            columns["role"].append(role)
            columns["mask"].append([1]*len(records)+[0]*pad)
            columns["start"].append(ids[w["start"]])
            columns["cue"].append(LABELS.index(w["cue"]))
            assignments = torch.zeros(N,4)
            for node,thing in w["items"].items():
                assignments[ids[node],w["choices"].index(thing)] = 1
            columns["items"].append(assignments)
            columns["y"].append(LABELS.index(w["answer"]))
            trail = [ids[x] for x in w["trail"]]
            columns["trace"].append((trail[1:]+[trail[-1]]*STEPS)[:STEPS])
    return {k:torch.stack(v) if k=="items" else torch.tensor(v) for k,v in columns.items()}

class PointerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(N,24)*.16)
        self.key = nn.Parameter(torch.randn(N,24)*.16)
        self.role_bias = nn.Parameter(torch.zeros(ROLES))
        self.cue_gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        # Learn a lookup table for each query slot over the visible transition rows.
        # Terminal self-loops and the final item mapping are deliberate structural priors.
        score = (self.query @ self.key[x["src"]].transpose(-1,-2))+self.role_bias[x["role"]].unsqueeze(1)
        score = score.masked_fill(~x["mask"].bool().unsqueeze(1),float("-inf"))
        dst = F.one_hot(x["dst"],N).float()
        transition = score.softmax(-1) @ dst
        state = F.one_hot(x["start"],N).float()
        trajectory = []
        for _ in range(STEPS):
            state = (state.unsqueeze(1) @ transition).squeeze(1)
            trajectory.append(state)
        return self.read(state,x),torch.stack(trajectory,dim=1)

    def read(self, state, x):
        probs = (state.unsqueeze(1) @ x["items"]).squeeze(1)
        return probs.clamp_min(1e-10).log()+self.cue_gain*F.one_hot(x["cue"],4)

def model_inputs(x):
    return {k:v for k,v in x.items() if k not in {"y","trace"}}

def take(x, index):
    return {k:v[index] for k,v in x.items()}

def assess(net, data, chunk=256):
    with torch.inference_mode():
        logits, paths = [],[]
        for start in range(0,len(data["y"]),chunk):
            x=take(data,slice(start,start+chunk))
            z,p=net(model_inputs(x))
            logits.append(z)
            paths.append(p)
        z,p=torch.cat(logits),torch.cat(paths)
        pred=z.argmax(-1).reshape(-1,4).tolist()
        y=data["y"].reshape(-1,4).tolist()
        cue=data["cue"].reshape(-1,4).tolist()
        report=summarize([metrics(a,b,c) for a,b,c in zip(pred,y,cue)])
        report["quartets"]=len(pred)
        report["step_accuracy_by_hop_including_terminal_repeats"]=(p.argmax(-1)==data["trace"]).float().mean(0).tolist()
        return report

def route_pairs(rows):
    # Disjoint intervention from training: change which edge leaves the start,
    # not which item belongs to a terminal. Swap destinations with a spectator
    # edge so both worlds have identical node/edge inventories.
    out = []
    for row in rows:
        b = row["worlds"][0]
        original_end = b["trail"][-1]
        other = next(a for a in sorted(b["items"]) if a != original_end)
        origin = b["start"]
        edges_a = dict(b["edges"], Extra_Spectator=other)
        edges_b = dict(edges_a)
        edges_b[origin],edges_b["Extra_Spectator"] = edges_b["Extra_Spectator"],edges_b[origin]
        vals=[]
        for edges in (edges_a,edges_b):
            item,trail=solve(origin,edges,b["items"])
            vals.append(dict(b,edges=edges,trail=trail,answer=LABELS[b["choices"].index(item)]))
        if vals[0]["answer"] == vals[1]["answer"]:
            raise RuntimeError("route edit failed to change gold")
        out.append(dict(id="route-"+row["id"],worlds=vals))
    return out

def intervene(net, rows):
    data=vectorize(route_pairs(rows))
    x=model_inputs(data)
    n=len(data["y"])
    with torch.inference_mode():
        clean,path=net(x)
        target=data["y"]
        pair=(torch.arange(n)^1)
        predicted=clean.argmax(-1)
        # Change last recurrent state but keep receiver assignments and nuisance.
        donor=path[pair,-1]
        patched=net.read(donor,x).argmax(-1)
        zero=net.read(torch.zeros_like(donor),x).argmax(-1)
        start=net.read(F.one_hot(x["start"],N).float(),x).argmax(-1)
        unrelated=torch.roll(donor,shifts=2,dims=0)
        scrambled=net.read(unrelated,x).argmax(-1)
        both_correct=(predicted==target).reshape(-1,2).all(dim=1)
        donor_available=both_correct.repeat_interleave(2)
        num=int(donor_available.sum())
        return dict(pairs=n//2, clean_case_accuracy=(predicted==target).float().mean().item(),
                    clean_strict_flips=int(both_correct.sum()), donor_patch_correct=int((patched==target[pair]).sum()),
                    donor_patch_eligible_cases=num,
                    donor_patch_transferred_on_eligible_cases=int(((patched==target[pair]) & donor_available & (patched!=predicted)).sum()),
                    start_state_only_case_accuracy=(start==target).float().mean().item(),
                    zero_state_case_accuracy=(zero==target).float().mean().item(),
                    unrelated_patch_case_accuracy=(scrambled==target).float().mean().item())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[123,124,125])
    p.add_argument("--data-seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--quartets",type=int,default=768)
    p.add_argument("--eval-quartets",type=int,default=96)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.steps,a.quartets,a.eval_quartets,a.batch)<1:
        p.error("steps and counts must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("output directory must be empty")
    torch.set_num_threads(2)
    sets=build(a.out/"data",a.data_seed,a.quartets,a.eval_quartets)
    X={s:vectorize(rows) for s,rows in sets.items()}
    report=dict(config=vars(a),data_hash={s:digest(v) for s,v in sets.items()},runs={})
    for seed in a.seeds:
        rng=random.Random(seed)
        order=[]
        while len(order)<a.steps*a.batch:
            ids=list(range(a.quartets))
            rng.shuffle(ids)
            order.extend(ids)
        idx=torch.tensor(order[:a.steps*a.batch]).reshape(a.steps,a.batch)
        report["runs"][seed]={}
        for arm in ("untrained","answer","paired","trace_paired"):
            torch.manual_seed(seed)
            model=PointerNet()
            opt=torch.optim.AdamW(model.parameters(),lr=.025)
            losses=[]
            if arm!="untrained":
                for step, ids in enumerate(idx,1):
                    x=take(X["train"],(4*ids.reshape(-1,1)+torch.arange(4)).flatten())
                    opt.zero_grad(set_to_none=True)
                    z,trace=model(model_inputs(x))
                    ce=F.cross_entropy(z,x["y"])
                    flip,hold=pair_terms(z.reshape(-1,4,4),x["y"].reshape(-1,4),1.)
                    path=-trace.gather(-1,x["trace"].unsqueeze(-1)).clamp_min(1e-10).log().mean()
                    loss=ce
                    if arm in {"paired","trace_paired"}:
                        loss=loss+.5*flip+.5*hold
                    if arm=="trace_paired":
                        loss=loss+path
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                    opt.step()
                    if step in {1, a.steps} or step%60==0:
                        losses.append(dict(step=step,loss=loss.item(),answer=ce.item(),trace=path.item()))
            report["runs"][seed][arm]=dict(loss=losses,parameters=sum(v.numel() for v in model.parameters()),
                                          cue_gain=model.cue_gain.item(),
                                          eval={s:assess(model,X[s]) for s in ("dev","lexical","transfer")},
                                          route_patch=intervene(model,sets["transfer"]))
            print(json.dumps({"seed":seed,"arm":arm,"lexical":report["runs"][seed][arm]["eval"]["lexical"],
                              "patch":report["runs"][seed][arm]["route_patch"]}),flush=True)
            (a.out/"summary.json").write_text(json.dumps(report,indent=2,default=str)+"\n")

if __name__=="__main__":
    main()
