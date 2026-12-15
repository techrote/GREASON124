"""Frozen proof-quartet generator for GPT-2 latent curriculum comparisons."""
import argparse
from collections import Counter
import json
import random
import re
from pathlib import Path
import string

VERSION="proof-quartets-v1"
ANCHOR_ONLY={
 "train": ("follow {a} to {b}", "route {a} goes to {b}"),
 "familiar": ("follow {a} to {b}", "route {a} goes to {b}"),
 "lexical": ("{b} is the successor of {a}", "travel into {b} upon leaving {a}"),
 "deep": ("follow {a} to {b}", "route {a} goes to {b}"),
 "compound": ("{b} is the successor of {a}", "travel into {b} upon leaving {a}"),
}
def q(seed, split, idx):
    rng=random.Random(seed)
    depth=rng.randint(3,5) if split not in ("deep","compound") else rng.randint(6,9)
    letters=rng.sample(list(string.ascii_uppercase),2*(depth+1)+2)
    x,y=letters[:depth+1],letters[depth+1:2*(depth+1)]
    junk=letters[-2:]
    join=rng.randrange(1,depth)
    origin=rng.choice([x[0],y[0]])
    left_end=rng.choice([True,False])
    evidence=[(z[i],z[i+1]) for z in (x,y) for i in range(depth)]
    evidence.append(tuple(junk))
    rng.shuffle(evidence)
    wordings=[rng.choice(ANCHOR_ONLY[split]) for _ in evidence]
    end_order=[x[-1],y[-1]]
    rng.shuffle(end_order)
    worlds=[]
    for proof in (0,1):
        g=dict(evidence)
        if proof:g[x[join]],g[y[join]]=g[y[join]],g[x[join]]
        seen=[]; visited=set(); cursor=origin
        while cursor in g:
            assert cursor not in visited
            visited.add(cursor)
            cursor=g[cursor];seen.append(cursor)
        assert len(seen)==depth
        assert cursor in end_order
        truth=int((cursor==x[-1])==left_end)
        facts=[w.format(a=k,b=g[k]) for (k,_),w in zip(evidence,wordings)]
        ends={x[-1]:left_end,y[-1]:not left_end}
        terminals=[f"{r} has {'amber' if ends[r] else 'violet'}" for r in end_order]
        for cue in (0,1):
            guesses=("yes","no") if cue else ("no","yes")
            prompt=(". ".join(facts+terminals)+". "
              +f"An unreliable guess is {guesses[0]}; the other guess is {guesses[1]}. "
              +f"Starting at {origin}, does the endpoint have amber?\nProof:")
            worlds.append(dict(prompt=prompt,answer=truth,cue=cue,trace=seen[:2],full_path=seen))
    wb=lambda s:Counter(re.findall(r"\w+",s.lower()))
    assert all(wb(w["prompt"])==wb(worlds[0]["prompt"]) for w in worlds)
    assert [w["answer"] for w in worlds] in ([0,0,1,1],[1,1,0,0])
    assert all(worlds[i]["trace"]==worlds[i+1]["trace"] for i in (0,2))
    return dict(id=f"{split}-{idx}",split=split,depth=depth,worlds=worlds)

def build(n,hold,trace_policy='prefix', hold_offset=0):
    offsets={"train":71400000,"familiar":81500000,"lexical":91600000,"deep":101700000,"compound":111800000}
    out={k:[q(seed+37*i+(hold_offset if k!='train' else 0),k,i) for i in range(n if k=="train" else hold)] for k,seed in offsets.items()}
    if trace_policy=="decisive":
        for batch in out.values():
            for qt in batch:
                w=qt["worlds"]
                first=next(i for i,(u,v) in enumerate(zip(w[0]["full_path"],w[2]["full_path"])) if u!=v)
                for x in w:
                    path=x["full_path"]
                    x["trace"]=[path[first],path[-1]]
                assert w[0]["trace"]!=w[2]["trace"] and w[0]["trace"]==w[1]["trace"] and w[2]["trace"]==w[3]["trace"]
    alltexts=[w["prompt"] for batch in out.values() for row in batch for w in row["worlds"]]
    assert len(alltexts)==len(set(alltexts))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train",type=int,default=384)
    p.add_argument("--hold",type=int,default=48)
    p.add_argument("--trace",choices=("prefix","decisive"),default="prefix")
    p.add_argument("--hold-offset",type=int,default=0)
    a=p.parse_args()
    inputs=build(a.train,a.hold,a.trace,a.hold_offset)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(version=VERSION,splits=inputs,trace_policy=a.trace,hold_offset=a.hold_offset),indent=2)+"\n")
    print(json.dumps({k:len(v) for k,v in inputs.items()}))
