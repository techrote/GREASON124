"""Precedence, not candidate swapping: role/span probes on complete held-out constructions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

# Each tuple contains text with source slot a and destination slot b.
# Paired chronology lines cross event order with mention order.
TRAIN = (
    ("{a} was logged before {b}.", "{b} was logged after {a}."),
    ("After {a} came {b}.", "Before {b} came {a}."),
    ("First the bell rang at {a}; later it rang at {b}.", "Later it rang at {b}; first it rang at {a}."),
    ("The first place visited was {a}; the second was {b}.", "The second place visited was {b}; the first was {a}."),
    ("The earlier checkpoint is {a}, and the later one is {b}.", "The later checkpoint is {b}, and the earlier one is {a}."),
    ("The record lists {a} in the morning and {b} in the evening.", "The record lists {b} in the evening and {a} in the morning."),
    ("Stop {a} was first and stop {b} was next.", "Stop {b} was next and stop {a} was first."),
    ("A person departed {a} and arrived at {b}.", "A person arrived at {b} following departure from {a}."),
    ("The trip began in {a} and ended in {b}.", "The trip ended in {b} and began in {a}."),
    ("It left from {a} toward {b}.", "It reached {b} from {a}."),
    ("{a} was recorded prior to {b}.", "{b} was recorded subsequent to {a}."),
    ("{a} was the predecessor and {b} the successor.", "{b} was the successor and {a} the predecessor."),
    ("{a} unlocked access to {b}.", "Access to {b} depended on passage through {a}."),
    ("The action at {a} happened earlier than the action at {b}.", "The action at {b} happened later than the action at {a}."),
    ("The event at {a} was the cause; the event at {b} was its later effect.", "The event at {b} was the effect; the event at {a} was its earlier cause."),
    ("The clock advanced between {a} and {b}, in that order.", "In reverse chronological order, the clock readings were for {b} and {a}."),
)
# These are fresh constructions relative to the earlier chronology and policy tests.
# Advance the model on train only; don't adjust this split after the first result.
HOLDOUT = {
    "inverse_listing": (
        ("The ledger runs chronologically through {a}, then {b}.", "Read newest to oldest, the ledger lists {b}, then {a}."),
        ("The entries ascend in date from {a} to {b}.", "The entries descend in date from {b} to {a}."),
        ("Listed oldest first: {a} and {b}.", "Listed newest first: {b} and {a}."),
        ("In order of increasing age of the document, the most recent entry {b} is followed by the oldest, {a}.", "The oldest entry {a} is followed in time by the youngest, {b}."),
        ("Forward in time the visits are {a} and {b}.", "Walking time backward yields {b} and {a}."),
        ("The time-sorted list begins with the older {a}, ending with {b}.", "The newest end of the list holds {b}; the oldest end holds {a}."),
    ),
    "relative_offsets": (
        ("Use {a} as time zero; {b} is one tick ahead.", "Use {b} as time zero; {a} is one tick behind."),
        ("The timestamp of {a} is smaller than the timestamp of {b}.", "The timestamp of {b} exceeds the timestamp of {a}."),
        ("The two sites had coordinates in time of {a} at minus two and {b} at zero.", "The two sites had coordinates in time of {b} at zero and {a} at minus two."),
        ("With {a} at the reference time, add an hour to find {b}.", "With {b} at the reference time, subtract an hour to find {a}."),
        ("{a} lies on the negative-time side of {b}.", "{b} lies on the positive-time side of {a}."),
        ("{a} preceded the reference instant; {b} coincided with it.", "{b} coincided with the reference instant; {a} preceded it."),
    ),
}
PAIRS = (("Alpha","Beta"),("Delta","Gamma"),("Oak","Lime"),("Stone","Cloud"))
WORDS = re.compile(r"[a-z]+|[^\w\s]",re.I)

def rows(pairs, names):
    for k,(left,right) in enumerate(pairs):
        for a,b in names:
            for swap in (False,True):
                source,dest=(b,a) if swap else (a,b)
                for rewrite,t in enumerate((left,right)):
                    assert t.count("{a}") == t.count("{b}") == 1
                    sent=t.format(a=source,b=dest)
                    assert sent.count(a)==sent.count(b)==1
                    yield dict(text=sent,a=a,b=b,target=int(swap),pair=k,swap=swap,
                               rewrite=rewrite,mention_swap=int(sent.index(a)>sent.index(b)))

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def validate():
    train=list(rows(TRAIN, PAIRS[:2]))
    test={k:list(rows(v,PAIRS[2:])) for k,v in HOLDOUT.items()}
    assert all(not set(map(lambda r:r["text"],tr)).intersection(r["text"] for r in train)
               for tr in test.values())
    for tests in test.values():
        counts=Counter((x["target"],x["mention_swap"]) for x in tests)
        assert len(counts)==4 and len(set(counts.values()))==1,counts
    return train,test

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    train,test=validate()
    if args.fixtures_only:
        print(json.dumps({k:len(v) for k,v in test.items()}))
        return
    if not args.model_dir or not args.out: p.error("model and output required")
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    tokenizer.padding_side="right"
    allrows=train+[r for s in test.values() for r in s]
    n=len(train)
    # Relation context around each mention and whole clause feature differences;
    # reference station identity is canonicalized to eliminate name memorization.
    def canonical(r):
        return re.sub(r"\b(?:"+r["a"]+"|"+r["b"]+r")\b",
                      lambda m: "Alpha" if m[0]==r["a"] else "Beta",r["text"])
    def endpoint_lex(c):
        toks=WORDS.findall(c.lower())
        def local(entity):
            j=toks.index(entity)
            return Counter(f"{i-j}:{toks[i]}" for i in range(max(0,j-4),min(len(toks),j+5)) if i!=j and toks[i] not in ("alpha","beta"))
        a,b=local("alpha"),local("beta")
        return {k:a[k]-b[k] for k in a.keys()|b.keys()}|{"mention-first":float(toks.index("alpha")<toks.index("beta"))*2-1}
    canonical_rows=[canonical(r) for r in allrows]
    cache=sorted(set(canonical_rows))
    pos={x:i for i,x in enumerate(cache)}
    lexical=[endpoint_lex(s) for s in cache]
    vocab=sorted({k for s in canonical_rows[:n] for k in lexical[pos[s]]})
    lx=torch.tensor([[f.get(k,0.) for k in vocab] for f in lexical],dtype=torch.float32)
    states=[]
    cs=[]
    with torch.inference_mode():
        for off in range(0,len(cache),8):
            part=cache[off:off+8]
            # Every forward sees the complete clause before each role probe.
            texts=[f"Log: {s}\nWhich site happened first? Examine {x}:" for s in part for x in ("Alpha","Beta")]
            batch=tokenizer(texts,return_tensors="pt",padding=True,add_special_tokens=False)
            ends=batch["attention_mask"].sum(1)-1
            h=model.model(**batch,use_cache=False,output_hidden_states=True).hidden_states
            take=(len(h)//3,2*len(h)//3,len(h)-1)
            z=torch.cat([h[i][torch.arange(len(ends)),ends].float() for i in take],dim=1).reshape(len(part),2,-1)
            states.append(z[:,0]-z[:,1])
            cs.append((z[:,0]+z[:,1])*0.5)
    perm=torch.tensor([pos[s] for s in canonical_rows])
    z=torch.cat(states)
    order=lx[:,-1] if vocab[-1]=="mention-first" else lx[:,vocab.index("mention-first")]
    targets=1-2*torch.tensor([r["target"] for r in train]).float()

    def ridge(x):
        x=x[perm]
        rms=x[:n].square().mean(0).sqrt().clamp_min(.1)
        x=x/rms/x.shape[1]**.5
        xa=x[:n]
        w=xa.T@torch.linalg.solve(xa@xa.T+.18*torch.eye(n),targets)
        return x@w,w,rms
    arms={"mention_first":(order[perm],None,None),
          "signed_local_words":ridge(lx),
          "lfm_role_difference":ridge(z),
          "lfm_role_plus_local_words":ridge(torch.cat([z/z.shape[1]**.5,lx/lx.shape[1]**.5],dim=1))}
    result={"samples":{k:len(v) for k,v in test.items()},"train_sha256":digest(train),"holdout_sha256":digest(test),"arms":{}}
    weights={}
    for name,(score,w,rms) in arms.items():
        if w is not None:
            weights[name+".weight"]=w.contiguous(); weights[name+".scale"]=rms.contiguous()
        receipts={}
        i=n
        for split, tests in test.items():
            preds=(score[i:i+len(tests)]<0).long().tolist()
            i+=len(tests)
            obs=[(r["target"]==v,r) for r,v in zip(tests,preds)]
            groups={}
            for ok,r in obs:
                groups.setdefault(r["pair"],[]).append(ok)
            cells={}
            for ok,r in obs:
                key=f'{r["target"]}:{r["mention_swap"]}'
                c=cells.setdefault(key,[0,0]);c[0]+=ok;c[1]+=1
            receipts[split]={"correct":sum(ok for ok,r in obs),"total":len(obs),
                             "complete_constructions":sum(all(x) for x in groups.values()),
                             "unique_constructions":len(groups),"crossed_cells":cells,
                             "misses":[r for ok,r in obs if not ok]}
        result["arms"][name]=receipts
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    (args.out/"feature_schema.json").write_text(json.dumps({"lexical_columns":vocab,"hidden_layers":take})+"\n")
    save_file(weights,str(args.out/"readout.safetensors"))
    print(json.dumps({k:{s:{m:v[m] for m in ("correct","total","complete_constructions","unique_constructions","crossed_cells")} for s,v in runs.items()} for k,runs in result["arms"].items()},indent=2))

if __name__=="__main__":
    main()
