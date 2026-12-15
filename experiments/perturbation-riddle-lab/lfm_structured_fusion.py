"""Matched position-aware relation parser vs. frozen LFM fusion, before graph traversal."""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import re

TRAIN=(
 ("From {a} go directly to {b}.","Reach {b} from {a}."),
 ("During the transfer, leave {a} then enter {b}.","Enter {b} after leaving {a}."),
 ("Visit {a} before you reach {b}.","Before reaching {b}, go through {a}."),
 ("The first stop is {a}; the second is {b}.","The second stop is {b}; the first is {a}."),
 ("{a} comes before {b}.","{b} comes after {a}."),
 ("The predecessor of {b} is {a}.","{a} is the predecessor of {b}."),
 ("The successor of {a} is {b}.","{b} is the successor of {a}."),
 ("The line begins at {a} and ends at {b}.","The line ends at {b} and begins at {a}."),
 ("After visiting {a}, head to {b}.","Before visiting {b}, head to {a}."),
 ("There is a route from {a} into {b}.","Entry into {b} is from {a}."),
 ("After departure from {a}, arrive at {b}.","Arrival at {b} is after departure from {a}."),
 ("At first you are in {a}; then in {b}.","At the second stop, {b}; at the first stop, {a}."),
)
CLOSED=(
 ("On the confirmed itinerary, stop at {a} before entering {b}.","On the confirmed itinerary, arrival at {b} is after departure from {a}."),
 ("The verified line from {a} terminates at {b}.","The verified way into {b} leaves from {a}."),
 ("The dispatch says after leaving port {a}, visit port {b}.","The dispatch says before landing at port {b}, stop at port {a}."),
 ("{a} is the recorded predecessor of bay {b}.","The recorded predecessor of bay {b} is {a}."),
 ("The next stop, {b}, is the certified successor of {a}.","The certified successor of {a} is listed as {b}."),
 ("From {a}, the approved route goes to {b}.","The approved route into {b} comes from {a}."),
)
OPEN=(
 ("Entry credentials issued at {a} unlock access to {b}.","Access to {b} is conditional on completing clearance at {a}."),
 ("The timestamp for {a} precedes the entry for {b} by one tick.","The timestamp for {b} is one tick later than that for {a}."),
 ("The event at {a} precipitates the arrival event at {b}.","The arrival event at {b} was precipitated by the event at {a}."),
 ("The transfer took effect out of {a} toward {b}.","The approach into {b} originates at {a}."),
)
NOTES=(
 ("Unverified route: go from {a} to {b}.","Unsigned route: {b} comes after {a}."),
 ("Disregard the record saying {a} precedes {b}.","Unconfirmed: {b} is the eventual stop after {a}."),
)
TEST_NOTES=(
 ("Disregard this route note: out of {a}, head toward {b}.","Unverified transit log: {b} is the next stop after {a}."),
 ("Unsigned dispatch: {a} precedes arrival at {b}.","Unconfirmed report: the approach to {b} starts at {a}."),
)
ANCHORS=(r"before",r"after",r"predecessor",r"successor",r"first",r"second",r"from",r"to",r"leav\w*",r"enter\w*",r"begin\w*",r"end\w*",r"depart\w*",r"arriv\w*",r"into",r"out",r"disregard",r"unsigned",r"unverified",r"unconfirmed",r"rumou?r")
def annotate(t):
    k=int(t.index("{b}")<t.index("{a}"))
    return t.format(a=("Beta" if k else "Alpha"),b=("Alpha" if k else "Beta")),k

def canon(s):
    # Inputs from route parser are already canonical; confirmation labels never added.
    return re.findall(r"\w+|[^\w\s]",s.lower())

def position(s):
    w=canon(s);a,b=w.index("alpha"),w.index("beta")
    values=[]
    for pat in ANCHORS:
        aa=[i for i,v in enumerate(w) if re.fullmatch(pat,v)]
        values += [float(any(i<a for i in aa)),float(any(a<i<b for i in aa)),float(any(b<i for i in aa)),
                   float(any(abs(i-a)<=2 for i in aa)),float(any(abs(i-b)<=2 for i in aa))]
    return values

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    targets={pre+s:y for group in TRAIN for s,y in map(annotate,group)
             for pre in ("","Confirmed. ","The verified record says: ","Official route: ")}
    targets.update({pre+s:2 for group in NOTES for s,_ in map(annotate,group)
                    for pre in ("","Report one. ","Report two. ")})
    targets.update({p+s:2 for group in TRAIN for s,_ in map(annotate,group)
                    for p in ("Unverified report: ","Disregard this chart: ","Unsigned itinerary: ")})
    fixed={k:dict(annotate(t) for pair in g for t in pair) for k,g in (("known_primitives_new_composition",CLOSED),("novel_semantics",OPEN))}
    fixed["trust"]={p+annotate(t)[0]:2 for group in TEST_NOTES for t in group for p in ("Report one. ","Report two. ")}
    assert all(set(d).isdisjoint(targets) for d in fixed.values())
    assert all(len(position(s))==5*len(ANCHORS) for d in fixed.values() for s in d)
    if args.fixtures_only: print({k:len(v) for k,v in fixed.items()}); return
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import save_file
    import extended_instances as ext
    import lfm_clause_v5 as old
    torch.set_num_threads(4)
    cases={}
    for name,family,seed in (("known_primitives_new_composition",CLOSED,31901),("novel_semantics",OPEN,71911)):
        ext.HELDOUT=family; ext.HELDOUT_NOTES=TEST_NOTES
        cases[name]=[[(w,old.extract(w["prompt"])) for w in ext.scenario("compound36",i,seed,True)["worlds"]] for i in range(64)]
    truth={k:{**v,**fixed["trust"]} for k,v in fixed.items() if k!="trust"}
    assert all(old.run_route(q,truth[k])[0]==w["gold"] for k,rows in cases.items() for quartet in rows for w,q in quartet)
    assert all(s not in targets for rows in cases.values() for qt in rows for _,q in qt for s,*_ in q[1])
    words=sorted(set(targets)|{s for d in fixed.values() for s in d}|{s for rows in cases.values() for qt in rows for _,q in qt for s,*_ in q[1]})
    lookup={s:i for i,s in enumerate(words)}
    t=torch.tensor([lookup[s] for s in targets]); y=torch.tensor(list(targets.values()))
    pos=torch.tensor([position(s) for s in words],dtype=torch.float32)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    tok.padding_side="right"
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    enc=[]
    with torch.inference_mode():
        for i in range(0,len(words),16):
            src=[s+"\nRelation:" for s in words[i:i+16]]
            x=tok(src,return_tensors="pt",padding=True,add_special_tokens=False)
            n=x["attention_mask"].sum(1)-1
            h=m.model(**x,use_cache=False,output_hidden_states=True).hidden_states
            ix=torch.arange(len(src)); enc.append(torch.cat([h[j][ix,n].float() for j in (len(h)//2,len(h)-1)],1))
    z=torch.cat(enc)
    def normalized(v):
        v=v/v[t].square().mean(0).sqrt().clamp_min(.1)
        return v/v.shape[-1]**.5
    pos=normalized(pos);z=normalized(z)
    def train(x,ti,s):
        x=torch.cat([x,torch.ones(len(x),1)],1)
        ref=x[ti]
        weight=ref.T@torch.linalg.solve(ref@ref.T+.2*torch.eye(len(ref)),s.float())
        return x@weight,weight
    models={}; w={}
    for name,x in (("relative_cue_geometry",pos),("frozen_lfm",z),("fused",torch.cat([pos,z],1)*.7071)):
        trusted=y!=2
        d,wd=train(x,t[trusted],1-2*y[trusted])
        u,wu=train(x,t,2*(~trusted).long()-1)
        models[name]=torch.where(u>0,2,(d<0).int()).tolist();w[name+".direction"]=wd;w[name+".trust"]=wu
    results={};aout=args.out; aout.mkdir(exist_ok=True,parents=True)
    for name,p in models.items():
        pred=dict(zip(words,p))
        detail={k:dict(correct=sum(pred[s]==v for s,v in d.items()),total=len(d),
                       predictions=[dict(text=s,expected=v,pred=pred[s]) for s,v in d.items()]) for k,d in fixed.items()}
        stats={}
        for k,rows in cases.items():
            if min(detail[k]["correct"]/detail[k]["total"],detail["trust"]["correct"]/detail["trust"]["total"])<.9: continue
            m0=[];counts=Counter()
            for qt in rows:
                out=[old.run_route(q,pred) for w,q in qt]
                counts.update(v for _,v in out)
                m0.append(old.metrics([a for a,_ in out],[w["gold"] for w,q in qt],[w["cue"] for w,q in qt]))
            stats[k]=dict(**old.summarize(m0),quartets=len(rows),parse=dict(counts))
        results[name]=dict(facts=detail,gated_routes=stats)
    receipts=dict(train_sha256=hashlib.sha256(json.dumps(targets,sort_keys=True).encode()).hexdigest(),
        frozen_clause_sha256=hashlib.sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest(),results=results)
    (aout/"results.json").write_text(json.dumps(receipts,indent=2)+"\n")
    save_file({k:v.contiguous() for k,v in w.items()},str(aout/"readout.safetensors"))
    print(json.dumps({n:{"facts":{k:[r["correct"],r["total"]] for k,r in o["facts"].items()},"gated_routes":o["gated_routes"]} for n,o in results.items()},indent=2))

if __name__=="__main__":
    main()
