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
 ("According to the morning despatch, depart {a} to land at {b}.","According to the morning despatch, landing at {b} is after leaving {a}."),
 ("The clerk calls {a} the predecessor of platform {b}.","The clerk names {b} after its predecessor {a} on the itinerary."),
 ("At the locked junction, the path leading from {a} enters {b}.","The locked junction is entered at {b} from the track that leaves {a}."),
 ("From the covered stop {a}, proceed to the arrival board at {b}.","The arrival board at {b} is reached directly from the covered stop {a}."),
 ("Before reaching the second hub {b}, stop at the first hub {a}.","After stopping at the first hub {a}, reach the second hub {b}."),
 ("The branch begins at platform {a} and ends beside platform {b}.","The branch ends beside platform {b}, having begun at platform {a}."),
 ("From the guard post {a}, the route terminates at terminal {b}.","The route terminates at terminal {b} and leads from the guard post {a}."),
 ("After the signal at {a}, enter the waiting hall {b}.","The waiting hall {b} is entered after the signal at {a}."),
)
OPEN=(
 ("Clearing the customs register at {a} is sufficient to initiate the next admission at {b}.","The next admission at {b} is contingent on satisfying the customs register at {a}."),
 ("The train's outgoing timestamp is attached to {a}; its immediate incoming timestamp is attached to {b}.","The train's incoming timestamp is at {b}; its immediately preceding outgoing timestamp was at {a}."),
 ("On a chronological reading of events, the instruction acknowledged at {a} is followed by the acknowledgment at {b}.","The acknowledgment at {b} is subsequent to the one at {a} in the sequence."),
 ("The survey traces a single conveyance outward from {a} and inward at {b}.","The survey found the conveyance inward at {b} immediately after its outward leg from {a}."),
 ("Gate {a} dispatches the only shuttle accepted by gate {b}.","Gate {b} accepts the only shuttle dispatched by gate {a}."),
 ("The pass is first relinquished at {a}, then a replacement is collected at {b}.","Collection of the pass at {b} immediately succeeds surrendering it at {a}."),
 ("A traveler recorded a release at {a} and then a commitment at {b}.","The recorded commitment at {b} was only valid following release at {a}."),
 ("The archive puts the stop at {a} immediately prior to the entry timestamp for {b}.","The entry timestamp for {b} is directly subsequent to the stop at {a}."),
)
FURTHER=(
 ("The verified corridor begins in {a} and terminates in {b}.","Its far end is {b}; the corridor begins in {a}."),
 ("Before entering the hangar at {b}, pass through the gate at {a}.","After passing through the gate at {a}, enter the hangar at {b}."),
 ("A dispatch takes the cargo from {a} to the receiving bay {b}.","The receiving bay {b} is supplied from the dispatch at {a}."),
 ("The signed roster puts {a} first, then {b} second.","The signed roster puts {b} second and {a} first."),
 ("The route lists {a} as the stop prior to arrival at {b}.","The route lists arrival at {b} subsequent to the stop at {a}."),
 ("To reach the terminus at {b}, use the departure from {a}.","Use the departure from {a} to reach the terminus at {b}."),
)
DEEP=(
 ("Departing the staging point {a}, enter the arrival bay {b}.","The arrival bay {b} accepts departures originating from {a}."),
 ("The register names {a} as the predecessor of dock {b}.","Dock {b} has {a} as the named predecessor in the register."),
 ("The published schedule places {a} before the arrival at {b}.","Arrival at {b} is after the scheduled stop at {a}."),
 ("The approved corridor starts at platform {a} and terminates at platform {b}.","Platform {b} terminates a corridor that starts at {a}."),
 ("On the departure board, {a} is earlier than {b}.","On the departure board, the later of these stops is {b}; the earlier one is {a}."),
 ("First the transport stops at {a}, then it stops at {b}.","Its second stop is {b}; its first stop is {a}."),
 ("Transit may start from {a}, with the next station at {b}.","The next station {b} follows transit departing from {a}."),
 ("A certified transfer connects the exit from {a} to the entrance at {b}.","At the certified transfer, the entrance at {b} receives the exit from {a}."),
)
DEEP_NOTES=(
 ("An unsigned note claims entry at {b} through the exit at {a}.","Do not use this rumour of a departure from {a} to {b}."),
 ("The unverified slate says {a} was the station before {b}.","Disregard this report claiming that {b} succeeds {a}."),
)
NOTES=(
 ("Unverified route: go from {a} to {b}.","Unsigned route: {b} comes after {a}."),
 ("Disregard the record saying {a} precedes {b}.","Unconfirmed: {b} is the eventual stop after {a}."),
)
TEST_NOTES=(
 ("Disregard this unapproved spur from {a} toward {b}.","Unverified control ticket: the hall {b} is next after {a}."),
 ("Unsigned operator memo: {a} precedes the journey to {b}.","Unconfirmed lock log: {b} was entered from {a}."),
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

def path_consensus(case, evidence):
    # Restricted to known single-chain components. Evidence assigns trust
    # and an oriented score to each quoted fact without access to solutions.
    q,clauses,items,options=case
    graph={}
    margin={}
    for line,a,b in clauses:
        direction,reject=evidence[line]
        if reject>0:continue
        if a==b or (a,b) in margin:return -1,"duplicate_or_self_edge"
        graph.setdefault(a,set()).add(b);graph.setdefault(b,set()).add(a)
        margin[a,b]=float(direction);margin[b,a]=-float(direction)
    if q not in graph:return -1,"query_disconnected"
    component={q}; todo=[q]
    for node in todo:
        for nei in graph.get(node,()):
            if nei not in component:component.add(nei);todo.append(nei)
    if any(len(graph[n])>2 for n in component):return -1,"confirmed_fork"
    ends=sorted(n for n in component if len(graph[n])==1)
    if len(ends)!=2:return -1,"cycle_or_isolate"
    if any(n not in component or n not in items for n in ends):return -1,"missing_terminal"
    route=[ends[0]]
    while route[-1]!=ends[1]:
        ans=graph[route[-1]]-set(route)
        if len(ans)!=1:return -1,"cannot_trace_single_chain"
        route.append(ans.pop())
    if len(route)!=len(component):return -1,"cannot_trace_single_chain"
    # The query is interior. Match the entire physical chain in either
    # direction; a local orientation error need not reject every world.
    signed=sum(margin[a,b] for a,b in zip(route,route[1:]))
    if abs(signed)<=1e-7:return -1,"unoriented"
    end=ends[1] if signed>0 else ends[0]
    if end==q or items[end] not in options:return -1,"bad_terminal"
    return options.index(items[end]),"ok"

def corruption_checks(case, templates, good, evidence):
    query,cl,items,opts=case
    true_edges=[(a,b) for s,a,b in cl if good[s]!=2]
    degree=Counter(v for pair in true_edges for v in pair)
    adj={}
    for a,b in true_edges:adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
    comp={query};todo=[query]
    for n in todo:
        for p in adj[n]:
            if p not in comp:comp.add(p);todo.append(p)
    ends=[a for a in comp if degree[a]==1]
    extra="Synthetic trusted fault"
    fault={**evidence,extra:(1.,-1.)}
    pick=sorted(set(adj)-comp)[0]
    cases = {"fork":(query,cl+[(extra,query,pick)],items,opts),
             "cycle":(query,cl+[(extra,ends[0],ends[1])],items,opts)}
    return {k:path_consensus(q,fault)[1] for k,q in cases.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--trained",type=Path,required=True)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    targets={pre+s:y for group in TRAIN for s,y in map(annotate,group)
             for pre in ("","Confirmed. ","The verified record says: ","Official route: ")}
    targets.update({pre+s:2 for group in NOTES for s,_ in map(annotate,group)
                    for pre in ("","Report one. ","Report two. ")})
    targets.update({p+s:2 for group in TRAIN for s,_ in map(annotate,group)
                    for p in ("Unverified report: ","Disregard this chart: ","Unsigned itinerary: ")})
    fixed={k:dict(annotate(t) for pair in g for t in pair) for k,g in (("known_primitives_new_composition",CLOSED),("novel_semantics",OPEN),("further_unseen_constructions",FURTHER),("deep_unseen_42_56",DEEP),("deep_unseen_58_72",DEEP))}
    fixed["trust"]={p+annotate(t)[0]:2 for group in (*TEST_NOTES,*DEEP_NOTES) for t in group for p in ("Report one. ","Report two. ")}
    assert all(set(d).isdisjoint(targets) for d in fixed.values())
    assert all(len(position(s))==5*len(ANCHORS) for d in fixed.values() for s in d)
    if args.fixtures_only: print({k:len(v) for k,v in fixed.items()}); return
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import load_file,save_file
    import chain_depth_instances as ext
    import lfm_clause_v5 as old
    torch.set_num_threads(4)
    cases={}
    for name,family,seed in (("known_primitives_new_composition",CLOSED,211091),("novel_semantics",OPEN,251093),("further_unseen_constructions",FURTHER,311011),("deep_unseen_42_56",DEEP,760013),("deep_unseen_58_72",DEEP,760021)):
        ext.HELDOUT=family; ext.HELDOUT_NOTES=DEEP_NOTES if name.startswith("deep_") else TEST_NOTES
        lower={"deep_unseen_42_56":42,"deep_unseen_58_72":58}.get(name)
        cases[name]=[[(w,old.extract(w["prompt"])) for w in ext.scenario("compound36",i,seed,True,
            forced_depth=None if lower is None else lower+(i*7)%15)["worlds"]] for i in range(64)]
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
    models={}; w={}; raw={}
    archived=load_file(args.trained)
    for name,x in (("relative_cue_geometry",pos),("frozen_lfm",z),("fused",torch.cat([pos,z],1)*.7071)):
        wd,wu=archived[name+".direction"],archived[name+".trust"]
        aug=torch.cat([x,torch.ones(len(x),1)],1)
        d,u=aug@wd,aug@wu
        models[name]=torch.where(u>0,2,(d<0).int()).tolist();w[name+".direction"]=wd;w[name+".trust"]=wu
        raw[name]=list(zip(d.tolist(),u.tolist()))
    # Negative controls: destroy only correspondence of training LFM rows;
    # leave symbolic features, test features, labels and regularization identical.
    for seed in (73,89,127):
        perm=torch.randperm(len(t),generator=torch.Generator().manual_seed(seed))
        zz=z.clone()
        zz[t]=z[t[perm]]
        xt=torch.cat([pos,zz],1)*.7071
        trusted=y!=2
        _,wd=train(xt,t[trusted],1-2*y[trusted]); _,wu=train(xt,t,2*(~trusted).long()-1)
        aug=torch.cat([torch.cat([pos,z],1)*.7071,torch.ones(len(z),1)],1)
        name=f"fused_shuffled_{seed}"
        d,u=aug@wd,aug@wu
        models[name]=torch.where(u>0,2,(d<0).int()).tolist()
        raw[name]=list(zip(d.tolist(),u.tolist()))
        w[name+".direction"]=wd;w[name+".trust"]=wu
    raw["fused_direction_lfm_trust"]=[(d,lfm_u) for (d,_),(_,lfm_u) in zip(raw["fused"],raw["frozen_lfm"])]
    raw["cue_direction_lfm_trust"]=[(d,lfm_u) for (d,_),(_,lfm_u) in zip(raw["relative_cue_geometry"],raw["frozen_lfm"])]
    raw["no_direction"]= [(0.,u) for d,u in raw["fused_direction_lfm_trust"]]
    constrained={}
    for name,e in raw.items():
        evidence=dict(zip(words,e))
        constrained[name]={}
        for k,rows in cases.items():
            m0=[];counts=Counter()
            for qt in rows:
                out=[path_consensus(q,evidence) for w,q in qt]
                counts.update(v for _,v in out)
                m0.append(old.metrics([a for a,_ in out],[w["gold"] for w,q in qt],[w["cue"] for w,q in qt]))
            checks=Counter()
            for qt in rows[:16]:
                check=corruption_checks(qt[0][1],None,truth[k],evidence)
                checks.update(f"{k}:{why}" for k,why in check.items())
            constrained[name][k]=dict(**old.summarize(m0),quartets=len(rows),parse=dict(counts),negative_checks=dict(checks))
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
        frozen_clause_sha256=hashlib.sha256(json.dumps(fixed,sort_keys=True).encode()).hexdigest(),results=results,constrained=constrained)
    (aout/"results.json").write_text(json.dumps(receipts,indent=2)+"\n")
    save_file({k:v.contiguous() for k,v in w.items()},str(aout/"readout.safetensors"))
    print(json.dumps(constrained,indent=2))

if __name__=="__main__":
    main()
