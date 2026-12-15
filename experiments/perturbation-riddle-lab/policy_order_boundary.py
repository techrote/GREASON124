"""Authority as a separate binding task, then a deterministic report lookup."""
import argparse,json,random,re
from collections import Counter
from pathlib import Path

# Two clauses cross the meaning with which source is mentioned first.
# Each semantic family also swaps the names, holding the word bag fixed.
TRAIN=(
 ("The valid channel is {a};","the practice channel is {b}."),
 ("Use {a} on the live run;","put {b} in the rehearsal."),
 ("The seal assigned to {a} is accepted;","the seal assigned to {b} is a dummy."),
 ("The real message is from {a};","the false message is from {b}."),
 ("{a} transmits on the working channel;","{b} transmits on the simulated channel."),
 ("Approve {a};","reject {b}."),
 ("The one to follow is {a};","the one to ignore is {b}."),
 ("The real sender is {a};","the real sender is not {b}."),
 ("The working dispatch was sent by {a};","{b} only tested the microphone."),
)
FRESH={
 "reordered_meta":(
 ("For the real run, the authenticated source is {a};","the simulated traffic is {b}."),
 ("The working dispatch arrives from {a};","the microphone check comes from {b}."),
 ("The accepted seal belongs to {a};","the dummy seal belongs to {b}."),
 ("Accept the dispatch from {a};","the practice circuit goes to {b}."),
 ("The approved signal is credited to {a};","the rehearsal sends through {b}."),
 ("The actual authority uses {a};","the false source is {b}."),
 ),
 "negation_scope":(
 ("It is {a} that is approved;","it is {b} that is rejected."),
 ("The report from {a} is not false;","the report from {b} is not valid."),
 ("The real sender is {a};","the statement that {b} is the authorized sender is false."),
 ("Follow {a};","the instruction to follow {b} is a dummy."),
 ("The simulator's role is not assigned to {a};","it is assigned to {b}."),
 ("The authorized sender is not {b};","the rehearsal is not assigned to {a}."),
 ),
 "novel_context":(
 ("{a} received the functional credential;","{b} was issued a plastic counter."),
 ("The credential able to open the newsroom belongs to {a};","{b} carries a prop."),
 ("The gate control responds to {a};","{b} is operated by understudies."),
 ("For the performance use {a};","{b} broadcasts for technical rehearsal only."),
 ("The supervisor listens to {a} on the control link;","they leave {b} on standby."),
 ("The source entitled to publish an order is {a};","the mock console is {b}."),
 ),
 "conditional_voice":(
 ("Only the principal channel belongs to {a};","{b} carries the rehearsal feed."),
 ("The record approved for the live gate was sent by {a};","{b} operates a practice channel."),
 ("The operational console receives from {a};","{b} is confined to the simulator."),
 ("The trusted register associates dispatch with {a};","the dummy filing system associates it with {b}."),
 ),
 "conditional_exclusion":(
 ("The authority is not the source named {b};","follow {a}."),
 ("Do not grant {b} the actual signing key;","give the live key to {a}."),
 ("The public evidence from {a} was accepted;","the example offered by {b} was not accepted."),
 ("Reject the claim that {b} speaks for the dispatcher;","the dispatcher delegated power to {a}."),
 )
}
ANCHORS=("valid","practice","live","rehearsal","accepted","dummy","real","false","working","simulated","approve","reject","follow","not","authenticated","authorized","working","mock")
def samples(templates,p1,p2):
    rr=[]
    for i,(left,right) in enumerate(templates):
        qq=[]
        surface=(left.rstrip(".;")+"; "+right.rstrip(".;")+".",
                 right.rstrip(".;")+"; "+left.rstrip(".;")+".")
        for reorder,t in enumerate(surface):
            for a,b in ((p1,p2),(p2,p1)):
                s=t.format(a=a,b=b)
                first=int(s.index(p2)<s.index(p1))
                qq.append(dict(text=s,template=i,reorder=reorder,target=int(a==p2),left=p1,right=p2,first_mentioned=first))
        assert len({tuple(sorted(Counter(re.findall(r"\w+",r["text"].lower())).items())) for r in qq})==1
        assert {(r["target"],r["first_mentioned"]) for r in qq}=={(0,0),(0,1),(1,0),(1,1)}
        rr.extend(qq)
    return rr

def amendments():
    variants=(
        ("Authorize {n} for the live dispatch","The later instruction overrides the earlier one","The earlier instruction overrides the later one"),
        ("Record {n} as the official sender","Where the instructions conflict, use the final entry","Where the instructions conflict, use the initial entry"),
        ("Accept the signal from {n}","Newer entries take precedence over older entries","Older entries take precedence over newer entries"),
        ("Give the valid channel to {n}","Only the second instruction has effect","Only the first instruction has effect"),
        ("The working credential belongs to {n}","The directive that follows supersedes the one preceding it","The directive that precedes supersedes the one following it"),
        ("{n} speaks for the supervisor","In the event of conflict, the subsequent directive prevails","In the event of conflict, the preceding directive prevails"),
    )
    out={"last_amendment":[],"first_amendment":[]}
    for k,mode in enumerate(out):
        for i,(clause,last,first) in enumerate(variants):
            for order in (0,1):
                for polarity in (0,1):
                    names=("Cedar","Juniper")
                    one,two=names if not polarity else names[::-1]
                    if order: one,two=two,one
                    left,right=(clause.format(n=v) for v in (one,two))
                    winner=(two,one)[k]
                    out[mode].append(dict(text=f"{left}; {right}. || {(last,first)[k]}.",
                         template=i,reorder=order,target=int(winner==names[1]),
                         left=names[0],right=names[1],first_mentioned=int(one==names[1]),sensitive=True))
        assert all(out[mode][i]["target"]!=out[mode][i+2]["target"] for i in range(0,len(out[mode]),4))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--fixtures-only",action="store_true");args=p.parse_args()
    ss={"train":samples(TRAIN,"Alpha","Beta")};ss.update({k:samples(v,"Cedar","Juniper") for k,v in FRESH.items()})
    ss.update(amendments())
    if args.fixtures_only:print({k:len(v) for k,v in ss.items()});return
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import save_file
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True);tok.padding_side="right"
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    allrows=[r for v in ss.values() for r in v];n=len(ss["train"])
    y=torch.tensor([r["target"] for r in allrows]);expected=1-2.*y
    def canon(r):
        l,r0=r["left"],r["right"]
        return re.sub(r"\b(?:"+l+"|"+r0+r")\b",lambda x:"Alpha" if x[0]==l else "Beta",r["text"])
    texts=[canon(r) for r in allrows]
    def span(x):
        w=re.findall(r"\w+|[^\w\s]",x.lower())
        rows=[]
        for name in ("alpha","beta"):
            positions=[j for j,s in enumerate(w) if s==name]
            vals=[]
            delimiters=[j for j,s in enumerate(w) if s in (".",";")]
            for v in ANCHORS:
                vv=[j for j,s in enumerate(w) if s==v or s.rstrip("sd")==v]
                for side in (-1,1):
                    near=sum(any(0<side*(j-i)<=4 and not any(min(i,j)<k<max(i,j) for k in delimiters)
                          for j in vv) for i in positions)
                    vals.append(near)
            rows.append(torch.tensor(vals,dtype=torch.float32))
        return rows[0]-rows[1]
    def switch(x):
        return re.sub(r"\b(Alpha|Beta)\b",lambda v:"Beta" if v[0]=="Alpha" else "Alpha",x)
    def reorder(x):
        body,sep,tail=x.partition(" || ")
        a,b=(v.strip(" .;") for v in body.split(";"))
        return b+"; "+a+"."+sep+tail
    views=[[f(s) for s in texts] for f in (lambda s:s,switch,reorder,lambda s:switch(reorder(s)))]
    cue_views=[torch.stack([span(s) for s in v]) for v in views]
    uniques=sorted(set(s for v in views for s in v))
    pos={s:i for i,s in enumerate(uniques)}
    hidden=[]
    with torch.inference_mode():
        for i in range(0,len(uniques),8):
            part=uniques[i:i+8]
            prompts=[f"Authorization policy: {s}\nAssess whether {n} is the authorized source.\nEvidence:"
                    for s in part for n in ("Alpha","Beta")]
            b=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
            end=b["attention_mask"].sum(1)-1;idx=torch.arange(len(end))
            hs=m.model(**b,use_cache=False,output_hidden_states=True).hidden_states
            zz=torch.cat([hs[j][idx,end].float() for j in (len(hs)//2,len(hs)-1)],dim=-1)
            pair=zz.reshape(len(part),2,-1);hidden.append(pair[:,0]-pair[:,1])
    bank=torch.cat(hidden)
    z_views=[bank[torch.tensor([pos[s] for s in v])] for v in views]
    def scale(x):return x/x[:n].square().mean(0).sqrt().clamp_min(.1)/x.shape[-1]**.5
    def odd(v):return (v[0]-v[1])*.5
    def invariant(v):return ((v[0]-v[1])+(v[2]-v[3]))*.25
    def fit(x):
        t=x[:n]
        w=t.T@torch.linalg.solve(t@t.T+.08*torch.eye(n),expected[:n])
        return x@w,w
    parity=torch.tensor([-1. if r.get("sensitive") else 1. for r in allrows]).view(-1,1)
    def matched_order_parity(v):return ((v[0]-v[1])+parity*(v[2]-v[3]))*.25
    arms={}
    for name,op in (("raw",lambda v:v[0]),("identity_odd",odd),("identity_odd_order_avg",invariant),("known_policy_order_parity",matched_order_parity)):
        a,b=scale(op(cue_views)),scale(op(z_views))
        arms[name+"_near_cues"]=fit(a);arms[name+"_frozen_lfm"]=fit(b)
        arms[name+"_fused"]=fit(torch.cat([a,b],dim=1)*.70710678118)
    arms["no_policy"]=(torch.zeros(len(texts)),None)
    arms["first_source_mentioned"]=(1.-2.*torch.tensor([v["first_mentioned"] for v in allrows]),None)
    arms["explicit_rule_oracle_on_amendments"]=(torch.tensor([0. if not r.get("sensitive") else 1.-2.*(r["first_mentioned"]^(r in ss["last_amendment"])) for r in allrows]),None)
    def counts(d):
        out={};i=0
        for k,rows in ss.items():
            scores=d[i:i+len(rows)].tolist();i+=len(rows)
            a=[dict(**r,margin=v,correct=abs(v)>1e-7 and int(v<0)==r["target"]) for r,v in zip(rows,scores)]
            out[k]=dict(correct=sum(r["correct"] for r in a),total=len(a),
                        strict_pairs=sum(x["correct"] and y["correct"] for x,y in zip(a[::2],a[1::2])),
                        pairs=len(a)//2,strict_complete=sum(all(q["correct"] for q in a[j:j+4]) for j in range(0,len(a),4)),
                        quartets=len(a)//4,observations=a)
        return out
    receipts={k:counts(d) for k,(d,w) in arms.items()}
    print(json.dumps({k:[receipts[a][k]["strict_complete"] for a in ("identity_odd_order_avg_fused","known_policy_order_parity_fused","explicit_rule_oracle_on_amendments")] for k in amendments()}),flush=True)
    assert all(receipts["identity_odd_order_avg_fused"][k]["strict_complete"]==0 for k in amendments())
    assert all(receipts["explicit_rule_oracle_on_amendments"][k]["strict_complete"]==6 for k in amendments())
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"bind.json").write_text(json.dumps(receipts,indent=2)+"\n")
    save_file({k:w.contiguous() for k,(d,w) in arms.items() if w is not None},str(args.out/"binding-readouts.safetensors"))
    print(json.dumps({a:{k:{q:v for q,v in d.items() if q!="observations"} for k,d in r.items()} for a,r in receipts.items()},indent=2))
if __name__=="__main__":main()
