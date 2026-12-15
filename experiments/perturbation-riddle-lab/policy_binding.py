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

def main():
    p=argparse.ArgumentParser();p.add_argument("--model-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--fixtures-only",action="store_true");args=p.parse_args()
    ss={"train":samples(TRAIN,"Alpha","Beta")};ss.update({k:samples(v,"Cedar","Juniper") for k,v in FRESH.items()})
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
    cue=torch.stack([span(s) for s in texts])
    hidden=[]
    with torch.inference_mode():
        for i in range(0,len(texts),8):
            part=texts[i:i+8]
            prompts=[f"Authorization policy: {s}\nAssess whether {n} is the authorized source.\nEvidence:"
                     for s in part for n in ("Alpha","Beta")]
            b=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
            end=b["attention_mask"].sum(1)-1;idx=torch.arange(len(end))
            hs=m.model(**b,use_cache=False,output_hidden_states=True).hidden_states
            zz=torch.cat([hs[j][idx,end].float() for j in (len(hs)//2,len(hs)-1)],dim=-1)
            pair=zz.reshape(len(part),2,-1)
            hidden.append(pair[:,0]-pair[:,1])
    z=torch.cat(hidden)
    def scale(x):return x/x[:n].square().mean(0).sqrt().clamp_min(.1)/x.shape[-1]**.5
    zz=scale(z);cc=scale(cue)
    score0={}
    def fit(x,train_x=None):
        t=x[:n] if train_x is None else train_x
        w=t.T@torch.linalg.solve(t@t.T+.08*torch.eye(n),expected[:n])
        return x@w,w
    xx=torch.cat([cc,zz],dim=1)*.70710678118
    arms={"near_cues":fit(cc),"frozen_lfm_policy":fit(zz),"fused":fit(xx)}
    for seed in (301,503,607):
        ix=torch.randperm(n,generator=torch.Generator().manual_seed(seed))
        arms["shuffle_"+str(seed)]=fit(xx,torch.cat([cc[:n],zz[ix]],dim=1)*.70710678118)
    arms["no_policy"]=(torch.zeros(len(texts)),None)
    arms["first_source_mentioned"]=(1.-2.*torch.tensor([v["first_mentioned"] for v in allrows]),None)
    def counts(d):
        out={};i=0
        for k,rows in ss.items():
            scores=d[i:i+len(rows)].tolist();i+=len(rows)
            a=[dict(**r,margin=v,correct=v!=0 and int(v<0)==r["target"]) for r,v in zip(rows,scores)]
            out[k]=dict(correct=sum(r["correct"] for r in a),total=len(a),
                        strict_pairs=sum(x["correct"] and y["correct"] for x,y in zip(a[::2],a[1::2])),
                        pairs=len(a)//2,strict_complete=sum(all(q["correct"] for q in a[j:j+4]) for j in range(0,len(a),4)),
                        quartets=len(a)//4,observations=a)
        return out
    receipts={k:counts(d) for k,(d,w) in arms.items()}
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"bind.json").write_text(json.dumps(receipts,indent=2)+"\n")
    save_file({k:w.contiguous() for k,(d,w) in arms.items() if w is not None},str(args.out/"binding-readouts.safetensors"))
    print(json.dumps({a:{k:{q:v for q,v in d.items() if q!="observations"} for k,d in r.items()} for a,r in receipts.items()},indent=2))
if __name__=="__main__":main()
