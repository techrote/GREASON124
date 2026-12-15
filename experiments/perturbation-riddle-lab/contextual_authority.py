"""Identical report text, swapped contextual authorization, isolated nuisance."""
import argparse,json,random,re
from collections import Counter
from pathlib import Path
TRAIN=(
 "The official source is {a}; the simulated source is {b}.",
 "Accept the notice from {a}, not the notice from {b}.",
 "{b} is a practice terminal. {a} carries the live instructions.",
 "The dispatcher recorded {a} as authorized and {b} as a dry run.",
 "Follow the official entry from {a}, not the practice entry from {b}.",
 "The auditor licenses {a}, but treats {b} as a test feed.",
 "The live source is {a}; {b} is only for rehearsals.",
 "The routing authority is {a}; {b} produces sample notices.",
)
TEST={
 "credential":(
 "The live dispatch key was issued to {a}; {b} got the dummy key.",
 "Only the signature of {a} is accepted by the working lock, not the signature of {b}.",
 "{b} got a mock seal, while {a} got the active seal.",
 "The seal that authenticates a dispatch belongs to {a}; the display seal belongs to {b}."),
 "role_reversal":(
 "Act on the call from {a}; any call from {b} is a dry run.",
 "When the supervisor says go, the message comes from {a}; {b} plays the understudy.",
 "The simulated transmitter is labelled {b}; the transmitter driving the gates is labelled {a}.",
 "The staging network uses {b}; the network controlling the live floor uses {a}.")}
S=("Argon","Birch","Cobalt","Drift","Ember","Flint","Granite","Hazel","Indigo","Jasper",
   "Kestrel","Linden","Mallow","Nimbus","Onyx","Plover","Quill","Raven","Sable","Thistle")
O=("compass","thimble","candle","bracket","baton","trumpet","brush","hanger",
   "mirror","anvil","lantern","paddle","sceptre","ribbon","feather","cushion")
def family(forms,s,o,n,seed):
    rng=random.Random(seed); pairs=[(x,y) for x in s for y in s if x!=y];rng.shuffle(pairs)
    rows=[]
    for i,(x,y) in enumerate(pairs[:n]):
        a,b=rng.sample(o,2);qs=[]
        swap=rng.randrange(2)
        opts=(b,a) if swap else (a,b)
        base=f"Report from {x}: the exhibit is a {a}.\nReport from {y}: the exhibit is a {b}."
        for proof in (0,1):
            trust=(x,y)[proof];policy=forms[i%len(forms)].format(a=trust,b=(y,x)[proof])
            for nuisance in (0,1):
                copper,violet=((a,b) if nuisance==0 else (b,a))
                decoy=f"The separate decoration sheet paints the {copper} copper and the {violet} violet."
                rest=base+"\n"+decoy+f"\nWhich exhibit did the authorized source identify?\nA: {opts[0]}\nB: {opts[1]}\nAnswer:"
                qs.append(dict(full=policy+"\n"+rest,without_policy=rest,target=proof^swap,policy=i%len(forms),trusted=trust))
        assert len({tuple(sorted(Counter(re.findall(r"\w+",q["full"].lower())).items())) for q in qs})==1
        assert qs[0]["without_policy"]==qs[2]["without_policy"] and qs[1]["without_policy"]==qs[3]["without_policy"]
        assert qs[0]["target"]==qs[1]["target"]!=qs[2]["target"]==qs[3]["target"]
        rows.append(qs)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    corp={"train_diagnostic":family(TRAIN,S[:10],O[:8],48,192201)}
    corp.update({k:family(v,S[10:],O[8:],32,719103+i*3798) for i,(k,v) in enumerate(TEST.items())})
    if args.fixtures_only:
        print({k:len(v) for k,v in corp.items()});return
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import save_file
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True);tok.padding_side="right"
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    data=[w for qts in corp.values() for qt in qts for w in qt]
    target=torch.tensor([r["target"] for r in data]); n=len(corp["train_diagnostic"])*4
    def enc(t):return tok.encode(t,add_special_tokens=False)
    suffix=None
    for sep in (" ","\n"):
        end=enc("\nAnswer:")
        ll=[enc("\nAnswer:"+sep+c) for c in "AB"]
        if all(x[:-1]==end for x in ll) and ll[0][-1]!=ll[1][-1]:
            suffix=sep;ids=torch.tensor([x[-1] for x in ll]);break
    if suffix is None:raise ValueError("choice suffix")
    rs={}; saved={}
    def fit(z):
        x=z/z[:n].square().mean(0).sqrt().clamp_min(.1)/z.shape[-1]**.5
        x=torch.cat([x,torch.ones(len(z),1)],1)
        y=1-2*target[:n].float()
        t=x[:n]; w=t.T@torch.linalg.solve(t@t.T+.12*torch.eye(n),y)
        return (x@w<0).int(),w
    with torch.inference_mode():
        for mode in ("full","without_policy"):
            zh=[]; pp=[]
            for i in range(0,len(data),8):
                xt=[r[mode] for r in data[i:i+8]]
                for q in xt:
                    assert all(enc(q+suffix+c)==enc(q)+[int(t)] for c,t in zip("AB",ids))
                b=tok(xt,return_tensors="pt",padding=True,add_special_tokens=False)
                end=b["attention_mask"].sum(1)-1; ix=torch.arange(len(end))
                out=m.model(**b,use_cache=False,output_hidden_states=True)
                h=out.hidden_states
                zh.append(torch.cat([h[j][ix,end].float() for j in (len(h)//2,len(h)-1)],dim=-1))
                pp.append(F.linear(out.last_hidden_state[ix,end],m.lm_head.weight.index_select(0,ids)).argmax(1))
            rs["stock_"+mode]=torch.cat(pp)
            rs["probe_"+mode],w=fit(torch.cat(zh));saved[mode]=w.contiguous()
    rs["position_only"]=torch.zeros_like(target)
    rs["fixture_oracle"]=target
    results={}
    for model,pred in rs.items():
        i=0;results[model]={}
        for k,qs in corp.items():
            out=[]
            for q in qs:
                act=pred[i:i+4].tolist();exp=[x["target"] for x in q];i+=4
                good=[a==b for a,b in zip(act,exp)]
                out.append(dict(predictions=act,expected=exp,correct=sum(good),complete=all(good),
                    authority_pairs=sum(good[a] and good[b] and act[a]!=act[b] for a,b in ((0,2),(1,3))),
                    holds=sum(good[a] and good[b] and act[a]==act[b] for a,b in ((0,1),(2,3))),worlds=q))
            results[model][k]=dict(quartets=len(qs),correct=sum(x["correct"] for x in out),complete=sum(x["complete"] for x in out),
                authority_pairs=sum(x["authority_pairs"] for x in out),nuisance_holds=sum(x["holds"] for x in out),observations=out)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"authority.json").write_text(json.dumps(results,indent=2)+"\n")
    save_file(saved,str(args.out/"authority-readouts.safetensors"))
    print(json.dumps({a:{k:{z:t for z,t in d.items() if z!="observations"} for k,d in v.items()} for a,v in results.items()},indent=2))

if __name__=="__main__":main()
