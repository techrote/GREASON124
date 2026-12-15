"""Small multi-block LoRA pilot with source/destination supervision and whole-family holdouts."""
import argparse
import json
from pathlib import Path
import re
import time

from lfm_precedence import TRAIN

NEW = {
    "trigger_order": (
        ("The event at {a} set in motion the later alarm at {b}.","The delayed alarm at {b} was set in motion by the event at {a}."),
        ("An occurrence at {a} caused the following occurrence at {b}.","The occurrence at {b} followed as a consequence of the one at {a}."),
        ("The start signal at {a} triggered a subsequent signal at {b}.","The subsequent signal at {b} was triggered by the start signal at {a}."),
        ("On the forward timeline the action at {a} gives rise to the action at {b}.","The action at {b} arises later as the result of the action at {a}."),
        ("No action at {b} occurred before the trigger at {a}.","The trigger at {a} was a prerequisite for the action at {b}."),
        ("The cause at {a} occurred ahead of its effect at {b}.","The effect at {b} occurred only after its cause at {a}."),
    ),
    "reverse_records": (
        ("The oldest-to-youngest index reads {a}; {b}.","The youngest-to-oldest index reads {b}; {a}."),
        ("The older receipt is labelled {a}, the succeeding receipt {b}.","The more recent receipt is labelled {b}, the preceding receipt {a}."),
        ("It is recorded that {a} was the earlier visit, followed by {b}.","Reading the record from the finish toward the start gives {b} then {a}."),
        ("Going forward through recorded time shows {a} and subsequently {b}.","Going backward through recorded time shows {b} and previously {a}."),
        ("The first mark on the chronological track was {a}; the next mark was {b}.","The first mark on the reverse chronological track was {b}; the next mark was {a}."),
        ("The chronology was archived in ascending order, {a} followed by {b}.","The chronology was archived in descending order, {b} followed by {a}."),
    ),
}
def pairs(grammars):
    for k,(f,b) in enumerate(grammars):
        for direction in (0,1):
            a,z=("Beta","Alpha") if direction else ("Alpha","Beta")
            for phrasing,t in enumerate((f,b)):
                source=t.format(a=a,b=z)
                assert source.count("Alpha")==source.count("Beta")==1
                yield k,direction,phrasing,source

def validate():
    train=list(pairs(TRAIN)); test={k:list(pairs(v)) for k,v in NEW.items()}
    ts={x[3] for x in train}
    assert len(ts)==len(train)
    assert all(len(set(x[3] for x in s))==len(s) and ts.isdisjoint(x[3] for x in s) for s in test.values())
    return train,test

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--steps",type=int,default=96)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    train,test=validate()
    if args.fixtures_only:
        print({k:len(v) for k,v in test.items()});return
    import random
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from safetensors.torch import save_file
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import parametrize
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    rng=random.Random(2026)
    started=time.monotonic()
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    m.requires_grad_(False)
    def encode(text):return tok.encode(text,add_special_tokens=False)
    end="\nAnswer:"
    suffix=None
    for sep in (" ","","\n"):
        a,b=(encode(end+sep+c) for c in ("A","B"))
        if a[:-1]==b[:-1]==encode(end) and len(a)==len(b)==len(encode(end))+1 and a[-1]!=b[-1]:
            suffix=sep; label_ids=torch.tensor([a[-1],b[-1]]); break
    if suffix is None:raise ValueError("unstable label token boundaries")
    pad=tok.pad_token_id
    pool={r[3] for r in train}|{r[3] for rows in test.values() for r in rows}
    prompts={}
    for s in pool:
        for late in (0,1):
            q="Which station's event is later?" if late else "Which station's event is earlier?"
            text=f"Read the record and return the named station.\nRecord: {s}\n{q}\nA: Alpha\nB: Beta"+end
            t=encode(text)
            assert all(encode(text+suffix+answer)==t+[int(x)] for answer,x in zip(("A","B"),label_ids))
            prompts[s,late]=t
    def scores(rows):
        pp=[prompts[s,late] for s,late in rows]
        lengths=torch.tensor([len(p) for p in pp])
        w=int(lengths.max())
        inputs=torch.tensor([p+[pad]*(w-len(p)) for p in pp])
        mask=torch.arange(w)[None,:]<lengths[:,None]
        h=m.model(input_ids=inputs,attention_mask=mask.long(),use_cache=False).last_hidden_state
        return F.linear(h[torch.arange(len(pp)),lengths-1],m.lm_head.weight.index_select(0,label_ids)).float()
    def qualify():
        reports={}
        with torch.no_grad():
            for name,rows in test.items():
                preds=[]
                for i in range(0,len(rows),4):
                    pl=rows[i:i+4]
                    preds.extend(scores([(s,late) for _,_,_,s in pl for late in (0,1)]).argmax(1).tolist())
                target=[direction^late for _,direction,_,_ in rows for late in (0,1)]
                obs=[a==b for a,b in zip(preds,target)]
                groups={k:[] for k,_,_,_ in rows}
                detail=[]
                for j,(k,d,p,s) in enumerate(rows):
                    groups[k]+=obs[2*j:2*j+2]
                    detail.append(dict(template=k,flipped=bool(d),rewrite=p,text=s,predictions=preds[2*j:2*j+2],expected=target[2*j:2*j+2]))
                reports[name]=dict(correct=sum(obs),total=len(obs),strict_complete=sum(all(v) for v in groups.values()),
                                   unique_constructions=len(groups),detail=detail)
        return reports
    stock=qualify()
    class Delta(nn.Module):
        def __init__(self,out,inp,r=8):
            super().__init__()
            self.a=nn.Parameter(torch.randn(r,inp)*.02)
            self.b=nn.Parameter(torch.zeros(out,r))
        def forward(self,w):
            return w+(self.b@self.a)*.5
    attached=[]
    # Adapt multiple blocks and their feature channels, not a replayed final-block head.
    for i in range(len(m.model.layers)-4,len(m.model.layers)):
        layer=m.model.layers[i]
        for name,sub in list(layer.named_modules()):
            if isinstance(sub,nn.Linear) and min(sub.weight.shape)>=64:
                parametrize.register_parametrization(sub,"weight",Delta(*sub.weight.shape))
                attached.append(f"{i}:{name}")
    params={n:p for n,p in m.named_parameters() if p.requires_grad}
    assert len({v.split(":")[0] for v in attached})==4
    opt=torch.optim.AdamW(params.values(),lr=.002)
    losses=[]
    for step in range(args.steps):
        k=rng.randrange(len(TRAIN)); form=rng.randrange(2)
        chosen=[r for r in train if r[0]==k and r[2]==form]
        entries=[(s,late) for _,_,_,s in chosen for late in (0,1)]
        y=torch.tensor([direction^late for _,direction,_,_ in chosen for late in (0,1)])
        opt.zero_grad(set_to_none=True)
        logits=scores(entries)
        margin=(logits[:,0]-logits[:,1])*(1-2*y)
        loss=F.cross_entropy(logits,y)+.25*F.relu(.6-margin).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True)
        opt.step();losses.append(float(loss))
        if (step+1)%12==0:print(json.dumps(dict(step=step+1,loss=losses[-1])),flush=True)
    trained=qualify()
    args.out.mkdir(exist_ok=True,parents=True)
    result=dict(stock=stock,trained=trained,losses=losses,modules=attached,
                trainable=sum(p.numel() for p in params.values()),seconds=time.monotonic()-started)
    (args.out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    save_file({n:p.detach().contiguous() for n,p in params.items()},str(args.out/"lora.safetensors"))
    print(json.dumps({a:{s:{k:v[k] for k in ("correct","total","strict_complete","unique_constructions")} for s,v in r.items()}
                      for a,r in (("stock",stock),("trained",trained))},indent=2))

if __name__=="__main__":
    main()
