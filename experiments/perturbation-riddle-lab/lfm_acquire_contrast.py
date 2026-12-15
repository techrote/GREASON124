"""Candidate-role contrast with acquisition gate; no answer-letter shortcut."""
import argparse
import json
from pathlib import Path
import random
import re

from lfm_precedence import TRAIN

EXTRA=(
("The lights blink at {a} and next at {b}.","At {b}, the lights blink only after blinking at {a}."),
("The witness first signs at {a}, then signs at {b}.","The witness's second signature is at {b}; their first is at {a}."),
("In the sequence {a} is position one and {b} position two.","In the sequence {b} is position two and {a} position one."),
("The visitor begins at {a} immediately before {b}.","The visit to {b} happens immediately after the visit to {a}."),
("Event {a} is indexed at zero; {b} is indexed at one.","Event {b} is indexed at one; {a} is indexed at zero."),
("The log says {a} happens first; {b} happens second.","The log says {b} happens second; {a} happens first."),
)
FRESH={
"receipts":(
("The initial receipt was issued for {a}; the follow-up was for {b}.","The follow-up receipt was for {b}; the initial issue was for {a}."),
("The original docket names {a}; its revision names {b}.","The revised docket names {b}; the original names {a}."),
("The keeper signed the preliminary ledger at {a}; the final ledger at {b}.","The final ledger was signed at {b}; the same keeper signed the preliminary one at {a}."),
("The preflight report records {a} and the postflight report records {b}.","After the flight the report records {b}; before the flight it records {a}."),
),
"terminus":(
("The traveler embarked at {a}; they disembarked at {b}.","The traveler disembarked at {b}, having embarked at {a}."),
("The outgoing journey launched at {a} and concluded at {b}.","The journey concluded at {b} after launching from {a}."),
("The convoy used {a} as its point of departure, and {b} as its destination.","The convoy's destination was {b}, its point of departure {a}."),
("{a} is the origin of the direct trip to its endpoint {b}.","{b} is this trip's endpoint; {a} is its origin."),
),
}
TRAIN_ALIASES=(("Alpha","Beta"),("Iris","Aster"),("Elm","Ash"),("Copper","Tin"))
NEW_ALIASES=(("Holly","Dahlia"),("Flint","Chalk"))
def examples(templates,names):
    for k,pair in enumerate(templates):
        for i,t in enumerate(pair):
            assert t.count("{a}")==t.count("{b}")==1
            for a,b in names:
                for flip in (0,1):
                    earlier,later=(b,a) if flip else (a,b)
                    sent=t.format(a=earlier,b=later)
                    assert sent.count(a)==sent.count(b)==1
                    for role in (0,1):
                        yield dict(k=k,rewrite=i,text=sent,left=a,right=b,role=role,target=flip^role)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--max-updates",type=int,default=240)
    p.add_argument("--fixtures-only",action="store_true")
    args=p.parse_args()
    grammar=TRAIN+EXTRA
    train=list(examples(grammar,TRAIN_ALIASES))
    fresh={k:list(examples(v,NEW_ALIASES)) for k,v in FRESH.items()}
    ts={t for q in grammar for t in q}
    assert all(ts.isdisjoint(t for q in v for t in q) for v in FRESH.values())
    if args.fixtures_only:
        print(len(train),{k:len(v) for k,v in fresh.items()});return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import parametrize
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(2081); rng=random.Random(2081); torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    m.requires_grad_(False)
    tok.padding_side="right"
    class Delta(nn.Module):
        def __init__(self,out,inp):
            super().__init__()
            self.a=nn.Parameter(torch.randn(8,inp)*.02)
            self.b=nn.Parameter(torch.zeros(out,8))
        def forward(self,w):return w+.5*(self.b@self.a)
    for layer in m.model.layers[-4:]:
        for _,sub in list(layer.named_modules()):
            if isinstance(sub,nn.Linear) and min(sub.weight.shape)>=64:
                parametrize.register_parametrization(sub,"weight",Delta(*sub.weight.shape))
    params={n:p for n,p in m.named_parameters() if p.requires_grad}
    head=nn.Linear(m.config.hidden_size,1,bias=False)
    opt=torch.optim.AdamW([*params.values(),*head.parameters()],lr=.0015)
    def score(rows):
        texts=[]
        for r in rows:
            role=("earlier","later")[r["role"]]
            texts += [f"Record: {r['text']}\nTest whether the {role} event happened at {name}.\nEvidence:"
                       for name in (r["left"],r["right"])]
        x=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False)
        end=x["attention_mask"].sum(1)-1
        h=m.model(**x,use_cache=False).last_hidden_state
        zz=head(h[torch.arange(len(texts)),end]).reshape(len(rows),2)
        return zz[:,0]-zz[:,1]
    def evaluate(rows,detail=False):
        with torch.no_grad():
            pred=[v for i in range(0,len(rows),10) for v in (score(rows[i:i+10])<0).int().tolist()]
        groups={}
        for r,y in zip(rows,pred):groups.setdefault(r["k"],[]).append(r["target"]==y)
        out=dict(correct=sum(x for g in groups.values() for x in g),total=len(rows),
                 complete=sum(all(g) for g in groups.values()),constructions=len(groups))
        if detail: out["observations"]=[dict(**r,prediction=y) for r,y in zip(rows,pred)]
        return out
    # Matched, preselected training subset has all families, both aliases,
    # chronological polarity and question roles. It measures acquisition, not transfer.
    matched=[r for r in train if r["left"] in {"Alpha","Iris"}]
    learn_ns={}
    losses=[]
    initial=evaluate(matched)
    for step in range(args.max_updates):
        k=rng.randrange(len(grammar)); draft=rng.randrange(2); a,b=rng.choice(TRAIN_ALIASES)
        batch=[r for r in train if (r["k"],r["rewrite"],r["left"])==(k,draft,a)]
        assert len(batch)==4
        targets=1-2*torch.tensor([r["target"] for r in batch]).float()
        opt.zero_grad(set_to_none=True)
        margin=targets*score(batch)
        loss=F.softplus(-margin).mean()+.1*F.relu(1-margin).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*params.values(),*head.parameters()],1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if (step+1)%40==0 or step+1==args.max_updates:
            m0=evaluate(matched)
            learn_ns[step+1]=m0
            print(json.dumps({"step":step+1,"acquisition":m0,"loss":losses[-1]}),flush=True)
            if m0["correct"]/m0["total"]>=.95:break
    result={"updates":len(losses),"initial_matched":initial,"acquisition":learn_ns,
            "new_names":evaluate(list(examples(grammar,NEW_ALIASES)),True),
            "untouched":{k:evaluate(rows,True) for k,rows in fresh.items()},
            "trainable":sum(p.numel() for p in params.values())+sum(p.numel() for p in head.parameters())}
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    save_file({**{n:p.detach().contiguous() for n,p in params.items()},"shared_role_head":head.weight.detach().contiguous()},str(args.out/"role-contrast.safetensors"))
    print(json.dumps({"acquisition":learn_ns,"new_names":{k:v for k,v in result["new_names"].items() if k!="observations"},
          "untouched":{s:{k:v for k,v in r.items() if k!="observations"} for s,r in result["untouched"].items()}},indent=2))
if __name__=="__main__":
    main()
