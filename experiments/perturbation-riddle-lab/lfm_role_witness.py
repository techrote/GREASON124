"""Deterministically diagnose whether role feature/readout can even memorize eight contrasts."""
import argparse, json
from pathlib import Path

FIT=(
    "From {s} go directly to {t}.","To reach {t}, first visit {s}.",
    "{s} was logged before {t}.","{t} was logged after {s}.",
)
PROBE=("The trip ends at {t}, after departing {s}.","The trip starts at {s} and ends at {t}.",
       "The later mark is {t}; the earlier mark is {s}.","The earlier mark is {s}; the later mark is {t}.")

def rows(templates,a,b):
    return [(t.format(s=(a,b)[y],t=(b,a)[y]),a,b,y) for t in templates for y in (0,1)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import parametrize
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(40617);torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    tok.padding_side="right"
    model=AutoModelForCausalLM.from_pretrained(a.model_dir,local_files_only=True,dtype=torch.float32).eval()
    model.requires_grad_(False)
    splits={"fit_8":rows(FIT,"Alpha","Beta"),"new_names_8":rows(FIT,"Oak","Lime"),
            "probe_8":rows(PROBE,"Alpha","Beta"),"probe_and_names_8":rows(PROBE,"Oak","Lime")}
    def featurize(rs):
        opts=[f"Record: {s}\nDid the journey start at {nm}?\nEvidence:" for s,left,right,y in rs for nm in (left,right)]
        inputs=tok(opts,padding=True,return_tensors="pt",add_special_tokens=False)
        indices=inputs["attention_mask"].sum(1)-1
        h=model.model(**inputs,use_cache=False,output_hidden_states=True).hidden_states
        def contrast(i):
            q=h[i][torch.arange(len(indices)),indices].reshape(len(rs),2,-1)
            return (q[:,0]-q[:,1])/q.shape[-1]**.5
        return [contrast(i) for i in range(len(h))]
    def labels(rs):
        return 1.-2.*torch.tensor([r[-1] for r in rs])
    def auth(score,rs):
        ys=labels(rs)
        margins=ys*score.detach().cpu()
        return dict(correct=int((margins>0).sum()),total=len(rs),
                    no_ties=int((margins.abs()>1e-7).sum()),signed_margins=margins.tolist())
    with torch.no_grad():
        frozen={k:featurize(rs) for k,rs in splits.items()}
        ff=frozen["fit_8"]
        target=labels(splits["fit_8"])
        # Ridge solved exactly on witness only. Rank is diagnostic, never a transfer claim.
        witnesses=[]
        for i,z in enumerate(ff):
            gram=z@z.T
            w=z.T@torch.linalg.solve(gram+1e-4*torch.eye(len(z)),target)
            ev={k:auth(f[i]@w,rs) for (k,f),rs in zip(frozen.items(),splits.values())}
            witnesses.append((w,dict(slot=i,rank=int(torch.linalg.matrix_rank(z)),
                                       min_row_rms=float(z.square().mean(1).sqrt().min()),scored=ev)))
    w0, meta=witnesses[-1]
    class Delta(nn.Module):
        def __init__(self,out,inp):
            super().__init__();self.a=nn.Parameter(torch.randn(4,inp)*.02);self.b=nn.Parameter(torch.zeros(out,4))
        def forward(self,w):return w+.5*(self.b@self.a)
    module_count=0
    for layer in model.model.layers[-4:]:
        for _,sub in list(layer.named_modules()):
            if isinstance(sub,nn.Linear) and min(sub.weight.shape)>=64:
                parametrize.register_parametrization(sub,"weight",Delta(*sub.weight.shape));module_count+=1
    trainable=[q for q in model.parameters() if q.requires_grad]
    head=nn.Parameter(w0.clone())
    opt=torch.optim.AdamW([head,*trainable],lr=.001)
    fit=splits["fit_8"]; updates=[]
    for i in range(24):
        opt.zero_grad(set_to_none=True)
        z=featurize(fit)[-1]
        score=z@head
        loss=F.softplus(-score*target).mean()
        loss.backward()
        g=float(torch.nn.utils.clip_grad_norm_([head,*trainable],1.,error_if_nonfinite=True))
        updates.append(dict(step=i+1,loss=float(loss.detach()),gradient_norm=g,witness_correct=auth(score,fit)["correct"]))
        opt.step()
    with torch.no_grad():
        evaluated={k:auth(featurize(rs)[-1]@head,rs) for k,rs in splits.items()}
    result=dict(arms={"frozen_linear_by_slot":[w[1] for w in witnesses],
                      "last_slot_ridge_plus_adapters":evaluated},updates=updates,adapter_modules=module_count)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"witness.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"frozen_sweep":[{"slot":m["slot"],"rank":m["rank"],
                      "correct":{k:r["correct"] for k,r in m["scored"].items()}} for _,m in witnesses],
                      "last_slot_with_adapters":{k:r["correct"] for k,r in evaluated.items()},
                      "gradient_first":updates[0]["gradient_norm"],"gradient_last":updates[-1]["gradient_norm"]},indent=2))
if __name__=="__main__":
    main()
