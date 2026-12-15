"""Matched CPU-size COCONUT-style comparison, not Sophontic's hidden method."""
import argparse, gc, hashlib, json, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors.torch import save_file

def read_json(p):return json.loads(Path(p).read_text())
def item(x):
    assert len(x)==1, x
    return x[0]

class Trial:
    def __init__(self, tok, model):
        self.tok,self.model=tok,model
        e=lambda t:tok.encode(t,add_special_tokens=False)
        self.letters=torch.tensor([item(e(" "+chr(i))) for i in range(65,91)])
        self.answers=torch.tensor([item(e(" No")),item(e(" Yes"))])
        self.suffix=e("\nAnswer:")
        self.lat=item(e(" ?"))
        self.pad=tok.eos_token_id
        assert len(set(self.letters.tolist()))==26
        self.scalar_ids={chr(i+65):int(v) for i,v in enumerate(self.letters)}
    def make(self, prompts, trace, mode):
        lens=torch.tensor([len(x) for x in prompts])
        stems=[p+(t if mode!="direct" else [])+self.suffix for p,t in zip(prompts,trace)]
        ends=torch.tensor([len(p)-1 for p in stems])
        width=int(ends.max())+1
        ids=torch.tensor([p+[self.pad]*(width-len(p)) for p in stems])
        return ids,torch.arange(width)[None,:]<=ends[:,None],lens,ends
    def run(self, rows, mode, stage=0, inference=False, counter=None):
        flat=[w for q in rows for w in q["worlds"]]
        prompts=[w["ids"] for w in flat]
        labels=torch.tensor([w["answer"] for w in flat]).reshape(-1,4)
        proof=[[self.scalar_ids[t] for t in w["trace"]] for w in flat]
        tr=self.model.transformer
        ar=torch.arange(len(flat))
        if inference and mode=="text":
            # Generate trace tokens without teacher evidence; accept only the node vocabulary.
            prefix=[p.copy() for p in prompts]
            produced=[[] for p in prompts]
            for _ in range(2):
                L=torch.tensor([len(p) for p in prefix]);n=int(L.max())
                h=tr(input_ids=torch.tensor([p+[self.pad]*(n-len(p)) for p in prefix]),
                    attention_mask=torch.arange(n)[None,:]<L[:,None],use_cache=False).last_hidden_state[ar,L-1]
                z=F.linear(h,self.model.lm_head.weight.index_select(0,self.letters))
                out=self.letters[z.argmax(1)].tolist()
                for p,t,v in zip(prefix,produced,out):p.append(v);t.append(v)
            proof=produced
        supplied=[[self.lat if i<stage else t for i,t in enumerate(v)] for v in proof]
        ids,mask,lens,ends=self.make(prompts,supplied,mode)
        if stage:
            em=tr.wte(ids)
            places=torch.arange(ids.shape[1])[None,:]
            donors=[]
            for j in range(stage):
                h=tr(inputs_embeds=em,attention_mask=mask,use_cache=False).last_hidden_state[ar,lens+j-1]
                donors.append(h)
                if counter=="skip":continue
                if isinstance(counter,torch.Tensor):h=counter[ar^2,j]
                em=torch.where((places==lens[:,None]+j).unsqueeze(-1),h[:,None,:],em)
            hs=tr(inputs_embeds=em,attention_mask=mask,use_cache=False).last_hidden_state
        else:
            hs=tr(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            donors=[]
        out=hs[ar,ends]
        # Full vocabulary supervision at each disclosed textual trace position and at answer.
        scores=self.model.lm_head(out).float()
        z=scores[:,self.answers].reshape(-1,4,2)
        if inference:
            return z, torch.stack(donors,dim=1) if donors else None
        targets=self.answers[labels.flatten()]
        answer_loss=F.cross_entropy(scores,targets)
        trace_loss=out.new_zeros((),dtype=torch.float32)
        if mode!="direct" and stage<2:
            pos=lens[:,None]+torch.arange(stage,2)[None,:]-1
            hh=hs[ar[:,None],pos]
            vv=self.model.lm_head(hh).float()
            yy=torch.tensor(proof)[:,stage:]
            trace_loss=F.cross_entropy(vv.reshape(-1,vv.shape[-1]),yy.flatten())
        return z, labels, answer_loss, trace_loss

def paired(z,y):
    p=z.softmax(-1)
    right=z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    wrong=z.gather(-1,(1-y).unsqueeze(-1)).squeeze(-1)
    flip=F.relu(1.0-right+wrong).mean()
    hold=(p[:,[0,2]]-p[:,[1,3]]).square().sum(-1).mean()
    return .25*flip+.25*hold

def exam(rows,trial,mode,stage,causal):
    trial.model.eval()
    records=[]
    with torch.inference_mode():
        for k in range(0,len(rows),4):
            qs=rows[k:k+4]
            z,h=trial.run(qs,mode,stage,inference=True)
            altered={}
            if causal and stage:
                altered["skip"]=trial.run(qs,mode,stage,True,"skip")[0].argmax(-1).tolist()
                altered["proof_swap"]=trial.run(qs,mode,stage,True,h)[0].argmax(-1).tolist()
            for i,(q,p) in enumerate(zip(qs,z.argmax(-1).tolist())):
                y=[w["answer"] for w in q["worlds"]]
                n=[w["cue"] for w in q["worlds"]]
                records.append(dict(id=q["id"],depth=q["depth"],actual=p,expected=y,cue=n,
                    margins=(z[i,:,1]-z[i,:,0]).tolist(),counter={key:v[i] for key,v in altered.items()}))
    return dict(summary=summarize(records, causal and bool(stage)),records=records)

def summarize(records, causal):
    units=[("flip",((0,2),(1,3))),("hold",((0,1),(2,3)))]
    summary={name:sum(r["actual"][i]==r["expected"][i] and r["actual"][j]==r["expected"][j] for r in records for i,j in indices) for name,indices in units}
    summary.update(pairs=len(records)*2,quartets=sum(r["actual"]==r["expected"] for r in records),groups=len(records),
        correct=sum(x==y for r in records for x,y in zip(r["actual"],r["expected"])),
        cue_conflict_correct=sum(x==y for r in records for x,y,c in zip(r["actual"],r["expected"],r["cue"]) if y!=c))
    if causal:
        summary["skip_changes"]=sum(a!=b for r in records for a,b in zip(r["actual"],r["counter"]["skip"]))
        targets=[(r,i) for r in records for i in range(4)
                 if r["actual"][i]==r["expected"][i] and r["actual"][i^2]==r["expected"][i^2]]
        summary["swap_eligible"]=len(targets)
        summary["swap_transfer"]=sum(r["counter"]["proof_swap"][i]==r["expected"][i^2] for r,i in targets)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=("stock","direct","text","latent","latent-paired"),required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--steps",type=int,default=144)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    assert a.steps%3==0
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    inp=read_json(a.data)
    sets=inp["splits"]
    tk=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    m=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    for w in m.parameters():w.requires_grad_(False)
    for b in m.transformer.h[-2:]:
        for w in b.parameters():w.requires_grad_(True)
    for w in m.transformer.ln_f.parameters():w.requires_grad_(True)
    trial=Trial(tk,m)
    for v in sets.values():
        for q in v:
            for w in q["worlds"]:
                w["ids"]=tk.encode(w["prompt"],add_special_tokens=False)
                assert len(w["ids"])+2+len(trial.suffix)<1024
    params=[w for w in m.parameters() if w.requires_grad]
    opt=torch.optim.AdamW(params,lr=4e-5,weight_decay=.01)
    diag=[]
    mode="latent" if a.arm.startswith("latent") else ("text" if a.arm=="text" else "direct")
    if a.arm!="stock":
        # Identical input order, two quartets per step. Disable dropout for matching and deterministic causal passes.
        m.eval()
        pos=[];rng=random.Random(a.seed)
        while len(pos)<a.steps*a.batch:
            order=list(range(len(sets["train"])));rng.shuffle(order);pos.extend(order)
        for t in range(a.steps):
            stage=min(2,(3*t)//a.steps) if mode=="latent" else 0
            chunk=[sets["train"][i] for i in pos[t*a.batch:(t+1)*a.batch]]
            opt.zero_grad(set_to_none=True)
            z,y,ans,tr=trial.run(chunk,mode,stage)
            extra=paired(z,y) if a.arm=="latent-paired" else ans.new_zeros(())
            loss=ans+.5*tr+extra
            if not torch.isfinite(loss):raise ValueError("nonfinite loss")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            if (t+1)%12==0 or t==0:
                obs=dict(step=t+1,stage=stage,answer_loss=float(ans.detach()),trace_loss=float(tr.detach()),paired_loss=float(extra.detach()),gradient_norm=float(norm))
                diag.append(obs);print(json.dumps(obs),flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    manifest=dict(arm=a.arm,seed=a.seed,steps=(a.steps if a.arm!="stock" else 0),batch=a.batch,
       trainable=sum(p.numel() for p in params),data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),milestones=diag)
    match_path=a.data.with_name("match.json")
    if match_path.exists():
        match=read_json(match_path)
        assert all([q["id"] for q in rows]==match["ids"][k] for k,rows in sets.items())
        manifest["shared_sha256"]=match["shared_sha256"]
        manifest["trace_policy"]=a.data.stem
        manifest["split_sha256"]=match["split_sha256"]
    hashes=a.data.with_name("model-files.sha256")
    if hashes.exists():
        manifest["model_files_sha256"]=dict((name, sha) for sha,name in (s.split() for s in hashes.read_text().splitlines()))
    manifest["holdout"]={}
    manifest["cue_only"]={}
    for k,rows in sets.items():
        if k=="train":continue
        d=exam(rows,trial,mode,2 if mode=="latent" else 0,causal=True)
        (a.out/(k+".json")).write_text(json.dumps(d,indent=2)+"\n")
        manifest["holdout"][k]=d["summary"]
        manifest["cue_only"][k]=summarize([dict(r, actual=r["cue"]) for r in d["records"]], False)
    (a.out/"summary.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2),flush=True)
    if a.save and a.arm!="stock":
        keep={k:v.detach().cpu().contiguous() for k,v in m.named_parameters() if v.requires_grad}
        save_file(keep,str(a.out/"trained-subset.safetensors"))
if __name__=="__main__":main()
