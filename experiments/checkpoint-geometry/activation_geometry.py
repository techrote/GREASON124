#!/usr/bin/env python3
"""Matched activation geometry, cue-factorized probes, and latent interventions."""
import argparse, collections, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from weight_geometry import verify

LEX = {
    "train": "vork nurk jimp zelm wesk talm lorp jilk korm narp fesk yimp vasp darn holf kelp".split(),
    "test_a": "gorp vemp tump xorn trog nyx flarp blorn prill drent chel krin zarp lok dorl keff".split(),
    "test_b": "noven feral ruvik daren zotor pellen cavor lentis meral sovan filen goben praven rukel yorin edran".split(),
}
def factorial(groups_per_split):
    for j,(split,words) in enumerate(LEX.items()):
        rng=random.Random(12407+j)
        for group in range(groups_per_split):
            ns=rng.sample(words,10)
            a,b,c,d,e,f,positive,negative,decoy1,decoy2=ns
            fixed=[(a,c),(b,d),(e,positive),(f,negative)]
            for gold in (0,1):
                for cue in (0,1):
                    edges=fixed+ ([(c,e),(d,f)] if gold else [(c,f),(d,e)])
                    # Pair IDs stay aligned; reverse some templates, but not within a quartet.
                    if group%2: edges=edges[::-1]
                    pat="Every {} is a {}." if split!="test_b" else "Each {} is a {}."
                    clauses=[pat.format(x,y) for x,y in edges]
                    clauses += [f"Every {positive} is bright.",f"Every {negative} is not bright."]
                    clauses += [f"Every {decoy1} is {'not ' if cue else ''}bright.",
                                f"Every {decoy2} is {'' if cue else 'not '}bright."]
                    clauses += [f"Alex is a {a}." if split!="test_b" else f"Finn is a {a}.",
                                "True or false: "+("Alex" if split!="test_b" else "Finn")+" is bright."]
                    by_name=dict(edges)
                    assert (by_name[by_name[by_name[a]]]==positive)==bool(gold)
                    yield dict(id=f"{split}-{group}-{gold}-{cue}",split=split,group=f"{split}-{group}",gold=gold,cue=cue,prompt=" ".join(clauses))

def frozen(upstream, n):
    rows=[json.loads(l) for l in (upstream/"demo/data/curriculum/test-curriculum.jsonl").read_text(encoding="utf-8").splitlines()]
    grouped=collections.defaultdict(list)
    for r in rows:
        level=r["ext"]["x-demo-level-ordinal"]
        if r["family"] in ("C1","D2") and level in (1,10): grouped[(r["family"],level)].append(r)
    rng=random.Random(12408)
    for (family,lv),rs in sorted(grouped.items()):
        assert len(rs)>=n
        for r in rng.sample(rs,n):
            for side in ("original","perturbed"):
                yield dict(id=f'{r["pair_id"]}-{side}',split=f"frozen-{family}-L{lv}",group=r["pair_id"],
                    gold=int(r[side]["answer"]=="True"),prompt=r[side]["prompt"])

def ridge_train(data, target, ridge):
    mu=data.mean(axis=0); centered=data-mu
    scale=np.sqrt(np.mean(np.sum(centered**2,axis=1)))
    if not scale>0: raise ValueError("constant features")
    x=centered/scale; bias=target.mean()
    w=x.T@np.linalg.solve(x@x.T+ridge*np.eye(len(x)),target-bias)
    return lambda data:(data-mu)@w/scale+bias

def cka(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64)
    x-=x.mean(axis=0); y-=y.mean(axis=0)
    a=x@x.T; b=y@y.T
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a*b).sum()/den) if den else None

def norm_cos(x,y):
    n=np.linalg.norm(x)*np.linalg.norm(y)
    return float((x@y)/n) if n>0 else None

def direction_stats(x, rows, field):
    q=x.reshape(-1,2,2,x.shape[-1])
    # Average across the other factor within each matched quartet.
    diff=(q[:,1,:,:]-q[:,0,:,:]).mean(axis=1) if field=="gold" else (q[:,:,1,:]-q[:,:,0,:]).mean(axis=1)
    return diff

def geometric_metrics(features, rows):
    arr=np.array(features)
    train=np.array([r["split"]=="train" for r in rows])
    ret={}
    fields=("gold","cue")
    for field in fields:
        y=np.array([r[field] for r in rows])
        results={}
        for x,name in zip(arr,["embedding"]+[f"block_{i}" for i in range(12)]+["final_norm"],strict=True):
            x=x.astype(np.float64)
            # Control probe uses identical train/test protocol with shuffled training labels.
            pred=ridge_train(x[train],y[train],.1)
            rng=np.random.default_rng(33)
            stats={}
            for split in ("test_a","test_b"):
                test=np.array([r["split"]==split for r in rows]); pp=pred(x[test])
                null=[float(np.mean((ridge_train(x[train],rng.permutation(y[train]),.1)(x[test])>=.5)==y[test])) for _ in range(32)]
                dtr=direction_stats(x[train],None,field).mean(axis=0)
                dte=direction_stats(x[test],None,field).mean(axis=0)
                stats[split]={"correct":int(np.sum((pp>=.5)==y[test])),"n":int(test.sum()),
                    "shuffled_mean":float(np.mean(null)),"shuffled_p95":float(np.quantile(null,.95)),
                    "contrast_cosine_train_to_test":norm_cos(dtr,dte),"matched_delta_rms":float(np.sqrt(np.mean(np.sum(direction_stats(x[test],None,field)**2,axis=1))))}
            results[name]=stats
        ret[field]=results
    # Orthogonality between average proof and cue axes is descriptive only.
    ret["gold_cue_contrast_cosine"]={}
    for i,x in enumerate(arr):
        ret["gold_cue_contrast_cosine"][str(i)]=norm_cos(direction_stats(x,None,"gold").mean(axis=0),direction_stats(x,None,"cue").mean(axis=0))
    return ret

def infer(upstream, soph, stock, rows, batch_size, cohort_size, snapshot=None):
    from safetensors.numpy import load_file
    sys.path.insert(0,str(upstream/"demo/models/pytorch"))
    from holodiff.gpt2 import GPT2CoconutConfig,GPT2CoconutModel,_gpt2_state_dict
    from holodiff.v5_phase3_data import build_v5_phase3_batch,_TRUE_TOKEN_ID,_FALSE_TOKEN_ID
    from holodiff.v5_chain_forward import _build_v5_attention_mask, v5_chain_forward
    import sophontic_geometric_reasoning as official
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer
    dev=torch.device("cpu")
    sophmodel,tok,max_len=official._load_model(soph,dev)
    # Positive control: compare the altered collector with official full-vocab logits.
    sample=[r["prompt"] for r in rows[cohort_size:cohort_size+4]]
    expected=official._predict_batch(sophmodel,tok,sample,max_len,dev)
    print("Official parity sample:",expected,file=sys.stderr,flush=True)
    feat={scope:[] for scope in ("sophontic_prompt","sophontic_answer","stock_prompt")}
    outputs=[]
    true_id,false_id=int(_TRUE_TOKEN_ID),int(_FALSE_TOKEN_ID)
    def pipeline(model, emb, mask, index=None):
        layers=[emb[torch.arange(len(emb)),index]] if index is not None else None
        for block in model.blocks:
            emb=block(emb,mask)
            if index is not None: layers.append(emb[torch.arange(len(emb)),index])
        out=model.ln_f(emb)
        if index is not None: layers.append(out[torch.arange(len(emb)),index])
        return out,torch.stack(layers).numpy() if layers is not None else None
    def margin(model,h,ans):
        h=h[torch.arange(len(h)),ans]
        return (h@(model.lm_head.weight[true_id]-model.lm_head.weight[false_id])).numpy()
    def make_batch(ss):
        b=build_v5_phase3_batch(tok,[{"question":t,"answer":None,"task":"_demo"} for t in ss],
                max_total_len=max_len,inference=True,device=dev)
        return {**b,"input_ids":b["input_ids"][:,:int(b["seq_lengths"].max())],
                "attention_mask":b["attention_mask"][:,:int(b["seq_lengths"].max())]}
    def normal(model,b,expect_capture):
        ids,am,lp,ans=(b[k] for k in ["input_ids","attention_mask","latent_positions","answer_position"])
        ar=torch.arange(len(ids))
        mask=_build_v5_attention_mask(len(ids),ids.shape[1],attention_mask=am,device=dev)
        initial=model._encode_inputs(ids,attention_mask=am); e=initial
        captured=None
        for j in range(lp.shape[1]):
            h,layer=pipeline(model,e,mask,lp[:,0]-2 if j==0 and expect_capture else None)
            if layer is not None: captured=layer
            ne=e.clone(); ne[ar,lp[:,j]]=h[ar,lp[:,j]-1]; e=ne*am.unsqueeze(-1)
        h,af=pipeline(model,e,mask,ans if expect_capture else None)
        return b,mask,initial,e,h,captured,af
    parity=normal(sophmodel,make_batch(sample),False)
    b,_,_,_,h,_,_=parity
    ar=torch.arange(len(sample))
    collected=[tok.decode([int(x)]).strip() for x in sophmodel.lm_head(h[ar,b["answer_position"]]).argmax(dim=-1)]
    assert collected==expected,(collected,expected)
    reference=v5_chain_forward(sophmodel,b["input_ids"],latent_positions=b["latent_positions"],attention_mask=b["attention_mask"],k_steps=4)
    assert torch.allclose(reference.final_hidden,h,atol=3e-5,rtol=2e-5)
    # Verify exact token identity before the costly passes. The public wrapper
    # uses encode_question, not raw encode_plain (it adds prompt delimiters).
    for start in range(0,len(rows),batch_size):
        segment=rows[start:start+batch_size]
        pre=make_batch([row["prompt"] for row in segment])
        qlen=pre["latent_positions"][:,0]-1
        assert all(pre["input_ids"][i,:qlen[i]].tolist()==tok.encode_question(row["prompt"])
                   for i,row in enumerate(segment)), "Truncated or mismatched question prefix"
    # The frozen prefix position excludes all special latent markers.
    hist=[]
    for start in range(0,len(rows),batch_size):
        seg=rows[start:start+batch_size]
        is_factor=start<cohort_size
        if is_factor: assert all("cue" in r for r in seg) and len(seg)%4==0
        b,mask,initial,e,h,pf,af=normal(sophmodel,make_batch([r["prompt"] for r in seg]),is_factor)
        lp,ans,am=(b[k] for k in ["latent_positions","answer_position","attention_mask"])
        ids=b["input_ids"]; ar=torch.arange(len(seg))
        vals={"normal":margin(sophmodel,h,ans)}
        for mode in ("skip","zero"):
            x=initial.clone() if mode=="skip" else e.clone()
            if mode=="zero": x[ar[:,None],lp]=0
            ih,_=pipeline(sophmodel,x,mask)
            vals[mode]=margin(sophmodel,ih,ans)
        if is_factor:
            feat["sophontic_prompt"].append(pf)
            feat["sophontic_answer"].append(af)
            for mode,flip in (("proof_donor",2),("cue_donor",1)):
                donor=ar^flip
                x=e.clone()
                x[ar[:,None],lp]=e[donor[:,None],lp[donor]]
                ih,_=pipeline(sophmodel,x,mask)
                vals[mode]=margin(sophmodel,ih,ans)
            latent=e[ar[:,None],lp].numpy()
            hist.append(latent)
        greedy=sophmodel.lm_head(h[ar,ans]).argmax(dim=-1)
        for i,r in enumerate(seg):
            outputs.append({**{k:v for k,v in r.items() if k!="prompt"},"greedy":tok.decode([int(greedy[i])]).strip(),
                "sophontic_margins":{k:round(float(v[i]),7) for k,v in vals.items()}})
        print("Sophontic",start+len(seg),"/",len(rows),file=sys.stderr,flush=True)
    # Save a local, non-published checkpoint for reproducibility/debugging.
    # The final JSON contains summaries and margins; features stay on this host.
    if snapshot is not None:
        np.savez(snapshot,**{k:np.concatenate(v,axis=1) for k,v in feat.items() if v},feedback=np.concatenate(hist))
        snapshot.with_suffix(".responses.json").write_text(json.dumps(outputs),encoding="utf-8")
    del sophmodel
    config=GPT2CoconutConfig(vocab_size=tok.n_vocab,max_seq_len=1024,n_layer=12,n_head=12,n_embd=768,layer_norm_epsilon=1e-5)
    stockmodel=GPT2CoconutModel(config,latent_token_id=tok.latent_token_id)
    raw=load_file(str(stock))
    stockmodel.load_state_dict(_gpt2_state_dict(model_config=config,source_weights=raw,source_vocab_size=50257,
        target_vocab_size=tok.n_vocab,init_token_id=tok.encode_plain("<<")[0]),strict=True)
    del raw
    stockmodel.eval()
    stock_labels=torch.tensor([tok.encode_plain(" False")[0],tok.encode_plain(" True")[0]])
    assert all(len(tok.encode_plain(" "+x))==1 for x in ("False","True"))
    for start in range(0,len(rows),batch_size):
        seg=rows[start:start+batch_size]; is_factor=start<cohort_size
        b=make_batch([r["prompt"] for r in seg])
        prefix=b["latent_positions"][:,0]-1
        assert all(b["input_ids"][i,:prefix[i]].tolist()==tok.encode_question(r["prompt"]) for i,r in enumerate(seg))
        ids=b["input_ids"][:,:int(prefix.max())]
        am=(torch.arange(ids.shape[1])[None,:]<prefix[:,None]).long()
        mask=_build_v5_attention_mask(len(ids),ids.shape[1],attention_mask=am,device=dev)
        h,pf=pipeline(stockmodel,stockmodel._encode_inputs(ids,attention_mask=am),mask,prefix-1 if is_factor else None)
        if is_factor: feat["stock_prompt"].append(pf)
        v=h[torch.arange(len(ids)),prefix-1]@(stockmodel.lm_head.weight[stock_labels[1]]-stockmodel.lm_head.weight[stock_labels[0]])
        for i in range(len(seg)): outputs[start+i]["stock_margin"]=round(float(v[i]),7)
    return {k:np.concatenate(v,axis=1) for k,v in feat.items()},np.concatenate(hist),outputs

def evaluate_outputs(out):
    split=collections.defaultdict(list)
    for r in out: split[r["split"]].append(r)
    ret={}
    for name,rows in split.items():
        z={}
        for mode in ["normal","skip","zero","proof_donor","cue_donor","stock"]:
            if mode!="stock" and mode not in rows[0]["sophontic_margins"]: continue
            vv=np.array([r["stock_margin"] if mode=="stock" else r["sophontic_margins"][mode] for r in rows])
            nom=np.array([r["sophontic_margins"]["normal"] for r in rows])
            preds=vv>0.; y=np.asarray([r["gold"] for r in rows])
            d={"correct":int(np.sum(preds==y)),"n":len(rows),"predicted_true":int(preds.sum()),
               "boolean_changes_vs_sophontic_normal":int(np.sum(preds!=(nom>0.))),
               "mean_abs_margin_change_vs_sophontic_normal":float(np.abs(vv-nom).mean())}
            if "cue" in rows[0]:
                a=vv.reshape(-1,2,2); pp=preds.reshape(-1,2,2)
                d.update({"mean_proof_signed_contrast":float((a[:,1,:]-a[:,0,:]).mean()),
                          "mean_cue_signed_contrast":float((a[:,:,1]-a[:,:,0]).mean()),
                          "strict_proof_flips":int(np.sum((~pp[:,0,:])&pp[:,1,:])),
                          "cue_holds_correct":int(np.sum(np.all(pp==np.array([[0,0],[1,1]]),axis=-1))),
                          "comparisons_per_factor":int(2*len(a))})
            else:
                d["strict_flips"]=int(np.sum(np.all((preds==y).reshape(-1,2),axis=-1)))
            z[mode]=d
        z["sophontic_actual_greedy"]={"correct":sum(r["greedy"].casefold()==("true" if r["gold"] else "false") for r in rows),
            "other_tokens":sum(r["greedy"].casefold() not in ("true","false") for r in rows),"n":len(rows)}
        ret[name]=z
    return ret

@torch.inference_mode()
def run(a):
    verify("stock",a.stock); verify("sophontic",a.sophontic)
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    f=list(factorial(a.groups)); rows=f+list(frozen(a.upstream,a.frozen_pairs))
    assert len(f)%a.batch==0 and a.batch%4==0
    # Explicitly reject lexical/token-count shortcuts for matched quartets.
    import tiktoken
    enc=tiktoken.get_encoding("gpt2")
    for i in range(0,len(f),4):
        h=[collections.Counter(enc.encode(r["prompt"])) for r in f[i:i+4]]
        assert all(x==h[0] for x in h),f[i]["id"]
    feat,states,out=infer(a.upstream.resolve(),a.sophontic,a.stock,rows,a.batch,len(f),a.snapshot)
    ckas={}
    for split in ("train","test_a","test_b"):
        mask=np.array([r["split"]==split for r in f])
        ckas[split]=[cka(x[mask],y[mask]) for x,y in zip(feat["stock_prompt"],feat["sophontic_prompt"],strict=True)]
    receipt={"factorial_prompts":len(f),"frozen_prompts":len(rows)-len(f),"groups_per_split":a.groups,
             "identical_token_bag_per_quartet":True,"matched_prompt_cka_embed_blocks_finalnorm":ckas,
             "probe_metrics":{k:geometric_metrics(x,f) for k,x in feat.items()},
             "feedback_vectors":[geometric_metrics(np.repeat(states[:,k,:][None,:,:],14,axis=0),f)["gold"]["embedding"] for k in range(4)],
             "responses":out,"summary":evaluate_outputs(out)}
    a.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser()
    for key in ["stock","sophontic","upstream","output"]: p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--groups",type=int,default=12)
    p.add_argument("--frozen-pairs",type=int,default=4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--snapshot",type=Path,help="Optional local feature checkpoint (.npz); do not commit")
    run(p.parse_args())
if __name__=="__main__":
    main()
