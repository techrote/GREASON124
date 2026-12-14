#!/usr/bin/env python3
"""Counterfactual rollback of explicit stock-aligned parameter groups."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from weight_geometry import base_get,verify
from activation_geometry import factorial,frozen

@torch.inference_mode()
def run(a):
    verify("stock",a.stock); verify("sophontic",a.sophontic)
    sys.path.insert(0,str(a.upstream.resolve()/"demo/models/pytorch"))
    from sophontic_geometric_reasoning import _load_model
    from holodiff.v5_phase3_data import build_v5_phase3_batch,_TRUE_TOKEN_ID,_FALSE_TOKEN_ID
    from holodiff.v5_chain_forward import _forward_blocks,_build_v5_attention_mask
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    dev=torch.device("cpu")
    model,tok,max_len=_load_model(a.sophontic,dev)
    positives=[]
    for r in frozen(a.upstream,2):
        if r["split"].endswith("-L1"): positives.append(r)
    assert len(positives)==8
    rows=positives+[r for r in factorial(2) if r["split"]=="test_a"]
    names=dict(model.named_parameters())
    ids=[int(_TRUE_TOKEN_ID),int(_FALSE_TOKEN_ID)]
    scopes={"trained":[],
            "stock_blocks_0_3":list(range(0,4)),
            "stock_blocks_4_7":list(range(4,8)),
            "stock_blocks_8_11":list(range(8,12)),
            "stock_all_blocks":list(range(12))}
    def forward(b):
        ids_,am,lp,ap=(b[k] for k in ("input_ids","attention_mask","latent_positions","answer_position"))
        width=int(b["seq_lengths"].max()); ids_=ids_[:,:width]; am=am[:,:width]
        ar=torch.arange(len(ap))
        mask=_build_v5_attention_mask(len(ids_),width,attention_mask=am,device=dev)
        e=model._encode_inputs(ids_,attention_mask=am)
        for j in range(lp.shape[1]):
            h=_forward_blocks(model,e,mask)
            e[ar,lp[:,j]]=h[ar,lp[:,j]-1]
        return _forward_blocks(model,e,mask)[ar,ap]
    groups=[]
    for i in range(0,len(rows),a.batch):
        prompts=[x["prompt"] for x in rows[i:i+a.batch]]
        groups.append(build_v5_phase3_batch(tok,[{"question":s,"task":"_demo","answer":None} for s in prompts],
                     max_total_len=max_len,inference=True,device=dev))
    results={}
    with safe_open(a.stock,framework="numpy") as base,safe_open(a.sophontic,framework="numpy") as trained:
        assert all(x<50257 for x in ids)
        reference=base.get_tensor("wte.weight")
        stock_readout=torch.from_numpy(reference[ids[0]]-reference[ids[1]])
        current=set()
        for scope,blocks in scopes.items():
            chosen={k for k in names if k.startswith("blocks.") and int(k.split(".")[1]) in blocks}
            for k in current-chosen: names[k].copy_(torch.from_numpy(trained.get_tensor(k)))
            for k in chosen-current: names[k].copy_(torch.from_numpy(np.ascontiguousarray(base_get(base,k))))
            current=chosen
            hidden=torch.cat([forward(b) for b in groups])
            direction=model.lm_head.weight[ids[0]]-model.lm_head.weight[ids[1]]
            def data(v):
                preds=(v>0).tolist()
                info={}
                for n,ix in (("frozen",[i for i,r in enumerate(rows) if r["split"].startswith("frozen-")]),
                             ("structured",[i for i,r in enumerate(rows) if "cue" in r])):
                    info[n]={"correct":sum(preds[i]==bool(rows[i]["gold"]) for i in ix),"n":len(ix),
                             "margins":[round(float(v[i]),7) for i in ix]}
                return info
            results[scope]=data(hidden@direction)
            if scope=="trained": results["stock_boolean_readout_only"]=data(hidden@stock_readout)
            print(scope,results[scope]["frozen"]["correct"],file=sys.stderr,flush=True)
    print(json.dumps({"samples":[{k:v for k,v in r.items() if k!="prompt"} for r in rows],"results":results,
      "interpretation":"Chimeric block rollback measures disruption, not modular ownership; frozen eight results and eight structured prompts are small localization witnesses."},indent=2))
def main():
    p=argparse.ArgumentParser()
    for k in ("stock","sophontic","upstream"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--threads",type=int,default=3)
    run(p.parse_args())
if __name__=="__main__":
    main()
