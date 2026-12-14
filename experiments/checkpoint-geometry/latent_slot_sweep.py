#!/usr/bin/env python3
"""Patch one saved latent feedback slot at a time, with exact recipient context."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from weight_geometry import verify
from activation_geometry import factorial
@torch.inference_mode()
def run(a):
    verify("sophontic",a.checkpoint)
    sys.path.insert(0,str(a.upstream.resolve()/"demo/models/pytorch"))
    from sophontic_geometric_reasoning import _load_model
    from holodiff.v5_phase3_data import build_v5_phase3_batch,_TRUE_TOKEN_ID,_FALSE_TOKEN_ID
    from holodiff.v5_chain_forward import _forward_blocks,_build_v5_attention_mask
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    dev=torch.device("cpu")
    model,tok,width=_load_model(a.checkpoint,dev)
    rows=list(factorial(a.groups))
    rows=rows[4*a.groups:]  # Two held-out lexical partitions only.
    feedback=torch.from_numpy(np.load(a.snapshot)["feedback"][4*a.groups:])
    original=json.loads(a.snapshot.with_suffix(".responses.json").read_text(encoding="utf-8"))[4*a.groups:12*a.groups]
    assert len(feedback)==len(rows)==len(original)
    direction=model.lm_head.weight[int(_TRUE_TOKEN_ID)]-model.lm_head.weight[int(_FALSE_TOKEN_ID)]
    out=[]
    # Batches preserve complete quartets, and all donors within each batch.
    for i in range(0,len(rows),a.batch):
        block=rows[i:i+a.batch]
        bs=len(block); ar=torch.arange(bs)
        b=build_v5_phase3_batch(tok,[{"question":r["prompt"],"task":"_demo","answer":None} for r in block],
             max_total_len=width,inference=True,device=dev)
        t=int(b["seq_lengths"].max())
        ids=b["input_ids"][:,:t]; am=b["attention_mask"][:,:t]; lp=b["latent_positions"]; ans=b["answer_position"]
        mask=_build_v5_attention_mask(bs,t,attention_mask=am,device=dev)
        e=model._encode_inputs(ids,attention_mask=am)
        local=feedback[i:i+bs]
        e[ar[:,None],lp]=local
        def margins(x):
            return (_forward_blocks(model,x,mask)[ar,ans]@direction).numpy()
        control=margins(e)
        assert np.max(np.abs(control-np.array([r["sophontic_margins"]["normal"] for r in original[i:i+bs]])))<1e-4
        acc=[dict(id=r["id"],split=r["split"],gold=r["gold"],cue=r["cue"],normal=float(control[j])) for j,r in enumerate(block)]
        for ax,bits in [("proof",2),("cue",1)]:
            for k in range(4):
                x=e.clone(); x[ar,lp[:,k]]=local[ar^bits,k]
                mm=margins(x)
                for j,r in enumerate(acc):r[f"{ax}_{k}"]=float(mm[j])
        out.extend(acc)
        print("slots",len(out),"/",len(rows),file=sys.stderr,flush=True)
    summaries={}
    for split in ("test_a","test_b"):
        part=[x for x in out if x["split"]==split]
        metrics={}
        for ax in ("proof","cue"):
            d=[]
            for k in range(4):
                values=np.array([x[f"{ax}_{k}"] for x in part]); normal=np.array([x["normal"] for x in part])
                direction=np.array([1-2*x["gold" if ax=="proof" else "cue"] for x in part])
                d.append({"slot":k,"mean_signed_donor_margin_effect":float(np.mean((values-normal)*direction)),
                          "booleans_changed":int(np.sum((values>0)!=(normal>0))),"n":len(values)})
            metrics[ax]=d
        summaries[split]=metrics
    print(json.dumps({"receipts":out,"summary":summaries},indent=2))
def main():
    p=argparse.ArgumentParser()
    for k in ("checkpoint","upstream","snapshot"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--groups",type=int,default=12);p.add_argument("--batch",type=int,default=8);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.batch%4:p.error("batch must be a multiple of four")
    run(a)
if __name__=="__main__":main()
