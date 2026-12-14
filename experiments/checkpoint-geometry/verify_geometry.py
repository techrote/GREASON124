#!/usr/bin/env python3
"""Check attention inner product and three exact matrix spectra."""
import argparse,json
from pathlib import Path
from math import prod
import numpy as np
from safetensors import safe_open
import weight_geometry as m

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",type=Path,default=Path("."))
    a=p.parse_args()
    rng=np.random.default_rng(501)
    l=rng.normal(size=(13,4)); r=rng.normal(size=(4,15))
    l2=rng.normal(size=(13,4)); r2=rng.normal(size=(4,15))
    assert abs(m.product_inner(l,r,l2,r2)-np.sum((l@r)*(l2@r2)))<1e-10
    mats=[]; counts={}
    for n in ("stock","sophontic","coconut","cot"):
        m.verify(n,a.directory/(n+".safetensors"))
        with safe_open(a.directory/(n+".safetensors"),framework="numpy") as f:
            totals={k:prod(f.get_slice(k).get_shape()) for k in f.keys()}
            buffers=sum(v for k,v in totals.items() if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"))
            counts[n]={"tensor_values":sum(totals.values()),"static_attention_buffer_values":buffers,
                "other_values":sum(totals.values())-buffers}
    with safe_open(a.directory/"stock.safetensors",framework="numpy") as base, safe_open(a.directory/"sophontic.safetensors",framework="numpy") as model:
        for k in ("blocks.3.attn.c_proj.weight","blocks.0.mlp.c_proj.weight","blocks.11.attn.c_attn.weight"):
            d=model.get_tensor(k)-m.base_get(base,k)
            approx=m.spectrum(d,m.sq(d))
            sig=np.linalg.svd(d,compute_uv=False).astype(float)
            exact=float((sig[:16]**2).sum()/m.sq(d))
            stable=float(m.sq(d)/sig[0]**2)
            assert approx["top16_delta_energy_lower_estimate"]<=exact+1e-5
            assert abs(approx["top16_delta_energy_lower_estimate"]-exact)<.02
            mats.append([k,approx,exact,stable])
    res={"qk_ov_inner_product_matches_materialized_test":True,"spectral_crosscheck":mats,"counts":counts}
    for metric in ("qk","ov"):
        v=[]
        for name in ("sophontic","coconut","cot"):
            d=json.loads((a.directory/(name+"-weight.json")).read_text())
            v.append([x[metric]["relative_frobenius"] for x in d["head_operators"]])
        res[metric+"_head_displacement_pearson_axes_sophontic_coconut_cot"]=np.corrcoef(v).tolist()
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
