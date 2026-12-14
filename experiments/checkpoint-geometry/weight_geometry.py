#!/usr/bin/env python3
"""Aligned weight geometry; run with verified stock and trained safetensors."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
from safetensors import safe_open

SHA = {
 "stock": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
 "sophontic": "07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843",
 "coconut": "fc6bdc7a547c0087bdbac9ac1fd8ff3d0cc61b874d7222d0e8aa07f6d44e6c25",
 "cot": "456c96e0a376b0618279cbb1152dfe59842b052f89adace6207956c3afdbad6d",
}
LINEAR = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
SPECIAL = {"token_embedding.weight":"wte.weight","position_embedding.weight":"wpe.weight",
           "ln_f.weight":"ln_f.weight","ln_f.bias":"ln_f.bias"}

def verify(name, path):
    with path.open("rb") as src:
        actual=hashlib.file_digest(src,"sha256").hexdigest()
    if actual!=SHA[name]: raise ValueError(f"{name} SHA256 mismatch: {actual}")
    return actual

def canonical_stock_key(k):
    if k=="lm_head.weight": return "wte.weight", False
    if k in SPECIAL: return SPECIAL[k], False
    if not re.fullmatch(r"blocks\.\d+\..+",k): return None,False
    return "h."+k.removeprefix("blocks."), any(k.endswith(x) for x in LINEAR)

def align(a,b,k):
    if k in ("token_embedding.weight","lm_head.weight"):
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or b.shape[0]<a.shape[0]:
            raise ValueError(f"Unexpected vocabulary shapes: {k}, {a.shape}, {b.shape}")
        return a,b[:a.shape[0]],b.shape[0]-a.shape[0]
    if a.shape!=b.shape: raise ValueError(f"Unexpected shapes: {k}, {a.shape}, {b.shape}")
    return a,b,0

def sq(x):
    flat=x.ravel()
    return float(flat@flat)

def spectrum(d, exact_sq):
    # Randomized range finder, rank 16 with 8 oversampling, two power iterations.
    q=np.linalg.qr(d@np.random.default_rng(124).standard_normal((d.shape[1],24),dtype=np.float32),mode="reduced")[0]
    for _ in range(2):
        z=np.linalg.qr(d.T@q,mode="reduced")[0]
        q=np.linalg.qr(d@z,mode="reduced")[0]
    sig=np.linalg.svd(q.T@d,compute_uv=False).astype(float)
    return {"leading_sigma_approx":float(sig[0]),"top16_delta_energy_lower_estimate":float((sig[:16]**2).sum()/exact_sq),
            "stable_rank_upper_estimate":float(exact_sq/(sig[0]**2))}
def product_inner(l,r,l2,r2):
    # Sum elementwise products avoids forming each 768x768 head operator.
    return float(np.sum((l.T@l2)*(r@r2.T),dtype=np.float64))

def relation(l,r,l2,r2):
    l,r,l2,r2=(x.astype(np.float64) for x in (l,r,l2,r2))
    aa=product_inner(l,r,l,r); bb=product_inner(l2,r2,l2,r2)
    ab=product_inner(l,r,l2,r2)
    return {"relative_frobenius":max(aa+bb-2*ab,0.)**.5/max(aa**.5,1e-30),
            "cosine":ab/max((aa*bb)**.5,1e-30)}
def base_get(f,k):
    sk,transpose=canonical_stock_key(k)
    a=f.get_tensor(sk)
    return a.T if transpose else a

def run(base,trained):
    keys=set(trained.keys()); stock_keys=set(base.keys())
    planned=set(SPECIAL)|{"lm_head.weight"}
    for n in range(12):
        planned|={f"blocks.{n}.{x}" for x in (*LINEAR,
           "attn.c_attn.bias","attn.c_proj.bias","mlp.c_fc.bias","mlp.c_proj.bias",
           "ln_1.weight","ln_1.bias","ln_2.weight","ln_2.bias")}
    missing=sorted(planned-keys)
    if missing: raise ValueError(f"Not the expected canonical runtime schema: {missing}")
    rows={}
    for k in sorted(planned):
        a,b,extra=align(base_get(base,k),trained.get_tensor(k),k)
        if a.dtype!=np.float32 or b.dtype!=np.float32: raise ValueError(k)
        d=b-a; aa,bb,dd=sq(a),sq(b),sq(d)
        row={"shape":list(a.shape),"extra_rows_excluded":extra,"stock_sq":aa,"trained_sq":bb,
             "delta_sq":dd,"relative_frobenius":dd**.5/max(aa**.5,1e-30),
             "cosine":(aa+bb-dd)/max(2*(aa*bb)**.5,1e-30)}
        if d.ndim==2 and dd and any(k.endswith(x) for x in LINEAR):
            row.update(spectrum(d,dd))
        rows[k]=row
    heads=[]
    for n in range(12):
        prefix=f"blocks.{n}.attn."
        # Include Q/K/V bias and homogeneous input coordinate. Output bias is
        # shared across heads and not assigned to any head.
        def components(get):
            qkv,bias,out=(get(prefix+s) for s in ("c_attn.weight","c_attn.bias","c_proj.weight"))
            return np.concatenate((qkv,bias[:,None]),axis=1),out
        qa,oa=components(lambda k:base_get(base,k))
        qb,ob=components(trained.get_tensor)
        for h in range(12):
            i=slice(64*h,64*(h+1))
            a0,a1,a2=(x[i] for x in np.split(qa,3,axis=0))
            b0,b1,b2=(x[i] for x in np.split(qb,3,axis=0))
            heads.append({"layer":n,"head":h,
                "qk":relation(a0.T,a1,b0.T,b1),
                "ov":relation(oa[:,i],a2,ob[:,i],b2)})
    report={"aligned_slots":sum(np.prod(x["shape"]).item() for x in rows.values()),
            "stock_unique_tensor_keys":len(stock_keys),"trained_tensor_keys":len(keys),
            "uncompared_trained_keys":sorted(keys-planned),"tensors":rows,"head_operators":heads}
    # The base output projection is tied to wte; aligned_slots deliberately
    # counts the two functional roles, not unique stock parameters.
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stock",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--kind",choices=("sophontic","coconut","cot"),required=True)
    a=p.parse_args()
    receipt={"stock_sha256":verify("stock",a.stock),"model_sha256":verify(a.kind,a.model),"kind":a.kind}
    with safe_open(a.stock,framework="numpy") as base,safe_open(a.model,framework="numpy") as trained:
        receipt.update(run(base,trained))
    print(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
