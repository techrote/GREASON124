#!/usr/bin/env python3
"""Geometric readout and learned special-token audit, no text generation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from safetensors import safe_open
from weight_geometry import verify
def cosine(a,b):
    a,b=(x.astype(np.float64) for x in (a,b))
    return float(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1.,1.))
def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--directory",type=Path,default=Path("."));a=p.parse_args()
    sys.path.insert(0,str(a.upstream.resolve()/"demo/models/pytorch"))
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer
    from holodiff.v5_phase3_data import _TRUE_TOKEN_ID,_FALSE_TOKEN_ID
    tok=build_gpt2_coconut_tokenizer()
    init=tok.encode_plain("<<")
    assert len(init)==1
    special={"start":tok.start_latent_token_id,"latent":tok.latent_token_id,"end":tok.end_latent_token_id}
    t,f=int(_TRUE_TOKEN_ID),int(_FALSE_TOKEN_ID)
    verify("stock",a.directory/"stock.safetensors")
    with safe_open(a.directory/"stock.safetensors",framework="numpy") as h:
        base=h.get_tensor("wte.weight")
    ref=base[t]-base[f]
    norms=np.linalg.norm(base,axis=1)
    records={}; feedback={}
    for k in ("sophontic","coconut","cot"):
        verify(k,a.directory/(k+".safetensors"))
        with safe_open(a.directory/(k+".safetensors"),framework="numpy") as h:
            w=h.get_tensor("lm_head.weight"); e=h.get_tensor("token_embedding.weight")
        d=w[t]-w[f]; di=e[t]-e[f]
        feedback[k]=e[special["latent"]].copy()
        records[k]={
            "boolean_output_direction_norm":float(np.linalg.norm(d)),
            "stock_boolean_direction_norm":float(np.linalg.norm(ref)),
            "boolean_output_direction_cosine_to_stock":cosine(d,ref),
            "boolean_output_direction_relative_displacement":float(np.linalg.norm(d-ref)/np.linalg.norm(ref)),
            "boolean_input_direction_cosine_to_stock":cosine(di,ref),
            "special_tokens":{},
        }
        for key,j in special.items():
            v=e[j]; mag=float(np.linalg.norm(v))
            cosines=(base@v)/(norms*mag)
            neighbors=np.argsort(-cosines,kind="stable")[:5]
            records[k]["special_tokens"][key]={"id":j,"norm":mag,"cosine_to_stock_initialization_token":cosine(v,base[init[0]]),
                "relative_displacement_from_stock_initialization":float(np.linalg.norm(v-base[init[0]])/np.linalg.norm(base[init[0]])),
                "nearest_base_rows":[{"id":int(x),"text":tok.decode([int(x)]),"cosine":float(cosines[x])} for x in neighbors]}
    keys=list(feedback)
    print(json.dumps({"stock_reference_init_token":init[0],"boolean_token_ids":[t,f],"records":records,
        "learned_latent_placeholder_cosine":{"models":keys,"matrix":[[cosine(feedback[x],feedback[y]) for y in keys] for x in keys]}},
        indent=2,ensure_ascii=True,allow_nan=False))
if __name__=="__main__":main()
