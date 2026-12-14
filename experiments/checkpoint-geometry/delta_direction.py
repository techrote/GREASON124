#!/usr/bin/env python3
"""Compare training-delta directions against stock in the common coordinates."""
import argparse, contextlib, json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from weight_geometry import verify,base_get,align,canonical_stock_key

def main():
    p=argparse.ArgumentParser()
    for k in ("stock","sophontic","coconut","cot"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args(); names=("sophontic","coconut","cot")
    sha={k:verify(k,getattr(a,k)) for k in ("stock",*names)}
    matrices={}
    with contextlib.ExitStack() as stack:
        fs={k:stack.enter_context(safe_open(getattr(a,k),framework="numpy")) for k in sha}
        common=set.intersection(*(set(fs[n].keys()) for n in names))
        for k in sorted(common):
            sk,_=canonical_stock_key(k)
            if sk is None or sk not in fs["stock"].keys(): continue
            base=base_get(fs["stock"],k)
            ds=[]
            for name in names:
                _,b,_=align(base,fs[name].get_tensor(k),k)
                ds.append((b-base).ravel())
            # Float32 tensor dots, float64 aggregation; avoid large flattened concatenations.
            mat=np.array([[float(x@y) for y in ds] for x in ds])
            prefix=".".join(k.split(".")[:2]) if k.startswith("blocks.") else k
            matrices[prefix]=matrices.get(prefix,0)+mat
    matrices["all_blocks"]=sum(v for k,v in matrices.items() if k.startswith("blocks."))
    def stats(g):
        scales=np.sqrt(np.diag(g))
        z=g/np.outer(scales,scales)
        residual=max(0.,float(g[0,0]-g[0,1:]@np.linalg.pinv(g[1:,1:])@g[1:,0]))
        return {"cosine":z.tolist(),"sophontic_delta_energy_outside_control_span":residual/float(g[0,0]),
                "sophontic_minus_cot_over_stock_to_sophontic":max(0.,float(g[0,0]+g[2,2]-2*g[0,2]))**.5/scales[0]}
    print(json.dumps({"axes":names,"sha256":sha,"results":{k:stats(v) for k,v in matrices.items()}},indent=2,allow_nan=False))
if __name__=="__main__":
    main()
