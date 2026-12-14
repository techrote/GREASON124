#!/usr/bin/env python3
"""Group-aware effect summaries; no independence assumption within quartets."""
import argparse,itertools,json
import numpy as np
def summarize(x,n_boot=10000):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(12449)
    draws=x[rng.integers(0,len(x),size=(n_boot,len(x)))].mean(axis=1)
    signed=np.array(list(itertools.product((-1,1),repeat=len(x))),dtype=np.int8)@x/len(x)
    return dict(groups=len(x),mean=float(x.mean()),bootstrap95=np.quantile(draws,[.025,.975]).tolist(),
        two_sided_signflip_p=float(np.mean(np.abs(signed)>=abs(x.mean())-1e-12)))
def main():
    p=argparse.ArgumentParser();p.add_argument("source");a=p.parse_args()
    rows=json.load(open(a.source,encoding="utf-8"))["responses"]
    result={}
    for split in ["test_a","test_b"]:
        selected=[r for r in rows if r["split"]==split]
        assert [(r["gold"],r["cue"]) for r in selected]==[(0,0),(0,1),(1,0),(1,1)]*(len(selected)//4)
        if len(selected)//4>16: p.error("exact sign-flip enumeration capped at 16 groups")
        vv=np.array([r["sophontic_margins"]["normal"] for r in selected]).reshape(-1,2,2)
        rd={}
        for label, effects in [("proof", (vv[:,1,:]-vv[:,0,:]).mean(axis=1)),("cue",(vv[:,:,1]-vv[:,:,0]).mean(axis=1))]:
            rd[label]=summarize(effects)
        # Donor swap changes margin in the direction of donor's altered factor.
        for mode,label in [("proof_donor","proof"),("cue_donor","cue")]:
            shifted=np.array([r["sophontic_margins"][mode]-r["sophontic_margins"]["normal"] for r in selected])
            direction=np.array([1-2*r["gold" if label=="proof" else "cue"] for r in selected])
            rd[mode]=summarize((shifted*direction).reshape(-1,4).mean(axis=1))
        result[split]=rd
    ordered=sorted((v["two_sided_signflip_p"],k,j) for k,d in result.items() for j,v in d.items())
    prev=0.
    for i,(p,k,j) in enumerate(ordered):
        prev=max(prev,min(1.,p*(len(ordered)-i)))
        result[k][j]["holm_p_over_both_splits_and_four_contrasts"]=prev
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
