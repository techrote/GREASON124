#!/usr/bin/env python3
"""Read-only mask/score witness from the original LFM calibration ZIP (stdlib only)."""
import argparse, hashlib, json, math, zipfile
from pathlib import Path

OUTER="e24d80176c227de259a9f9fab1d40515c9f9ff49da040095381a010ffce60382"
TOKENS="687768ef95f7cf9a0f8d2ce3ca36cd4cee0bc05ac71fd1b7e35f5117e738b9b1"
MEMBER="controlled-recalibration.json"

def need(ok,label):
    if not ok:
        raise ValueError(label)

def rank(s,k):
    return set(sorted(range(len(s)),key=lambda i:(-s[i],i))[:k])

def swaps(a,b):
    return len(a-b)

def boundary(scores, k):
    r=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    return r[:k],r[k:]

def sensitivity(scores, k, validate=False):
    kept,dropped=boundary(scores,k)
    low=scores[kept[-1]]
    high=scores[dropped[0]]
    gap=low-high
    radii=[]
    for m in range(1,min(len(kept),len(dropped))+1):
        eps=(scores[kept[-m]]-scores[dropped[m-1]])/2
        radii.append(eps)
        if not validate:
            continue
        bump=max(max(abs(x) for x in scores)*1e-10,1e-12)
        for radius in ([eps-bump,eps+bump] if eps>bump else [eps+bump]):
            t=scores.copy()
            for i in kept[-m:]: t[i]=max(0., scores[i]-radius)
            for i in dropped[:m]: t[i]+=radius
            # L-inf bound uses a score perturbation, not a resampled routing witness.
            got=swaps(set(kept),rank(t,k))
            need((got>=m)==(radius>eps),"adverse perturbation disagrees with threshold")
    return dict(gap=gap, one_swap_additive_linf=radii[0],
                one_swap_relative_eps=gap/(low+high) if low+high>0 else 0.,
                m_swap_additive_linf=radii, exact_tie=(gap==0))

def vet(doc):
    s=doc["summary"]
    need(s["token_ids_sha256"]==TOKENS and s["calibration_rows"]==32 and s["updates"]==24,"calibration identity")
    need(s["route_order"]==list(range(22))+["output_norm"],"layer order")
    for phase in ("initial","repeat","after"):
        ep, kp=doc[phase]["evidence"],doc[phase]["keep"]
        need(len(ep)==len(kp)==22,"layer count")
        for layer,(e,k) in enumerate(zip(ep,kp)):
            x,h=e["score"],e["hits"]
            need(len(x)==len(h)==32 and all(math.isfinite(v) and v>=0 for v in x),"score validation")
            need(all(type(v) is int and v>=0 for v in h),"hit validation")
            need(all(n or y==0 for y,n in zip(x,h)),"nonzero empty expert")
            need(k==sorted(rank(x,16)),f"50% mask mismatch {phase}:{layer}")
    need(doc["initial"]==doc["repeat"],"exact no-update replay differs")
    need(doc["initial"]["evidence"][:20]==doc["after"]["evidence"][:20],"unexpected upstream change")

def analyze(doc):
    vet(doc)
    evidence=doc["initial"]["evidence"],doc["after"]["evidence"]
    result={}
    for k in (16,24):
        lane=[]
        for i,(a,b) in enumerate(zip(*evidence)):
            p,q=a["score"],b["score"]
            keep0,keep1=rank(p,k),rank(q,k)
            delta=max(abs(x-y) for x,y in zip(p,q))
            first=sensitivity(p,k,validate=True);last=sensitivity(q,k,validate=True)
            need(swaps(keep0,keep1)==0 or delta>=first["one_swap_additive_linf"],"violated cutoff bound")
            min_for_actual=max(0.,(max(p[j] for j in set(range(32))-keep1)-min(p[j] for j in keep1))/2)
            need(delta>=min_for_actual,"violated post-mask bound")
            need(rank([2*x+1 for x in p],k)==keep0,"common positive affine change moved rank")
            lane.append(dict(block=i,keep_before=sorted(keep0),keep_after=sorted(keep1),
                swaps=swaps(keep0,keep1),entered=sorted(keep1-keep0),exited=sorted(keep0-keep1),
                entrants_unseen_before=[j for j in sorted(keep1-keep0) if a["hits"][j]==0],
                entrants_unseen_after=[j for j in sorted(keep1-keep0) if b["hits"][j]==0],
                observed_before=sum(h>0 for h in a["hits"]),observed_after=sum(h>0 for h in b["hits"]),
                hits_changed=sum(x!=y for x,y in zip(a["hits"],b["hits"])),score_delta_max=delta,
                cutoff_before=first,cutoff_after=last,minimum_additive_linf_for_actual_mask=min_for_actual))
        result[str(k)]=lane
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    raw=a.archive.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==OUTER,"unexpected archive hash")
    with zipfile.ZipFile(a.archive) as z:
        need(z.testzip() is None and sorted(z.namelist())==["checkpoint.txt",MEMBER,"resources.txt"],"archive contents")
        member=z.read(MEMBER)
    r=analyze(json.loads(member))
    from copy import deepcopy
    # These checks are run against decoded bytes after exact hash admission.
    for mutation in ("duplicate-mask-id","duplicate-layer","zero-hit-score"):
        bad=deepcopy(json.loads(member))
        if mutation=="duplicate-mask-id": bad["initial"]["keep"][0][1]=bad["initial"]["keep"][0][0]
        if mutation=="duplicate-layer": bad["summary"]["route_order"][1]=0
        if mutation=="zero-hit-score": bad["initial"]["evidence"][0]["hits"][0]=0
        try: vet(bad)
        except ValueError: pass
        else: raise ValueError("admitted "+mutation)
    print(json.dumps(dict(archive_sha256=OUTER,member_sha256=hashlib.sha256(member).hexdigest(),lanes=r),indent=2))

if __name__=="__main__":
    main()
