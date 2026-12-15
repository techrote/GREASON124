"""Model-free, frozen cue-direction replay of the exact earlier 72-hop result."""
import argparse,json,re
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
import lfm_chain_factorized as f
import chain_depth_instances as ext
import lfm_clause_v5 as old

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--readouts",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(2)
    train={pre+s:y for group in f.TRAIN for s,y in map(f.annotate,group)
           for pre in ("","Confirmed. ","The verified record says: ","Official route: ")}
    train.update({pre+s:2 for group in f.NOTES for s,_ in map(f.annotate,group)
                  for pre in ("","Report one. ","Report two. ")})
    train.update({p+s:2 for group in f.TRAIN for s,_ in map(f.annotate,group)
                  for p in ("Unverified report: ","Disregard this chart: ","Unsigned itinerary: ")})
    tx=torch.tensor([f.position(s) for s in train],dtype=torch.float32)
    scale=tx.square().mean(0).sqrt().clamp_min(.1)
    weight=load_file(args.readouts)["relative_cue_geometry.direction"]
    cases={}
    for name,family,seed,lower in (("known_primitives",f.CLOSED,211091,None),("novel_semantics",f.OPEN,251093,None),
                                 ("further_unseen",f.FURTHER,311011,None),
                                 ("deep_42_56",f.DEEP,760013,42),("deep_58_72",f.DEEP,760021,58)):
        ext.HELDOUT=family;ext.HELDOUT_NOTES=f.DEEP_NOTES if lower else f.TEST_NOTES
        cases[name]=[[(w,old.extract(w["prompt"])) for w in ext.scenario("compound36",i,seed,True,
          forced_depth=None if lower is None else lower+(i*7)%15)["worlds"]] for i in range(64)]
    lines=sorted({s for rows in cases.values() for qt in rows for _,p in qt for s,*_ in p[1]})
    xx=torch.tensor([f.position(s) for s in lines])/scale/len(scale)**.5
    scores=torch.cat([xx,torch.ones(len(lines),1)],1)@weight
    key=re.compile(r"\b(?:unsigned|unverified|unconfirmed|disregard|rumou?r)\b",re.I)
    modes={
       "report_prefix_only": lambda s:s.startswith(("Report one. ","Report two. ")),
       "five_word_filter_only": lambda s:bool(key.search(s)),
    }
    results={}
    for arm,filter_ in modes.items():
        results[arm]={}
        for arm0,use_direction in ((arm,True),(arm+"_no_direction",False)):
            decoder={s:(float(v) if use_direction else 0., 1. if filter_(s) else -1.) for s,v in zip(lines,scores)}
            by_case={}
            for k,qs in cases.items():
                counts=Counter();m=[]
                for qt in qs:
                    out=[f.path_consensus(p,decoder) for w,p in qt]
                    counts.update(why for _,why in out)
                    m.append(old.metrics([g for g,_ in out],[w["gold"] for w,_ in qt],[w["cue"] for w,_ in qt]))
                by_case[k]=dict(**old.summarize(m),quartets=len(qs),parse=dict(counts))
            results[arm0]=by_case
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    print(json.dumps({arm:{k:{p:x[p] for p in ("strict_flip","quartet","quartets","parse")} for k,x in rr.items()} for arm,rr in results.items()},indent=2))
if __name__=="__main__":
    main()
