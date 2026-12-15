"""Audit existing REAP score receipts; no model load."""
import argparse
import json
import statistics
from pathlib import Path
def med(x):return statistics.median(x) if x else None
def cut(scores, keep):
    gone=set(range(len(scores)))-keep
    assert len(keep)>0 and len(gone)>0
    lo=min(scores[i] for i in keep)
    hi=max(scores[i] for i in gone)
    assert lo>=hi
    return dict(min_kept=lo,max_dropped=hi,gap=lo-hi,relative_gap=(lo-hi)/max(abs(lo),abs(hi),1e-12),equal_at_cut=sum(x==lo for x in scores))
def main():
    p=argparse.ArgumentParser()
    for k in ("old","new","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    old,new=(json.loads(x.read_text()) for x in (a.old,a.new))
    for k in ("model","revision","seed","drop","current_params","tuned_parameter_count"):
        assert old[k]==new[k], k
    assert len(old["calibration"])==len(new["calibration"])==len(old["masks"])==len(new["masks"])==22
    result=[]
    for l,(os,ns,o,n) in enumerate(zip(old["calibration"],new["calibration"],old["masks"],new["masks"])):
        ss,hs=os["score"],os["hits"];ts,ks=ns["score"],ns["hits"]
        o,n=set(o),set(n)
        assert len(ss)==len(ts)==len(hs)==len(ks) and len(o)==len(n)
        before=cut(ss,o);after=cut(ts,n)
        entrants=[dict(expert=i,old_hits=hs[i],new_hits=ks[i],old_score=ss[i],new_score=ts[i],
                       gap_below_old_cut=(before["min_kept"]-ss[i])/max(before["min_kept"],1e-12))
                  for i in sorted(n-o)]
        result.append(dict(routed_block=l,router_tuned=l>=20,changes=len(entrants),
                           coverage_old=sum(h>0 for h in hs),coverage_new=sum(h>0 for h in ks),
                           observations_old=sum(hs),observations_new=sum(ks),
                           altered_counts=sum(x!=y for x,y in zip(hs,ks)),before=before,after=after,
                           swept_in=entrants,swept_out=[dict(expert=i,before_hits=hs[i],after_hits=ks[i],before_score=ss[i],after_score=ts[i]) for i in sorted(o-n)]))
    changed=[l for l in result if l["changes"]]; entrants=[i for l in changed for i in l["swept_in"]]
    summary=dict(blocks=len(result),changed_blocks=[l["routed_block"] for l in changed],replaced=len(entrants),
        changed_untuned_blocks=[l["routed_block"] for l in changed if not l["router_tuned"]],
        coverage_ranges=[(min(l[key] for l in result),max(l[key] for l in result)) for key in ("coverage_old","coverage_new")],
        entrants_unseen_old=sum(i["old_hits"]==0 for i in entrants),
        entrants_old_below_cut_pct=[round(100*i["gap_below_old_cut"],4) for i in entrants],
        median_relative_cut_gap_before=med([l["before"]["relative_gap"] for l in result]),
        exact_cut_tie_blocks=[l["routed_block"] for l in result if l["before"]["gap"]==0 or l["after"]["gap"]==0],
        changed_counts_blocks=[l["routed_block"] for l in result if l["altered_counts"]])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summary,layers=result),indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
