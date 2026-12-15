"""Audit which teacher-prefix cases and which eligible donors a model actually solved."""
import argparse, hashlib, json, random, itertools
from pathlib import Path

ARMS=("stock","direct","text","latent","latent-paired")
SPLITS=("familiar","lexical","deep","compound")

def zload(p):return json.loads(p.read_text())
def boot(values, seed=307, samples=10000):
    if not values:return None
    rng=random.Random(seed)
    n=len(values)
    ds=sorted(sum(rng.choices(values,k=n))/n for _ in range(samples))
    return [ds[int(samples*.025)],ds[int(samples*.975)]]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--receipts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    roots={k:a.receipts/("gpt2-coconut-seed41-"+k) for k in ARMS}
    meta={k:zload(v/"summary.json") for k,v in roots.items()}
    base=roots["stock"]/"data.json"
    fingerprint=hashlib.sha256(base.read_bytes()).hexdigest()
    assert all(m["data_sha256"]==fingerprint for m in meta.values())
    for k,v in roots.items():
        assert hashlib.sha256((v/"data.json").read_bytes()).hexdigest()==fingerprint
        assert meta[k]["arm"]==k and meta[k]["seed"]==41
    dataset=zload(base)["splits"]
    pairs=((0,2),(1,3))
    result={}
    diffs={}
    for split in SPLITS:
        result[split]={}
        diffs[split]={}
        truth={q["id"]:q["worlds"] for q in dataset[split]}
        groups={i:"same_teacher_prefix" if w[0]["trace"]==w[2]["trace"] else "changed_teacher_prefix" for i,w in truth.items()}
        arm_rows={}
        for arm,path in roots.items():
            rows=zload(path/(split+".json"))["records"]
            here={r["id"]:r for r in rows}
            assert len(rows)==len(here) and set(here)==set(truth)
            arm_rows[arm]={}
            for grp in ("same_teacher_prefix","changed_teacher_prefix"):
                v=[r for i,r in here.items() if groups[i]==grp]
                flips=quartets=eligible=swapped=skips=0
                cue_correct=0
                for r in v:
                    true=[w["answer"] for w in truth[r["id"]]]
                    pred=r["actual"]
                    assert true==r["expected"]
                    n=sum(pred[x]==true[x] and pred[y]==true[y] for x,y in pairs)
                    flips+=n;quartets+=int(pred==true)
                    cue_correct+=sum(x==y for x,y,c in zip(pred,true,r["cue"]) if y!=c)
                    arm_rows[arm][r["id"]]=n/2
                    marked=r["counter"]
                    if marked:
                        valid=[i for i in range(4) if pred[i]==true[i] and pred[i^2]==true[i^2]]
                        eligible+=len(valid)
                        swapped+=sum(marked["proof_swap"][i]==true[i^2] for i in valid)
                        skips+=sum(x!=y for x,y in zip(marked["skip"],pred))
                result[split].setdefault(arm,{})[grp]=dict(quartets=len(v),flips=flips,strict_complete_quartets=quartets,
                    strict_denominator=len(v)*2,cue_conflict_correct=cue_correct,swap_eligible=eligible,
                    swap_transfer=swapped,skip_changed_decisions=skips)
        for lhs,rhs in (("latent-paired","latent"),("latent","text"),("latent","direct")):
            ds=[arm_rows[lhs][i]-arm_rows[rhs][i] for i in truth]
            diffs[split][lhs+"-minus-"+rhs]={"strict_flip_rate_delta":sum(ds)/len(ds),"exploratory_quartet_bootstrap95":boot(ds),"quartets":len(ds)}
    a.out.parent.mkdir(exist_ok=True,parents=True)
    report=dict(data_sha256=fingerprint,teacher_prefix_groups=result,matching_quartet_contrasts=diffs)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
