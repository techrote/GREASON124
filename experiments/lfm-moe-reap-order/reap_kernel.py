"""REAP rank and matched order synthetic smoke; no pretrained weights required."""
import json
import numpy as np

def saliency(routes, gates, outputs, n):
    """Mean gate-weighted L2 norm conditional on selection, plus hit counts."""
    if routes.shape != gates.shape or outputs.shape[:-1] != routes.shape:
        raise ValueError("Shape mismatch")
    c = np.bincount(routes.ravel(), minlength=n)
    s = np.bincount(routes.ravel(), (gates * np.linalg.norm(outputs, axis=-1)).ravel(), minlength=n)
    return np.divide(s, c, out=np.zeros(n), where=c>0), c

def retain(scores, ratio, top_k):
    n = len(scores)
    if not 0 <= ratio < 1 or not 0 < top_k <= n or not np.isfinite(scores).all():
        raise ValueError("Invalid experts, ratio, or scores")
    k = max(top_k, n-round(n*ratio))
    return np.sort(np.argsort(-scores, kind="stable")[:k])

def run(seed):
    rng=np.random.default_rng(seed)
    e,d,k=8,6,2
    r,w,teacher=rng.normal(size=(3,e,d))
    cal,tr,ev=[rng.normal(size=(n,d)) for n in (256,512,512)]
    all_ids=np.arange(e)
    def dispatch(x,w,keep):
        z=x@r[keep].T
        chosen=np.argsort(-z,axis=1,kind="stable")[:,:k]
        ids=keep[chosen]
        scores=np.take_along_axis(z,chosen,1)
        gates=np.exp(scores-scores.max(axis=1,keepdims=True))
        gates/=gates.sum(axis=1,keepdims=True)
        return ids,gates,(x[:,None,:]*w[ids]).sum(axis=-1)
    def predict(x,w,keep):
        _,g,v=dispatch(x,w,keep)
        return (g*v).sum(axis=-1)
    def rank(w, frac):
        ids,g,v=dispatch(cal,w,all_ids)
        s,_=saliency(ids,g,v[...,None],e)
        return retain(s,frac,k)
    def fit(w,keep):
        w=w.copy()
        for _ in range(32):
            ids,g,v=dispatch(tr,w,keep)
            err=(g*v).sum(axis=-1)-predict(tr,teacher,all_ids)
            grad=np.zeros_like(w)
            np.add.at(grad,ids,(2/len(tr))*err[:,None,None]*g[:,:,None]*tr[:,None,:])
            w-=0.2*grad
        return w
    trained=fit(w,all_ids)
    return [{
        "drop": frac,
        "arm": arm,
        "retained": keep.tolist(),
        "mse":float(np.mean((predict(ev,weights,keep)-predict(ev,teacher,all_ids))**2)),
    } for frac in (0,.25,.5,.75) for keep0,keep1 in [(rank(w,frac),rank(trained,frac))]
      for arm,weights,keep in (
        ("prune_only",w,keep0),("prune_then_train",fit(w,keep0),keep0),
        ("train_then_prune_frozen_mask",trained,keep0),("train_then_recalibrate_prune",trained,keep1))]
if __name__=="__main__":
    data={str(seed):run(seed) for seed in (23,71,113)}
    for rows in data.values():
        assert len(rows)==16
        assert len(set(x["mse"] for x in rows[1:4]))==1
        assert all(len(row["retained"])>=2 for row in rows)
    print(json.dumps(data,indent=2))
