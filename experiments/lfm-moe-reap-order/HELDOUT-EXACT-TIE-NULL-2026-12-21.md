# Held-out exact-tie null and token tails

**Evidence recorded 2026-12-21 · Draft/HOLD. Starting research head `17668c314f051d4ebc27cba3c55011f43f438089`.** The [Dec 20 receipt gate](HELDOUT-ROUTING-RECEIPT-GATE-2026-12-20.md) already defines the next dense capture. Rechecked the [cancelled 25% campaign](https://github.com/techrote/GREASON124/actions/runs/49687447923): job 153052317819 remains cancelled and the artifact list is empty. The [calibration archive](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320) is still unexpired with the retained digest; it is not a held-out routing trace or a recoverable set of tuned tensors. No campaign started this wake.

## Exact null to put on the next routing receipt

Condition on archived calibration rank: keep all strictly-above-cutoff expert IDs H, choose exactly r from exact-boundary ties T. For each document stratum and layer, sum normalized dense routed weights by expert (normalize and validate per token, preserve the original top-k). Bounds on mean retained mass across all legal equal-score masks are the sum for H plus the r smallest/largest weight totals among T, divided by the token count. Report the canonical, overlap-first and original masks unchanged across strata; do not choose a different deployed mask per stratum or treat an exact conditional rank as a sampling p-value. Report tie range and signed differences per document; pooling can hide opposite effects. Do not require shuffled IDs to do worse: use dense=1, identical-mask delta=0, relabel-invariance and a collapsed no-choice range as deterministic controls.

**The mean does not bound zero retention.** Synthetic top-2 witness: four tokens at equal weights on (0,1), (0,1), (2,3), (2,3). Masks {0,1} and {0,2} both retain half the mass and 4/8 assignments. Their token exposures are [1,1,0,0] and [.5,.5,.5,.5], respectively: zero-retained rates 2/4 versus 0/4. Preserve per-token top-k evidence or materialize zero-retention counts before discarding it; per-expert totals are insufficient. Neither diagnostic measures NLL, application behavior, or throughput.

## Executed synthetic check

Exhaustive subset bounds matched sorting in all 12 stratum/keep combinations. Identical/dense checks passed in all three strata. Each row has ten tenths of normalized mass:

| Stratum | Fixed A | Fixed B | B minus A | Legal retention range |
|---|---:|---:|---:|---:|
| All | 19/40 | 20/40 | +1/40 | 13–20/40 |
| Literal | 15/20 | 4/20 | −11/20 | 4–15/20 |
| Perturbed | 4/20 | 16/20 | +12/20 | 4–16/20 |

The unit fixture below is synthetic. It validates arithmetic, not a claim about any trained mask. Use the [Dec 20 gate](HELDOUT-ROUTING-RECEIPT-GATE-2026-12-20.md) for pinned same-state capture before scoring. No full replay, NLL/app claim, merge, or release.

```js
'use strict';
const assert = require('node:assert/strict');
const ties = ['A', 'B', 'C'];
const traffic = [
  ['literal', {H:1,A:6,B:1,C:2}],
  ['literal', {H:2,A:6,B:0,C:2}],
  ['perturbed', {H:1,A:0,B:7,C:2}],
  ['perturbed', {H:2,A:1,B:6,C:1}],
];
const exact = (rows, keep) => rows.reduce((p,[,r]) =>
  p+r.H+keep.reduce((a,k)=>a+r[k],0),0);
const bounds = (rows, n) => {
  const vals=ties.map(k=>rows.reduce((p,[,r])=>p+r[k],0)).sort((a,b)=>a-b);
  const mandatory=exact(rows,[]);
  return [mandatory+vals.slice(0,n).reduce((a,b)=>a+b,0),
          mandatory+vals.slice(ties.length-n).reduce((a,b)=>a+b,0)];
};
function subsets(i,n) {
  if(!n)return [[]];
  if(ties.length-i<n)return [];
  return [...subsets(i+1,n), ...subsets(i+1,n-1).map(s=>[ties[i],...s])];
}
for (const [name,rows] of [['all',traffic],...['literal','perturbed'].map(n=>[n,traffic.filter(x=>x[0]===n)])]) {
  for(let n=0;n<=ties.length;n++){
    const brute=subsets(0,n).map(s=>exact(rows,s));
    assert.deepEqual(bounds(rows,n),[Math.min(...brute),Math.max(...brute)]);
  }
  assert.equal(exact(rows,['A'])-exact(rows,['A']),0); // identical-mask null
  assert.equal(exact(rows,ties),10*rows.length); // dense, unit mass per row
  const a=exact(rows,['A']),b=exact(rows,['B']);
  console.log(name, 'A', a, 'B', b, 'B-A', b-a, 'range', bounds(rows,1));
}
```


## 2026-12-22 — Preserve token alignment across MoE layers

Verified starting head `f3aad0fb315ff41b1068339a068563523ffccced`. Cancelled job 153052317819 still has no artifact. The unexpired calibration archive 16907087320 retains the known digest but is not a held-out trace. No new workflow dispatched.

Layer-wise histograms do not show whether exposure concentrates on the same tokens at different depths. In this two-layer, four-token, equal-weight top-2 fixture, two masks match the **entire** retained-mass histogram in both layers (0, 0, 0.5, 1). Both average 3/8 and have two zero-retained tokens per layer. Mask A concentrates zeros on two tokens in both layers; mask B touches all four tokens only once. Neither is a blanket winner. Report at least any zero, two-or-more zeros, and maximum consecutive MoE-layer zero streak for the same exact token positions, with rates stratified by document. Keep per-layer exposure in the same receipt. A dense-route zero refers only to mass retained by the candidate mask: it is not a zero activation, NLL change, application failure, or inference-speed measurement.

| Mask | Mean per layer | Zero per layer | Any zero /4 | Both layers zero /4 |
|---|---:|---:|---:|---:|
| A | 3/8 | 2/4 | 2 | 2 |
| B | 3/8 | 2/4 | 4 | 0 |
| Dense | 1 | 0/4 | 0 | 0 |

Key each record by exact stream fingerprint, document ID, and token position; align by a shared token-ID manifest before calculating joint statistics. A mismatched layer is refused, not silently intersected; independent row shuffles destroy the joint evidence even if marginals still match. The same pinned dense forward can supply both candidate masks without another model load. This is an executable synthetic control, not pretrained-model evidence.

```js
const assert=(v,m)=>{if(!v)throw Error(m)};
const ids=['A:1','A:2','B:1','B:2'];
const layer=(a,keys=ids)=>new Map(keys.map((k,i)=>[k,a[i]]));
function score(all){
  const first=all[0];
  assert(all.every(x=>x.size===first.size&&[...first.keys()].every(k=>x.has(k))),"unmatched token identities");
  const rows=[...first.keys()].map(k=>all.map(x=>x.get(k)));
  assert(rows.flat().every(q=>Number.isFinite(q)&&q>=0&&q<=1),"invalid mass");
  return {layerMeans:all.map(x=>[...x.values()].reduce((a,b)=>a+b,0)/x.size),
    layerZeros:all.map(x=>[...x.values()].filter(v=>v===0).length),
    anyZero:rows.filter(r=>r.includes(0)).length, bothZero:rows.filter(r=>r.every(q=>q===0)).length};
}
const routes=[[[4,5],[2,3],[0,1],[0,2]],[[2,3],[4,5],[0,2],[0,1]]];
const retention=(routes,keep)=>routes.map(r=>layer(r.map(pair=>pair.filter(e=>keep.has(e)).length/2)));
const A=retention(routes,new Set([0,1])), B=retention(routes,new Set([2,3]));
const [base]=A;
const a=score(A), b=score(B);
const d=score([layer([1,1,1,1]),layer([1,1,1,1])]);
assert(JSON.stringify(a)===JSON.stringify(score([base,new Map([...A[1]].reverse())])),"order invariance");
assert(JSON.stringify(a.layerMeans)===JSON.stringify(b.layerMeans)&&JSON.stringify(a.layerZeros)===JSON.stringify(b.layerZeros),"marginals should tie");
assert(a.bothZero===2&&b.bothZero===0&&a.anyZero===2&&b.anyZero===4&&d.anyZero===0,"joint contrast");
let refused=false;try{score([base,layer([0,0,1,1],['A:1','A:2','B:1','C:2'])])}catch(e){refused=e.message==="unmatched token identities"}assert(refused,"missing token must fail");
console.log(JSON.stringify({a,b,d}));
```
