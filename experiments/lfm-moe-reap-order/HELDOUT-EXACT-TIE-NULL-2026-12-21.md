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

## 2026-12-23 — Replacement margin under matched dense exposure

Starting branch head `7940ad55d11c7a48813f5b7c91c67dec13f30236`. The [cancelled same-state 25% run](https://github.com/techrote/GREASON124/actions/runs/49687447923) still has no artifacts. The [calibration archive](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320) and [cutoff archive](https://github.com/techrote/GREASON124/actions/runs/49591531290/artifacts/16904957433) still exist and are unexpired at inspection. The retained archive format does not contain trained tensors or an aligned held-out full-score trace. No CI or model inference ran this wake.

[The local compactor](https://github.com/techrote/GREASON124/blob/7940ad55d11c7a48813f5b7c91c67dec13f30236/experiments/lfm-moe-reap-order/lfm_hooks.py#L45-L61) slices router weights and optional bias alongside expert tensors and leaves top-k unchanged. Retained mass on the old dense top-k therefore does not describe who fills the vacated slots after physical compaction. In an executed synthetic fixture with dense top-2 [0,1], both masks retain only old expert 0 (toy dense normalized mass 0.73105858). Selecting top-2 from surviving scores instead:

| Mask | Before perturbation | Boundary gap | After +0.02 to lowest surviving competitor |
|---|---|---:|---|
| Near [0,2,3] | [0,2] | 0.01 | [0,3] |
| Far [0,4,5] | [0,4] | 2.00 | [0,4] |

Dense top-2 is unchanged. Renormalizing the old surviving choice incorrectly returns just one expert for both masks. The exact-tie control keeps the entire boundary tie set; no spare candidate yields a null, not a zero gap. Non-tied expert relabeling and invalid input refusals passed. The synthetic replay ran twice with identical results.

**Next cheap falsification:** On the same held-out hidden input rows, capture the actual gate ranking scores before top-k, including any selection bias at the point where it is applied, and retain the dense selected IDs and actual weights separately. Compare candidate re-selection and kth/next allowed score gaps against one observed compact-router forward, mapping compact IDs back to originals and preserving token identities. Report disagreements first; do not substitute a softmax over scores for actual model gates. This is a same-hidden-input diagnostic only. Once compacted routing changes hidden states downstream, dense-forward scores cannot prove downstream route stability, NLL, PPL, application quality or latency. The [REAP authors’ result](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed93b2b5722acc2341d421b8916404a1-Abstract-Conference.html) is context for the pruning method, not evidence here.

```js
function runReplacementWitness() {
 const require=(p,m)=>{if(!p)throw Error(m)};
 const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 function top(scores,mask,k) {
  require(Array.isArray(scores)&&scores.length>0&&scores.every(Number.isFinite),"invalid or incomplete score vector");
  require(Array.isArray(mask)&&new Set(mask).size===mask.length
   &&mask.every(i=>Number.isInteger(i)&&i>=0&&i<scores.length),"invalid IDs");
  require(Number.isInteger(k)&&k>=1&&mask.length>=k,"insufficient survivors");
  const order=[...mask].sort((i,j)=>scores[j]-scores[i]||i-j);
  const margin=order.length>k?scores[order[k-1]]-scores[order[k]]:null;
  const boundary=order.filter(i=>scores[i]===scores[order[k-1]]).sort((a,b)=>a-b);
  return {selected:order.slice(0,k),margin,boundary};
 }
 const all=[0,1,2,3,4,5], near=[0,2,3], far=[0,4,5], exactK=[0,2], k=2;
 const base=[4,3,2,1.99,0,-2], perturbed=[4,3,2,2.01,0,-1.98], tied=[4,3,2,2,0,-2];
 const ds=top(base,all,k).selected;
 const retained=(s,m)=>{
  const dense=top(s,all,k).selected;
  const weights=dense.map(i=>Math.exp(s[i]-s[dense[0]]));
  return weights.reduce((a,w,j)=>a+(m.includes(dense[j])?w:0),0)/weights.reduce((a,w)=>a+w,0);
 };
 const a=top(base,near,k),b=top(base,far,k),ap=top(perturbed,near,k),bp=top(perturbed,far,k);
 require(eq(ds,[0,1])&&eq(ds,top(perturbed,all,k).selected),"dense identity");
 require(retained(base,near)===retained(base,far)&&retained(base,near)===retained(perturbed,near),"equal dense mass");
 require(ds.filter(i=>near.includes(i)).length===1&&ds.filter(i=>far.includes(i)).length===1,"truncation cannot keep k");
 require(eq(a.selected,[0,2])&&eq(b.selected,[0,4])&&eq(ap.selected,[0,3])&&eq(bp.selected,[0,4]),"replacement identity");
 require(Math.abs(a.margin-.01)<1e-12&&b.margin===2,"replacement margins");
 require(top(base,exactK,k).margin===null,"no runner-up is null");
 const tie=top(tied,near,k);require(tie.margin===0&&eq(tie.boundary,[2,3]),"exact boundary tie is explicit");
 const permutation=[4,2,0,5,1,3], permuted=[];
 for(const i of all) permuted[permutation[i]]=base[i];
 const lifted=top(permuted,near.map(i=>permutation[i]),k);
 require(eq(lifted.selected,a.selected.map(i=>permutation[i]))&&lifted.margin===a.margin,"non-tied relabel invariance");
 for(const bad of [()=>top(base,[0],2),()=>top(base,[0,0],2),()=>top(base,[0,8],2),()=>top([4,NaN],[0,1],1)]){
  let failed=false;try{bad()}catch{failed=true};require(failed,"invalid input must refuse");
 }
 return {dense:ds, retained:retained(base,near),near:[a,ap],far:[b,bp],tie, noRunnerUp:top(base,exactK,k)};
}
console.log(JSON.stringify(runReplacementWitness(),null,2));
```
