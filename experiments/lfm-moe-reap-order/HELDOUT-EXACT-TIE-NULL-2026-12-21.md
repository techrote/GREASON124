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
