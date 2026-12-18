'use strict';
// Exact held-out dense-route coverage bounds over cutoff ties. No model loading.
function ensure(ok, why) { if (!ok) throw Error(why); }
function bounds(scores, keep, counts, authenticatedMask) {
  const n = scores.length;
  ensure(n > 1 && counts.length === n && Number.isInteger(keep) && keep > 0 && keep < n, 'shape/keep');
  ensure(scores.every(x => Number.isFinite(x) && x >= 0), 'invalid calibration score');
  ensure(counts.every(x => Number.isSafeInteger(x) && x >= 0), 'invalid held-out hit count');
  const sum = xs => xs.reduce((a,b)=>a+b,0);
  const total = sum(counts);
  ensure(Number.isSafeInteger(total) && total > 0, 'absent or unsupported held-out count');
  const ranked = scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a] || a-b);
  const canonical = ranked.slice(0,keep);
  if (authenticatedMask !== undefined) {
    ensure(Array.isArray(authenticatedMask) && authenticatedMask.length===keep &&
      authenticatedMask.every((id,i)=>id===canonical[i]), 'mask does not replay in canonical rank order');
  }
  const cut=scores[canonical.at(-1)], forced=ranked.filter(i=>scores[i]>cut),
    tier=ranked.filter(i=>scores[i]===cut), slots=keep-forced.length;
  const h = tier.map(i=>counts[i]).sort((a,b)=>a-b);
  const guaranteed=sum(forced.map(i=>counts[i]));
  return {total, retained:sum(canonical.map(i=>counts[i])), low:guaranteed+sum(h.slice(0,slots)),
    high:guaranteed+sum(h.slice(h.length-slots)), cut, slots, tier, canonical};
}
function compare(fixed,recal,keep,heldout,fixedMask,recalMask) {
  const f=bounds(fixed,keep,heldout,fixedMask), r=bounds(recal,keep,heldout,recalMask);
  return {fixed:f,recal:r, observedDelta:r.retained-f.retained,
    tieDeltaLow:r.low-f.high,tieDeltaHigh:r.high-f.low, robustPositive:r.low>f.high};
}
function choose(n,k) {
  k=Math.min(k,n-k);
  let r=1n;
  for(let i=1;i<=k;i++)r=r*BigInt(n-k+i)/BigInt(i);
  return r;
}
function selfTest() {
  const a=compare([5,0,0,0],[0,5,0,0],2,[1,10,0,0]);
  ensure(a.observedDelta===0 && a.tieDeltaLow===-1 && a.tieDeltaHigh===10,'canonical tie hides coverage spread');
  const b=compare([5,4,3,2],[5,2,4,3],2,[0,0,7,5]);
  ensure(b.observedDelta===7 && b.tieDeltaLow===7 && b.robustPositive,'strict no-tie positive');
  const c=compare([10,0,0,0],[0,10,0,0],2,[3,12,9,1]);
  ensure(c.observedDelta===0 && !c.robustPositive,'ties must not count as robust gains');
  const d=compare([5,0,0,0],[5,0,0,0],2,[1,0,0,12]);
  ensure(d.tieDeltaLow===-12 && d.tieDeltaHigh===12,'marginal interval is conservative for independent tie choices');
  for(const bad of [[0,0,0,0],[1,-1,2,0],[1,1.5,2,0]]) {
    let refused=false;try {bounds([1,1,0,0],2,bad);} catch (_) {refused=true;}
    ensure(refused,'malformed or unobserved traffic must refuse');
  }
  let refused=false;try{bounds([1,1,0,0],2,[1,2,3,4],[1,0]);}catch(_){refused=true;}
  ensure(refused,'noncanonical mask custody');
  const perBlock=[choose(16,8),choose(17,9)];
  return {syntheticChecks:8, archiveCombinatorics:perBlock.map(String),
    jointCombinatorics:String(perBlock[0]*perBlock[1])};
}
const path=process.argv[2];
if(path==='--self-test')console.log(JSON.stringify(selfTest(),null,2));
else {
  ensure(path,'usage: node heldout-route-tie-bounds.cjs --self-test|matched-block.json');
  const d=JSON.parse(require('fs').readFileSync(path,'utf8'));
  ensure(Array.isArray(d.fixedMask) && Array.isArray(d.recalMask),'supply both authenticated masks');
  console.log(JSON.stringify(compare(d.fixed,d.recal,d.keep,d.heldout,d.fixedMask,d.recalMask),null,2));
}
