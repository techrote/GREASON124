/*
Replay wake, 2026-12-16. Parent: 157e315ecf878681e8dc1cccb187d43545d31eee.
Run 49687447923 live artifact registry is empty: no 25% matched result.
Separate 50% control 49595292471 retained artifact 16907087320 (27909
bytes, ZIP digest e24d80176c227de259a9f9fab1d40515c9f9ff49da040095381a010ffce60382):
the replay audit documents masks and routing/update counts, not trained tensors
or a reloadable optimizer. Its calibration ID digest is not an evaluation
token-stream digest. An upstream mask substitution is not a tuning effect
without a within-process, ordered-token, no-update control.

Next real campaign: persist a trusted manifest before scoring, materialize
ordered eval token-ID bytes including document boundaries, hash exact trained
tensors, save fixed/recalibrated mask manifests and scoring/model configuration,
then emit each arm separately with token count and summed NLL. Do not score an
unmatched arm; keep route/app/no-prune/null rows separate. Below verifies identity
strings supplied by the receipt collector; it does not independently hash files.
Runnable: node experiments/lfm-moe-reap-order/partial-receipt-dec16.cjs
11 synthetic fixtures passed. No new model load, Actions dispatch or efficacy claim.
*/
// Partial REAP receipts. Trusted manifest required; no masks/effect inferred from missing rows.
function score(manifest, left, right) {
  if (!manifest || !left || !right) return {status:"missing",reason:"receipt"};
  const identity=["model","trainedState","tokens","scorer"];
  if (identity.some(k=>![manifest[k],left[k],right[k]].every(v=>typeof v==="string"&&v.length))) return {status:"missing",reason:"identity"};
  if (identity.some(k=>left[k]!==manifest[k]||right[k]!==manifest[k])) return {status:"mismatch",reason:"identity"};
  if (!left.mask || !right.mask || !manifest.fixed || !manifest.recalibrated) return {status:"missing",reason:"mask"};
  if (left.mask!==manifest.fixed||right.mask!==manifest.recalibrated||left.mask===right.mask) return {status:"mismatch",reason:"mask"};
  if (![manifest.count,left.count,right.count].every(v=>Number.isSafeInteger(v)&&v>0)||![left.nll,right.nll].every(v=>Number.isFinite(v)&&v>=0)) return {status:"missing",reason:"score"};
  if (manifest.count!==left.count||left.count!==right.count) return {status:"mismatch",reason:"count"};
  const delta=(right.nll-left.nll)/manifest.count;
  return {status:"complete",tokens:manifest.count,deltaMeanNll:delta,pplRatio:Math.exp(delta)};
}
const m={model:"fixture-model",trainedState:"fixture-state",tokens:"ordered-1-2-3",scorer:"fixture-v1",fixed:"fix",recalibrated:"recal",count:3};
const f={...m,mask:"fix",nll:6},r={...m,mask:"recal",nll:3};
const tests=[
["complete",r,"complete"],["absent",null,"missing"],["missing model", {...r,model:null},"missing"],
["same count, reordered tokens",{...r,tokens:"ordered-3-2-1"},"mismatch"],["wrong state",{...r,trainedState:"other"},"mismatch"],
["same mask",{...r,mask:"fix"},"mismatch"],["partial score",{...r,nll:null},"missing"],
["wrong count",{...r,count:2},"mismatch"],["wrong scorer",{...r,scorer:"other"},"mismatch"],
["tie",{...r,nll:6},"complete"],["harm",{...r,nll:9},"complete"]];
for(const [k,b,w] of tests){const x=score(m,f,b);if(x.status!==w) throw Error(k+": "+x.status);if(w!=="complete"&&("deltaMeanNll" in x)) throw Error(k+" false delta");}
if(score(m,f,r).deltaMeanNll!==-1||score(m,f,{...r,nll:6}).deltaMeanNll!==0||score(m,f,{...r,nll:9}).deltaMeanNll!==1) throw Error("incorrect signed delta");
console.log(tests.length+" fixture checks plus signed improvement/tie/harm: PASS");
