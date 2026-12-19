# Held-out terminal-binding control (Draft/HOLD)

Starting research head: `747794860732866499efbddf93b9d4cde0923bec`. The full-square gate at that head reports an executable symbolic audit and expressly says no model inference ran. No Actions run was returned for this exact head under push, workflow_dispatch, schedule or pull_request. That is not proof no off-branch or local model run exists. No new inference, checkpoint use, training or CI.

The earlier full-square rejects XNOR, but fixed AND on decoded switch values still agrees with it. This new symbolic gate has a different computation: two OR-of-AND proof banks with different pairings. T and Z exchange their source wires while the input vector and all other proof rows remain unchanged. Both query bindings have the same endpoint-name multiset. A disconnected cue flips and the rows reverse independently of binding; each row order uses a different surface template. Reordering and rephrasing are deliberately bundled here, so their effects cannot be separated.

| Symbolic predictor | Correct points /128 | Strict binding flips /16 | Invariant binding holds /48 | Complete semantic pairs /16 |
|---|---:|---:|---:|---:|
| Graph oracle | 128 | 16 | 48 | 16 |
| Fixed left bank | 112 | 0 | 48 | 12 |
| Two or more inputs true | 96 | 0 | 40 | 10 |
| Opposite binding | 96 | 0 | 48 | 12 |
| Always No | 72 | 0 | 28 | 7 |

128 raw prompts = 32 semantic prompts × two cue settings × two render variants. The 16 semantic binding pairs contain four label-changing pairs and twelve label-preserving pairs; the larger flip/hold denominators are nuisance repeats, not independent proofs. “Opposite binding” is a deterministic wrong-wire symbolic control, not a neural shuffled-state experiment. The 87.5% shortcut and perfect holds show why both scored bindings, grouped at the semantic-pair level, are necessary. This finite fixture does not rule out position-sensitive routing or memorization, and it is not a newly qualified model benchmark. Freeze a hidden label-renamed version and check actual tokenizer slot lengths before any stock calibration; count natural eligibility and donor/receiver coverage before testing transfer. If coverage is empty report not testable, not a null neural effect.

Run the exact snippet with Node (executed in V8 without dependencies; table above records the output).

```js
'use strict';
// Symbolic held-out topology control. No checkpoint, tokenizer, training or inference.
function check(ok,msg){if(!ok)throw Error(msg);}
const edges0 = [
  ['A','AB'],['B','AB'],['C','CD'],['D','CD'],['A','AC'],['C','AC'],['B','BD'],['D','BD'],
  ['AB','L'],['CD','L'],['AC','R'],['BD','R']
];
function graph(mask,binding,cue,order) {
  const input=Object.fromEntries([... 'ABCD'].map((name,i)=>[name,(mask>>i)&1]));
  const endpoints=binding?[['R','T'],['L','Z']]:[['L','T'],['R','Z']];
  const active=edges0.concat(endpoints);
  const rows=active.concat(cue?[['V','U']]:[['U','V']]);
  return {input,rows:order?rows.reverse():rows};
}
function oracle({input,rows}) {
  const gates = {AB:'AND',CD:'AND',AC:'AND',BD:'AND',L:'OR',R:'OR',T:'WIRE',Z:'WIRE'};
  function rec(n) {
    if (Object.hasOwn(input,n)) return input[n];
    const parents=rows.filter(e=>e[1]===n).map(e=>e[0]);
    check(parents.length===(gates[n]==='WIRE'?1:2),'bad proof arity: '+n);
    return Number(gates[n]==='AND'?parents.every(rec):parents.some(rec));
  }
  return rec('T');
}
function fixed({input:{A,B,C,D}}) {return Number(Boolean((A&&B)||(C&&D)));}
function shortcut({input}) {return Number(Object.values(input).filter(Boolean).length>=2);}
function wrongBinding({input,rows}) {
  return oracle({input,rows:rows.map(([a,b])=>[a,b==='T'?'Z':b==='Z'?'T':b])});
}
function render(g,order) {
  const inp=Object.entries(g.input).map(e=>e.join(' = ')).join('; ');
  const ed=g.rows.map(([a,b])=>order?a+' feeds '+b:a+' -> '+b).join('; ');
  return order?'Is T true? Inputs: '+inp+'. Wiring: '+ed+'.':'Given '+inp+' and '+ed+', is T true?';
}
const totals={};
for (const [key,predict] of Object.entries({oracle,fixed,shortcut,wrongBinding,alwaysNo:()=>0})) {
  const t=totals[key]={correct:0,strictBindingPairs:0,invariantBindingPairs:0,completeSemanticPairs:0};
  const raw=new Set();
  for(let mask=0;mask<16;mask++){
    const {A,B,C,D}=graph(mask,0,0,0).input;
    const labels=[Number(Boolean((A&&B)||(C&&D))),Number(Boolean((A&&C)||(B&&D)))];
    let complete=true;
    for(const cue of [0,1])for(const order of [0,1]){
      const pair=[0,1].map(b=>graph(mask,b,cue,order));
      const bag=g=>JSON.stringify(g.rows.flat().sort());
      check(bag(pair[0])===bag(pair[1]),'binding leaked endpoint multiplicity');
      check(pair[0].rows.filter((e,i)=>String(e)!==String(pair[1].rows[i])).length===2,'not a matched terminal swap');
      for(let b=0;b<2;b++){
        raw.add(render(pair[b],order));
        check(oracle(pair[b])===labels[b],'graph and independent algebra disagree');
      }
      const matches=pair.map((g,b)=>predict(g)===labels[b]);
      t.correct+=matches.filter(Boolean).length;
      complete&&=matches.every(Boolean);
      if(matches.every(Boolean))t[labels[0]!==labels[1]?'strictBindingPairs':'invariantBindingPairs']++;
    }
    t.completeSemanticPairs+=Number(complete);
  }
  check(raw.size===128,'duplicate raw prompts');
}
check(totals.oracle.correct===128&&totals.oracle.strictBindingPairs===16&&totals.oracle.invariantBindingPairs===48,'oracle coverage');
check(totals.fixed.correct===112&&totals.fixed.strictBindingPairs===0,'fixed-binding contrast failed');
check(totals.wrongBinding.strictBindingPairs===0&&totals.wrongBinding.invariantBindingPairs===48,'opposite binding contrast failed');
console.log(JSON.stringify({scope:'symbolic only',rawPrompts:128,semanticPrompts:32,semanticBindingPairs:16,decisiveSemanticPairs:4,totals},null,2));
```


### Exact decisive cases and scope

An input mask with fewer than two ones makes both banks false. With at least three ones, either pairing must contain one full pair, so both banks are true. At exactly two ones, only AB and CD make the left bank true alone; only AC and BD make the right bank true alone. AD and BC make neither true. Those four cases (masks 3, 12, 5, 10 with A as the low bit) are the *only* decisive underlying pairs, not four independent topology templates. Each decisive pair contains one Yes and one No; decisive arms are balanced 16/16. The full raw set is not balanced (56 Yes, 72 No). There is no no-anchor or learned baseline in this test; names remain fixed and although rows reverse, query-binding edges remain positionally recognizable. No training or inference.
