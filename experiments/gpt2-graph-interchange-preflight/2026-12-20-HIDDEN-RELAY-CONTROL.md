# Hidden-relay and donor-answer controls (Draft/HOLD)

Starting branch head: `5fcb6c3068abe630c72d453bb9ad16a59d28a4d7`. Verified all six original [trace-policy jobs](https://github.com/techrote/GREASON124/actions/runs/49678516095) are successful and re-executed the prior terminal-binding symbolic snippet. The connector returned no current artifact entries for the six jobs; the previous independently rescored results and hashes remain the receipt of record. No workflows were returned for the current branch head. No inference, training, checkpoint change or new CI.

## Routing control

Insert two relays, X and Y. The final rows X→T and Y→Z are now identical between both query conditions; only the two incoming relay wires change. Counterbalance all 16 cyclic placements, both row directions, and two independent edge spellings. Compare each binding under exactly the same layout and score complete semantic pairs, not only the overall point score.

| Predictor | Points /2048 | Strict flips /256 | Correct holds /768 | Complete semantic pairs /16 |
|---|---:|---:|---:|---:|
| Graph oracle | 2048 | 256 | 768 | 16 |
| Read immediate terminal then assume left ancestry | 1792 | 0 | 768 | 12 |
| Follow first row’s source if L/R/X/Y, otherwise left | 1792 | 32 | 768 | 12 |
| Query wrong terminal Z | 1536 | 0 | 768 | 12 |

The 32 fixed-slot hits are eight per decisive semantic pair in layouts where the first row exposes X ancestry. None passes all layouts. Four decisive masks under one fixed topology are not 256 independent examples. The renderer’s wording is parsed back to edge identities for these symbolic predictors; this is not a tokenizer comparison or a robustness estimate. Independent V8 executions reproduced all counts.

```js
const assert=(x,m)=>{if(!x) throw Error(m)};
const middle=[['A','AB'],['B','AB'],['C','CD'],['D','CD'],['A','AC'],['C','AC'],['B','BD'],['D','BD'],['AB','L'],['CD','L'],['AC','R'],['BD','R']];
const gate={AB:'all',AC:'all',BD:'all',CD:'all',L:'any',R:'any',T:'wire',Z:'wire',X:'wire',Y:'wire'};
const totals=Object.fromEntries(['oracle','terminalOnly','firstRow','wrongQuery'].map(n=>[n,{points:0,flips:0,holds:0,semantic:0}]));
const raw=new Set();let decisive=0;
for(let mask=0;mask<16;mask++){
 const inputs=Object.fromEntries([... 'ABCD'].map((a,i)=>[a,Boolean(mask&(1<<i))]));
 const {A,B,C,D}=inputs,left=(A&&B)||(C&&D),right=(A&&C)||(B&&D);
 const labels=[left,right],flips=left!==right;
 decisive+=Number(flips);const good=Object.fromEntries(Object.keys(totals).map(n=>[n,true]));
 for(const reverse of [false,true]) for(const spelling of [' -> ',' feeds ']) for(let shift=0;shift<16;shift++){
  const rows=[0,1].map(b=>{
   const a=middle.concat([[b?'R':'L','X'],[b?'L':'R','Y'],['X','T'],['Y','Z']]);
   if(reverse)a.reverse();
   return a.slice(shift).concat(a.slice(0,shift));
  });
  assert(rows[0].filter((r,i)=>String(r)!==String(rows[1][i])).length===2,'two-row intervention');
  const bag=r=>r.flat().sort().join(',');
  assert(bag(rows[0])===bag(rows[1]),'matched names');
  const pairs=[];
  for(let b=0;b<2;b++){
   const rs=rows[b],par=n=>rs.filter(e=>e[1]===n).map(e=>e[0]);
   const evalNode=n=>{if(Object.hasOwn(inputs,n))return inputs[n];const p=par(n);
    assert(p.length===(gate[n]==='wire'?1:2),'arity');return gate[n]==='all'?p.every(evalNode):p.some(evalNode);};
   assert(par('T')[0]==='X'&&evalNode('T')===labels[b],'fixed terminal and oracle');
   raw.add(JSON.stringify(inputs)+'; '+rs.map(e=>e.join(spelling)).join('; ')+'; is T true?');
   const first=rs[0][0];
   pairs.push({oracle:evalNode('T'),terminalOnly:left,firstRow:['L','R','X','Y'].includes(first)?evalNode(first):left,wrongQuery:evalNode('Z')});
  }
  for(const n of Object.keys(totals)){const c=Number(pairs[0][n]===left)+Number(pairs[1][n]===right);
   totals[n].points+=c;totals[n][flips?'flips':'holds']+=Number(c===2);good[n]&&=c===2;}
 }
 for(const n of Object.keys(totals)) totals[n].semantic+=Number(good[n]);
}
assert(raw.size===2048&&decisive===4,'coverage');
assert(totals.oracle.points===2048&&totals.terminalOnly.flips===0&&totals.firstRow.semantic===12,'controls');
console.log(JSON.stringify({raw:raw.size,decisive,totals},null,2));
```

## Counterfactual target sanity check

A donor's final answer need not be the correct intervention target: transplanting an internal value into an inverting or masking receiver is different from copying the donor's output. Running the tiny logic control below gave oracle 8/8 changes and 4/4 holds; output copy and inverted copy each 4/8 and 2/4; unchanged receiver 0/8 and 4/4. These are deterministic controls, not neural interchange results.

```js
const cases=[];
for(const p of [0,1]) for(const n of [0,1]) for(const route of ['pass','invert','masked']){
  const receiver=(v)=>route==='masked'?n:(route==='invert'?1-v:v);
  cases.push({base:receiver(p),donor:1-p,oracle:receiver(1-p)});
}
for(const [name,answer] of Object.entries({
  oracle:x=>x.oracle, copy:x=>x.donor, unchanged:x=>x.base, invert:x=>1-x.donor
})){
  const flips=cases.filter(x=>x.base!==x.oracle), holds=cases.filter(x=>x.base===x.oracle);
  console.log(name,flips.filter(x=>answer(x)===x.oracle).length,
      holds.filter(x=>answer(x)===x.oracle).length);
}
```

## Next gate

Following [Geiger et al.'s interchange-intervention method](https://proceedings.mlr.press/v162/geiger22a.html) as an analogy only, predeclare the matched relay location, compute the expected output by executing the intervened *receiver* graph, and include matched pass, invert and mask receivers. Freeze separate label-renamed graph templates; verify actual tokenizer slots and neutral/cue balance before a stock behavior-only run. Count both directions of naturally correct source/receiver pairs per topology before swapping representations; empty cells are untestable, not counterevidence. Include same-value shams, shuffled donors excluding the intended donor, and output-copy as a separate control before contemplating matched paired-interchange training. This is no evidence about Sophontic's unpublished method.
