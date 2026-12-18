'use strict';
// Executable symbolic branching-mechanism control. No model or training.
const bits=[0,1];
function graph(state,upstream=0){
  const route=state^upstream, l=(route>>1)&1,r=route&1;
  const ul=(upstream>>1)&1,ur=upstream&1;
  return [
    ['S','LS'],['S','RS'],['D','LD'],['D','RD'],
    ['LS',ul?'L1':'L0'],['LD',ul?'L0':'L1'],['RS',ur?'R1':'R0'],['RD',ur?'R0':'R1'],
    ['L0',l?'P':'U'],['L1',l?'U':'P'],['R0',r?'Q':'V'],['R1',r?'V':'Q'],
    ['P','T'],['Q','T'],['U','Z'],['V','Z']
  ];
}
function oracle(edges,seed='S',target='T'){
  // Kahn ordering and evaluate all incoming predecessors at each gate.
  const nodes=new Set(edges.flat());
  const incoming=new Map([...nodes].map(n=>[n,edges.filter(([,v])=>v===n).map(([u])=>u)]));
  const memo=new Map();
  for(let i=0;i<nodes.size;i++){
    for(const [v,is] of incoming){
      if(memo.has(v)||!is.every(x=>memo.has(x)))continue;
      memo.set(v,is.length===0?+(v===seed):is.length===1?memo.get(is[0]):+is.every(x=>memo.get(x)===1));
    }
  }
  if(memo.size!==nodes.size)throw Error('Cycle or incomplete graph');
  return +memo.get(target);
}
function assert(c,m){if(!c)throw Error(m);}
function fullSquareEarly() {
  const models = {
    oracle: x => oracle(x.rows),
    xnor: x => +(Boolean(x.state & 2) === Boolean(x.state & 1)),
    left: x => x.state >> 1,
    right: x => x.state & 1,
    or: x => +(x.state !== 0),
    downstream: x => +x.rows.some(e => e.join() === "L0,P") * +x.rows.some(e => e.join() === "R0,Q"),
    alwaysNo: _ => 0
  };
  const totals = Object.fromEntries(Object.keys(models).map(k => [k, {flips:0,holds:0,full:0}]));
  const graphFamilies = new Set(), rawPrompts = new Set();
  let families = 0;
  for (const route of [0,1,2,3]) for (const leftOrder of bits) for (const rightOrder of bits)
  for (const earlyLeftOrder of bits) for (const earlyRightOrder of bits) {
    const square = [0,1,2,3].map(state => bits.map(cue => {
      const rows = graph(state,state^route);
      for (const [flag,i] of [[earlyLeftOrder,4],[earlyRightOrder,6],[leftOrder,8],[rightOrder,10]])
        if (flag) [rows[i],rows[i+1]] = [rows[i+1],rows[i]];
      return {state,cue,rows};
    }));
    families++;
    graphFamilies.add(JSON.stringify(square.map(([x]) => x.rows.map(e => e.join("|")).sort())));
    const down = JSON.stringify(square[0][0].rows.slice(8));
    for (const x of square.flat()) {
      rawPrompts.add(JSON.stringify([x.cue,x.rows]));
      assert(JSON.stringify(x.rows.slice(8))===down,"downstream changed");
      assert(oracle(x.rows)===+(x.state===3),"incorrect AND oracle");
    }
    for (const [a,b] of [[0,1],[0,2],[1,3],[2,3]]) {
      assert(square[a][0].rows.filter((e,i)=>String(e)!==String(square[b][0].rows[i])).length===2,
        "comparison is not one early switch");
    }
    for (const [k,fn] of Object.entries(models)) {
      const r=totals[k];
      for (const cue of bits) {
        for (const [a,b] of [[1,3],[2,3]]) r.flips += +(fn(square[a][cue])===0 && fn(square[b][cue])===1);
        for (const [a,b] of [[0,1],[0,2]]) r.holds += +(fn(square[a][cue])===0 && fn(square[b][cue])===0);
      }
      r.full += +square.flat().every(x=>fn(x)===+(x.state===3));
    }
  }
  assert(families===64 && graphFamilies.size===4 && rawPrompts.size===512,"unexpected coverage");
  assert(totals.oracle.flips===256 && totals.oracle.holds===256 && totals.oracle.full===64,"oracle failed");
  assert(totals.xnor.flips===256 && totals.xnor.holds===0 && totals.xnor.full===0,"XNOR did not collide then fail");
  return {scope:"no model; orbit counts, not independent samples",families,semanticFamilies:graphFamilies.size,rawPrompts:rawPrompts.size,totals};
}
console.log(JSON.stringify(fullSquareEarly(),null,2));
