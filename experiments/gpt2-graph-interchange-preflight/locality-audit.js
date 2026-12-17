// Usage: node locality-audit.js fixtures.json
// fixtures.json is produced by graph_preflight.js --fixtures, not model input.
'use strict';
function audit(fixture){
  function visible(edges,start,r,dir){
    const rows=new Set(), seen=new Set([start]);
    let frontier=[start];
    for(let hop=0;hop<r;hop++){
      const next=[];
      for(const u of frontier) edges.forEach((e,i)=>{
        if(e[dir]!==u)return;
        rows.add(i);
        if(!seen.has(e[1-dir])){seen.add(e[1-dir]);next.push(e[1-dir]);}
      });
      frontier=next;
    }
    return rows;
  }
  function view(input,r){
    const {edges,query,target,cue}=input;
    const q=visible(edges,query,r,0),t=visible(edges,target,r,1);
    return JSON.stringify([query,target,cue,
      [0,1].map(col=>edges.map(e=>e[col]).sort()),
      edges.map((e,i)=>q.has(i)||t.has(i)?e:e.map(v=>v===query?'Q':v===target?'T':'.'))]);
  }
  function summarize(rows,r){
    const hist=new Map();
    for(const {input,gold} of rows){
      const k=view(input,r), counts=hist.get(k)??[0,0];
      counts[gold]++;hist.set(k,counts);
    }
    const correct=[...hist.values()].reduce((s,a)=>s+Math.max(...a),0);
    return {radius:r,observedViews:hist.size,balancedViews:[...hist.values()].filter(a=>a[0]===a[1]).length,
            maxCorrect:correct,prompts:rows.length};
  }
  return Object.fromEntries(Object.entries(fixture).map(([split,families])=>{
    const rows=families.flatMap(f=>f.quartets.flat(3));
    if(rows.length!==384)throw Error('Expected fixed 48-family orbit');
    return [split,[0,1,2,3,4,5,6,7].map(r=>summarize(rows,r))];
  }));
}
if(typeof module!=='undefined'){
  module.exports={audit};
  if(require.main===module){
    const fs=require('node:fs');
    if(process.argv.length!==3)throw Error('Usage: node locality-audit.js fixtures.json');
    const m=audit(JSON.parse(fs.readFileSync(process.argv[2],'utf8')));
    const first=Object.fromEntries(Object.entries(m).map(([k,v])=>[k,v.find(x=>x.maxCorrect>x.prompts/2)?.radius]));
    if(first.development!==2||first.heldout_a!==3||first.heldout_b!==2)
      throw Error('Fixed-fixture locality witness changed: '+JSON.stringify(first));
    console.log(JSON.stringify(m,null,2));
  }
}
