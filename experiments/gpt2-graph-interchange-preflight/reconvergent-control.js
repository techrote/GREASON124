'use strict';
// Executable symbolic branching-mechanism control. No model or training.
const pairs=[[0,3],[1,3],[2,3]];
const bits=[0,1];
const roles=['S','D','L0','L1','R0','R1','LS','LD','RS','RD','P','Q','U','V','T','Z'];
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
function hashstr(s){let x=2166136261;for(const c of s)x=Math.imul(x^c.charCodeAt(0),16777619);return x>>>0;}
function order(f,n){return Array.from({length:n},(_,i)=>i).sort((a,b)=>hashstr(f+'/'+a)-hashstr(f+'/'+b)||a-b);}
function assert(c,m){if(!c)throw Error(m);}
function view(rows,q,t,cue,col){
  const sorted=[0,1].map(k=>rows.map(r=>r[k]).sort());
  if(col===-1)return JSON.stringify([q,t,cue,sorted]);
  return JSON.stringify([q,t,cue,sorted,rows.map(row=>[row[col],...row.map(n=>n===q?'S':n===t?'T':'.')])]);
}
const result={};
for(const split of ['dev','heldout']){
  const hist=new Map([-1,0,1].map(c=>[c,new Map()]));
  const m={quartets:0,shortcuts:{},intervention:{}};
  const count=(obj,k,v)=>{const r=obj[k]??=[0,0];r[0]+=+v;r[1]++;};
  for(let f=0;f<12;f++){
    const id=split+':'+f, p=order(id+'labels',roles.length);
    const names=Object.fromEntries(roles.map((r,j)=>[r,id+'_'+p[j]]));
    const q=names.S,t=names.T;
    const permutation=order(id+'rows',16);
    for(const upstream of [0,1,2,3])for(const [zero,one] of pairs)for(const a of bits)for(const b of bits){
      const quartet=[zero,one].flatMap(state=>bits.map(cue=>{
        const rows=graph(state,upstream).map(e=>e.map(x=>names[x]));
        if(a)[rows[8],rows[9]]=[rows[9],rows[8]];
        if(b)[rows[10],rows[11]]=[rows[11],rows[10]];
        const observed=permutation.map(i=>rows[i]);
        assert(observed.filter(([x])=>x===q).length===2,'missing fork');
        assert(observed.filter(([,y])=>y===t).length===2,'missing merge');
        const y=oracle(observed,q,t);
        assert(y===+(state===3),'label disagrees with live oracle');
        for(const [col,table] of hist){
          const k=view(observed,q,t,cue,col), r=table.get(k)??[0,0];
          r[y]++;table.set(k,r);
        }
        for(let donor=0;donor<4;donor++){
          const expected=oracle(graph(donor));
          // Counterfactual cut states at P,Q. Downstream graph stays fixed.
          const left=+!!(donor&2),right=donor&1;
          const label=y===expected?'hold':'flip';
          for(const [key,answer] of Object.entries({
            full:left&right, leftOnly:(left<<1|(state&1))===3?1:0,
            rightOnly:((state&2)|right)===3?1:0,
            swappedPorts:right&left, donorZLabel:oracle(graph(donor),'S','Z'), unpatched:y
          }))count(m.intervention,key+':'+label,answer===expected);
        }
        return state;
      }));
      m.quartets++;
      for(const [key,fn] of Object.entries({left:s=>+(s>=2),right:s=>s&1,or:s=>+(s!==0),and:s=>+(s===3),downstreamOnly:s=>+((s^upstream)===3)}))
        count(m.shortcuts,key,quartet.map(fn).join() === '0,0,1,1');
    }
  }
  for(const h of hist.values())assert([...h.values()].every(([a,b])=>a===b),'marginal leak');
  assert(m.shortcuts.and.join()==='576,576','oracle quartets');
  assert(m.shortcuts.downstreamOnly.join()==='144,576','late-switch edge shortcut');
  assert(['flip','hold'].every(k=>m.intervention['swappedPorts:'+k][0]===m.intervention['full:'+k][0]),'symmetric sham');
  assert(m.intervention['full:flip'][0]===m.intervention['full:flip'][1]&&m.intervention['full:hold'][0]===m.intervention['full:hold'][1],'cut replay');
  result[split]=m;
}

function earlyControl(){
  const counts={oracleFlips:0,downstreamFlips:0,leftFlips:0,rightFlips:0,orFlips:0,quartets:0};
  for(let route=0;route<4;route++)for(const leftMirror of bits)for(const rightMirror of bits)
  for(const earlyLeft of bits)for(const earlyRight of bits)
  for(const negative of [1,2]){
    const four=[negative,3].flatMap(state=>bits.map(cue=>{
      const actual=state^route, rows=graph(state,actual);
      for(const [flag,i] of [[earlyLeft,4],[earlyRight,6],[leftMirror,8],[rightMirror,10]])
        if(flag)[rows[i],rows[i+1]]=[rows[i+1],rows[i]];
      return {state,rows,cue,label:oracle(rows)};
    }));
    const d=x=>JSON.stringify(x.rows.slice(8));
    assert(four.every(x=>d(x)===d(four[0])),'downstream must be identical');
    assert(four[0].rows.filter((e,i)=>String(e)!==String(four[2].rows[i])).length===2,'not a single early switch');
    for(const cue of bits){
      const [x,y]=[four[cue],four[cue+2]];
      const succeeds=fn=>fn(x)===0&&fn(y)===1;
      counts.oracleFlips+=+succeeds(z=>z.label);
      counts.downstreamFlips+=+succeeds(z=>+z.rows.some(e=>e.join()==='L0,P')*+z.rows.some(e=>e.join()==='R0,Q'));
      counts.leftFlips+=+succeeds(z=>z.state>>1);
      counts.rightFlips+=+succeeds(z=>z.state&1);
      counts.orFlips+=+succeeds(z=>+(z.state!==0));
    }
    counts.quartets+=+(four.map(x=>x.label).join()==='0,0,1,1');
  }
  assert(counts.oracleFlips===256&&counts.downstreamFlips===0&&counts.leftFlips===128&&counts.rightFlips===128&&counts.orFlips===0&&counts.quartets===128,'early switches');
  return counts;
}
result.fixedDownstream=earlyControl();
console.log(JSON.stringify(result,null,2));
