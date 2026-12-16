// Run: node graph_preflight.js
'use strict';
(() => {
  const check = (p, name) => { if (!p) throw Error(name); };
  const range = n => Array.from({length:n}, (_, i) => i);
  const bits = [0, 1];
  const swap = (a, i, j) => { [a[i], a[j]] = [a[j], a[i]]; };
  const toggled = (a, i, j) => { const b = a.slice(); swap(b,i,j); return b; };
  const rng = seed => {
    let x = seed >>> 0;
    return n => { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; return (x>>>0)%n; };
  };
  const permute = (a, draw) => {
    const b = a.slice();
    for (let i = b.length-1; i > 0; --i) swap(b, i, draw(i+1));
    return b;
  };
  function reachable(edges, starts) {
    const seen = new Set(starts);
    const pending = [...starts];
    while (pending.length) {
      const u = pending.pop();
      for (const [x,v] of edges)
        if (x === u && !seen.has(v)) { seen.add(v); pending.push(v); }
    }
    return seen;
  }
  // Two directed chains; switch successor assignments at the internal cut.
  // Include a disconnected directed cycle as a topology nuisance.
  function family(spec, caseID, draw) {
    const {split, pre, post, cycle} = spec;
    const n = pre + post + 2;
    const names = permute(range(2*n+cycle).map(i => split+'_'+caseID+'_'+i), draw);
    const [A,B,C] = [names.slice(0,n),names.slice(n,2*n),names.slice(2*n)];
    const link = a => a.slice(1).map((v,i) => [a[i],v]);
    const cuts = [A[pre], B[pre]], q = A[0], mirror = B[0], t = A.at(-1);
    const before = [...link(A.slice(0,pre+1)),...link(B.slice(0,pre+1))];
    const after = [...link(A.slice(pre+1)),...link(B.slice(pre+1)),
      ...C.map((v,i) => [v,C[(i+1)%cycle]])];
    const stable = [...before,...after];
    const m = stable.length;
    const order = permute(range(m+2),draw);
    const orbit = [order,toggled(order,order.indexOf(m),order.indexOf(m+1))];
    const connected = [[cuts[0],A[pre+1]],[cuts[1],B[pre+1]]];
    const disconnected = [[cuts[0],B[pre+1]],[cuts[1],A[pre+1]]];
    const multiset = edges => edges.flat().sort().join(' ');
    const groups = orbit.map(rowOrder => [connected,disconnected].map((bridge,k) =>
      bits.map(cue => ({edges:rowOrder.map(i => [...stable,...bridge][i]), bridge,
        q,t,cue,y:1-k}))));
    for (const quartet of groups) {
      const x = quartet[0][0], y = quartet[1][0];
      check(multiset(x.edges) === multiset(y.edges),'lexical multiset');
      for (const col of bits) check(
        JSON.stringify(x.edges.map(r=>r[col]).sort()) ===
        JSON.stringify(y.edges.map(r=>r[col]).sort()),'endpoint-role multiset');
      check(x.edges.filter((e,i) => e.join() !== y.edges[i].join()).length === 2,
        'exact two-row switch');
    }
    return {groups,before,after,cuts,mirror,names};
  }
  const graph = x => +reachable(x.edges,[x.q]).has(x.t);
  const bag = x => [x.q,x.t,x.cue,...x.edges.flat().sort()];
  // Saturated lookup bound over each view, not just a fitted classifier.
  // Full order of one endpoint role; positional query/target masks for BOTH
  // roles; multiset of tokens separately for BOTH roles; full cue.
  const orderView = col => x => [x.q,x.t,x.cue,
    ...x.edges.map(row => [row[col],...row.map(v=>v===x.q?'Q':v===x.t?'T':'.')]),
    ...bits.map(j=>x.edges.map(r=>r[j]).sort())];
  const exactLookup = (examples, view) => {
    const hist = new Map(), key = x => JSON.stringify(view(x));
    for (const x of examples) {
      const k = key(x);
      if (!hist.has(k)) hist.set(k,[0,0]);
      hist.get(k)[x.y]++;
    }
    for (const [n,p] of hist.values()) check(n===p,'negative projection leaked');
    return x => { const [n,p] = hist.get(key(x)); return +(p>n); };
  };
  const record = (o,key,ok) => {
    const a = o[key] ??= [0,0]; a[0] += +ok; a[1]++;
  };
  const specs = [
    {split:'development',pre:1,post:1,cycle:3},
    {split:'heldout_a',pre:2,post:2,cycle:4},
    {split:'heldout_b',pre:3,post:1,cycle:5},
  ];
  const draw = rng(0x2199fcA7), shuffle = rng(0x4aedf102);
  const results = {}, manifests = {};
  const fixtureMode = typeof process !== 'undefined' && process.argv.includes('--fixtures');
  for (const spec of specs) {
    const cases = range(48).map(i=>family(spec,i,draw));
    const examples = cases.flatMap(f=>f.groups.flat(2));
    check(new Set(cases.flatMap(f=>f.names)).size === cases.reduce((n,f)=>n+f.names.length,0),
      'unique case vocabularies');
    if (fixtureMode) manifests[spec.split] = cases.map(f=>({
      mirror_query:f.mirror, ordered_cut_ports:f.cuts,
      quartets:f.groups.map(g=>g.map(row=>row.map(({edges,q,t,cue,y})=>({
        input:{edges,query:q,target:t,cue}, gold:y,
      })))),
    }));
    const models = {graph, cue:x=>x.cue, bag:exactLookup(examples,bag),
      source_order:exactLookup(examples,orderView(0)),
      target_order:exactLookup(examples,orderView(1))};
    const metrics = {}, interventions = {};
    for (const f of cases) for (const group of f.groups) {
      for (const [name,model] of Object.entries(models)) {
        const m = metrics[name] ??= {}, pred = group.map(row=>row.map(model));
        for (const c of bits)
          record(m,'strict_flip',pred[0][c]===1 && pred[1][c]===0);
        for (const k of bits) {
          for (const c of bits) record(m,'accuracy',pred[k][c]===group[k][c].y);
          record(m,'nuisance_hold',pred[k][0]===pred[k][1]);
          record(m,'correct_nuisance_hold',pred[k][0]===1-k && pred[k][1]===1-k);
        }
        record(m,'full_quartet',pred.flat().join()==='1,1,0,0');
      }
      for (const base of group.flat()) {
        const donors = bits.flatMap(q=>bits.map(cue=>({q:q?f.mirror:base.q,cue})));
        const bitsAtCut = q => f.cuts.map(v=>+reachable(f.before,[q]).has(v));
        const propagate = state => +reachable([...base.bridge,...f.after],
          f.cuts.filter((v,i)=>state[i])).has(base.t);
        const randomDonors = permute(donors,shuffle);
        donors.forEach((donor,i) => {
          const expected = graph({...base,q:donor.q});
          const label = expected===base.y?'hold':'flip';
          const state = bitsAtCut(donor.q);
          const positive = propagate(state);
          check(positive===expected,'interchange vs independent full-graph oracle');
          for (const [name,value] of Object.entries({
            aligned:positive, wrong_ports:propagate(state.slice().reverse()),
            shuffled:propagate(bitsAtCut(randomDonors[i].q)), no_patch:graph(base),
          })) {
            const m = interventions[name] ??= {};
            record(m,label,value===expected);
            record(m,'total',value===expected);
          }
        });
      }
    }
    check(metrics.graph.full_quartet.join()==='96,96','graph quartet ceiling');
    for (const name of ['bag','cue','source_order','target_order']) {
      check(metrics[name].accuracy.join()==='192,384','negative point balance');
      check(metrics[name].full_quartet.join()==='0,96','negative quartet ceiling');
      check(metrics[name].strict_flip.join()==='0,192','negative flip');
    }
    check(interventions.aligned.flip.join()==='768,768','positive flip ceiling');
    check(interventions.aligned.hold.join()==='768,768','positive hold ceiling');
    check(interventions.wrong_ports.total.join()==='0,1536','port negative');
    check(interventions.no_patch.total.join()==='768,1536','no-patch balance');
    results[spec.split] = {topology:spec, metrics, interventions};
  }
  console.log(JSON.stringify(fixtureMode ? manifests : results,null,2));
})();
