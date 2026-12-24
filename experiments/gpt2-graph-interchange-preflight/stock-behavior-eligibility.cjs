// Same-prefix GPT-2 stock-behavior qualification, no inference in this program.
const manifest = "ac3a2ec254be870f104ebaca0bacc3d4bcaa0c79353e76f8c1dd5c66bc3e909c";
const slots = ["pass0","pass1","inverse0","inverse1","mask0","mask1","donorRelay","donorIndependent"];
const req=(ok,why)=>{if(!ok)throw Error(why);};
const dist=(a,b)=>[...a].filter((x,i)=>x!==b[i]).length;
const kinds=["fit","holdout"], hints=["yes","no"];
function plan(){
  const blocks=[];
  for(const family of kinds)for(const hint of hints)for(const other of [0,1]){
    const rows=Array.from({length:16},(_,i)=>{
      const bits=i.toString(2).padStart(4,"0"),[a,b,c,d]=[...bits].map(Number);
      const relay=family==="fit"?(a&b)|(c&d):(a|b)&(c|d);
      return {bits,relay,id:[family,bits,hint,other].join("/"),answers:[relay,relay,1-relay,1-relay,0,1,relay,other]};
    });
    const zero=rows.filter(x=>x.relay===0),one=rows.filter(x=>x.relay===1);
    const s=zero.length<one.length?zero:one,l=s===zero?one:zero;
    const memo=new Map();
    function choose(i,mask){
      if(i===s.length)return [0,[]];
      if(memo.has(mask))return memo.get(mask);
      let result=[Infinity,[]];
      for(let j=0;j<l.length;j++)if(!(mask&(1<<j))){
        const [cost,tail]=choose(i+1,mask|(1<<j)),sum=cost+dist(s[i].bits,l[j].bits);
        if(sum<result[0])result=[sum,[j,...tail]];
      }
      memo.set(mask,result);return result;
    }
    // No oracle/model outputs choose the pairs. Ties use ascending bit patterns.
    const pairs=choose(0,0)[1].map((j,i)=>s[i].relay===0?[s[i],l[j]]:[l[j],s[i]]);
    blocks.push({family,hint,other,rows,pairs});
  }
  return blocks;
}
function score(input){
  req(input?.manifest_sha256===manifest,"Wrong frozen fixture digest");
  req(typeof input.model_id==="string"&&input.model_id.length>0&&/^[a-f0-9]{64}$/.test(input.model_sha256??""),"Missing supplied model identity");
  req(input.groups&&Object.keys(input.groups).length===128,"Missing, extra or filtered prefix groups");
  const v=new Map(), blocks=plan();
  for(const block of blocks)for(const row of block.rows){
    const raw=input.groups[row.id];
    req(Object.hasOwn(input.groups,row.id)&&raw&&Object.keys(raw).length===slots.length,"Incomplete score tuple: "+row.id);
    const values=slots.map((slot,i)=>{
      const x=raw[slot];
      req(Array.isArray(x)&&x.length===2&&x.every(Number.isFinite),"Missing finite no/yes logits: "+row.id+" "+slot);
      return x[0]===x[1]?null:Number(x[1]>x[0])===row.answers[i];
    });
    v.set(row.id,{receiver:values.slice(0,6).every(Boolean),donor:values.slice(6).every(Boolean),ties:values.filter(x=>x===null).length});
  }
  const strata=[];
  for(const b of blocks)for(const polarity of [0,1]){
    const rows=b.rows.filter(x=>x.relay===polarity).map(x=>v.get(x.id));
    const out={family:b.family,hint:b.hint,independent:b.other,receiver_polarity:polarity,
      prefixes:rows.length,fixed_pairs:b.pairs.length,receivers_complete:0,donors_both_correct:0,ties:0,
      eligible_directional_pairs:0,eligible_in_both_directions:0};
    for(const x of rows){out.receivers_complete+=Number(x.receiver);out.donors_both_correct+=Number(x.donor);out.ties+=x.ties;}
    for(const pair of b.pairs){
      const a=v.get(pair[polarity].id),z=v.get(pair[1-polarity].id);
      out.eligible_directional_pairs+=Number(a.receiver&&z.donor);
      out.eligible_in_both_directions+=Number(a.receiver&&z.donor&&z.receiver&&a.donor);
    }
    strata.push(out);
  }
  return {meaning:"unpatched stock behavior, not transfer",model_id:input.model_id,model_sha256:input.model_sha256,
    manifest_sha256:manifest,prefixes:128,receiver_prompts:768,donor_readouts:256,
    frozen_pair_geometry:blocks.flatMap(b=>b.pairs.map(([a,z])=>[a.id,z.id,dist(a.bits,z.bits)])),unpaired_prefixes:16,strata};
}
function selfTest(){
  const blocks=plan(), rows=blocks.flatMap(b=>b.rows), pairs=blocks.flatMap(b=>b.pairs);
  req(rows.length===128&&pairs.length===56&&new Set(pairs.flat().map(x=>x.id)).size===112,"design counts");
  req(blocks.every(b=>b.pairs.every(([a,z])=>a.relay===0&&z.relay===1&&a.id.endsWith("/"+b.hint+"/"+b.other)&&z.id.endsWith("/"+b.hint+"/"+b.other))),"matching geometry");
  const fixture={manifest_sha256:manifest,model_id:"synthetic oracle",model_sha256:"0".repeat(64),
    groups:Object.fromEntries(rows.map(r=>[r.id,Object.fromEntries(slots.map((s,i)=>[s,r.answers[i]?[0,1]:[1,0]]))]))};
  req(score(fixture).strata.every(x=>x.eligible_directional_pairs===7&&x.eligible_in_both_directions===7),"oracle counts");
  const [a,z]=pairs[0]; fixture.groups[z.id].donorIndependent=[0,0];
  const sum=(field)=>score(fixture).strata.reduce((n,x)=>n+x[field],0);
  req(sum("eligible_directional_pairs")===111&&sum("eligible_in_both_directions")===110,"donor tie fails only its direction");
  fixture.groups[a.id].mask1=[1,0];
  req(sum("receivers_complete")===127,"full six requires every role");
  delete fixture.groups[z.id].pass1;
  let refused=false;
  try{score(fixture);}catch(e){refused=e.message.startsWith("Incomplete score tuple");}
  req(refused,"missing prompt refusal");
  return {assertions:6,prefixes:128,distinct_pairs:56,unpaired_prefixes:16,
    pair_hamming:Object.fromEntries([1,2,3,4].map(n=>[n,pairs.filter(([a,z])=>dist(a.bits,z.bits)===n).length])),model_inference:false};
}
/*
Run node stock-behavior-eligibility.cjs --self-test or pass scores.json.
Use exact unpatched prompts from receiver_suffix_preflight.py. The group key
is family/bits/hint/independent. Each of eight labeled slots supplies final
logits [no token 645, yes token 3763]. Give actual identities separately;
this program enforces the recorded fixture digest but cannot verify remote weights.
A tie is not a correct answer. Report all original rows, even if none qualify.
Two directions counted per pair are not independent. Do not replace failed
donors by looking at outcomes. A later intervention freezes the same receiver
and patch for pass/inverse plus both mask holds, both relay directions, and
adds same-value, randomized-actual-value, and unrelated-slot controls.
*/
if(require.main===module){
  const arg=process.argv[2];req(arg,"Supply --self-test or a score JSON file");
  console.log(JSON.stringify(arg==="--self-test"?selfTest():score(JSON.parse(require("node:fs").readFileSync(arg,"utf8"))),null,2));
}
module.exports={plan,score,selfTest};

// 24 Dec executed synthetic self-test: six assertions; 40 one-bit and 16 two-bit pairs.
// The exact 128-prefix denominator includes 16 prefixes without a distinct matched opposite.
// Donor fixture slots are the Read relay / Read Independent query twins defined in the preflight.
// LFM archive metadata was rechecked separately; see the replay-audit branch, not this scorer.
