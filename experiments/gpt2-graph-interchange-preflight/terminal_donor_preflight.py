"""Validate pinned GPT-2 token geometry and exact symbolic nulls. No model load."""
import hashlib, itertools, json, sys
from pathlib import Path
from tokenizers import Tokenizer

PIN = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
path = Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN, "wrong tokenizer"
tok = Tokenizer.from_file(str(path))
FAMILIES = (
    ("fit", (" Alice", " Brian", " Carol", " David"), "AND", "OR"),
    ("holdout", (" Emma", " Frank", " Grace", " Henry"), "OR", "AND"),
)
ANSWER = {k: tok.encode(" "+name).ids for k, name in [(0,"no"),(1,"yes")]}
assert all(len(v)==1 for v in ANSWER.values()) and ANSWER[0]!=ANSWER[1]
def encode(first, second, names, bits, route, cue, answer, ask):
    a,b,c,d=names
    inputs = "".join(n+"="+str(v)+";" for n,v in zip(names,bits))
    prompt = f"Inputs:{inputs} Gate: ({a} {first}{b}) {second} ({c} {first}{d}); Hint: {cue}; Route: {route}; Mask: {bits[4]}; Independent: {bits[5]}; relay ready. Read {ask}. Answer:"
    enc = tok.encode(prompt)
    start = prompt.index("relay ready.")
    found=[i for i,(s,e) in enumerate(enc.offsets) if s<start+5 and e>start]
    assert len(found)==1 and enc.tokens[found[0]]=="Ġrelay", (found,enc.tokens)
    n=found[0]
    full = tok.encode(prompt+(" yes" if answer else " no")).ids
    assert full==enc.ids+ANSWER[answer], "unstable answer"
    ids=[tok.encode(name).ids for name in names]
    assert all(len(k)==1 and enc.ids.count(k[0])==2 for k in ids)
    return n, tuple(enc.ids), tuple(k[0] for k in ids)

def operator(name,a,b):
    return (a&b) if name=="AND" else (a|b)
def receiver(route, relay, mask):
    return {"pass":relay,"inverse":1-relay,"mask":mask}[route]

slots=set(); lengths=set(); seen=set(); identifier_sets={}; frozen=[]
for family,names,first,second in FAMILIES:
    pools={(route,r,n,d,c):[] for route,r,n,d,c in itertools.product(("pass","inverse","mask"),range(2),range(2),range(2),("yes","no"))}
    for bits in itertools.product(range(2),repeat=6):
        p=operator(second,operator(first,*bits[:2]),operator(first,*bits[2:4]))
        m,d=bits[4:]
        for route,cue in itertools.product(("pass","inverse","mask"),("yes","no")):
            twins=[encode(first,second,names,bits,route,cue,label,q) for label,q in
                [(receiver(route,p,m),"Target"),(p,"relay"),(d,"Independent")]]
            assert all(t[0]==twins[0][0] and t[1][:t[0]+1]==twins[0][1][:t[0]+1] for t in twins)
            for n,ids,name_ids in twins:
                slots.add(n); lengths.add(len(ids)); seen.add(ids)
                identifier_sets[family]=set(name_ids)
            pools[route,p,m,d,cue].append((bits, [t[1] for t in twins]))
    # Independent donor answers, masks and hints must be exactly balanced.
    sizes=sorted({len(v) for v in pools.values()})
    assert sizes==[7,9]
    for key, cases in sorted(pools.items()):
        ranked=sorted(cases,key=lambda item: hashlib.sha256(repr(item[0]).encode()).hexdigest())
        for bits, ids in ranked[:7]:
            frozen.append((family,key,bits,ids))
    print(f"{family}: marginal cell counts {sizes}; seven per cell selected by frozen input hash")
assert not identifier_sets["fit"]&identifier_sets["holdout"]
assert len(slots)==len(lengths)==1
assert len(seen)==2304 and len(frozen)==672
canonical=json.dumps(frozen,separators=(",",":")).encode()
print(f"{len(seen)} unique prompts, splice index {next(iter(slots))} / {next(iter(lengths))} tokens; answer IDs {ANSWER}")
print(f"{len(frozen)} balanced groups (three queries each); canonical SHA-256 {hashlib.sha256(canonical).hexdigest()}")
roles=("pass","inverse","mask")
scores={s:[0,0,0] for s in ("oracle","unchanged","copy_terminal","copy_relay","flip_on_change")}
den=[0,0,0]
for p,m,f,role,relay in itertools.product(range(2),range(2),range(2),roles,range(2)):
    before,target=receiver(role,p,m),receiver(role,relay,m)
    group=2 if relay==p else (1 if role=="mask" else 0)
    den[group]+=1
    for s,pred in (("oracle",target),("unchanged",before),("copy_terminal",f),("copy_relay",relay),("flip_on_change",before^(p!=relay))):
        scores[s][group]+=pred==target
assert den==[16,8,24] and scores["oracle"]==den and scores["flip_on_change"]==[16,0,24]
print("flip / opposite relay mask hold / same relay sham:",den,scores)
