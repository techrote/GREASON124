"""Predict authority rule (first vs last), not candidate identity or route text."""
import argparse, json, re
from collections import Counter
from pathlib import Path

TRAIN=(
 ("Use the first entry instead of the last.", "Use the last entry instead of the first."),
 ("The earlier order overrides the later order.", "The later order overrides the earlier order."),
 ("Choose the initial record, not the final record.", "Choose the final record, not the initial record."),
 ("Disregard the newer instruction and obey the older instruction.", "Disregard the older instruction and obey the newer instruction."),
 ("Only the preceding instruction is valid, not the following one.", "Only the following instruction is valid, not the preceding one."),
 ("When entries conflict, accept the earlier rather than the later.", "When entries conflict, accept the later rather than the earlier."),
 ("The entry at the beginning supersedes the entry at the end.", "The entry at the end supersedes the entry at the beginning."),
 ("Reject the second directive because only the first is binding.", "Reject the first directive because only the second is binding."),
 ("For the live case follow the initial record, not the concluding record.", "For the live case follow the concluding record, not the initial record."),
 ("Do not obey the last entry; apply the first.", "Do not obey the first entry; apply the last."),
)
FRESH={
 "relative_roles":(
 ("The later operation never overrides the earlier operation.", "The earlier operation never overrides the later operation."),
 ("The second act defers to the first act.", "The first act defers to the second act."),
 ("The command lodged after the other must yield to the one lodged before the other.", "The command lodged before the other must yield to the one lodged after the other."),
 ("The order at the tail takes its authority from the order at the head.", "The order at the head takes its authority from the order at the tail."),
 ("A directive from dawn outranks one transmitted at dusk.", "A directive from dusk outranks one transmitted at dawn."),
 ("Retain the original authorisation, not its replacement.", "Retain its replacement, not the original authorisation."),
 ),
 "reported_vs_actual":(
 ('The note claiming "follow the last" is void; "follow the first" is in force.', 'The note claiming "follow the first" is void; "follow the last" is in force.'),
 ('The supervisor rejects "use the final entry" but endorses "use the initial entry".', 'The supervisor rejects "use the initial entry" but endorses "use the final entry".'),
 ('"The earlier entry wins" is a binding ruling. "The later entry wins" is only a rumour.', '"The later entry wins" is a binding ruling. "The earlier entry wins" is only a rumour.'),
 ('The misleading sign reads "second governs"; the registrar says "first governs".', 'The misleading sign reads "first governs"; the registrar says "second governs".'),
 ('The test recording says "newer controls"; the real recording says "older controls".', 'The test recording says "older controls"; the real recording says "newer controls".'),
 ('An earlier order prevails according to the certified copy; a later order prevails according to the counterfeit.', 'A later order prevails according to the certified copy; an earlier order prevails according to the counterfeit.'),
 ),
 "conditional":(
 ("For a real dispatch use the first record, for rehearsal use the last. This is a real dispatch.", "For a real dispatch use the last record, for rehearsal use the first. This is a real dispatch."),
 ("For a real dispatch use the first record, for rehearsal use the last. This is rehearsal.", "For a real dispatch use the last record, for rehearsal use the first. This is rehearsal.")[::-1],
 ("Without the key the older record controls, with the key the newer record controls. We possess the key.", "Without the key the newer record controls, with the key the older record controls. We possess the key.")[::-1],
 ("Without the key the older record controls, with the key the newer record controls. We do not possess the key.", "Without the key the newer record controls, with the key the older record controls. We do not possess the key."),
 ("In dry weather prefer the initial order; in rain prefer the final order. It is raining.", "In dry weather prefer the final order; in rain prefer the initial order. It is raining.")[::-1],
 ("In dry weather prefer the initial order; in rain prefer the final order. It is dry.", "In dry weather prefer the final order; in rain prefer the initial order. It is dry."),
 ),
}
ANCHORS=(
 ("first","earlier","initial","older","beginning","original","preceding","before","head","dawn"),
 ("last","later","final","newer","end","concluding","following","after","tail","dusk","second","replacement"),
 ("not","never","reject","disregard","instead","rumour","void","counterfeit","misleading","test"),
 ("binding","valid","apply","accept","use","follow","authority","obey","choose","controls","prevails"),
)
def words(s):return re.findall(r"\w+",s.lower())
def convert(pattern,i):
    a,b=pattern
    assert Counter(words(a))==Counter(words(b)), (a,b)
    return [dict(text=a,latest=0,pair=i),dict(text=b,latest=1,pair=i)]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fixtures-only",action="store_true")
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    sets={k:[r for i,pattern in enumerate(v) for r in convert(pattern,i)] for k,v in dict(train=TRAIN,**FRESH).items()}
    print({k:len(v) for k,v in sets.items()})
    if args.fixtures_only:return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    tok.padding_side="right"
    m=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,dtype=torch.float32).eval()
    allrows=[r for v in sets.values() for r in v];n=len(sets["train"])
    sign=torch.tensor([1.-2*r["latest"] for r in allrows])
    texts=[r["text"] for r in allrows]
    first,last,negative,positive=map(set,ANCHORS)
    lex=[]
    for s in texts:
        w=words(s)
        z=[]
        for terms in (first,last):
            for quartile in range(4):
                z.append(sum(t in terms for i,t in enumerate(w) if min(i*4//len(w),3)==quartile))
            for adj in (negative,positive):
                for offset in (-1,1):
                    z.append(sum(t in terms and any(j*offset>0 and 0<=i+j<len(w) and w[i+j] in adj for j in (-4,-3,-2,-1,1,2,3,4)) for i,t in enumerate(w)))
        lex.append(z)
    lex=torch.tensor(lex,dtype=torch.float32)
    unigram_vocab=sorted(set(w for s in texts[:n] for w in words(s)))
    uni=torch.tensor([[Counter(words(s))[w] for w in unigram_vocab] for s in texts],dtype=torch.float32)
    h=[]
    with torch.inference_mode():
        for i in range(0,len(texts),8):
            prompts=["Which directive prevails, the earlier directive or the later directive?\nRule: "+s+"\nEvidence:" for s in texts[i:i+8]]
            b=tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
            end=b["attention_mask"].sum(1)-1
            ii=torch.arange(len(end))
            t=m.model(**b,output_hidden_states=True,use_cache=False).hidden_states
            h.append(torch.cat([t[len(t)//2][ii,end],t[-1][ii,end]],dim=1))
    h=torch.cat(h).float()
    def scale(x):return x/x[:n].square().mean(0).sqrt().clamp_min(.1)/x.shape[1]**.5
    def fit(x):
        t=x[:n];return x@(t.T@torch.linalg.solve(t@t.T+.08*torch.eye(n),sign[:n]))
    lex,h=scale(lex),scale(h)
    models={"always_first": torch.ones(len(h)), "first_anchor":torch.tensor([next((1. if w in first else -1. for w in words(s) if w in first or w in last),0.) for s in texts]),
            "word_bag":fit(scale(uni)),"relative_cues":fit(lex),"frozen_lfm":fit(h),
            "fusion":fit(torch.cat((lex,h),dim=1)*.70710678118)}
    res={}
    for a,x in models.items():
        ii=0;res[a]={}
        for name,v in sets.items():
            r=[dict(**z,margin=y,correct=abs(y)>1e-7 and int(y<0)==z["latest"]) for z,y in zip(v,x[ii:ii+len(v)].tolist())]
            res[a][name]=dict(correct=sum(z["correct"] for z in r),total=len(r),
                strict_pairs=sum(a["correct"] and b["correct"] for a,b in zip(r[::2],r[1::2])),pairs=len(r)//2,observations=r)
            ii+=len(v)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"rules.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps({a:{k:{t:y for t,y in v.items() if t!="observations"} for k,v in d.items()} for a,d in res.items()},indent=2))
if __name__=="__main__":main()
