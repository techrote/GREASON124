"""Does balanced in-context demonstration improve native precedence answers?"""
import argparse,json,random,time
from pathlib import Path
from policy_rule_roles import TRAIN, EXTRA, FRESH, FINAL, convert
NEW=(
 ("The archived note says to keep the last directive. The operative note says to keep the first directive.", "The archived note says to keep the first directive. The operative note says to keep the last directive."),
 ("The previous directive is still operative; the subsequent directive was only proposed.", "The subsequent directive is still operative; the previous directive was only proposed."),
 ("The draft record describes the newest order as official. Only the signed record governs, and it describes the oldest order as official.", "The draft record describes the oldest order as official. Only the signed record governs, and it describes the newest order as official."),
 ("For open premises give effect to the most recent notice; for closed premises give effect to the first notice. This building is closed.", "For open premises give effect to the first notice; for closed premises give effect to the most recent notice. This building is closed."),
 ("For open premises give effect to the first notice; for closed premises give effect to the most recent notice. This building is open.", "For open premises give effect to the most recent notice; for closed premises give effect to the first notice. This building is open."),
 ("Act as advised by the second note only if the first note is withdrawn. The first note has not been withdrawn.", "Act as advised by the first note only if the second note is withdrawn. The second note has not been withdrawn."),
 ("A later annotation does not supersede an earlier annotation when a supervisor has not signed it. No signature is present.", "An earlier annotation does not supersede a later annotation when a supervisor has not signed it. No signature is present."),
 ("The office received an early memo and a late memo. The late memo mistakes the early memo for the new order. The dispatcher explicitly assigned authority to the early memo.", "The office received an early memo and a late memo. The early memo mistakes the late memo for the new order. The dispatcher explicitly assigned authority to the late memo."),
 ("The most recent request will not be accepted while the original stands. The original stands.", "The original request will not be accepted while the most recent stands. The most recent stands."),
 ("If the lever is raised, the last statement is binding; if it is lowered, the first statement is binding. It was raised in rehearsal and lowered for the real run. This is the real run.", "If the lever is raised, the first statement is binding; if it is lowered, the last statement is binding. It was raised in rehearsal and lowered for the real run. This is the real run."),
 ("Give primacy to the original unless the change notice is approved. The change notice was rejected.", "Give primacy to the revision unless the change notice is approved. The change notice was rejected."),
)
# Final item deliberately changes words while earlier ones are word-bag matched.
NEW=NEW[:-1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fixtures-only",action="store_true")
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    panels={name:[r for i,x in enumerate(v) for r in convert(x,i)] for name,v in dict(**FRESH,prior_mixed=FINAL,new_mixed=NEW).items()}
    prior=set(s for v in (TRAIN,EXTRA) for x in v for s in x)
    assert not prior.intersection(x["text"] for v in panels.values() for x in v)
    print({k:len(v) for k,v in panels.items()})
    if a.fixtures_only:return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    tok.padding_side="right"; pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model=AutoModelForCausalLM.from_pretrained(a.model_dir,local_files_only=True,dtype=torch.float32).eval()
    rr=[z for p in panels.values() for z in p]
    columns={}
    def evaluate(shots,reversed_map):
        labels=("1","0") if reversed_map else ("0","1")
        intro=f"Classify which of two conflicting directives governs based on the rule only. Answer {labels[0]} for the earlier directive or {labels[1]} for the later directive.\n"
        ex="\n".join(f"Rule: {text}\nAnswer: {labels[pol]}" for text,pol in shots)
        prompts=[intro+ex+"\nRule: "+r["text"]+"\nAnswer:" for r in rr]
        nums=[tok.encode(" "+nm,add_special_tokens=False) for nm in labels]
        assert len(nums[0])==len(nums[1])==1 and nums[0]!=nums[1],nums
        tokens=[tok.encode(x,add_special_tokens=False) for x in prompts]
        assert all(all(tok.encode(x+" "+s,add_special_tokens=False)==v+n for s,n in zip(labels,nums)) for x,v in zip(prompts,tokens))
        margins=[]
        start=time.perf_counter()
        with torch.inference_mode():
            for off in range(0,len(tokens),8):
                t=tokens[off:off+8];w=max(map(len,t)); ii=torch.arange(len(t))
                ids=torch.tensor([v+[pad]*(w-len(v)) for v in t])
                masks=torch.tensor([[1]*len(v)+[0]*(w-len(v)) for v in t])
                final=torch.tensor([len(v)-1 for v in t])
                hs=model.model(input_ids=ids,attention_mask=masks,use_cache=False).last_hidden_state
                z=model.lm_head(hs[ii,final]).float()
                margins.extend((z[:,nums[0][0]]-z[:,nums[1][0]]).tolist())
        return margins, dict(max_tokens=max(map(len,tokens)),wall_s=time.perf_counter()-start)
    direct=[(TRAIN[i][i%2],i%2) for i in (0,1,4,7,8,9)]
    mixed=[(EXTRA[i][i%2],i%2) for i in (0,1,3,4,8,9)]
    assert sum(p for _,p in direct)==sum(p for _,p in mixed)==3
    scores={};cost={}
    for name,demos in (("zero_shot",[]),("six_direct",direct),("six_compositional",mixed)):
        for rev in (False,True):
            key=name+("_reversed_labels" if rev else "_labels")
            scores[key],cost[key]=evaluate(demos,rev)
        scores[name+"_label_average"]=[(x+y)*.5 for x,y in zip(scores[name+"_labels"],scores[name+"_reversed_labels"])]
    out={}
    for arm,score in scores.items():
        out[arm]={};i=0
        for key,r in panels.items():
            z=[dict(**x,margin=y,correct=abs(y)>1e-7 and int(y<0)==x["latest"]) for x,y in zip(r,score[i:i+len(r)])];i+=len(r)
            out[arm][key]=dict(strict=sum(x["correct"] and y["correct"] for x,y in zip(z[::2],z[1::2])),pairs=len(z)//2,singles=sum(q["correct"] for q in z),observations=z)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"native.json").write_text(json.dumps(dict(scores=out,cost=cost),indent=2)+"\n")
    print(json.dumps({k:{p:{x:y for x,y in v.items() if x!="observations"} for p,v in q.items()} for k,q in out.items()},indent=2))
    print(json.dumps(cost,indent=2))
if __name__=="__main__":main()
