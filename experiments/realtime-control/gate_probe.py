#!/usr/bin/env python3
"""Isolated CyberSand-inspired gate selector. No Godot or gameplay modifications."""
import argparse, importlib, json, random, sys, time, statistics
from pathlib import Path

def destination(row, take_left):
    edges, start, target, _ = row
    by_name = dict(edges)
    node = start[0 if take_left else 1]
    while node in by_name:
        node = by_name[node]
    return node == target

def samples(seed, n, depth):
    rng = random.Random(seed)
    names = "vork nurk jimp zelm wesk talm lorp jilk korm narp fesk yimp vasp darn holf kelp gorp vemp tump xorn".split()
    for i in range(n):
        ns = rng.sample(names, 2 * depth)
        a, b = ns[:depth], ns[depth:]
        goal, waste, decoy = rng.sample(["rel", "mip", "fos", "mir", "zot", "pir"], 3)
        ends = (goal,waste) if i%2 else (waste,goal)
        links = list(zip(a,a[1:]+[ends[0]]))+list(zip(b,b[1:]+[ends[1]]))+[(decoy,waste)]
        rng.shuffle(links)
        base=(links,(a[0],b[0]),goal,decoy)
        # Swap two intermediate destinations; preserve edges' vocabulary and terminal facts.
        k=rng.randrange(depth-1)
        swap={a[k]: b[k+1], b[k]: a[k+1]}
        changed=([(x,swap.get(x,y)) for x,y in links],base[1],goal,decoy)
        # The disconnected inlet may target the goal, but the gate decision must not change.
        irrelevant=([(x,goal if x==decoy else y) for x,y in links],base[1],goal,decoy)
        assert destination(base,True)!=destination(changed,True)
        assert destination(base,True)==destination(irrelevant,True)
        assert all(destination(row,True)!=destination(row,False) for row in (base,changed,irrelevant))
        yield (base,changed,irrelevant)

def prompt(row, signed=False):
    links,(left,right),goal,_=row
    premises=" ".join(f"Each {a} is a {b}." for a,b in links)
    if signed:
        by_name = dict(links)
        dead = next(y for _,y in links if y not in by_name and y != goal)
        return f"{premises} Each {goal} is bright. Each {dead} is not bright. Alex is a {left}. True or false: Alex is bright."
    return f"{premises} Alex is a {left}. True or false: Alex is a {goal}."

def evaluate(groups, ask):
    timings=[]; flips=holds=correct=invalid=stale=0
    for i, group in enumerate(groups):
        answers=[]
        labels=(bool(i % 2), not bool(i % 2), bool(i % 2))
        for row, expected in zip(group, labels, strict=True):
            start=time.perf_counter_ns()
            choice=ask(row)
            ms=(time.perf_counter_ns()-start)/1e6
            timings.append(ms)
            invalid+=choice is None
            stale+=ms>50
            ok=choice is not None and choice==expected
            correct+=ok
            answers.append(ok)
        flips+=answers[0] and answers[1]
        holds+=answers[0] and answers[2]
    return dict(decisions=len(timings),correct=correct,strict_flips=flips,holds=holds,invalid=invalid,
                over_50ms=stale,p50_ms=round(statistics.median(timings),4),
                p95_ms=round(sorted(timings)[int(.95*(len(timings)-1))],4))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pairs",type=int,default=64)
    p.add_argument("--depth",type=int,choices=range(2,11),default=4)
    p.add_argument("--seed",type=int,default=124)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--base-checkpoint",type=Path,help="Verified stock GPT-2 safetensors; boolean-only format rescue")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.pairs<2 or a.pairs % 2 or a.threads<1: p.error("need an even group count >=2 and at least one thread")
    if bool(a.upstream)!=bool(a.checkpoint or a.base_checkpoint): p.error("pass upstream and one checkpoint")
    if a.checkpoint and a.base_checkpoint: p.error("test one checkpoint per process")
    groups=list(samples(a.seed,a.pairs,a.depth))
    nearest=lambda row: dict(row[0])[row[1][0]]==row[2]
    result={"workload":"synthetic static routing; not game ticks", "seed":a.seed,"groups":a.pairs,
            "depth":a.depth,"flat_first_hop":evaluate(groups,nearest),
            "topology_oracle":evaluate(groups,lambda row:destination(row,True))}
    if a.checkpoint or a.base_checkpoint:
        import torch
        torch.set_num_threads(a.threads)
        torch.set_num_interop_threads(1)
        sys.path.insert(0,str(a.upstream.resolve()/"demo/models/pytorch"))
        device=torch.device("cpu")
        start=time.perf_counter()
        if a.checkpoint:
            adapter=importlib.import_module("sophontic_geometric_reasoning")
            model,tokenizer,limit=adapter._load_model(a.checkpoint.resolve(),device)
            def predict(text):
                return adapter._predict_batch(model,tokenizer,[text],limit,device)[0].casefold()
            policy="sophontic"
            result["readout"]="Released latent inference; unrestricted answer token"
        else:
            import hashlib
            from safetensors.numpy import load_file
            from holodiff.gpt2 import GPT2CoconutConfig, GPT2CoconutModel, _gpt2_state_dict
            from holodiff.tokenizer import build_gpt2_coconut_tokenizer
            import vanilla_gpt2_format_rescue as adapter
            with a.base_checkpoint.open("rb") as source:
                if hashlib.file_digest(source,"sha256").hexdigest() != "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707":
                    p.error("unexpected SHA-256 on stock GPT-2 baseline")
            tokenizer=build_gpt2_coconut_tokenizer()
            config=GPT2CoconutConfig(vocab_size=tokenizer.n_vocab,max_seq_len=1024,n_layer=12,n_head=12,n_embd=768,layer_norm_epsilon=1e-5)
            model=GPT2CoconutModel(config,latent_token_id=tokenizer.latent_token_id)
            source=load_file(str(a.base_checkpoint))
            model.load_state_dict(_gpt2_state_dict(model_config=config,source_weights=source,source_vocab_size=50257,target_vocab_size=tokenizer.n_vocab,init_token_id=tokenizer.encode_plain("<<")[0]),strict=True)
            del source
            model.eval()
            labels=["True","False"]
            label_ids=adapter._choice_token_ids(tokenizer,labels)
            def predict(text):
                return adapter._predict_batch(model,tokenizer,[text],labels,label_ids,device)[0].casefold()
            policy="vanilla_gpt2"
            result["readout"]="Upstream GPT-2 format rescue; constrained to True/False"
        result["model_load_s"]=round(time.perf_counter()-start,3)
        for _ in range(3): predict(prompt(groups[0][0]))
        rows = [json.loads(l) for l in (a.upstream/"demo/data/curriculum/test-curriculum.jsonl").read_text(encoding="utf-8").splitlines()]
        selected = {}
        for row in rows:
            if row["ext"]["x-demo-level-ordinal"] in (1, 10):
                selected.setdefault((row["ext"]["x-demo-level-ordinal"],row["family"]),row)
        witnesses=[]
        for row in selected.values():
            for side in ("original","perturbed"):
                record=row[side]
                start=time.perf_counter_ns()
                got=predict(record["prompt"])
                ms=(time.perf_counter_ns()-start)/1e6
                witnesses.append({"pair_id":row["pair_id"],"side":side,"expected":record["answer"].casefold(),"actual":got,"ms":round(ms,3)})
        result["fresh_minibench"]={"answers":len(witnesses),"correct":sum(w["expected"]==w["actual"] for w in witnesses),"witnesses":witnesses}
        for signed in (False, True):
            result[policy+("_signed" if signed else "_membership")]=evaluate(
                groups,lambda row:{"true":True,"false":False}.get(predict(prompt(row,signed))))
        result["model_threads"]=a.threads
        result["torch"]=torch.__version__
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
