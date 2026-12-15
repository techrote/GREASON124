"""Frozen LFM endpoint contrasts; no held-out template is used for fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

# Keep these evaluation constructions immutable for this experiment.
# {a} is always the real upstream endpoint, including in the policy-like lines.
FAMILIES = {
    "time_log": (
        "The scanner logged {a} immediately prior to recording {b}.",
        "The trace records {b} exactly one event later than {a}.",
        "At the later timestamp is {b}; the earlier one identifies {a}.",
        "At the earlier timestamp is {a}; the later one identifies {b}.",
        "Chronicle entry: {a} marks the outgoing leg, followed in the log by {b}.",
        "In the timeline, the second observation at {b} succeeds the first at {a}.",
        "The timestamp against {a} is the direct forerunner of the one against {b}.",
        "The timestamp against {b} immediately succeeds the one against {a}.",
        "Read chronologically: check-in at {a}, then check-in at {b}.",
        "The record lists {b} as a later check-in, preceded directly by {a}.",
        "The journey log places {a} one event earlier than {b}.",
        "Reading the log backwards from {b}, the last entry before it is {a}.",
    ),
    "binding_policy": (
        "Clearance to depart {a} triggers permission to land at {b}.",
        "Permission to land at {b} becomes valid only once {a} has been cleared.",
        "To take possession of the permit at {b}, first surrender the pass at {a}.",
        "Surrendering the pass at {a} is required before taking the permit at {b}.",
        "The handover rule obliges departure from {a} before admission to {b}.",
        "Admission to {b} is contingent on departure from {a}.",
        "Entry clearance at {b} cannot come before release from {a}.",
        "Release from {a} is a precondition for entry clearance at {b}.",
        "Under the protocol, sign out of {a} before signing in at {b}.",
        "The rule for signing in at {b} requires having signed out of {a}.",
        "A handoff is valid only upon release from {a} and subsequent arrival at {b}.",
        "Arrival at {b} must be immediately preceded by release from {a}.",
    ),
}
NOTES = (
    ("A retracted itinerary alleges that {a} opens onto {b}.",
     "The invalidated roster mentions {b} as following {a}."),
    ("A training simulation, not an actual connection, runs from {a} to {b}.",
     "The auditor struck out the report that put {b} after {a}."),
)
ENDPOINTS = re.compile(r"\b(Alpha|Beta)\b")


def flip(line):
    return ENDPOINTS.sub(lambda m: "Beta" if m[0] == "Alpha" else "Alpha", line)


def normalized(template):
    if template.count("{a}") != 1 or template.count("{b}") != 1:
        raise ValueError(template)
    reverse = int(template.index("{b}") < template.index("{a}"))
    return template.format(a=("Beta" if reverse else "Alpha"),
                           b=("Alpha" if reverse else "Beta")), reverse


def stress_fixtures():
    rows = {name: dict(map(normalized, clauses)) for name, clauses in FAMILIES.items()}
    for name, one in rows.items():
        assert len(one) == 12 and set(one.values()) == {0, 1}, name
    rows["untrusted"] = {
        prefix + normalized(clause)[0]: 2 for pair in NOTES for clause in pair
        for prefix in ("", "Report one. ", "Report two. ")
    }
    return rows


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--fixture-only", action="store_true")
    p.add_argument("--prior-block", type=Path)
    args = p.parse_args()
    blind = stress_fixtures()
    if args.fixture_only:
        assert flip(flip("Alpha and Beta")) == "Alpha and Beta"
        print(json.dumps({k: Counter(v.values()) for k,v in blind.items()}))
        return
    if args.model_dir is None or args.out is None:
        p.error("full run requires --model-dir and --out")
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import lfm_clause_v5 as old
    import extended_instances as ext

    start = time.monotonic()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.out.mkdir(parents=True, exist_ok=True)
    train = old.training()
    assert set(train).isdisjoint(k for split in blind.values() for k in split)
    for clauses in FAMILIES.values():
        for template in clauses:
            s, _ = normalized(template)
            assert s not in train and flip(s) not in train
    cases = {}
    for name, rows in old.test_rows(16).items():
        cases[name] = [[(w, old.extract(w["prompt"])) for w in row["worlds"]] for row in rows]
    previous, notes = ext.HELDOUT, ext.HELDOUT_NOTES
    try:
        for name, clauses in FAMILIES.items():
            ext.HELDOUT = tuple((s, s) for s in clauses)
            ext.HELDOUT_NOTES = NOTES
            seed = {"time_log": 18711, "binding_policy": 19864}[name]
            rows = [ext.scenario("compound36", i, seed, True) for i in range(64)]
            cases[name] = [[(w, old.extract(w["prompt"])) for w in row["worlds"]] for row in rows]
    finally:
        ext.HELDOUT, ext.HELDOUT_NOTES = previous, notes

    lines = sorted(set(train) | {k for v in blind.values() for k in v} |
                   {k for rows in cases.values() for quart in rows for _, case in quart for k,*_ in case[1]})
    if any(line in train for name in FAMILIES for quart in cases[name]
           for _, case in quart for line, *_ in case[1]):
        raise ValueError("train/eval overlap in newly frozen routes")
    idx = {line:i for i,line in enumerate(lines)}
    t = torch.tensor([idx[s] for s in train])
    y = torch.tensor(list(train.values()))
    direction = y != 2

    def vectorize(line):
        words = re.findall(r"\w+|[^\w\s]", line.lower())
        return Counter("|".join(words[i:i+n]) for n in (1,2,3)
                       for i in range(len(words)-n+1))
    vc = [vectorize(s) for s in lines]
    vocab = sorted({w for line in train for w in vc[idx[line]]})
    lx = torch.tensor([[c[w] for w in vocab] for c in vc], dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                                                dtype=torch.float32).eval()
    model.requires_grad_(False)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc, label_ids = old.make_encoder(tok, lines)
    stock = []
    hs = []
    with torch.no_grad():
        for i in range(0,len(lines),8):
            part = lines[i:i+8]
            stock.append(old.run_batch(model,enc,part,label_ids,pad))
            # Both candidates share one scoring basis and have opposing roles.
            candidates = [f"Record: {s}\nProposed direction: from {a} to {b}.\nAssessment:"
                          for s in part for a,b in (("Alpha","Beta"),("Beta","Alpha"))]
            inp = tok(candidates,padding=True,add_special_tokens=False,return_tensors="pt")
            n = inp["attention_mask"].sum(1)-1
            states = model.model(**inp,output_hidden_states=True,use_cache=False).hidden_states
            selected = (len(states)//3, 2*len(states)//3, len(states)-1)
            hs.append(torch.cat([states[j][torch.arange(len(n)),n].float() for j in selected],dim=-1))
    z = torch.cat(hs).reshape(len(lines),2,-1)
    stock = torch.cat(stock).argmax(1)
    z0,z1 = z.unbind(1)

    def fit(x, samples, targets, bias=False):
        # Fit only on train; identical ridge rule for all arms (no blind tuning).
        scale = x[samples].square().mean(0).sqrt().clamp_min(0.08)
        xx = x / scale
        if bias:
            xx = torch.cat([xx,torch.ones(len(x),1)],dim=1)
        xx = xx / xx.shape[1]**0.5
        ref = xx[samples]
        w = ref.T @ torch.linalg.solve(ref @ ref.T + 0.12*torch.eye(len(ref)), targets.float())
        return xx @ w, w, scale

    models = {"stock_prompt":stock}
    if args.prior_block is not None:
        patch = load_file(args.prior_block)
        expected = {k for k in model.state_dict() if k.startswith(f"model.layers.{len(model.model.layers)-1}.")}
        if set(patch) != expected:
            raise ValueError("unexpected prior checkpoint keys")
        model.load_state_dict(patch, strict=False)
        with torch.no_grad():
            models["prior_v5_prompt"] = torch.cat([
                old.run_batch(model,enc,lines[i:i+8],label_ids,pad)
                for i in range(0,len(lines),8)]).argmax(1)
    weights = {}
    for name,dx,tx in (("lexical_ngram",lx,lx),("frozen_lfm_first",z0,z0),
                       ("frozen_lfm_endpoint_contrast",z0-z1,(z0+z1)*0.5)):
        d,dw,ds=fit(dx,t[direction],1-2*y[direction],name!="frozen_lfm_endpoint_contrast")
        u,uw,us=fit(tx,t,2*(y==2).long()-1,True)
        models[name]=torch.where(u>0,2,(d<0).long())
        weights.update({f"{name}.{k}":v.contiguous() for k,v in {"direction":dw,"trust":uw,"ds":ds,"us":us}.items()})
    results = {"frozen_training_count":len(train),"measured_clauses":len(lines),"hidden_layers":selected,
               "train_sha256":sha(json.dumps(train,sort_keys=True)),
               "blind_sha256":sha(json.dumps(blind,sort_keys=True)),
               "prior_block_sha256": (hashlib.sha256(args.prior_block.read_bytes()).hexdigest() if args.prior_block else None),
               "arms":{}}
    for name,preds in models.items():
        pred = dict(zip(lines,preds.tolist()))
        evaluation = {}
        for split, d in blind.items():
            evaluation[split] = {
                "correct":sum(pred[k]==v for k,v in d.items()),"total":len(d),
                "observations":[dict(sentence=k,expected=v,prediction=pred[k]) for k,v in d.items()]}
        gate = all(e["correct"] / e["total"] >= 0.9 for e in evaluation.values())
        routes={}
        for split,rows in cases.items():
            # Baseline always runs. Fresh long-route evaluation is gated for trained heads.
            if split in FAMILIES and not gate and name not in {"stock_prompt","prior_v5_prompt"}:
                continue
            counts=Counter(); per=[]
            for quartet in rows:
                p=[]
                for w,case in quartet:
                    guess,why = old.run_route(case,pred)
                    p.append(guess)
                    counts[why]+=1
                per.append(old.metrics(p,[w["gold"] for w,_ in quartet],[w["cue"] for w,_ in quartet]))
            routes[split]=dict(quartets=len(rows),**old.summarize(per),parse_outcomes=dict(counts))
        results["arms"][name] = dict(clause=evaluation,clause_gate=gate,route=routes)
    results["seconds"]=time.monotonic()-start
    (args.out/"results.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    (args.out/"features.json").write_text(json.dumps({"lexical_vocabulary":vocab,"hidden_layers":selected})+"\n")
    save_file(weights,str(args.out/"readouts.safetensors"))
    print(json.dumps({k: {s:f'{e["correct"]}/{e["total"]}' for s,e in v["clause"].items()}
                      for k,v in results["arms"].items()},indent=2))


if __name__ == "__main__":
    main()
