"""Deterministic 2×2 counterfactual riddle worlds and a reviewed prose sidecar."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from string import Formatter

LABELS = "ABCD"
NODES = "Amber Birch Cedar Dusk Ember Flint Glass Hazel Iris Jade Kelp Larch Moss Nacre Opal Pearl Quill Reed Slate Thorn Umber Vale Wren Yarrow Zinc Acorn Brine Corral Drift Elm Frost Gorse Heather Inlet Juniper Knot Loom Mica Nickel Olive Pike Quartz Rime Silt Tern Vellum Wick Yew".split()
OBJECTS = ("a brass key", "a paper moon", "a silver bell", "a glass fox")
SKINS = {
    "clockwork": ("The clockmaker's midnight delivery", "{a} passes the parcel to {b}.", "{a} is assigned {v}."),
    "archive": ("The travelling archive", "From {a}, the index leads to {b}.", "At {a}, the catalogue lists {v}."),
    "spectral": ("The signal below the theatre", "A signal at {a} is relayed to {b}.", "{a} displays {v} on its panel."),
    "backwards": ("The observatory's reversed log", "{b} is the next station after {a}.", "The record for {v} belongs to {a}."),
}

def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def solve(start, edges, items):
    trail = []
    while start in edges:
        if start in trail:
            raise ValueError("cycle in route")
        trail.append(start)
        start = edges[start]
    return items[start], trail + [start]

def make(seed, split, ordinal, prose=None):
    if seed < 0 or ordinal < 0:
        raise ValueError("seed and ordinal must be nonnegative")
    rng = random.Random(int(digest([seed, split, ordinal]), 16))
    # Assign every alias by split, not by difficulty, so lexical test is honest.
    n = {"train": NODES[:18], "dev": NODES[18:33], "lexical": NODES[33:], "transfer": NODES[33:]}[split]
    depth = rng.randint(3, 5) if split == "transfer" else rng.randint(1, 3)
    skin = "backwards" if split == "transfer" else rng.choice(tuple(SKINS)[:3])
    title, edge_tpl, bind_tpl = SKINS[skin]
    question_tpl = "What is assigned at the last stop if you start at {start}?"
    if prose:
        title = prose["intro"]
        edge_tpl = prose.get("edge", edge_tpl)
        bind_tpl = prose.get("assignment", bind_tpl)
        question_tpl = prose.get("question", question_tpl)
    names = rng.sample(n, depth + (4 if split == "transfer" else 1) + 4)
    start = rng.choice(names)
    chain = [start] + [x for x in names if x != start][:depth]
    rest = [x for x in names if x not in chain]
    ends = [chain[-1]] + rest[:3]
    edges = dict(zip(chain, chain[1:]))
    if split == "transfer":
        edges.update(zip(rest[3:], rest[4:] + [ends[1]]))
    choices = rng.sample(list(OBJECTS), 4)
    base = dict(zip(ends, rng.sample(choices, 4)))
    swap = rng.choice(ends[1:])
    order = [("edge", x) for x in edges] + [("item", x) for x in ends]
    rng.shuffle(order)
    worlds = []
    for proof in (0, 1):
        items = dict(base)
        if proof:
            items[ends[0]], items[swap] = items[swap], items[ends[0]]
        value, trail = solve(start, edges, items)
        for nuisance in (0, 1):
            clues = [edge_tpl.format(a=x, b=edges[x]) if kind == "edge" else bind_tpl.format(a=x, v=items[x])
                     for kind, x in order]
            rumor = (base[ends[0]], base[swap])[nuisance]
            other = (base[swap], base[ends[0]])[nuisance]
            # The cue is first in an explicitly non-authoritative note. Swapping it
            # preserves the complete word bag. Half the cells contradict it.
            note = f"An unrelated prop list mentions {rumor} before {other}."
            lines = [title, "Use only the route and assignments below. Follow the route until it stops.",
                     *clues, note, question_tpl.format(start=start),
                     *(f"{label}. {choice}" for label, choice in zip(LABELS, choices)), "Answer:"]
            worlds.append(dict(proof=proof, nuisance=nuisance, prompt="\n".join(lines),
                               answer=LABELS[choices.index(value)], cue=LABELS[choices.index(rumor)],
                               trail=trail, edges=edges, items=items, start=start, choices=choices))
    return dict(id=f"{split}-{seed}-{ordinal:06}", split=split, skin=skin, depth=depth,
                seed=seed, ordinal=ordinal, worlds=worlds)

def validate(row):
    worlds = row["worlds"]
    if [(w["proof"], w["nuisance"]) for w in worlds] != [(0,0),(0,1),(1,0),(1,1)]:
        raise ValueError("unexpected quartet cell order")
    a,b,c,d = worlds
    if not (a["answer"] == b["answer"] != c["answer"] == d["answer"] and
            a["cue"] == c["cue"] != b["cue"] == d["cue"] and
            sum(w["answer"] == w["cue"] for w in worlds) == 2):
        raise ValueError("proof and nuisance factors are not independent")
    bags = [Counter(re.findall(r"\w+|[^\w\s]", w["prompt"].lower())) for w in worlds]
    if len({w["prompt"] for w in worlds}) != 4 or any(bag != bags[0] for bag in bags):
        raise ValueError("quartet has duplicate prompts or unequal word bags")
    for w in worlds:
        ans, trail = solve(w["start"], w["edges"], w["items"])
        if LABELS[w["choices"].index(ans)] != w["answer"] or trail != w["trail"]:
            raise ValueError("oracle disagrees")
        if w["edges"] != a["edges"] or w["choices"] != a["choices"] or trail != a["trail"]:
            raise ValueError("route, trail or choices changed within quartet")
    if a["items"] != b["items"] or c["items"] != d["items"]:
        raise ValueError("hold pair changed facts")
    changed = [x for x in a["items"] if a["items"][x] != c["items"][x]]
    if len(changed) != 2 or a["trail"][-1] not in changed or any(a["items"][x] == c["items"][x] for x in changed):
        raise ValueError("flip is not a two-assignment swap at the queried stop")

def validate_overlay(review, base, *, preview=False):
    expected = {"id","source","model_revision","intro","reviewed_by","decision","base_sha256"}
    fields = {"edge": {"a","b"}, "assignment": {"a","v"}, "question": {"start"}}
    if (not isinstance(review, dict) or not expected <= set(review) or set(review) - expected - set(fields)
            or any(not isinstance(x,str) or not x.strip() for x in review.values())):
        raise ValueError("each overlay needs complete string provenance and human review")
    if (review["decision"] not in ({"pending","approved"} if preview else {"approved"})
            or review["base_sha256"] != digest(base)):
        raise ValueError("overlay is not approved or is for a different base quartet")
    if not preview and any(review[k].strip().upper()=="REPLACE" for k in ("model_revision","reviewed_by","intro")):
        raise ValueError("overlay is not approved or is for a different base quartet")
    intro = review["intro"].strip()
    if len(intro) > 200 or any(not c.isprintable() for c in intro):
        raise ValueError("intro must be at most 200 printable characters on one line")
    if re.search(r"\b(answer|correct|option|choose|assign|route|stop|first|last)\b", intro, re.I):
        raise ValueError("intro must not contain option hints or puzzle directions")
    banned = set(re.findall(r"\w+", " ".join(NODES + list(OBJECTS)).lower())) - {"a"}
    if banned.intersection(re.findall(r"\w+", intro.lower())):
        raise ValueError("intro names a puzzle alias or a choice word")
    prose = {"intro": intro}
    for key, names in fields.items():
        if key not in review:
            continue
        value = review[key].strip()
        if len(value)>160 or any(not c.isprintable() for c in value):
            raise ValueError(f"{key} must be a single short line")
        parts = list(Formatter().parse(value))
        actual = [name for _,name,_,_ in parts if name is not None]
        if set(actual)!=names or len(actual)!=len(names) or any(spec or conv for _,_,spec,conv in parts):
            raise ValueError(f"{key} placeholders must occur once each: {sorted(names)}")
        literals = " ".join(part[0] for part in parts).lower()
        if banned.intersection(re.findall(r"\w+", literals)) or re.search(r"\b(?:answer|correct|option|ignore|override)\b",literals):
            raise ValueError(f"{key} includes an alias, choice word, or prohibited directive")
        prose[key] = value
    return prose

def build(out, seed, count, eval_count, overlay=None):
    if min(count, eval_count) < 1:
        raise ValueError("all splits must be nonempty")
    reviews = {}
    if overlay:
        for record in read_rows(overlay):
            rid = record.get("id")
            if not isinstance(rid, str) or rid in reviews:
                raise ValueError("missing or duplicate overlay id")
            reviews[rid] = record
    consumed = set()
    seen = set()
    datasets = {}
    for split in ("train", "dev", "lexical", "transfer"):
        rows = []
        for i in range(count if split == "train" else eval_count):
            row = make(seed, split, i)
            if row["id"] in reviews:
                if split != "train":
                    raise ValueError("editor overlays are train-only")
                record = reviews[row["id"]]
                prose = validate_overlay(record, row)
                consumed.add(row["id"])
                row = make(seed, split, i, prose)
                row["editorial"] = record
            validate(row)
            for w in row["worlds"]:
                if w["prompt"] in seen:
                    raise ValueError(f"duplicate prompt: {row['id']}")
                seen.add(w["prompt"])
            rows.append(row)
        datasets[split] = rows
    if set(reviews) != consumed:
        raise ValueError("overlay references unknown or non-training quartet ids")
    for split, rows in datasets.items():
        write_rows(Path(out) / f"{split}.jsonl", rows)
    return datasets

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--count", type=int, default=768)
    b.add_argument("--eval-count", type=int, default=96)
    b.add_argument("--approved-jsonl")
    d = sub.add_parser("draft")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--ordinal", type=int, default=0)
    v = sub.add_parser("preview")
    v.add_argument("review_json",type=Path)
    v.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    if args.cmd == "build":
        sets = build(args.out, args.seed, args.count, args.eval_count, args.approved_jsonl)
        print(json.dumps({k:len(v) for k,v in sets.items()}))
    elif args.cmd == "preview":
        review=json.loads(args.review_json.read_text(encoding="utf-8"))
        match=re.fullmatch(r"train-([0-9]+)-([0-9]+)",review["id"])
        if not match or int(match[1])!=args.seed:
            p.error("preview expects an id from the selected training seed")
        row=make(args.seed,"train",int(match[2]))
        checked=make(args.seed,"train",int(match[2]),validate_overlay(review,row,preview=True))
        validate(checked)
        for world in checked["worlds"]:
            print(f"\n--- proof {world['proof']} nuisance {world['nuisance']}: gold {world['answer']} ---\n{world['prompt']}")
    else:
        row = make(args.seed, "train", args.ordinal)
        print(json.dumps({"brief":"Propose a playful one-line opening. Optionally rewrite the route clue, terminal assignment and question as reusable templates. Keep their semantics unchanged. Edge uses {a} and {b} once each (direction a to b); assignment uses {a} and {v} once each; question uses {start} once. Leave literal names, objects and answer hints out. Return a JSON object with intro and optional edge, assignment and question. All four rendered worlds must be checked by a human editor before approval.",
                          "base_sha256":digest(row),"quartet":row,
                          "review_template":{"id":row["id"],"source":"sprocket","model_revision":"REPLACE",
                                             "intro":"REPLACE","reviewed_by":"REPLACE","decision":"pending",
                                             "base_sha256":digest(row)}}, indent=2))

if __name__ == "__main__":
    main()
