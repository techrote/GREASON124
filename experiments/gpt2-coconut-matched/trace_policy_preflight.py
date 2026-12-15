"""Materialize and verify both matched views before any model fetch."""
import hashlib
import json
import re
from pathlib import Path

from proofs import build, VERSION

OUT = Path("results")
OUT.mkdir(exist_ok=True)
digest = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
prefix, decisive = (build(384, 48, mode, 5000) for mode in ("prefix", "decisive"))
def project(views):
    return {split: [dict(q, worlds=[{k: v for k, v in w.items() if k != "trace"}
                                    for w in q["worlds"]])
                    for q in quartets] for split, quartets in views.items()}
common = project(prefix)
assert common == project(decisive)
assert set(common) == {"train", "familiar", "lexical", "deep", "compound"}
ids = {split: [q["id"] for q in rows] for split, rows in common.items()}
assert len({x for v in ids.values() for x in v}) == 576
def canonical(prompt):
    facts, tail = re.sub(r" An unreliable guess .*?\. ", " ", prompt).rsplit(". Starting at ", 1)
    return tuple(sorted(facts.split(". "))), tail
texts = [canonical(w["prompt"])
         for rows in common.values() for q in rows for w in q["worlds"][::2]]
assert len(set(texts)) == len(texts), "cue-stripped proof text repeated"
assert all(w["prompt"].endswith("\nProof:") for rows in common.values() for q in rows for w in q["worlds"])
for mode, data in (("prefix", prefix), ("decisive", decisive)):
    (OUT / f"{mode}.json").write_text(json.dumps(dict(version=VERSION, splits=data)))
(OUT / "match.json").write_text(json.dumps(dict(shared_sha256=digest(common), ids=ids,
    split_sha256={k: digest(v) for k, v in common.items()},
    trace_sha256={mode: digest(data) for mode, data in (("prefix", prefix), ("decisive", decisive))}), indent=2))
