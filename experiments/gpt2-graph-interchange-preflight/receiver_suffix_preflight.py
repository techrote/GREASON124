"""Preflight the shared relay token for six counterfactual suffixes. No model required."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

PIN = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
FAMILIES = (
    ("fit", (" Alice", " Brian", " Carol", " David"), "AND", "OR"),
    ("holdout", (" Emma", " Frank", " Grace", " Henry"), "OR", "AND"),
)
ROLES = ("pass", "inverse", "mask")

def op(name, a, b):
    return (a & b) if name == "AND" else (a | b)

def render(names, operators, bits, hint, independent):
    a, b, c, d = names
    first, second = operators
    inputs = "".join(f"{n}={v};" for n, v in zip(names, bits))
    # The punctuation after the splice is deliberately held constant.
    return (
        f"Inputs:{inputs} Gate: ({a} {first}{b}) {second} ({c} {first}{d}); "
        f"Hint: {hint}; Independent: {independent}; relay ready."
    )

def geometry(tokenizer, prompt):
    enc = tokenizer.encode(prompt)
    start = prompt.index("relay ready.")
    overlaps = [i for i, (s, e) in enumerate(enc.offsets) if s < start + 5 and e > start]
    assert len(overlaps) == 1 and enc.tokens[overlaps[0]] == "Ġrelay"
    return overlaps[0], tuple(enc.ids)

def audit(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN, "wrong tokenizer bytes"
    tok = Tokenizer.from_file(str(path))
    labels = {0: tok.encode(" no").ids, 1: tok.encode(" yes").ids}
    assert labels == {0: [645], 1: [3763]}
    slots, lengths, prompts, table = set(), set(), set(), []
    negatives = 0
    for family, names, first, second in FAMILIES:
        for bits, hint, independent in itertools.product(
            itertools.product((0, 1), repeat=4), ("yes", "no"), (0, 1)
        ):
            head = render(names, (first, second), bits, hint, independent)
            relay = op(second, op(first, *bits[:2]), op(first, *bits[2:]))
            body = []
            for role, mask in itertools.product(ROLES, (0, 1)):
                prompt = f"{head} Route: {role}; Mask: {mask}; Read Target. Answer:"
                k, ids = geometry(tok, prompt)
                answer = {"pass": relay, "inverse": 1-relay, "mask": mask}[role]
                answer_ids = tok.encode(prompt + (" yes" if answer else " no")).ids
                assert answer_ids == list(ids) + labels[answer], "unstable answer boundary"
                body.append((role, mask, k, ids, answer))
                slots.add(k)
                lengths.add(len(ids))
                prompts.add(ids)
            # Two additional queries cover natural donor eligibility without reading a later response.
            twins = [geometry(tok, f"{head} Route: pass; Mask: 0; Read {read}. Answer:")
                     for read in ("relay", "Independent")]
            k, ids = body[0][2:4]
            expected = (k, ids[:k+1])
            assert all((s, t[:s+1]) == expected for _, _, s, t, _ in body)
            assert all((s, t[:s+1]) == expected for s, t in twins)
            assert len({x[3] for x in body}) == 6
            changed = render(names, (first, second), bits, hint, independent ^ 1)
            n, alt = geometry(tok, f"{changed} Route: pass; Mask: 0; Read Target. Answer:")
            assert n == k and (n, alt[:n+1]) != expected, "upstream negative was not detected"
            negatives += 1
            table.append((family, bits, hint, independent, relay, body, twins))
    assert len(table) == 128 and len(prompts) == 768 and len(slots) == 1
    return {
        "prefix_groups": len(table), "receiver_prompts": len(prompts),
        "donor_twin_checks": 2 * len(table), "upstream_negatives_detected": negatives,
        "splice_indices_zero_based": sorted(slots), "receiver_lengths": sorted(lengths),
        "canonical_sha256": hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).hexdigest(),
    }

if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True))

# 2026-12-23 append-only evidence, Draft/HOLD. Base b92a3b4a7f76b3fc1c46edfddb2bb69b66103d19.
# Scope: a synthetic toy relay's GPT-2 BPE geometry, not model inference, transfer or training.
# Replay: use tokenizers==0.21.4 with tokenizer.json from openai-community/gpt2 revision
# 607a30d783dfa663caf39e06633721c8d4cfcd7e; the script verifies the pinned file SHA-256.
# Run: python receiver_suffix_preflight.py /path/to/tokenizer.json
# Two local runs reproduced 128 fixed prefixes, 768 receiver prompts, 256 donor-twin checks,
# all 128 deliberate upstream edits caught, and actual slot index 41 in each 57-token prompt.
# Canonical SHA-256: ac3a2ec254be870f104ebaca0bacc3d4bcaa0c79353e76f8c1dd5c66bc3e909c.
# The 768 prompts are 128 linked groups, not 768 independent trials.
# Next: freeze balanced strata and count stock behavioral eligibility by family and relay
# direction before patching; preserve complete same-patch controls and hold out the novel
# family. No conclusion about GPT-2 localization or the Sophontic training procedure.
