# Graph interchange preflight (2026-12-16)

Run `node graph_preflight.js` for JSON assertions and metrics; run `node graph_preflight.js --fixtures` to export JSON with input and gold kept in separate fields. No training, model, package download or hosted CI is needed. Both entry points were executed in a local JavaScript isolate; the scoring output reproduced exactly.

The seed-73 trace-policy factorial ([run 49678516095](https://github.com/techrote/GREASON124/actions/runs/49678516095)) had 0/192 complete quartets in every arm; decisive+latent+paired had no eligible swaps. This preflight instead validates a synthetic causal task with guaranteed flip and hold cases. It does not reinterpret that previous result.

## Construction and controls

Each graph has two parallel chains and a disconnected cycle. An internal directed 2-edge switch exchanges successors, preserving the entire endpoint-token multiset separately in tail and head roles, and changing reachability from the queried chain start to the queried target. Every quartet crosses switch status with an independent binary polarity cue. Both members share an edge ordering; a mirrored row-order copy transposes just the two switch rows. That matched orbit gives an exact empirical 50% accuracy ceiling to any function of either tested no-binding view: ordered tails **or** ordered heads, plus full cue, multisets by role, and the positional masks of both queried names in both columns. Neither projection can reconstruct the erased non-query endpoint pairing. Bag+cue also balances exactly. This does not bound edge-aware order shortcuts or a joint view of both columns. Do not give a model labels, case IDs, paired candidates together, or latent port annotations as input. Keep mirrored copies as one paired statistical unit.

Per split there are 48 graph families, 96 order-specific quartets, and 384 prompts. Vocabularies are disjoint by split and family. Upstream/downstream segment length and disconnected cycle length vary from development (1/1/3) to held-out A (2/2/4) and B (3/1/5); all splits share the twin-chain/switch grammar. These are held-out topology variants, not independently sampled graph mechanisms. Future checkpoint comparisons should add counterbalanced decoy motifs, cut depths and genuinely different graph families.

| Observable control, per split | Strict flips | Nuisance holds (raw / correct) | Full quartets |
| --- | ---: | ---: | ---: |
| Independent graph traversal | 192/192 | 192/192 / 192/192 | 96/96 |
| Bag+cue / tail-order / head-order | 0/192 | 192/192 / 96/192 | 0/96 |
| Cue only | 0/192 | 0/192 / 0/192 | 0/96 |

A strict flip requires both graph-counterfactual answers to be right. A raw hold is output invariance under cue change; a correct hold additionally requires both outputs to be right. Full quartet requires all four predictions correct. Every negative has 192/384 pointwise accuracy.

## Interchange controls

Causal state is the two-bit reachability vector at the ordered cut. For each base prompt, compute donor state upstream with either original or mirror query, crossed with both donor cues; apply it to the unchanged base bridge and downstream graph. Independently verify expected answers by full-graph traversal with the donor query. All 1,536 directed cases per split are eligible by construction: 768 intended flips and 768 intended holds; these include cue and row-order repetitions, not independent data points. Donor-order shuffling is seeded independently and stays within each base.

| Abstract mechanism | Correct flip (dev / A / B) | Correct hold (dev / A / B) | Correct total (dev / A / B) |
| --- | ---: | ---: | ---: |
| Aligned cut replacement | 768 / 768 / 768 of 768 | 768 / 768 / 768 of 768 | 1536 / 1536 / 1536 of 1536 |
| Wrong-port replacement | 0 / 0 / 0 of 768 | 0 / 0 / 0 of 768 | 0 / 0 / 0 of 1536 |
| Shuffled donors | 383 / 383 / 384 of 768 | 383 / 383 / 384 of 768 | 766 / 766 / 768 of 1536 |
| No replacement | 0 / 0 / 0 of 768 | 768 / 768 / 768 of 768 | 768 / 768 / 768 of 1536 |

This is a symbolic analogy to the aligned base/donor counterfactual of [Geiger et al., ICML 2022](https://proceedings.mlr.press/v162/geiger22a.html), not IIT on a neural model, evidence for a latent circuit, or a claim that Sophontic uses IIT. Wrong ports are a deliberately anti-aligned contrast, not a chance baseline. A model experiment would additionally record checkpoint eligibility (correct base and donor, plus counterfactual disagreement for the flip measure), including coverage against all construction-eligible cases rather than silently dropping failures. Preregister the representation, checkpoint, cue-resistant margins, and held-out sets before model intervention.
