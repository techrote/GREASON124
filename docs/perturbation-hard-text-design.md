# Harder perturbation stress design

The earlier structured positive control saw actual edges. This pass receives line-delimited text and must learn which direction a two-alias statement describes, or whether it is a rumour. The front end recognises the explicit synthetic alias and item spellings; literal identity matching, record boundaries and the terminal-item readout are built in. This is **not** a general prose reader, latent GPT-2, or a Sophontic replication. The text model gets the story and start query at inference; the oracle's intermediate stops are training targets only.

Each world has four disjoint, equally long routes with shuffled records, terminal assignments and answer options. Proof perturbations exchange the first destinations of two routes, preserving their lengths, degree profile, choices and word inventory. The orthogonal nuisance perturbation reverses two unverified destination claims. It leaves the proof unchanged and intentionally disagrees with the gold route in half the worlds. Randomisation changes which component is queried.

| Split | Novel factors |
| --- | --- |
| Match | New aliases and instances, 1–3 hops, familiar wording |
| Long | New aliases, 4–7 hops vs 1–3 in training |
| Decoys | Eight unverified lines rather than two |
| Unseen | Both edge phrasings absent during training |
| Compound | Long routes, extra decoys, and unseen edge wording together |

Compare untrained, paired answer loss, and paired answer loss plus explicit waypoint targets. Report strict flip/hold, entire quartet success, and accuracy on cells where the cue is wrong. Swap final states across opposite proof worlds without touching the receiving text facts; report eligibility and actual transfers (not just all patched outputs). Cap the same trained model to three state transitions as a depth control. Training and evaluation budgets match across learned arms and the inference always runs without waypoint hints.

```sh
python hard_text.py --out runs/hard-text --steps 240 --seeds 71 72 73
```
