# LFM clause paraphrase contrasts: transfer gate not met

[Exact hosted run](https://github.com/techrote/GREASON124/actions/runs/49439683612) · [Verified trained block, original attribution and observations](https://github.com/techrote/GREASON124/actions/runs/49439683612/artifacts/16832777485) · [Permanent compact receipt](lfm-clause-pass5.json)

The 128-update run compares pinned stock LFM2-350M, the exact pass-4 warm start, and the new last-block-only clause fine-tune. It trains on 12 paired paraphrase constructions and explicit confirmed/unverified contrasts. The two added, independently frozen 64-quartet sets use different prose families and data seeds, 28–36 hops, two candidate terminals, and 32 rumours. No exact confirmed lines from these families or the previous new blind36 set enter training.

| Route set | Stock strict flips | V4 strict flips | V5 strict flips |
| --- | ---: | ---: | ---: |
| Earlier alternate wording, 12–15 hops | 0/64 | 0/64 | 64/64 |
| Original 28–36-hop development set | 0/128 | 128/128 | 128/128 |
| Prior new blind 28–36-hop set | 0/128 | 0/128 | 0/128 |
| Independent 28–36-hop A | 0/128 | 0/128 | 0/128 |
| Independent 28–36-hop B | 0/128 | 0/128 | 0/128 |

V5 also retained 64/64 flips and holds on each of the six earlier passing splits. On both independent long sets every parsed graph was rejected for conflicting edges. At the fact level, V5 classified 2/6 confirmed lines correctly in A and 4/6 in B, the same totals as V4, with different mistakes. All eight unique rumour forms in each set were correctly rejected by both V4 and V5. The limiting step is **direction under unfamiliar confirmed wording**, not rumour rejection, context budget, or graph traversal. The clauses enter LFM one at a time, so this experiment does not measure native long-context proof computation.

Compare the [structured-reader result](https://github.com/techrote/GREASON124/blob/a49d7df6f17269b4546c39cc0cf4a69e8f8d350d/docs/perturbation-robust-reader-results.md), which passed its independent 36-hop challenge, and the [whole-riddle LFM pilot](https://github.com/techrote/GREASON124/blob/9b04412c635db2db497ca737a847098543037699/docs/lfm350m-direct-results.md), which reached 4/80 strict flips with paired loss. Stop automatic runs on this frozen-last-block/prompt setup: additional replay risks fitting each known sentence family instead of improving transfer. A successor should change the representation or trainable scope and first demonstrate high independent *clause-level* direction accuracy across construction families; only then run the long-route gate again.
