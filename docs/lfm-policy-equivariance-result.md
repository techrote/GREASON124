# Frozen LFM policy binding with controlled views

[Completed job](https://github.com/techrote/GREASON124/actions/runs/49564795943/job/152613930579) · [receipts](https://github.com/techrote/GREASON124/actions/runs/49564795943/artifacts/16893336588) · source `96d199e87d9644573c372c19d67c98561dbf954b`.

Nine training templates; 26 held-out policy templates across five families. Each template is tested as a quartet crossing assignment and mention order. The object is to bind an authorization policy to one source, not to navigate a route or exercise an application. The reports are not part of the scorer.

| Complete held-out quartets | Near-position cues | Frozen LFM2‑350M | Fusion |
| --- | ---: | ---: | ---: |
| Raw | 9/26 | 4/26 | 12/26 |
| Identity-odd | 9/26 | 12/26 | 14/26 |
| Identity-odd + two clause orders | 9/26 | 18/26 | 21/26 |

First-source and no-policy baselines passed zero quartets. With four views, fusion beat LFM-only on novel context (6/6 vs 3/6) and conditional voice (4/4 vs 3/4), but lost on negation scope (3/6 vs 4/6). Reordered metadata tied (5/6), as did conditional exclusion (3/4).

**What is learned and what isn't.** Positive evidence that frozen activations carry a useful cue beyond the specific nearby-word baseline in these fixtures. Identity names are canonicalized even on the held-out panel. The transformation enforces sign change on a name swap and invariance to exchange of the two semicolon clauses. For the four-view scorer a whole quartet is consequently one independent sign decision, not four independent successes. Performance pertains to these independent policy clauses only. In a last-amendment-wins policy, swapping amendments must change the answer; averaging erases that ability by construction. Do not apply the transform without an independently justified order-invariance condition. No evidence here of a causal native reasoning circuit.
