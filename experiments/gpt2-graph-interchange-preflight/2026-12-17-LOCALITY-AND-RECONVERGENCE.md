# 2026-12-17 — locality audit and reconvergent gate

**Starting point:** graph preflight `a9f8690024ded7a7d736972ec7e84f8c8768a7b9`, and the published six-arm seed-73 receipt `78ff84146285446924a1d23f1b43e2b72abec7f1` / [successful run 49678516095](https://github.com/techrote/GREASON124/actions/runs/49678516095). Every arm previously had 0/192 complete quartets; no latent arm had eligible swaps outside familiar language. Those are the prior findings, not rerun training here.

## Why lengthening the old chains is insufficient

```sh
node graph_preflight.js --fixtures > /tmp/greason-graph-fixtures.json
node locality-audit.js /tmp/greason-graph-fixtures.json
node reconvergent-control.js
```

The locality audit retains query/target, cue, endpoint-role multisets, query/target positional masks for every row, and full edge binding only within radius r in the forward query and backward target neighbourhoods. A saturated collision counter gives the best possible **in-fixture** point score for that view; it is not a learned probe or an out-of-sample score.

| Old split | Last radius with all fibers balanced | First radius with full separability | Correct ceiling at transition |
|---|---:|---:|---:|
| Development | 1 | 2 | 192/384 → 384/384 |
| Held-out A | 2 | 3 | 192/384 → 384/384 |
| Held-out B | 1 | 2 | 192/384 → 384/384 |

In particular, a longer query-side chain does not guarantee a harder task when the other side exposes the switch. Name collision counting conditions on exact observed views and only describes this corpus. It does not demonstrate that a short-context GPT-2 finds a general shortcut.

## New symbolic control

A live root forks into two channels and they reconverge at an AND gate. A disjoint input root feeds complementary routes and a second merge gate (decoy output). Each channel has two independent switch stages. Each minimal edit swaps two internal successors, keeping endpoint-token bags and query-name masks matched. The live root has outdegree two and the target indegree two; no relabeling makes these simple twin chains. This has different semantics too: plain reachability/OR cannot certify both arrivals.

**Primary adverse comparison:** hold every downstream edge byte-for-byte fixed; vary exactly one early switch, reuse both cues and independently reverse each of the four paired switch rows. Orbit copies and two candidate contrasts are not independent replications. Oracle 256/256 strict flips, 128/128 quartets; a final-edge decoder 0/256; either one-port decoder 128/256; OR 0/256. A zero-offset opposite-cue pair is not a proof flip. Additional dev/holdout namespaces in the harness are label/row-order holdouts, not distinct mechanisms.

**Secondary contrast set:** vary late switches at fixed early wiring with all four early settings crossed. Per namespace: 576/576 full quartets; left-only or right-only 384/576, OR 192/576, final-edge shortcut 144/576. The sampled contrast orbit is balanced within the projected bag/single-role fibers; repeated positives from separate contrasts do not imply balance in unique four-state prompts (AND has one positive and three negatives).

**Interchange:** the cut state is the pair at P,Q and the downstream gate stays fixed. In each secondary namespace, symbolic aligned replacement passes 4,608/4,608 flips and 4,608/4,608 holds. No replacement passes 0/4,608 flips; replacing one port passes 2,688/4,608. Swapping ports is not a negative control for symmetric AND. Copying the donor label would pass if its queried output were always T, so the decoy Z-label copy control passes only 2,304/4,608 flips and 2,304/4,608 holds. These counts belong to the specified secondary weighting, not to the unique four-state prompts. Inspired by [Geiger et al. 2022](https://proceedings.mlr.press/v162/geiger22a.html); no neural IIT experiment and no claim about Sophontic training.

**Next gate:** don't launch training from symbolic results. First build balanced, model-readable text with names/token lengths matched within intervention slots, freeze a held-out mechanism rather than another relabeling, and measure unpatched stock performance against both minimal early contrasts. Count correct bidirectional donor/receiver coverage by distinct families. If natural eligibility is near zero, pivot to a calibrated short-format or grounded prefix primer with an exact matched direct baseline; do not score 0/0 as no effect and don't optimize against the held-out prompts. Test decoy-query label copy, no patch, same-proof donor, and a genuine shuffled-state null before any neural inference claim.
