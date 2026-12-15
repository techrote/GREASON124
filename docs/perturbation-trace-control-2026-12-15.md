# Riddle Lab proof-trace control: measured result

[Experiment and reproduction](../experiments/perturbation-riddle-lab/TRACE-CONTROL.md) · [Exact-run logs](https://github.com/techrote/GREASON124/actions/runs/49428866747/job/152148416282) · [Full result artifact](https://github.com/techrote/GREASON124/actions/runs/49428866747/artifacts/16827164516) · [Persistent compact results](perturbation-trace-control-2026-12-15.json)

Run at source `075c3c9204ff5f75bc849be6b4d45e8d877e4773`: all six regression tests and all three matched-seed campaigns passed execution. The default corpus was 768 train quartets and 96 quartets per evaluation split. There were 240 optimizer steps per trained arm, eight quartets per step, with matched order and initialisation within each seed. This is a learned pointer over **structured graph facts**; no prose parsing and no stock/Sophontic checkpoint were used.

| Arm | Ordinary lexical strict flips | Edge-reroute strict flips, seeds 123 / 124 / 125 |
| --- | --- | --- |
| Untrained | 192/192 each | 3 / 5 / 1 of 96 |
| Answer-only | 192/192 each | 3 / 4 / 2 of 96 |
| Answer + paired loss | 192/192 each | 4 / 1 / 3 of 96 |
| Answer + paired + explicit per-hop targets | 192/192 each | 96 / 96 / 96 of 96 |

Ordinary assignment-swap scoring is non-discriminating in this model class, even though it detected problems for the language checkpoint. A plausible confound is that the original graph topology privileges one terminal: a diffuse pointer can disproportionately flow into it. We did not isolate that mechanism. Never use the easy score as evidence of tracing.

In the held-out route-edit challenge, assignments and answer choices stay fixed while the path changes. Swapping the trained model's final pointer state between opposite worlds transferred the intended answer **192/192** times at each of the three seeds, with the receiver's facts and readout unchanged. Bypassing recurrence and reading only the start, or zeroing the state, gave 50% single-answer accuracy. Unrelated-state swaps gave 26.6–29.7% single-answer accuracy on the receiver's gold label. The causal experiment tests the deliberately scaffolded pointer; it does not identify geometric reasoning in a transformer.

**Next gate for the prose experiment:** Make an edge-reroute version of the textual generator with the same word inventory and a matched non-routing edit. Teach the next waypoint, reduce the available waypoint supervision in stages, and evaluate with no waypoint hints. Test the untrained and answer-only conditions on this harder split before investing in another headline run. The graph result does not yet show that a language model can infer the edges from prose.
