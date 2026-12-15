# Exact whole-riddle LFM2-350M pilot

[Hosted run](https://github.com/techrote/GREASON124/actions/runs/49430079202) · [Fine-tuned last-block tensors, licenses and raw predictions](https://github.com/techrote/GREASON124/actions/runs/49430079202/artifacts/16830645639) · [Permanent compact log](lfm350m-direct-results.json)

The stock model was the exact pinned Liquid AI checkpoint. The two separate last-block-only copies received 36 updates each with matched initialisations, task sample order, optimizer and training scope. Evaluation used eight orientation quartets per split and no structured graph or intermediate waypoint hints. For every split, 16 proof-changing pairs and 16 proof-preserving pairs were scored. One training seed, small test slice: treat this as a verified pilot, not an estimate of asymptotic capability.

| Split | Stock strict flips | Answer-only strict flips | Paired strict flips |
| --- | ---: | ---: | ---: |
| Familiar | 0/16 | 0/16 | 2/16 |
| Familiar wording, 8–11 hops | 0/16 | 0/16 | 0/16 |
| Extra decoys | 0/16 | 0/16 | 0/16 |
| Unseen wording, short | 0/16 | 0/16 | 0/16 |
| Unseen wording, 12–15 hops, extra decoys | 0/16 | 0/16 | 2/16 |

Paired got only **4/80** strict flips in aggregate and only **2/40** complete quartets. It did not acquire robust end-to-end solving. The parallel clause curriculum is an explicit hybrid: LFM classifies a local relation, then a graph traversal executes the proof. Keep its results separate from this direct-arm comparison.
