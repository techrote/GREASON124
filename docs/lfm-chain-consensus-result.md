# Chain-consensus decoder recovers some long routes but is not generally qualified

[Exact job](https://github.com/techrote/GREASON124/actions/runs/49525658592/job/152476395618) · [full evidence](https://github.com/techrote/GREASON124/actions/runs/49525658592/artifacts/16870669187).

| Frozen evidence with identical chain decoder | Known-cue diagnostic complete quartets | Novel semantic diagnostic complete quartets | Further untouched wording complete quartets |
|---|---:|---:|---:|
| Relative cue geometry | 0/64 | 1/64 | 0/64 |
| Frozen LFM | 62/64 | 4/64 | 63/64 |
| Fusion | 64/64 | 64/64 | 0/64 |
| Three shuffled-feature controls, each | 0/64 | 1/64 | 0/64 |
| Direction scores set to zero | 0/64 | 0/64 | 0/64 |

The first two route families use new graph seeds but previously inspected language. The third family is independent language. For the first two, independent edge acceptance was fragile; summing direction margins across the trusted undirected chain made the fused signal useful. For the third, fusion broke all query components (missing terminal), while LFM features alone did not. Both frozen-LFM-only and fusion rejected all 16 injected forks and all 16 injected cycles per split, though the third split's fused cycle rejections occurred while the base parser was already missing a terminal. Do not call that independent cycle qualification.

This is a deliberately restricted topology prior: it assumes a single simple undirected query chain ending twice at labelled alternatives, exactly as in this benchmark. It abstains rather than answering on other topologies, and does not establish general-purpose graph or latent reasoning. Follow-up crosses independently sourced trust and direction scores with a third, no-direction control, then tests 42–56 and 58–72 hop routes with new confirmed and untrusted phrasings.
