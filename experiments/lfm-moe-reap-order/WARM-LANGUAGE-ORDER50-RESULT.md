# Fixed 50%: tuning order and literal continuation

[Partial multi-rate job](https://github.com/techrote/GREASON124/actions/runs/49578121963/job/152661699671) · [uploaded JSONs](https://github.com/techrote/GREASON124/actions/runs/49578121963/artifacts/16902712694) · exact source `5393749f7cf724199da2c983cb48ef7210c02b47`.

Both 50% arms finished all 24 updates and all 190 tokens before the multi-rate job stopped in the 75% tune-first training arm, after logged step 16. No 75% language-order result was generated here. The final across-arm assertion was not reached; the 50% log summaries independently show matching model revision, seed, mask hash, 4,591,598,336 retained parameters and token count.

| Method | Mean NLL | Perplexity |
| --- | ---: | ---: |
| Prune-only (matched quantification run) | 3.8246 | 45.81 |
| Prune then task-tune | 3.8442 | 46.72 |
| Task-tune then prune with fixed expert mask | 3.8794 | 48.39 |

Prune-first was better by 0.0352 nats/token, the opposite direction to the small difference at 25%. Each won four of eight documents; single-document omissions kept the aggregate sign, but the short code passage accounts for 5.43 of the full 6.69-nat gap. Both orders remained behind prune-only on these text samples. Route application still has zero strict wins from the separate initial route evaluation. This does not establish a general recipe, and it is not evidence about fully tuning all parameters.
