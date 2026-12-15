# Fixed 25%: language retention after actual small-router tuning

[Exact completed job](https://github.com/techrote/GREASON124/actions/runs/49571963433/job/152639633706) · [verified paired evidence](https://github.com/techrote/GREASON124/actions/runs/49571963433/artifacts/16895439597) · source `b44dd7e6cc0a57077551336dda1695b4241fd5fe`.

The same base BF16 weights, exact 25% mask, seed 23, fixed order of 24 directional classification updates, 6,529,727,232 retained parameters, and identical 190-token literal-language evaluation. Training only touched the final output RMSNorm and two deepest expert routers. Router dimensions differ during training (100,352 trainable parameters after pruning versus 133,120 before); this is intrinsic to this comparison, not matched trainable capacity.

| Condition | Mean NLL | Perplexity |
| --- | ---: | ---: |
| Stock, earlier matched curve | 3.2067 | 24.70 |
| 25% prune-only, earlier matched curve | 3.3591 | 28.76 |
| Prune then task-tune | 3.3868 | 29.57 |
| Task-tune then prune with the fixed mask | 3.3732 | 29.17 |

Tune-first was numerically ahead by 0.0136 nats/token and on six of eight passages, but both trailed prune-only. Largest individual relative contribution favors tune-first on the short Python snippet; rematching on a new corpus/seed matters. Do not claim a general ordering winner, a language recovery, or extrapolate to full-model post-training. The separate held-out route experiments reached zero strict successful flips. See the [literal pruning curve](WARM-LANGUAGE-CURVE-RESULT.md) for comparison context. No weight release.
