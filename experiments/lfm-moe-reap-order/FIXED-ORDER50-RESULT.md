# Real 50% REAP fixed-mask and recalibrated comparison

[Three completed fixed-mask arms](https://github.com/techrote/GREASON124/actions/runs/49509275182/artifacts/16868390564) · [recalibration and fixed-mask verification](https://github.com/techrote/GREASON124/actions/runs/49520339167/job/152457855925) · [recalibration artifact](https://github.com/techrote/GREASON124/actions/runs/49520339167/artifacts/16871875357).

| Actual 50% condition | Direction correct out of 12 | Untrusted rejection out of 16 |
|---|---:|---:|
| Prune only | 4 | 0 |
| Prune then tune | 6 | 0 |
| Train then apply original mask | 5 | 0 |
| Train then recalibrate and prune | 5 | 0 |

All conditions had zero strict blind-route flips. The isolated completion verified identical retained IDs for the first three completed arms; all retained 4,591,598,336 parameters. Recalibration replaced 12 retained experts across five of 22 routed layers (including changes outside the two directly tuned routers). That fact alone does not attribute those earlier mask changes to learning: the calibration included sparse observations and potential score ties or numeric sensitivity. An offline cutoff-margin/coverage analysis should distinguish a rank change with evidence from a selection change near the cutoff. Recalibration did not improve the measured behaviour. Pruning order changed no broadly usable task score on this floor. The next stock gate uses exact completion tasks with a preset minimum stock accuracy before interpreting a retention comparison.
