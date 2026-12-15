# Actual 25% REAP fixed-mask before/after diagnostic

[Exact job](https://github.com/techrote/GREASON124/actions/runs/49503253483/job/152398791558) · [results + masks](https://github.com/techrote/GREASON124/actions/runs/49503253483/artifacts/16862464433) · [unpruned controls](ROUTER-CONTROL-RESULT.md).

| Real checkpoint arm | Confirmed-clause direction A/B | Untrusted rejection A/B |
|---|---:|---:|
| Prune only | 1/6, 3/6 | 1/8, 1/8 |
| Prune then tune | 0/6, 0/6 | 6/8, 6/8 |
| Tune then prune with identical mask | 0/6, 1/6 | 6/8, 6/8 |

The workflow asserted identical retained expert IDs in every routed layer, same parameter count of 6,529,727,232, seed, training examples and update count. Trainable router dimensions necessarily differ during optimization before vs after removal. No arm reached a useful blind route score; one order did not convincingly beat the other. Direction showed no improvement and may have regressed even as trust classification improved. This does not predict equivalent full post-training or general retention. Next comparison doubles per-layer removal to 50% and adds a *separate* post-tune recalibrated selection arm.
