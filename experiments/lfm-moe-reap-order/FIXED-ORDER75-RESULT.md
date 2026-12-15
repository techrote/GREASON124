# Real 75% REAP, same retained experts before vs. after the tune

[Completed matched job](https://github.com/techrote/GREASON124/actions/runs/49559068964/job/152593473545) · [paired margins and masks](https://github.com/techrote/GREASON124/actions/runs/49559068964/artifacts/16889566084) · [original after-tune artifact](https://github.com/techrote/GREASON124/actions/runs/49552857690/artifacts/16885544713).

The prune-before arm re-used the archived stock-ranked expert IDs from prune-after, eliminating another calibration run. CI asserted that all masks, parameter counts, and scored clause identities matched. Each arm retained 2,653,469,440 of the original 8,467,856,128 parameters (68.66% total removal; 75% of routed experts, fixed active top-k). The nominal BF16 parameter payload is ~5.31 GB versus ~16.94 GB; this is calculated, not a saved checkpoint or measured warm RAM.

| 75% fixed-mask arm | Direction | Reject untrusted | Strict blind-route flips |
|---|---:|---:|---:|
| Prune, then tune | 5/12 | 2/16 | 0 |
| Tune, then prune | 5/12 | 0/16 | 0 |

The arms disagreed on **5/34 unique scored clauses** overall, so identical direction totals do not imply identical predictions. The modest rejection difference does not establish route retention or a winner. No broad conclusions about model post-training or other LFM releases follow. An additional non-floor literal-token probe will compare the same mask without tuning to stock for modest, measured language retention and warm prefilling; it is not a benchmark of interactive generation, nor another direct comparison of tuning order.
