# Exact archived four-block adapters: acquisition and transfer audit

[Exact job](https://github.com/techrote/GREASON124/actions/runs/49504235348/job/152402146002) · [per-example results](https://github.com/techrote/GREASON124/actions/runs/49504235348/artifacts/16860159616).

| Test | Stock | Archived trained |
|---|---:|---:|
| Familiar training formulations | 68/128 | 77/128 |
| Familiar grammar, new entities | 63/128 | 66/128 |
| Familiar grammar, shuffled answer positions | 66/128 | 68/128 |
| Familiar grammar, both changes | 66/128 | 62/128 |
| Trigger-order family | 27/48 | 26/48 |
| Reverse-record family | 23/48 | 25/48 |

All strict construction scores were zero. Loading the archived adapters also repeated the previous untouched-family scores exactly. The primary failure is now **weak acquisition**, not a learner that mastered its own examples and only lost the skill on transfer. The next pilot removes fixed answer letters entirely, trains a shared score for the two candidate roles, and gates on measured acquisition before interpreting the separate name and family holdouts. No replay of the prior blind formulations.
