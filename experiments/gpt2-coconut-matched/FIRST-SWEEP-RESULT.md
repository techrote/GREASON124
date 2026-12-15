# First matched stock GPT-2 and COCONUT-style sweep

[Completed five-arm run](https://github.com/techrote/GREASON124/actions/runs/49629030170) · [matched evidence with teacher-prefix strata](https://github.com/techrote/GREASON124/actions/runs/49636189849/artifacts/16925355813) · exact source `b25ab3cbb6908c70e4090a621fa7c4c89dbeac81` · same dataset SHA-256 `be837b28f7e3ce92518add513c3d02e9f6c83af56149dde3b3fd1dbb2277d304` per arm.

| Arm | Familiar wording | Unseen wording | Longer proofs | Combined stress |
| --- | ---: | ---: | ---: | ---: |
| Stock GPT-2 | 0/96 | 0/96 | 1/96 | 0/96 |
| Direct answer supervision | 6/96 | 0/96 | 3/96 | 1/96 |
| Text trace supervision | 2/96 | 1/96 | 1/96 | 0/96 |
| COCONUT-style | 1/96 | 0/96 | 0/96 | 0/96 |
| COCONUT-style + paired loss | 0/96 | 0/96 | 0/96 | 0/96 |

Numbers are strict flips: both sides of an opposite-answer pair have to be right. Only direct supervision solved a complete quartet (one familiar example). All compared trained arms used the same exact stock checkpoint, last two blocks/final norm, seed 41 and 96 updates. They are matched by updates/examples, not FLOPs. The paired loss had no observed transfer benefit in this setup.

The supervised trace exposed the first two route states. In 50 of 192 held-out quartets (100 flip pairs), a proof splice changed this prefix; across these 100 pairs the latent arm got one strict flip, paired arm zero. Both got zero across the other 284 pairs. Bypassing feedback changed 7/768 binary decisions for ordinary latent and 8/768 for the paired arm. The ordinary latent arm had just **two** eligible donor-world transfers and transferred zero, and the paired arm had **zero eligibility**. This is a floor-limited diagnostic, not proof that well-trained latent feedback cannot matter. Inputs were constructed to match word bags; other shortcuts remain possible if a model never learns the task.

The first launch stopped at a cycle-detector bug in fixture validation, before training. The corrected five-arm matrix completed; no failed run was counted as a score. A fair next controlled comparison is to make both trace checkpoints outcome-relevant, budget more updates for both latent arms, and keep fresh lexical/depth transfer frozen; this changes the training intervention and is not a seed-only replication.
