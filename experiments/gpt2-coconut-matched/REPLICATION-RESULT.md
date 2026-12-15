# Same-seed replication and decisive-trace launch status

## Results

The [first five-arm run](https://github.com/techrote/GREASON124/actions/runs/49629030170) at `b25ab3cbb6908c70e4090a621fa7c4c89dbeac81` and the [same-seed replica](https://github.com/techrote/GREASON124/actions/runs/49636367356) at `abe8e718e49c21c982aa351f86316907e1a77e33` both finished successfully. Direct comparison of all five Actions job logs found every logged `holdout` object exactly equal per arm, including correctness, proof flips, nuisance holds, complete quartets, cue conflicts, and causal diagnostics where emitted. Seed 41, 96 updates per trained arm, batch of two quartets. This is reproducibility under the same recipe, corpus and seed, not corroboration on a new dataset or a claim of identical checkpoint bytes.

| Arm | Familiar | Lexical | Deep | Compound | Total strict proof flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 0 | 1 | 0 | 1/384 |
| Direct | 6 | 0 | 3 | 1 | 10/384 |
| Explicit trace | 2 | 1 | 1 | 0 | 4/384 |
| Latent | 1 | 0 | 0 | 0 | 1/384 |
| Latent + paired loss | 0 | 0 | 0 | 0 | 0/384 |

Only direct completed one full quartet (familiar). Latent skip interventions changed 7 of 768 answers; paired changed 8. Donor swapping transferred 0 of 2 eligible latent cases; for paired there were zero eligible cases. These counts do not support proof-transfer but the tiny eligible population limits causal inference.

Input SHA-256 is `be837b28f7e3ce92518add513c3d02e9f6c83af56149dde3b3fd1dbb2277d304` in the first run and `8f5cdaf43359727388aefe88f30c069e0946ba7e8397fd413d8a074640fd72fb` in the replica, each matching across its five arms. Source diff shows the default generates identical prompts/traces from the same offsets; two top-level JSON fields (`trace_policy: prefix`, `hold_offset: 0`) were added, so these are not byte-identical files. See [first sweep and shortcut audit](FIRST-SWEEP-RESULT.md).

## No decisive-trace result yet

[Two-arm seed-73 workflow](https://github.com/techrote/GREASON124/blob/cab5dc3aa7d43391e7918ffc5f4fd7af0e98a33d/.github/workflows/gpt2-decisive-trace.yml) is prepared for 192 updates, with decisive intermediate node and endpoint labels, held-out offset 5000, and shared matched conditions. [Run 49643923175](https://github.com/techrote/GREASON124/actions/runs/49643923175) reached runners after the deadline gate. Both arms stopped before checkout or model download. No training, checkpoint, or result. Resume only in a fresh authorized window using a new valid cutoff and the same matched controls. This two-arm test isolates paired loss within the decisive-trace condition; comparing its absolute rates to the earlier seed/budget/holdout does not isolate the effect of trace supervision. A matched prefix arm or a 2×2 is necessary to attribute a gain to trace content itself.
