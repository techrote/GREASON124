# 2026-12-18 — Full-square early-switch gate (Draft/HOLD)

Start: `58c38088e0c40329d78b6972885271382feb56f2`. The [six prior jobs](https://github.com/techrote/GREASON124/actions/runs/49678516095) are still marked successful; prior independent six-arm rescoring is recorded at `78ff84146285446924a1d23f1b43e2b72abec7f1`. This wake did not recover raw ZIPs from the connector or independently re-score them again. No new training or inference was run.

An independent read-only audit found that the primary byte-identical-downstream fixture only compares states 01 or 10 with 11. XNOR perfectly impersonates AND on those three states. The earlier secondary suite varied different switches and included 00, so this does not invalidate the separate reported controls, but it does invalidate the early-only assay as a sufficient eligibility check.

Run `node early-full-square-gate.js` (source introduced at `dd0d50e325f635cf0cdd78423dc810d1ce226706`). The self-checks confirm that each edge of the four-state square changes just one early switch, downstream rows remain byte-identical, and both cue values are crossed. Require strict flips 01→11 and 10→11 **and** the expected-negative holds 00→01 and 00→10. Score all eight prompts per complete family; don't settle for an overall point accuracy, because the square contains six negatives and two positives.

| Symbolic model | Correct flips / 256 | Correct negative holds / 256 | Complete ordered families / 64 |
|---|---:|---:|---:|
| Graph oracle | 256 | 256 | 64 |
| XNOR | 256 | 0 | 0 |
| Left-only or right-only | 128 | 128 | 0 |
| OR | 0 | 0 | 0 |
| Downstream-only | 0 | 192 | 0 |
| Always No | 0 | 256 | 0 |

These are 512 distinct raw prompts in this representation, but only four route families after quotienting the 16 presentation-order copies per family. Even the four are variants of a single underlying mechanism, not replications. No GPT-2 ability or hidden-state transfer follows from this check.

**Next:** lock the full-square natural-prediction gate before considering training or patching. Freeze token-slot lengths and a truly distinct held-out mechanism before testing stock, keep same-proof and shuffled-state shams, and count donor/receiver coverage after grouping semantic duplicates. With few naturally correct families, report the sparse coverage and pivot to shorter grounded text; do not pad the intervention denominator with row permutations or interpret 0/0.