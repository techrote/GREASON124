# 2026-12-17 — archived REAP cutoff sensitivity

**Claim:** in the matched LFM2.5-8B-A1B-Base calibration archive, late-router score ranks changed, but some post-update mask picks are solely tie-breaking among experts the calibration never selected. All rows below are offline analyses of retained evidence, not language, application, or throughput results.

- Producer [49595292471](https://github.com/techrote/GREASON124/actions/runs/49595292471), source `60da709800c637b8e84d04055b4ef55a6e64eb96`. Pinned checkpoint `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`, token-ID digest `687768ef95f7cf9a0f8d2ce3ca36cd4cee0bc05ac71fd1b7e35f5117e738b9b1`, same 32 ordered calibration texts, 24 updates, 22 routed blocks × 32 experts. [Original ZIP](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320) SHA-256 `e24d80176c227de259a9f9fab1d40515c9f9ff49da040095381a010ffce60382`; decoded JSON `a6ee0afbe2ffede18300aae814c109aeb97d9339127a328d9d2a15839792983d`. The ZIP does **not** contain trained tensors; checkpoint.txt is a snapshot path, not a checkpoint.
- Reopened [historical cutoff ZIP](https://github.com/techrote/GREASON124/actions/runs/49591531290/artifacts/16904957433), SHA-256 `66658858c6093c0ef984ef8d939fa483a5f7c4376132386814fe70d43cf27950`. It contains cutoff/entrant summaries, not complete paired score vectors. It still shows 12 replacements (including 3 upstream blocks) and changed hit counts in all 22 blocks across the unmatched jobs. That is not evidence of a training effect in those upstream blocks.
- [Cancelled 25% run](https://github.com/techrote/GREASON124/actions/runs/49687447923) still has zero artifacts. No rerun, model load, or new action. No NLL, PPL, app/no-model, speed/memory or held-out mask stability result here.

## Results

All 66 retained masks reproduce exactly with the producer's descending conditional score and stable ascending expert-ID tie-break. Initial/repeat receipts are exactly equal, and post-update block scores/hits are unchanged at blocks 0–19. Matched late blocks:

| Keep | Routed block | Swaps | Experts with nonzero hits, before → after | Post cutoff gap | Entering experts with zero post hits |
|---|---:|---:|---:|---:|---|
| 16 (recorded 50% cutoff) | 20 | 4 | 28 → 16 | 0.86426330 | none |
| 16 (recorded 50% cutoff) | 21 | 3 | 29 → 15 | 0 | 0 |
| 24 (offline 25% rethreshold) | 20 | 5 | 28 → 16 | 0 | 3, 6, 10, 16 |
| 24 (offline 25% rethreshold) | 21 | 5 | 29 → 15 | 0 | 1, 2, 12, 15, 17 |

At k=24, 8 of 16 tied zero-score experts occupy retained slots in block 20, and 9 of 17 in block 21. Nine of the ten entrants have no post hits. Three of those (20/16 and 21/2,17) were never seen at either point; the only post-observed entrant (20/1) rose from 114 to 2,097 hits. At k=16 block 21 only one retained slot is tied; entrant 0 went from 307 hits to none. These counts are conditional on these calibration inputs. Zero hits does not mean the expert stays unused on other text. The 25% rethreshold uses the same full-model score vectors as the 50% report; it is not a result for the cancelled 25%-pruned inference campaign.

## Reproduction and stability

```sh
python archived-cutoff-sensitivity-dec17.py /path/to/github-actions-artifact-16907087320.zip > result.json
```

Two independent executions produced identical output SHA-256 `2d097200b4586a0928014fa36273e6006094748fb3bffbae3cad529c6f718000`. Reader verifies coding convention, original ZIP, token-ID digest, dimensions, counts, frozen upstream and untrained repeats; duplicate mask ID, invalid route order and a nonzero score for zero hits are rejected. An independent read gave the same exact masks and entrant counts.

For the weakest retained score a and strongest dropped score b, the infimum uniform additive L-infinity radius for a swap is (a−b)/2; equality depends on tie-breaking. For m swaps, compare the m-th weakest retained and m-th strongest dropped. The script exercises constructive smaller/larger perturbations with nonnegative scores and positive affine rank invariance. The analogous one-swap independent relative perturbation radius is (a−b)/(a+b) when positive; these deterministic radii are **not** sampling uncertainty or p-values. Initial 50% cut gaps for blocks 20/21 were 0.11187575/0.11398791. The old-score minimum additive displacement to make the *specific* new masks possible was 0.96608017/1.61242116. Related method: [REAP authors, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed93b2b5722acc2341d421b8916404a1-Abstract-Conference.html); their benchmark results do not qualify this model.

**Next bounded step:** stage route coverage before another large scorer job. Predeclare disjoint calibration folds/domains, exact token digests and trained-state identity; retain per-row weighted activation sums and hit counts (not raw text) so leave-one-document-out masks can be rebuilt from the ratio of sums to hits, rather than averaging per-document means. Log zero-hit tie slots and overlap between masks for each fold. Only then spend remaining budget on identical held-out inputs: no-prune null, fixed/recalibrated 25% on one state/load, NLL/PPL, no-model app control, resource measurements. If archive state remains missing use one new state with mandatory stage receipts; do not substitute an inferred checkpoint or retry the previous monolith.
