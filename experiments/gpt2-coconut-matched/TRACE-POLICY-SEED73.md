# Matched trace-policy factorial (Draft/HOLD)

This single campaign compares a two-node prefix target to the first node that diverges under the proof splice plus the terminal node, crossed with the existing paired loss. It does not recover or replicate Sophontic's withheld recipe. Only the two target labels change across the trace axis; pairing is toggled at both levels. Stock and direct answer supervision are independent same-corpus references; the cue-only predictor always copies the first named unreliable guess and uses the same scorer.

- Fixed original GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and exact safetensors hash; each arm records actual tokenizer/model file hashes.
- Seed 73, 96 updates for each trained arm, batch two quartets, same training permutation and evaluation IDs. The 96-update budget matches the earlier successfully completed campaign for feasibility, but seed and holdout offset differ, so historical scores are not the primary control.
- Fixture preparation verifies exact cross-policy corpus identity after dropping only trace labels, unique cue-stripped proof prompts, globally unique quartet IDs, and prompt termination before any teacher trace. The model sees the same prompts without teacher traces at inference. No held-out selection or early stopping. The shared corpus and split digests are included with each score. Compare them before interpreting results.
- Per split report strict proof flips, correct nuisance holds, complete quartets and cue-conflict correctness. Count swap eligibility only when both baseline predictions in a matched opposite-proof pair were correct. Transfer counts only receiver predictions that flip to the donor answer, never a margin change. Report 0 eligible as uninformative, not a failed transfer.
- Run on standard GitHub-hosted `ubuntu-latest` in this public repository. Unique push-scoped branch and workflow, 45-minute start gate measured from launch commit, 36-minute per-job limit, no weights in artifacts.

From `experiments/gpt2-coconut-matched/`, preflight with `python trace_policy_preflight.py`. With the pinned model files placed in `$MODEL`, run each cell using `python experiment.py --arm "$ARM" --model "$MODEL" --data "results/$TRACE.json" --out "results/$TRACE-$ARM" --seed 73 --steps 96 --batch 2`. Use prefix for the stock and direct controls.

## Launch receipt

[Single campaign 49678516095](https://github.com/techrote/GREASON124/actions/runs/49678516095), exact experiment source `86b8e7d7987221815a37679a2dda96b09465adc1`. Workflow path `.github/workflows/gpt2-trace-policy-seed73.yml`. Tests before launch: executed fixture preflight, synthetic strict scoring/causal-count assertions, Python compilation, YAML parse and Bash syntax checks. Shared corpus SHA-256 `6a1cf32f1bbd2f5a8c7de521bfe476ca12d1f23b674a52f58cc9378c98949ef9`; prefix trace view `3c9abf5fcb1ea6b158cf0946c43833c7e17ec37a3a5cf0dc68fd4f295368a5e3`; decisive trace view `1d9a7059e9df5d889a5c449fa1d7328535b20190541d8617d0915da98afdf978` (canonical JSON digests, not bytes of emitted files).

At launch verification all six jobs passed the start gate and were in checkout or installing dependencies: prefix latent 153021230997, decisive latent 153021231390, prefix paired 153021231518, decisive paired 153021231513, direct 153021231504, stock 153021231353. No scores yet.

## Completed result — 2026-12-16 03:55 UTC

All six jobs succeeded. **Replacing prefix labels with decisive-node and terminal labels did not improve held-out proof following in either pairing condition.** No arm solved a complete quartet. The better nuisance-hold counts in paired arms did not come with better proof-flip counts. This is a bounded null result on one seed/grammar/budget, not a conclusion about all latent curricula or the Sophontic recipe.

In order: **familiar / lexical / deep / compound**. Each split has 48 quartets, 96 eligible proof-flip pairs, 96 nuisance-hold pairs (both predictions must be right for either pair metric), 96 cue-conflict prompts and 192 predictions. Transfer counts are numerator/eligible directed donor-receiver cases and are not four independent replication sets.

| Arm | Strict proof flips (sum /384) | Correct nuisance holds (sum /384) | Cue-conflict correct (sum /384) | Complete quartets | Swap transfer/eligible | Bypass label changes |
|---|---|---|---|---|---|---|
| GPT-2 stock | 0/0/1/0 (1) | 48/48/47/48 (191) | 48/48/47/48 (191) | 0/192 | n/a | n/a |
| Direct labels | 1/0/1/1 (3) | 45/46/46/47 (184) | 45/46/46/47 (184) | 0/192 | n/a | n/a |
| Prefix, latent | 4/0/0/0 (4) | 33/48/41/48 (170) | 33/48/41/48 (170) | 0/192 | 1/8; 0/0; 0/0; 0/0 | 116/0/27/0 |
| Decisive, latent | 1/0/0/0 (1) | 38/48/39/48 (173) | 38/48/39/48 (173) | 0/192 | 0/2; 0/0; 0/0; 0/0 | 122/0/40/0 |
| Prefix, latent + paired | 2/0/0/0 (2) | 40/48/46/48 (182) | 40/48/48/48 (184) | 0/192 | 0/4; 0/0; 0/0; 0/0 | 100/0/19/0 |
| Decisive, latent + paired | 0/0/0/0 (0) | 47/48/48/48 (191) | 47/48/48/48 (191) | 0/192 | 0/0; 0/0; 0/0; 0/0 | 2/0/0/0 |
| Cue-only | 0/0/0/0 (0) | 0/0/0/0 (0) | 0/0/0/0 (0) | 0/192 | n/a | n/a |

With pairing off the decisive-label contrast was −3 flips; with pairing on it was −2. Pairing itself reduced flips by 2 on prefix and 1 on decisive, while increasing correct holds by 12 and 18 respectively. Near-constant outputs can score well on holds without proof tracking. Every latent arm had **zero** eligible swaps outside familiar language; 0/0 is uninformative. The sole recorded transfer (prefix latent, familiar-6, depth 5, index 0) changed [No, Yes, Yes, Yes] to [Yes, Yes, Yes, Yes], identical to bypass. The original receiver margin was −0.0029068; the reverse transfer did not occur. Feedback can change labels, but this case does not establish transfer of proof content, and a same-proof/nuisance or shuffled-donor sham was not part of this campaign.

### Reproducibility and custody

Independently downloaded and hash-checked all six original ZIPs, replayed the exact score function on 24 raw per-quartet split files, and matched each per-split summary and the cue-only predictor exactly. Split IDs, depths, labels and nuisance cues match across archives. Re-executed exact fixture preflight: reconstructed byte-identical match.json, unique cue-stripped proofs and 576 unique IDs (384 train, 192 held out); raw input file SHA-256 prefix `1c9e17ad68c15fb5924b5f694805e8708b87e0c129bda00c3570907ed745dc52`, decisive `2f4a6a92dba54b2fb793987f9d5d51340bae19eb13ac4c06ab2188addc4210e6`. All six model/tokenizer file manifests were identical (model bytes `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`). Trained arms had 96 updates, batch 2, and 14,177,280 trainable parameters. No training checkpoint weights were uploaded.

Each ZIP contains summary.json, match.json, model-files.sha256 and the four raw split files.

| Arm | Original artifact | Outer SHA-256 |
|---|---|---|
| prefix-latent-paired | [16947096885](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16947096885) | `e941d791fc62e50d8daa9c84f3e1e6f4a47a4116bd496d5252ad90ffb6b5ac86` |
| prefix-latent | [16946068068](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16946068068) | `f5e731765028371a2a563867649beed999ec4287adaab711f62398f978a64f71` |
| decisive-latent-paired | [16946062401](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16946062401) | `ca1f03632b1ad861542e6433dcbe814040314a7e3a4bd6f10730f67e78d60fba` |
| prefix-stock | [16945760833](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16945760833) | `8a30415af5c5ab61ce4c2f84ccee2221a96fa72f48e80908d7f0c7c0772a28a3` |
| decisive-latent | [16944534515](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16944534515) | `6c93fcc2ec3cbf6629a24178c81020438111e4bdc92e6b89cbc83644670acb0d` |
| prefix-direct | [16943369632](https://github.com/techrote/GREASON124/actions/runs/49678516095/artifacts/16943369632) | `4888b4d6bfd1da1d10e4dd9d7e2ec1cc3dacb1191d1d4dc7a5d2d312ac91eb3d` |

**Disposition:** no duplicate launch. For any future causal study, first predeclare a behavioral gate that produces enough correct opposite-proof donors on a fresh split. Require bidirectional transfer to beat same-proof, shuffled-donor and bypass controls; keep proof flips, nuisance holds and complete quartets separate. Longer training alone would not fix a causal assay with no eligible examples.
