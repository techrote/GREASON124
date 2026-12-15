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
