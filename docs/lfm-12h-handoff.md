# GREASON124 12-hour handoff — 2026-12-15

Scope: the LFM2-350M directional/rule transfer and the LFM2.5-8B-A1B-Base pruning-order study. Experimental GREASON124 branches only. No game integration, main merge or MoE weight redistribution. Receipts are pinned by commit and include Actions artifacts where available.

## 350M: keep the explicit verification; do not deploy a prose policy reader

- [Initial training and harder gates](https://github.com/techrote/GREASON124/blob/7489affc0e9d6819c557b4369af8691abf51ddbf/docs/lfm-clause-pass5.md): training recovered familiar constructions, not genuinely held-out wording. Check the [topology shortcut](https://github.com/techrote/GREASON124/blob/abd0df79dc4558bb56666de9d2abe9582d5705b2/docs/lfm-chain-consensus-result.md); it depends on a known single simple chain.
- [Audited 72-hop result](https://github.com/techrote/GREASON124/blob/9f8f5b4265b38d672c82162339fd3bc856935d65/docs/lfm-factorized-72-hop-result.md): 320/320 strict quartets, but a model-free marker filter duplicates the score. No demonstrated neural advantage on this route panel.
- [Known-commuting policy boundary](https://github.com/techrote/GREASON124/blob/63dfb852a50733acb8412935dccb7d17d3f2e8c2/docs/lfm-policy-order-boundary-result.md): 21/26 template quartets with constrained fusion versus 9/26 near-word baseline. The same procedure cannot score an order-sensitive amendment correctly; even supplied parity permits rather than solves the rule.
- [Standalone and paired rule comparison](https://github.com/techrote/GREASON124/blob/1f5be8c4939939a60d38fedcc6e7e3964ae9bd2e/docs/lfm-policy-rule-roles-result.md): 3/8 fresh strict pairs at best without the alternate prompt. Privileged centering can reach 6/8 but is diagnostic only.
- [Native few-shot](https://github.com/techrote/GREASON124/blob/9b98d4f90a9775ae5c9b53e5ce6fe937078df591/docs/lfm-policy-rule-native-result.md): the corrected balance-tested prompt run got at most 2/11 fresh strict pairs. Demonstrations did not rescue standalone rule interpretation.
- [Executable branching verifier](https://github.com/techrote/GREASON124/blob/7803004cf72ce98b2eb6a007ab5c6ef5ab1ac582/docs/branching-route-certificate-result.md): confirmed against 2,700 enumerated small graphs; also ran 512 successive forks without enumerating 2^512 paths. Input is a complete candidate-edge graph, not prose. The [final JSON CLI gates](https://github.com/techrote/GREASON124/actions/runs/49621323755/job/152817114354) allow explicit unresolved exits; a reachable unresolved exit refuses certification. Proved why checking a single witness path is insufficient: when an alternative terminal branch is added, the original path survives unchanged, but the verdict becomes ambiguous. If a text extractor hides a branch and fails to flag any uncertainty, the checker cannot recover it.

Minimal invocation (supply a complete candidate graph or tag unknown exits):

```sh
python experiments/perturbation-riddle-lab/route_certificate.py --facts graph.json
```

Example `graph.json`: `{"origin":"gate","terminals":["dock"],"edges":[["gate","bridge"],["bridge","dock"]],"unresolved":[]}`.

**Resume:** branch `research/lfm-endpoint-transfer`, start from `route_certificate.py` and the strict policy-boundary panels. If returning to neural extraction, use fresh disjoint templates counterbalanced for style and authority, compare a no-model cue feature baseline, and treat correct graph construction and decision as separate gates. Do not use the true counterfactual in a deployed score.

## MoE: actual BF16 compaction and honest quality/footprint estimates

- [Same-runner prune-only curve](https://github.com/techrote/GREASON124/blob/0f2cde8f83fa1fd3b56def23a5e0e9e9da5fca49/experiments/lfm-moe-reap-order/WARM-LANGUAGE-CURVE-RESULT.md): 8.468B stock, 6.530B (25%), 4.592B (50%), 2.653B (75%). Literal-token perplexity 24.70, 28.76, 45.81 and 102.83 respectively on the same eight snippets. Warm footprint shrinks. Load-plus-compaction peak does not; prefill speedup is runner/paging sensitive, not a decoding estimate.
- [Matched before/after tuning at all three rates](https://github.com/techrote/GREASON124/blob/a7ac6f3e338c7b6682cb9cf3ca480e38c9e5288a/experiments/lfm-moe-reap-order/WARM-LANGUAGE-ORDER75-RESULT.md): a tiny task-adaptation of two routers and final norm, not full-model post-training. Same masks across orders. Neither beat prune-only on the literal panel, and the order preference changed with the rate. No successful strict blind-route application demonstrated.
- [Causal recalibration control](https://github.com/techrote/GREASON124/blob/6ec76eff5a6850e04146304933d6325ccbe86731/experiments/lfm-moe-reap-order/CONTROLLED-RECALIBRATION-RESULT.md): same token IDs, repeat baseline exact, seven swaps occur only in the two updated routers. The archival upstream mask changes should not be attributed to tuning.

**Resume:** branch `research/lfm-moe-reap-order`, start with the pinned 25% fixed-mask row, add a random/frequency-only mask control and a larger normal application benchmark before claiming a useful deployment trade-off. For timing, build pre-compacted artifacts in a permitted environment and benchmark with/without file paging; current measurements are in-process experiments, not deployed products.

## Final MoE scoring boundary

The exact seven local mask replacements are verified, but their application value is **unmeasured**. The [adapter-in-runner attempt](https://github.com/techrote/GREASON124/actions/runs/49598361612/job/152734473819) prepared that control, then the runner shut down in the first scoring arm without a score. The [one-load attempt](https://github.com/techrote/GREASON124/actions/runs/49604442433/job/152756357186) timed out after 24 updates, before scoring. The [archived-mask replay](https://github.com/techrote/GREASON124/actions/runs/49617510910/job/152803425261) matched calibration token IDs but rejected the purported replayed trained state: route loss at update 24 was 1.35280, versus 1.23982 in the archive, with earlier checkpoints different too. No score claimed from any of these. If resuming this specific comparison, keep both masks and the actual three learned tensors from one calibration process together on the same authorized host; apply both masks to that exact state. Keep the checkpoint/adapter bytes out of published artifacts. Do not bypass the replay check.

## Reproduction notes

The dense weights are the pinned LFM2‑350M baseline already referenced in the fork. MoE is publisher revision `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`, exact BF16 stock source. MoE weight payloads were loaded from the publisher and not redistributed. The tool logs distinguish failed or cancelled runs from successfully scored arms. Mainline and both game projects remain untouched.
