# Position-aware cues plus frozen LFM: preliminary result

[Exact run](https://github.com/techrote/GREASON124/actions/runs/49520567240/job/152458670145) · [readouts and clause observations](https://github.com/techrote/GREASON124/actions/runs/49520567240/artifacts/16868352850).

| Reader | Familiar cues in new constructions | Novel constructions | Reject untrusted |
|---|---:|---:|---:|
| Learned cue-relative geometry | 12/12 | 5/8 | 8/8 |
| Frozen LFM features and learned readout | 8/12 | 4/8 | 8/8 |
| Fused | 12/12 | 7/8 | 8/8 |

Cue-only and fused both got 128/128 correct proof flips/holds and 64/64 complete quartets on the new known-cue 28–36-hop sets. The fused reader did not unlock the harder route family: 7/8 missed the pre-set 90% clause gate and covers only four independently authored pairs. This suggests a possible incremental contribution from LFM features, not a validated gain. The follow-up scores the exact archived readouts (recomputing original training-only feature scales) on new held-out families and compares shuffled LFM features as negative controls. The traversal still uses a deterministic graph solver.
