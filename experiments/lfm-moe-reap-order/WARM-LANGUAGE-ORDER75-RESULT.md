# Fixed 75% pruning: paired tuning order completed

[Successful isolated 75% job](https://github.com/techrote/GREASON124/actions/runs/49591287785/job/152709087976) · [full evidence](https://github.com/techrote/GREASON124/actions/runs/49591287785/artifacts/16904599943) · source `d25c048e43675c377561118fc0ee6411f78c6fab`.

Both arms use the same BF16 checkpoint and fixed 75% exact expert mask (2,653,469,440 retained parameters), seed 23, same 24 examples/updates, same active top-k and 190 literal-language held-out tokens. These are narrow router/output-norm updates with 34,816 vs 133,120 trainable scalars, not full fine-tuning. Workflow verified the seed, mask digest, parameters, revision, update count and token count match as expected. The separate, previous interrupted multi-rate job contributes no 75% tuned result.

| Share of experts removed | Prune only | Prune then tune | Tune then prune |
| --- | ---: | ---: | ---: |
| [25%](WARM-LANGUAGE-ORDER25-RESULT.md) | 28.76 | 29.57 | 29.17 |
| [50%](WARM-LANGUAGE-ORDER50-RESULT.md) | 45.81 | 46.72 | 48.39 |
| 75% | 102.83 | 105.77 | 114.21 |

Metric: literal-token perplexity (lower is better); stock 24.70. Values are on the same eight passages, not independent evaluations of one another. For 75%, prune-first beats tune-first on seven of eight passages, by 0.0767 nats/token pooled; the sign survives leaving any one document out. Prune-only still beats both. All calibrated prune-and-tune route variants previously got zero strict flips in the blind task. The direction of the order effect is not stable across rates. This is a measured trade-off on one narrow task adaptation and one small panel, not a recommendation to prune aggressively or to apply this order to a different model.
