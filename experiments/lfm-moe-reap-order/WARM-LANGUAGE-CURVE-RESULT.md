# Real MoE pruning curve: literal validation with stock bookends

[Exact successful job](https://github.com/techrote/GREASON124/actions/runs/49568339395/job/152626650706) · [complete timings, masks digests and per-document scores](https://github.com/techrote/GREASON124/actions/runs/49568339395/artifacts/16895148470) · source `df9072fbb58e5f6c71462a1972e411ae1477f27d`.

Separate processes on the same hosted CPU in the row order shown. Same BF16 base, 190 teacher-forced tokens over eight held-out original snippets, same top-k. Used exact previously archived masks; no training in these arms.

| Arm | Parameters | Mean NLL | Perplexity | Median short prefill after warmup | RSS after warmup | Peak RSS (including load/compaction) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock first | 8.468B | 3.2067 | 24.70 | 4.147 s | 14.64 GiB | 14.83 GiB |
| 50% experts removed | 4.592B | 3.8246 | 45.81 | 0.353 s | 9.69 GiB | 14.86 GiB |
| 25% experts removed | 6.530B | 3.3591 | 28.76 | 0.536 s | 12.67 GiB | 14.84 GiB |
| 75% experts removed | 2.653B | 4.6331 | 102.83 | 0.234 s | 6.79 GiB | 14.82 GiB |
| Stock last | 8.468B | 3.2067 | 24.70 | 4.392 s | 14.73 GiB | 14.90 GiB |

25% removed 22.89% of total model parameters for roughly +16.5% relative perplexity on this small panel. 50% removed 45.78% for roughly +85.5%; 75% removed 68.66% for roughly +316%. Do not compare these figures to general-corpus perplexity or blind-route performance. Stock bookends had identical NLL; the first pilot independently found very similar 75% quality loss. **Speed is hardware/working-set dependent**: the first matched pilot gave 8.64 vs 4.25 seconds stock-to-75%, while this runner gave 4.15–4.39 vs 0.234 seconds. The rank within this runner is informative for that working set; the speedup multiplier is not portable and not a compute-only or decoding measure. None of these in-process pruning arms reduced load-plus-compaction peak memory.
