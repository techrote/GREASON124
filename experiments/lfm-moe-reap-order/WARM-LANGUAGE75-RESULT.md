# Stock versus pruning 75% of experts: literal-language smoke

[Completed job](https://github.com/techrote/GREASON124/actions/runs/49564967276/job/152614549574) · [per-document receipts](https://github.com/techrote/GREASON124/actions/runs/49564967276/artifacts/16893575399) · source `0b68f2652817ae765bba05829ea1937be9c03235`.

Stock LFM2.5-8B-A1B-Base BF16 versus the **same untrained checkpoint** compacted using the previously captured 75% expert mask (artifact 16885544713). The adapter from that arm was not applied. Each arm runs in its own process on the same runner with the same local snapshot, stock first. Eight authored passages, 190 teacher-forced tokens scored in each arm. Timings are medians over eight distinct prefills after pilot warmup, not decoding throughput. File paging remains possible.

| Metric | Stock | Prune-only 75% |
| --- | ---: | ---: |
| Actual parameters | 8.468B | 2.653B |
| Mean token negative log likelihood | 3.2030 | 4.6333 |
| Perplexity | 24.61 | 102.85 |
| Median prefill after warmup | 8.64 s | 4.25 s |
| Process RSS after warmup | 14.33 GiB | 6.57 GiB |
| Process RSS at end | 14.59 GiB | 6.95 GiB |
| Peak process RSS, load and compaction included | 14.78 GiB | 14.84 GiB |

Loss increased on every one of the eight texts. The speed and resident footprint win is real on this host and test order, but the 4.18× perplexity penalty rules out calling the quality retained. This does not establish compute-only acceleration: asymmetric paging/cache order is not eliminated, global peak memory was not reduced while compacting in process, and no pre-compacted weights were deployed. The fixed-order router experiments separately found no winner on blind route application tasks. A 25/50/75 curve and matched tuning-order measurements on a non-floor language task are distinct follow-ups.
