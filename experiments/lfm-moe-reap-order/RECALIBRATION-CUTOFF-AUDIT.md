# Recalibrated 50% expert masks: evidence and confound

[Completed cutoff analysis](https://github.com/techrote/GREASON124/actions/runs/49591531290/job/152709965242) · [layer-level cutoffs and hits](https://github.com/techrote/GREASON124/actions/runs/49591531290/artifacts/16904957433) · source `e82d74abbaf82889f69d6e6dd492fd0e71c090c6`.

- Twelve replacements in five routed blocks, indexed 3, 8, 11, 20, 21; the first three are upstream of the two tuned routers.
- Activation hit tallies differed in all 22 routed blocks. The old observed-expert range was 25–32 per block, newer range 13–32. One replacement entrant had no old observations.
- The median old adjacent cut gap was 3.0% relative to the cut score. Exact cutoff equality was present only in routed block 21 (old or new). The new entrants include both near misses (0.15% below old cutoff) and far misses (up to 100%); not simply a universal exact-tie effect.
- An update downstream cannot alter an upstream forward computation on the same ordered inputs. These were archival jobs, not a deliberate within-process before/after control of token IDs and identical numeric state. Do not label the upstream mask movement an effect of tuning. A no-update repeat followed by a post-update pass on the same cached input bytes would provide the missing control.
