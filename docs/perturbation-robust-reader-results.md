# Structured riddle reader: directional relation learning at 36 hops

[Design and evidence rules](perturbation-robust-reader-design.md) · [Implementation](../experiments/perturbation-riddle-lab/robust_relation.py) · [Exact CI run](https://github.com/techrote/GREASON124/actions/runs/49433159941) · [Artifact](https://github.com/techrote/GREASON124/actions/runs/49433159941/artifacts/16828674221) · [Persistent metrics](perturbation-robust-reader-v3.json)

Three 262,275-parameter relation classifiers, each trained from scratch on generated sentence labels, read directed declarations and reject rumour declarations. The final model votes 2-of-3, requires confidence `≥0.60` for each vote, and uses exact directed graph traversal instead of a soft terminal readout. Semantic-marker categories and their positions relative to aliases are supplied as features. Direction and trust decisions are fitted from examples. Alias identity, option syntax, and graph traversal are supplied; there is no claim of an unassisted general language reasoner.

| Evaluation | Early reader | Final flips | Final holds | Final exact paths |
| --- | --- | ---: | ---: | ---: |
| Original 8–11-hop familiar, preserved verbatim | 128/128 | 128/128 | 128/128 | 256/256 |
| Original 12–15-hop unseen wording + 16 rumours, preserved verbatim | 0–19/128 | 128/128 | 128/128 | 256/256 |
| New 18–24-hop familiar | 128/128 in first revised classifier pass | 128/128 | 128/128 | 256/256 |
| First 18–24-hop unseen-template + 32-rumour test | 2/128, 128/128, 128/128 for three initial seeds | 128/128 | 128/128 | 256/256 |
| Second 18–24-hop phrase family + 32 rumours, now diagnostic | 0/128 from first ensemble | 128/128 | 128/128 | 256/256 |
| Fresh 28–36-hop phrase family + 32 rumours, distinct data seed | Not run on prior reader | 128/128 | 128/128 | 256/256 |

The final ensemble records these perfect flip/hold/path counts in all ten tested splits, with no abstentions on those clean cases. It abstained on all 64 deliberate conflicting forks and 64 deliberate cycles, and there were zero premature answers on routes longer than three hops. The new phrase families contain known semantic constructions in new full sentences, not unseen primitives or arbitrary prose. Training templates exclude those held-out strings. The second family was inspected during design correction and is diagnostic; the last family was evaluated only in the final revision and uses its own generation seed.

The initial single-seed failure was almost entirely low-confidence abstention. A majority vote fixed that diagnostic but failed on a separate phrase family (252/256 abstentions). The final run adds inputs for which direction-marker stems appear before, between, or after the aliases, plus contrasting labeled training paraphrases. This exposed and corrected a brittle reliance on wording. Evidence is scoped to the synthetic generated grammar and these tested perturbations; it is not a proof about stock GPT-2, LFM2, or checkpoint latent geometry.

Reproduction: from `experiments/perturbation-riddle-lab`, with the pinned project dependencies, run `python robust_relation.py --out robust-results.json`. The hosted run also passed all six inherited generator/objective tests. Intermediate negative results were kept as [v1](perturbation-robust-reader-v1.json) and [v2](perturbation-robust-reader-v2.json).
