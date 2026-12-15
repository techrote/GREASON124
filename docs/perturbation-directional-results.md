# Directional stress, extended to 15 hops

[Hosted run](https://github.com/techrote/GREASON124/actions/runs/49429824460) · [Full results](https://github.com/techrote/GREASON124/actions/runs/49429824460/artifacts/16828286024) · [Persistent measurements](perturbation-directional-results.json)

The first hard-text pass revealed a shortcut: the untrained reader could use undirected connectivity because each component had a single candidate terminal. In the corrected challenge, two branches share a start. Reverse their arrows so one leads outward and the other inward, and vice versa. Both variants have the same unordered edges, word bag, item bindings, answer choices and candidate path lengths. The rumour ordering changes independently. Familiar training routes are 1–3 hops; the long familiar test is 8–11, and the compound test is 12–15 with 16 rumour lines and unseen phrasing.

| Condition | Direction-blind | Paired answer loss | Paired + waypoint targets |
| --- | ---: | ---: | ---: |
| Familiar wording, 8–11 hops | 0/128 each seed | 128/128 each seed | 128/128 each seed |
| Extra rumours, familiar wording | 0/128 each seed | 128/128 each seed | 128/128 each seed |
| Unseen wording, 1–3 hops | 0/128 each seed | 0 / 30 / 0 of 128 | 0 / 14 / 0 of 128 |
| Compound: 12–15 hops, new wording, extra rumours | 0/128 each seed | 0 / 19 / 0 of 128 | 0 / 0 / 0 of 128 |

These are strict correct flip pairs, not single-question accuracy. The reader learned the familiar syntax: every modal waypoint was correct through step 12 on the long familiar split (including terminal repeats). Do **not** use the short-budget answer control as proof that this full path was necessary. In some trained arms the final answer already reads correctly from a three-step state; the soft readout can act on very small terminal signals, potentially along soft rumour edges, while the most likely state is still en route. The terminal-only output is not a reliable stopping test. Waypoint supervision did not rescue unseen wording. The compound split changes three factors and does not isolate their effects; the separate short unseen split demonstrates that depth alone is not needed for collapse.

The LFM2 pilot uses this stronger dataset generator rather than the old assignment-swap rail. The previous model still has explicit token-identity and terminal-readout scaffolding; the LFM receives ordinary prompt text and is not given structured edges.
