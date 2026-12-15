# Hard text pass 1: the shortcut discovered before arrow reversal

[Design](perturbation-hard-text-design.md) · [Actions run](https://github.com/techrote/GREASON124/actions/runs/49429497772) · [Full results](https://github.com/techrote/GREASON124/actions/runs/49429497772/artifacts/16828710797)

The text-to-pointer reader was tested at exact source `25d0afc246c8c08006a8b760167cd13af802da68` with three matched training seeds. Every arm, **including the untrained reader**, scored 128/128 strict flips on short held-out reroutes. In this layout every undirected component had exactly one item-bearing terminus, so direction was not a necessary signal. We reject the short split as evidence of learning. The compound split (4–7 hops plus decoys and unseen wording) showed a gap, but the untrained baseline still managed 71.9–80.5% strict flips. The paired arm reached 77.3–100%; adding waypoint targets reached 53.9–71.9%. Do not select the training objective on these results alone.

The next run preserves undirected connectivity while reversing which route exits the same start toward one of two candidate terminals. It also extends length to 8–11 and 12–15 hops and increases untrusted rumour lines. A direction-blind control is required to score zero strict flips under the new pair construction.
