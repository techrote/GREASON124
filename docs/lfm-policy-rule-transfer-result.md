# Held-out precedence rules: learned readout did not transfer

[Completed job](https://github.com/techrote/GREASON124/actions/runs/49581883040/job/152675254112) · [per-rule evidence](https://github.com/techrote/GREASON124/actions/runs/49581883040/artifacts/16901091070) · source `b9fd13c1aabae211abe7bb647fee8e4cf9e7d498`.

Remove candidate names, source order and routes entirely. Given only a rule, predict whether an earlier or later directive prevails. Every pair has the same case-normalized bag of words but a different ground truth. The train split has ten direct construction pairs. Fresh families change grammatical roles, distinguish quoted text from operative instructions, or make the winner conditional on a fixed fact.

| Strict complete pairs | Relative roles | Reported vs operative | Conditional | Total |
| --- | ---: | ---: | ---: | ---: |
| Always earlier or word bag | 0/6 | 0/6 | 0/6 | 0/18 |
| First chronological cue | 2/6 | 2/6 | 3/6 | 7/18 |
| Nearby positional clues | 2/6 | 4/6 | 2/6 | 8/18 |
| Frozen LFM | 0/6 | 0/6 | 0/6 | 0/18 |
| Fusion | 2/6 | 3/6 | 1/6 | 6/18 |

The frozen readout fit all ten training pairs, scored 15/36 individual held-out rules, and got no opposite-rule pair wholly right. No case for autonomously selecting the reorder/parity mode from unrestricted text. This specifically tests a linear frozen readout trained on ten direct families, not an upper bound on the model. A candidate-role-contrast question and a richer, independently held-out compositional curriculum are separately testable; any pair-centering diagnostic must not be mistaken for a single-input result.
