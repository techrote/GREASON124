# Candidate-relative scoring and expanded rule supervision

[Completed run](https://github.com/techrote/GREASON124/actions/runs/49584815269/job/152685773047) · [all margins and answers](https://github.com/techrote/GREASON124/actions/runs/49584815269/artifacts/16899903878) · exact source `e9ffe020653368955062f982acb91e529ebbf0cd`.

Both older and newer candidates were presented through the same question template, with the difference of either yes/no margins or frozen hidden features. Compare a head fitted on 10 direct opposite-rule pairs and one fitted on those plus 12 compositional pairs. Replay the preceding 18 held-out pairs and evaluate eight untouched mixed constructions. Neither splitting a pair nor reusing its text in training was allowed.

| Strict complete opposite-rule pairs | Previously held-out | Fresh mixed |
| --- | ---: | ---: |
| First chronological cue | 7/18 | 1/8 |
| Direct nearby word features | 8/18 | 2/8 |
| Native yes/no candidate comparison | 0/18 | 1/8 |
| Expanded frozen LFM single question | 0/18 | 3/8 |
| Expanded shared-candidate LFM | 2/18 | 1/8 |
| Direct shared-candidate fusion | 8/18 | 3/8 |
| Expanded shared-candidate fusion | 3/18 | 3/8 |

**Paired-oracle diagnostic, not a usable predictor:** If given both sides before choosing their sign, the expanded candidate LFM correctly orders 8/18 previous and 6/8 fresh pairs, while the closest expanded lexical control has 7/18 and 3/8. The native yes/no pair-centered diagnostic is 10/18 and 3/8. This suggests some ranking signal and an input-dependent margin offset, not a single global calibration fix or reliable classification. Giving a classifier the actual counterfactual is extra supervision at test time. A separate calibration test would have to use examples unrelated to the test pairs and report held-out risk/coverage without privileged contrast.
