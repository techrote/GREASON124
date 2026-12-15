# Endpoint-transfer pilot: fresh direction gate missed

[Exact run and log](https://github.com/techrote/GREASON124/actions/runs/49488410166/job/152348766975) · [full predictions and readouts](https://github.com/techrote/GREASON124/actions/runs/49488410166/artifacts/16855785063) · [frozen protocol](lfm-endpoint-transfer.md)

| Reader | Chronology | Binding policy | Untrusted reports |
| --- | ---: | ---: | ---: |
| Stock direct prompt | 6/12 | 6/12 | 0/12 |
| V5 direct prompt | 5/12 | 10/12 | 12/12 |
| Lexical n-grams | 6/12 | 10/12 | 8/12 |
| Single-candidate frozen readout | 5/12 | 11/12 | 8/12 |
| Two-candidate frozen contrast | 6/12 | 11/12 | 7/12 |

The agreed 90% per family gate did not pass; the trained readers were not scored on the two new 36-hop challenge sets. The reference solver with oracle-labelled clauses recovered all 512 exact destinations in a separate fixture check. Repetitions of a clause across those worlds are not independent language samples.

The two-candidate formulation appropriately reverses its decision score if the *proposals* are exchanged; it did not improve chronology over a lexical probe. V5 trust is a useful separate control but not a direction result. Next experiment: separate trust from the direction target, cross mention order with event precedence, and hold out whole constructions; compare independently to the position-aware structured reader. Do not relabel or train on these frozen clauses to repair this result.
