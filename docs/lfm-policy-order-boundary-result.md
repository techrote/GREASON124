# Order-sensitive boundary of the frozen-LFM binding probe

[Exact completed job](https://github.com/techrote/GREASON124/actions/runs/49578039472/job/152661404735) · [row-level evidence](https://github.com/techrote/GREASON124/actions/runs/49578039472/artifacts/16898783070) · source `cc64681eca101a0d35ed30994a9b83322f1592e1`.

The scorer fit the original nine training families, then evaluated the prior 26 independent-clause policy quartets plus six fresh amendment constructions with fixed opposing directives. Those same six constructions were evaluated in both first-wins and last-wins regimes, independently crossing candidate identity and directive order. Independent-clause scores below replicate the previous fixtures; they do not add independent evidence. The rule oracle was deliberately supplied the correct precedence label, not asked to infer natural-language semantics.

| Complete quartets | Independent clauses | First amendment wins | Last amendment wins |
| --- | ---: | ---: | ---: |
| First-mentioned source | 0/26 | 6/6 | 0/6 |
| Raw frozen LFM | 4/26 | 3/6 | 1/6 |
| Raw fusion | 12/26 | 2/6 | 1/6 |
| Identity-odd frozen LFM | 12/26 | 3/6 | 2/6 |
| Identity-odd fusion | 14/26 | 4/6 | 1/6 |
| Identity-odd + order average, frozen LFM | 18/26 | 0/6 | 0/6 |
| Identity-odd + order average, fusion | 21/26 | 0/6 | 0/6 |
| Externally supplied order parity, frozen LFM | 18/26 | 3/6 | 2/6 |
| Externally supplied order parity, fusion | 21/26 | 4/6 | 1/6 |
| Explicit precedence/actual order oracle | n/a | 6/6 | 6/6 |

Order averaging forbids the desired amendment flip. The parity-aware scorer permits a flip but cannot determine its correct phase reliably and does not decide when order matters. Never enable the order-averaged transformation on natural instructions without a supported commuting contract. Name normalization further limits the claim, and paired cases are not independent individual wins.

The initial attempt tripped its structural-zero assertion before export. The successful attempt computes signed view differences before summing them and abstains on absolute margins at or below 1e-7. Neither the fixtures nor training set were changed after that numerical correction. Result: evidence for improved binding in a controlled commuting regime, not an autonomous authority parser or evidence of a learned proof circuit.
