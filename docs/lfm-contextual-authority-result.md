# Context-bound authority: strong gap between fitting and transfer

[Exact run](https://github.com/techrote/GREASON124/actions/runs/49547355708/job/152552039116) · [full receipts](https://github.com/techrote/GREASON124/actions/runs/49547355708/artifacts/16883505693).

| Reader | Familiar 48 quartets | Credential 32 quartets | Role reversal 32 quartets |
|---|---:|---:|---:|
| Stock LFM full context | 1 | 0 | 0 |
| Trained frozen-feature head full context | 23 | 1 | 0 |
| Stock or frozen head with authority removed | 0 | 0 | 0 |
| Structured fixture oracle | 48 | 32 | 32 |

The frozen-feature head got 60/96 correct authority-flip pairs on inspected training constructions, 3/64 on unseen credentials and 2/64 on role reversal. Reports are literally unchanged across proof conditions, and the entire prompt's word bag is identical across all four worlds. This avoids the known fixed report prefix and trust-word leakage in the older route study. The learned head did not reliably bind new authorities to unchanged reports. The next isolated test names the authorized source before a deterministic exhibit lookup, comparing position-aware lexical evidence, frozen LFM and fusion on untouched policy phrasings.
