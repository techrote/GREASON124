# Terminal-decoupled relay and real tokenizer preflight (Draft/HOLD)

Base `125fa9a0ba5eae8bba88afd0ea36f2c91e37be94`. The six original [trace-policy jobs](https://github.com/techrote/GREASON124/actions/runs/49678516095) still read back as successful; live artifact enumeration is empty. The prior independently matched rescoring remains the evidence of record. No workflow runs returned at the graph branch head. No model inference, training, or CI dispatched.

## What the previous control missed

Donor terminal accuracy does not imply it tracked the internal relay. Give each donor two queries whose actual GPT-2 prefix IDs are identical through the relay: an independent terminal output and a direct relay readout. Each donor tetrad crosses relay 0/1 with independent terminal 0/1. A receiver uses pass, inverse, or mask logic. The causal target is the **receiver result with the internal value transplanted**, not the donor answer. This uses [Geiger et al.](https://proceedings.mlr.press/v162/geiger22a.html) as an analogy, not evidence about Sophontic.

Core control on a full 48-case Boolean factorial:

| Predictor | Actual flips /16 | Opposite-relay masked holds /8 | Same-relay shams /24 |
|---|---:|---:|---:|
| Execute intervened receiver | 16 | 8 | 24 |
| Keep receiver answer | 0 | 8 | 24 |
| Copy donor terminal | 8 | 4 | 12 |
| Copy donor relay to output | 8 | 4 | 12 |
| Flip when relay changes, ignore receiver role | 16 | 0 | 24 |

The last shortcut is indistinguishable from perfect transfer if only flips and same-value shams are measured. A donor shuffle that happens to supply the required relay value is an equivalent positive for this one-bit claim. Use balanced randomized-value swaps and report agreement with the actual transplanted value separately from agreement with the intended donor; also include an unrelated-slot sham.

## Tokenizer checked, model untested

Use `terminal_donor_preflight.py` with `tokenizers==0.21.4` and [GPT-2 tokenizer.json at the pinned 607a30d revision](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json), SHA-256 `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`. Capitalized “Relay” and “invert” split under the actual BPE; the verified form uses lowercase “relay” and “inverse”. All 2,304 unique short prompts are 57 tokens. The relay token is at zero-based 49 in every full prompt, and each query twin is token-identical through that marker. The no/yes continuations are one token, 645/3763, with stable prefix IDs. Identifiers are singleton and disjoint between the two dual logic families. After exact seven-per-cell balancing on relay bit, mask bit, independent answer, cue and role, 672 groups of three queries remain; canonical token data SHA-256 `c3e08c124bd0171ff94526121a64df20f071ee79d7b7233dd302dd7efe426fb6`. Two isolated executions emitted identical output. Script SHA-256 `81c44767f4baba6e60c31d3a599848011ec439adfe374bde5a234d6d020c1407`.

This is a narrow held topology/operator and entity vocabulary contrast, not a language-general robustness set. No claim that the stock model will satisfy the task.

## Next gate (no training yet)

Run the frozen stock behavioral check before any representation swap: donor terminal and donor relay-readout twin must both naturally be correct, alongside the receiver baseline. Report all pre-filter counts and symmetric eligible donor tetrad counts separately for each role, direction and family. Insufficient eligible strata mean untestable, not negative transfer. Keep complete intervention groups together; never optimize on the reported held family. Require positive pass **and** inverse results alongside score-preserving mask controls, same-value sham, randomized-actual-value donors, and unrelated-slot patch. Do not proceed to training without a genuinely discriminating and populated behavior/causal stage.
