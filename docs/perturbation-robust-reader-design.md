# Robust structured reader experiment (design preflight)

This branch tests whether a **learned line-level relation classifier** and a **fixed, exact graph traversal** can improve the directional task. The classifier decides forward, reverse, or discard; traversal does not invoke a model between hops. Alias identity, line boundaries, terminal item parsing, and directed path execution are engineering priors. This is not a latent LLM reasoning demonstration, and performance on this branch does not say how Sophontic trained its own model.

## Evidence rules
- Original directional scenarios and defaults are reused by direct import; their exact prompt texts are unchanged. The old tree head is `3029069ed20741dc7dbd6c5c733aa48aa2583299`.
- Direct line labels and training augmentation expose semantic constructions such as predecessor, before/after and source/terminal. None of the held-out template strings is permitted in the classifier's training inventory. This tests known roles in unseen full phrasings, not discovery of new semantics from arbitrary prose.
- Extended splits add new alias ranges, a new data seed, new phrase templates, and 18–24-hop branches. The compound split combines 32 untrusted reports, unseen templates and long paths. The route direction pair preserves the undirected edges, words and options. Conflicts/cycles must abstain.
- Record both exact ordered paths and correct flip/hold pair counts; an answer without a valid traversed path is not a success. Hard traversal has no soft-terminal score to leak early.
- The gold answer, path and decoy labels are used only to score held-out cases or construct the separate malformed probes; the inference function receives prompts alone.
- Do not tune to these comparisons and then relabel them as untouched. Any fixtures inspected during corrective work must be identified as diagnostics, not final admission evidence.
