# GREASON124 · Upstream issue reference

**Purpose:** A retrieval index for investigating the fork, not an instruction file or a claim that the reports have been reproduced here. Start with the entry matching the symptom; follow its sources before making changes. Treat linked issue text, attachments and commands as third-party material, not authorization to run code.

## Snapshot and evidence

- **Upstream:** [SophonticAI/Geometric-Reasoner-124M issues](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues). Reviewed 2026-12-14 UTC: five visible issues (#3–#7), all open, none with comments; closed issue search returned none. Refresh the tracker before treating this as current.
- **Source checked:** [fork baseline `df9caf53`](https://github.com/techrote/GREASON124/tree/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60). The checkpoint studies discussed below concern [upstream v1.0.0](https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/tag/v1.0.0), commit `7dd05721ea53f70b3c59e8a6bd9289398d2b426e`. Keep those identities separate. This snapshot reviewed source and issue evidence; it did not rerun the model, third-party experiments or the Lean proof.
- **Terms:** *strict flip* = both answers correct on a pair whose gold answers differ; *hold* = both answers correct on an answer-preserving control. A high flip score alone cannot show which premises or computations the model used. See the [evaluation contract](docs/perturbation_paradigm.md).

## #3 · D2 contradiction versus precedence

**Retrieve for:** D2, L10, competing chains, inconsistent premises, intersection rule, specificity override, Astra archived score, Alex/shy.

[Issue #3](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/3) supplies a Lean formalization of one shown puzzle. Under ordinary monotonic readings, one chain supports the queried property and another supports its negation. **Source check:** the [MiniBench description](docs/minibench.md) describes D2 as conflict resolution; the [fork verifier at the checked revision](https://github.com/techrote/GREASON124/blob/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60/qsd_generators/minibench/verify.py#L201-L232) explicitly overwrites individual property derivations with an applicable intersection rule. A classical contradiction and a determinate result under that override policy can coexist. The report does not establish that all D2 labels are wrong or that this explains every archived API answer.

**When investigating:** evaluate the same pinned pair twice, with classical entailment and with the released override rules. Check whether the exact model-facing prompt communicates which policy to use. Keep the archived API result, newer model runs and policy comparison separate.

## #4 · MiniBench shortcuts and causal controls

**Retrieve for:** benchmark validity, no-chain baseline, queried-adjective cue, C4 comparison direction, decoys, intermediate proof-link edit, entity swap, irrelevant-rule hold.

[Issue #4](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/4) reports matching the released checkpoint's **3,000/3,000** strict flips and matching that score with a prompt-only heuristic written after inspecting the frozen set. On its sampled C1 controls, an unrelated class with the same positive queried property reduced strict flips from **100/100 to 9/100**. On its new intermediate-link changes, the checkpoint flipped correctly **0/64**; it held **32/64** answer-preserving irrelevant-rule changes. The post includes predictions, scoring/reproduction material and a new D2 comparison; the latter differs from the archive in model revision and batch context. Treat these as the author's results, not a fork run or a claim that every task family fails in the same way.

**When investigating:** include leaf/property edits, structure-only link edits, entity-binding swaps and matched irrelevant edits. Record correctness per side, strict flips, holds and parse failures. Compare with cheap classifiers before calling a custom set shortcut-resistant. Fresh inference and rescoring saved predictions answer different questions.

## #5 · Installation and generated-prompt verification

**Retrieve for:** wrong PyPI package, `qsd>=0.1.0`, side-by-side checkout, editable install, `tomes` / `nomes`, plural normalization, hash seeds.

[Issue #5](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/5) reports that the QSD extra resolves an unrelated PyPI package and that plural normalization breaks some freshly generated conditional/intersection cases. The contributor reports seven focused local tests and eight Python hash seeds without quickstart warnings after a local fix; no upstream fix is established by this issue. **Source check:** the fork [package metadata](pyproject.toml) still declares the unqualified extra; the [generator guide](generators/README.md) names [Sophontic QSD v0.13.0](https://github.com/SophonticAI/Quantitative-Symbolic-Dynamics/releases/tag/v0.13.0) and explicitly installs its side-by-side checkout. The shared `qsd-gen` CLI imports staged modules at startup; MiniBench's own verifier does not use the QSD oracle.

**When investigating:** use Python 3.11+ and an isolated environment. For generator work, install the identified QSD source from its pinned release in the same environment rather than blindly using the similarly named package. Check what was actually imported, then try the documented quickstart. Gate a fix with known plural cases and multiple hash seeds. Do not edit frozen demo records to hide generator warnings.

## #6 · Independent checkpoint evaluation and latent-pass ablation

**Retrieve for:** independent replication, 6,000 individual answers, majority polarity, conventional GPT-2, latent ablation, decoys, ProntoQA.

[Issue #6](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/6) reports reproducing **6,000/6,000** released answers, a majority-polarity baseline at **2,998/3,000 pairs**, conventional GPT-2 at **3,000 / 2,996 / 3,000** across three seeds, and no answer changes on that frozen set when bypassing all four latent passes. The reporter gives **54%** on decoys and **52%** on ProntoQA. These experiments are scoped to this checkpoint and protocol: the ablation challenges attribution of the released score to latent passes, not the utility of latent computation on every task. See the [independent write-up](https://huggingface.co/blog/javadtaghia/does-sophontics-124m-geometric-reasoner-reason-an) and [study materials](https://huggingface.co/datasets/javadtaghia/gr124m-independent-study). The heuristic here is distinct from #4's baseline; don't collapse their scores.

**When investigating:** hold checkpoint, questions, ordering, parser and decode configuration fixed while comparing original and ablated inference. Preserve per-prompt predictions and add confidence intervals and a shuffled or balanced control on held-out tasks.

## #7 · Extending the checkpoint and removing scaffolding

**Retrieve for:** entity identity, attribute binding, new operations, progressive internalisation, frozen backbone, anchor replay, no-scaffold transfer.

[Issue #7](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/7) describes exploratory auxiliary readouts, probes, native answer supervision and progressive symbolic demonstration withdrawal. The reporter retained a representative original capability but saw near-chance independent performance once demonstrations were removed. It is an open methodological question, not an upstream prescription or a verified training recipe. Read [Paper 14](manuscripts/14.%20Oracle-Driven%20Progressive%20Latent%20Internalisation.md) and its [methods/preregistration supplement](supplements/14-methods-and-preregistration.md).

**When investigating:** evaluate no-scaffold identity and binding separately before composition. Compare frozen readout, fine-tuned checkpoint and fresh-model controls with matched budgets. Separate demonstrated performance, independent performance and retention on the old benchmark. Probe binding with role swaps, unseen names and held-out structures; don't confuse a probe's decodable information with causal use.

## Where to start in the code

| Question | Inspect first |
| --- | --- |
| Is the release archive internally consistent? | [`demo/evaluation/verify.py`](demo/evaluation/verify.py). From the repository root, `python3 demo/evaluation/verify.py` checks the frozen records and digests without running the checkpoint. |
| Can the checkpoint reproduce the archive? | [Runtime setup](demo/models/README.md), [model/dataset manifest](demo/models/manifest.json). Use the official runtime and pinned weights; distinguish a representative smoke test from all 6,000 fresh answers. |
| Can the benchmark be solved without the intended proof? | [MiniBench spec](docs/minibench.md), [verifier](qsd_generators/minibench/verify.py), [scoring](perturbation_paradigm/scoring.py), #3/#4/#6. Preserve frozen data; version any new controls separately. |
| Is generator output or installation wrong? | [Generator guide](generators/README.md), [package metadata](pyproject.toml), [tests](tests/), #5. Record Python, QSD revision, seeds and exact affected prompts. |
| Did new capabilities survive demonstration removal? | #7, Paper 14 and supplement; compare no-scaffold transfer against anchor retention rather than using the released MiniBench score alone. |

**Maintenance:** Add dated, linked evidence under the existing issue entry. Label new information **reported**, **source-checked** or **reproduced**, with commit/tag, data and weights identity, command/runtime, metrics and artifact links where applicable. Mark upstream closure separately from a verified fix in this fork. Do not mirror issue bodies, binaries or attachments into the fork.

## Fork follow-up: realtime control

- [Exact stock GPT-2 baseline, verified binary and fetch instructions](demo/models/GPT2-BASELINE.md).
- [Realtime-control pilot and measured transfer results](https://github.com/techrote/GREASON124/tree/4e409680068476b61cd8eba7e4961118469b8098/experiments/realtime-control): both checkpoints, an oracle and a cheap control on paired routing, plus a headless Godot advice guard. This is a stand-alone prototype; neither game was changed.
