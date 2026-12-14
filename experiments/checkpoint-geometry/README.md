# GREASON124 checkpoint geometry audit

**Scope:** weight and activation analysis only. No adaptation, training, game changes or changes to any checkpoint file. CPU research audit. Figures and claims in this directory are recoverable from exact receipts rather than inferred from a benchmark score.

## What changed in the tensors?

The released Sophontic checkpoint has real, measurable geometry distinct from the stock model and from the two available trained comparisons. **The places that move are much more consistent across those trained checkpoints than the directions in which they move.** Neither fact by itself identifies a reasoning program.

![Common-scale layer and head map](attention-atlas.svg)

### Inputs and alignment

All four exact files verified against the SHA-256 values compiled in [the audit](weight_geometry.py), which match the [release manifest](../../demo/models/manifest.json). Upstream v1.0.0: `7dd05721ea53f70b3c59e8a6bd9289398d2b426e`. Checkpoints: [stock GPT-2 revision 607a30d](../../demo/models/GPT2-BASELINE.md), [Sophontic Phase 4b step 1000, Foundation COCONUT and terminal textual CoT](https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/tag/v1.0.0). Same GPT-2-scale backbone and 12×12 attention-head indexing. PyTorch stock Conv1D weights were transposed to the release Linear layout; stock uses tied embeddings/readout, so the stock embedding supplies the readout reference. Matched token-index rows only; extra latent tokens and the two controls' extra projection tensors were not folded into stock ratios. No arbitrary remapping of neuron identities.

**The “124M” label is the base scale, not the count of independently stored learned scalars in the Sophontic file.** The stock model has 124,439,808 unique non-buffer values. Its file also contains 12,582,912 static causal-mask values. The Sophontic file contains 163,041,792 FP32 learned tensor values, including an untied output matrix with 50,260 × 768 values. The controls each store 163,632,384 and include a separate latent projection. These are parameter-accounting distinctions, not an assessment of speed or architecture quality. See [counts and spectral checks](geometry-checks-v2.json).

### Weight displacement and spectra

For same-shape tensors use `d = W − Wstock` and report `||d||F / ||Wstock||F`. For the whole block stack pool squares before taking the square root, rather than averaging layer percentages. Directional cosine is calculated on the aligned flattened differences, not on the mostly unchanged weights themselves.

| Relative Frobenius movement from stock | Sophontic | Foundation COCONUT | Textual CoT |
| --- | ---: | ---: | ---: |
| Input token embeddings, shared rows | 1.06% | 0.49% | 0.94% |
| Position embeddings | 4.24% | 2.45% | 4.86% |
| Transformer blocks, pooled | 6.08% | 3.99% | 5.63% |
| Output projection, shared token rows | 9.44% | 5.46% | 10.05% |
| QK head operator, median | 9.51% | 6.36% | 8.95% |
| OV head operator, median | 11.78% | 8.02% | 10.82% |

A rank-16 approximation captured about **30–41%** of Sophontic's block-matrix update energy at the median, depending on matrix family: 38.2% QKV, 41.3% attention output, 33.8% MLP input and 29.9% MLP output. It is **not** a rank-16 update. Stable-rank estimates (energy divided by leading singular value squared) at the corresponding family medians were 20.6, 14.7, 18.1 and 21.7; stable rank is not algebraic rank. Randomized estimates used seed 124, oversampling 8 and two power iterations. For three matrices, exact SVD found top-16 energy within 0.71 percentage points of the approximate values, with no upward error in that check. Spectra summarize concentration, not the function of a direction.

### Where it moves versus how it moves

For each head compare QK and OV products on augmented inputs `[x;1]`, including affine Q/K/V biases. In PyTorch output-by-input orientation: `QᵀK` controls the bilinear score before scale, mask and softmax; `OV` is the linear value-to-residual path with attention coefficients held fixed. Head-width scaling cancels in a ratio. Output bias is shared and not assigned to a head. Comparing these products avoids mistaking a compensating internal head-basis change for operator movement. Residual coordinates and head numbering remain tied to the audited model alignment; actual attention and network effects still depend on inputs, normalization and softmax.

- Across the 144 head locations, relative QK drift correlated **0.959** with COCONUT and **0.955** with CoT; OV correlations were **0.927** and **0.932**. These are descriptive Pearson correlations across heads, not independent statistical replicates of training.
- Yet vector cosines of Sophontic's combined block-stack delta with COCONUT and CoT were only **0.0865** and **0.1050**. **98.59%** of that delta's squared norm remained after ordinary Euclidean projection onto the span of both control delta vectors. It is not a variance-explained result across training runs; two controls cannot isolate the effect of any one training choice.
- Peak Sophontic QK displacement was **16.00% at layer 1/head 2**; peak OV displacement was **20.32% at layer 4/head 11** (zero-based). Neither head is thereby “the reasoning head.” The substantial changes in attention output and the untied readout are plausible experimental targets, not explanations.

Raw receipts: [Sophontic](sophontic-weight.json), [Foundation COCONUT](coconut-weight.json), [CoT](cot-weight.json), [cross-delta alignment](directions.json), [verification](geometry-checks-v2.json).

## The placeholder embedding is not the latent thought

The four runtime slot vectors are written by re-using hidden state from the previous token of the previous full forward pass. The learned placeholder row from the weight file initializes those positions; it is not the sequence-dependent vector that reaches the readout after replacement. Across all three trained files its cosine to the stock initializer `<<` exceeded 0.999999, though the rows are not identical (Sophontic's relative displacement is 0.709%). It would be misleading to decode the nearest stock token and call that what the model thinks.

For the specific bare-token Boolean output axis, use `u = Wout[True] − Wout[False]`, so the margin at hidden state `h` is `u·h`. Relative from-stock motion is **20.55% for Sophontic**, **5.64% for Foundation COCONUT** and **6.69% for textual CoT**. Sophontic's output direction cosine is **0.979**, about 12° of rotation, while its norm is just 2.769 versus stock 2.759. The input contrast remains more aligned with stock. The readout change is principally directional, not simple scaling. This is an identified task readout direction, not evidence that the readout represents proofs. See [readout/token audit](readout-precise.json).

## Experimental separation of proof and cue

The synthetic probe crosses two independent factors within each quartet:

1. Swapping two interior edges flips whether the queried entity reaches the positive branch. It preserves terminal facts, names, total length and the multiset of GPT-2 tokens.
2. Swapping the signs on two *disconnected* distractor classes flips the last visible polarity cue while preserving the proof and the same token bag.

There are 12 training quartets and two separately generated 12-quartet lexical holdouts. The second holdout also changes the template and queried entity name. Total: **144** synthetic prompts, independently verified target paths, and **32** fresh frozen MiniBench prompts from C1/D2 at L1/L10. This does not control every shortcut: rule order, syntax and token positions can still be used, and the cue tested is local polarity order, not majority polarity in general.

Compare centered linear CKA on the same packed question prefix (before both special markers and causal feedback). Linear CKA is the normalized Frobenius inner product of centered example Gram matrices and ignores rotations and isotropic rescaling; it is descriptive and can be biased upward on small high-dimensional samples. No inference of matching algorithms from similar CKA. Ridge probes use the same fixed penalty across layers, disjoint lexical holdouts, balanced labels and 32 shuffled-training-label comparisons. Decodability is neither necessity nor sufficiency.

Treat causal tests as interventions, not model variants for deployment. **Skip** keeps all four original placeholder embeddings and reads through the same suffix; **zero** replaces the final four learned feedback values with zero just before readout. Neither deletes tokens nor changes positions. **Donor swaps** replace all four feedback embeddings with a sibling's, leaving the recipient prefix and suffix unchanged. Within each quartet compare a donor that differs only in proof against one that differs only in irrelevant cue. Signed margins matter even when no label flips. Hybrid prefix/feedback combinations can be off-distribution. The collector matched official greedy labels and final hidden states on four frozen prompts before running the independent pipeline. Statistical summaries resample/switch signs at the **quartet** level and adjust the eight exploratory tests together, rather than counting 48 held-out prompts as independent.

## Results: weights changed substantially; the tested proof structure did not take control

| Fresh test | Sophontic full | Sophontic skip all four | Sophontic zero final slots | Stock GPT-2 |
| --- | ---: | ---: | ---: | ---: |
| Frozen C1/D2, 32 individual answers | 32/32 | 32/32 | 32/32 | 16/32 |
| Frozen strict flips | 16/16 | 16/16 | 16/16 | 0/16 |
| New lexical holdouts, 96 answers | 48/96 | 48/96 | 46/96 | 48/96 |
| New proof-only strict flips | 0/48 | 0/48 | 0/48 | 0/48 |

For all 176 prompts, skipping the latent updates changed **zero** Sophontic Boolean decisions, although it moved the margins. Zeroing the actual final latent embeddings changed **44/96** holdout decisions without improving accuracy, and changed none of the frozen witness labels. Zeroing is a stronger, potentially out-of-distribution perturbation. This distinction shows the output can react to a disrupted latent input while the **learned feedback computation** is unnecessary for these labels.

The [group-aware analysis](grouped-effects.json) separates effects in raw True-minus-False logit units:

| Matched intervention or prompt change | Lexical holdout A | Lexical + template holdout B |
| --- | ---: | ---: |
| Make true conclusion follow by swapping proof edges | −0.026 | −0.071 |
| Swap only the irrelevant last polarity cue | +0.786 | +1.781 |
| Swap all four feedback vectors from proof-only donor | −0.00017 | −0.00018 |
| Swap all four feedback vectors from cue-only donor | +0.00183 | +0.00122 |

Proof-change bootstrap intervals included zero in both holdouts. In B the visible cue effect was +1.78 logits (group bootstrap 95% interval +0.94 to +2.62; Holm-adjusted sign-flip p≈0.024). The B cue-donor shift is statistically detectable on these groups after correction (p≈0.0039), but its magnitude is around **0.07%** of the visible cue effect and it changed no labels. A had the same visible cue direction but did not clear the correction. These are exploratory effects, not a preregistered model-wide claim.

### Representation geometry versus use

- **Prompt-prefix geometry changes well before the latent wrapper.** Matched stock/Sophontic prompt CKA drops from **0.986 to 0.042** from embedding to final norm in holdout A; in B it falls from **0.891 to 0.315**. The endpoint and the size of the drop depend on the stimulus set. This establishes representational change before feedback, not that the new geometry encodes the proof.
- **The irrelevant cue is more stable than the proof label near the trained answer.** At the final Sophontic answer state the fixed ridge probe read the cue on **40/48 and 38/48** of the two holdouts, versus **26/48 and 24/48** for the proof label. Average within-quartet cue contrast directions transferred with cosine **0.999 and 0.998**. The gold contrast cosine changed sign across holdouts (+0.672 vs −0.763); don't select a winning layer after looking across all 14 states.
- **None of the four feedback-slot proof probes robustly generalized.** Each slot's held-out accuracy was between **23/48 and 26/48**. The first latent slot had a moderately aligned average proof contrast in both lexical holdouts, but the fixed held-out classifier got **24/48** in both. That is a useful warning: a directional statistic alone can look encouraging without enabling classification or controlling the model.

The tested model learned a genuinely different computation in the sense of changed parameters and hidden states. These experiments do **not** identify a reusable proof mechanism. The strongest positive evidence is for a task-specific classifier whose score survives bypassing iterative feedback and whose output margins are much more sensitive to an irrelevant surface cue than to the controlled proof change. This does not prove that no other behavior, subspace or nonlinear decoder uses the feedback. [All case IDs, margins, probes and parity-backed CKA](activations.json).


### Single-slot swaps narrow where the small cue effect enters

On 96 holdout prompts, I reloaded the exact feedback embeddings, verified unpatched margins against the prior run to 0.0001 logits, and transferred one slot at a time. None of the eight slot/factor conditions changed any decision in either split. For cue-only donors, mean signed effects increased from **+0.000067 to +0.001316 logits** across slots 0→3 in A, and **+0.000044 to +0.000870** in B. Proof-only donor effects for each slot were smaller than **0.000081 logits** in magnitude and not in the hypothesized positive direction. Later slots carried a small but detectable cue influence in this intervention; this is not an independently verified iterative amplification mechanism or a decision-level effect. [Single-slot receipts](latent-slots.json).

## Localizing score leverage with stock rollback

With the trained non-target tensors retained, I temporarily substituted the exact stock weights for blocks 0–3, 4–7, 8–11 or all blocks. Separately I substituted only the stock True−False readout vector on the *same trained hidden states*. These changes were in memory only and used a small, fixed witness (eight L1 frozen prompts and eight held-out structured prompts). This is a coordination/disruption test: a bad hybrid is not proof that the reverted region contains a self-contained circuit.

| Counterfactual | Frozen correct / 8 | Frozen mean absolute margin | Structured correct / 8 |
| --- | ---: | ---: | ---: |
| Released tensors | 8 | 11.441 | 4 |
| Roll back Boolean readout only | 8 | 2.729 | 4 |
| Stock blocks 0–3 | 7 | 5.250 | 4 |
| Stock blocks 4–7 | 5 | 0.906 | 4 |
| Stock blocks 8–11 | 8 | 1.916 | 4 |
| Stock blocks 0–11 | 3 | 0.499 | 4 |

The trained Boolean readout makes the frozen answers much more confident, but it is not the sole source of their signs. Blocks 4–7 caused the biggest loss of correctness among the four-block substitutions here; later blocks altered margins without a label loss on this tiny sample. No rollback gave the tested structured problem better accuracy. The error under all-block rollback is not official stock GPT-2 performance because wrapper, token rows and the trained head remain. [Exact rollback inputs and margins](rollback-fixed.json).

## What would count as identifying a reasoning structure?

1. **First obtain a positive behavioral witness that needs the proof.** Use opposite gold answers with matched lexical evidence, and irrelevant changes that preserve the answer, across held-out graph and template families. The current checkpoint fails this witness; it is a useful negative result, not a source of clean correct proof trajectories.
2. **Then separate representation from use.** Train probes on proof states (active edge, reachable class or compositional intermediate), not the output label alone. Test cross-lexicon and cross-topology generalization, compare shuffled labels and matched-strength nuisance directions, then intervene on the putative subspace with positive and negative controls. Require a correct directional effect on proof flips without harmful direction changes on irrelevant edits.
3. **Only then localize the mechanism.** Compare reversible and reciprocal patching at receiver positions and candidate blocks/heads, preserving the attention mask, embeddings and readout. Use equal-norm random directions and alternative trained checkpoints. Replicate on new stimuli, and prefer interval estimates over a single saliency ranking. Raw weight positions and PCA axes are not generally identifiable circuit labels.
 
This audit separates fixed weights, prompt-conditioned states and causal output dependence. It gives quantitative candidate locations and a tested negative case, not either a proof of general reasoning or a proof that it is impossible.

## Reproduce

Use Python 3.12 with the upstream release's CPU PyTorch adapter dependencies (measured here with PyTorch 2.12.0+cpu, NumPy 2.4.4, tiktoken 0.12.0 and safetensors 0.7.0 on an EPYC 9V74 cloud slice). All weights are loaded from verified local safetensors; tokenizer initialization may fetch its standard GPT-2 tokenizer files. Name the verified files as below or pass their paths. The stock mirror is linked from [the fork's baseline notes](../../demo/models/GPT2-BASELINE.md); other checkpoints are not rehosted.

```sh
# Run from this experiment directory; paths shown only as examples.
export OPENBLAS_NUM_THREADS=2
for name in sophontic coconut cot; do
  python weight_geometry.py --stock stock.safetensors --kind "$name" --model "$name.safetensors" > "$name-weight.json"
done
python delta_direction.py --stock stock.safetensors --sophontic sophontic.safetensors --coconut coconut.safetensors --cot cot.safetensors > directions.json
python verify_geometry.py > geometry-checks-v2.json
python readout_geometry.py --upstream /path/to/v1.0.0 > readout-precise.json
python render_atlas.py --output attention-atlas.svg
python activation_geometry.py --upstream /path/to/v1.0.0 --stock stock.safetensors --sophontic sophontic.safetensors --groups 12 --frozen-pairs 4 --batch 8 --threads 5 --output activations.json --snapshot local-features.npz
python grouped_analysis.py activations.json > grouped-effects.json
python rollback_geometry.py --upstream /path/to/v1.0.0 --stock stock.safetensors --sophontic sophontic.safetensors > rollback-fixed.json
python latent_slot_sweep.py --upstream /path/to/v1.0.0 --checkpoint sophontic.safetensors --snapshot local-features.npz --threads 3 > latent-slots.json
```

Scratch feature tensors and weight files are not committed. Retain the exact label/readout distinctions when comparing runs: stock next-token labels are constrained for this audit; the trained readout uses the released suffix, with an actual open-vocabulary label count recorded separately. Neither number proves in-domain or out-of-domain reasoning. Research background: [COCONUT](https://arxiv.org/abs/2412.06769), [linear CKA](https://proceedings.mlr.press/v97/kornblith19a.html), [activation-patching methods and pitfalls](https://arxiv.org/abs/2309.16042), [causal analysis of COCONUT](https://arxiv.org/abs/2512.21711), and [the independent Sophontic evaluation in upstream issue #6](https://github.com/SophonticAI/Geometric-Reasoner-124M/issues/6).
