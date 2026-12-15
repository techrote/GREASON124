# Perturbation Riddle Lab

A model-only experiment: does training on controlled edits improve sensitivity to the facts that determine a riddle's answer, without making the model react to incidental edits?

This is **not** a reimplementation of Sophontic's unpublished geometric gradient. It uses an inspectable supervised objective and a forced-choice GPT-2 readout. It neither runs latent feedback nor claims to identify a latent reasoning circuit.

## Run

Use Python 3.11+; on Windows use the venv's Python executable. Install PyTorch for your OS/device, then `python -m pip install -r requirements.txt`. The pilot used PyTorch 2.7.1+cpu and Transformers 4.53.3.

```sh
python -m unittest -v test_riddles test_objectives
python riddles.py build --out data --seed 42
python train.py --data data --out runs/stock-123 --seed 123 --steps 384 --batch 2
```

The last command runs both training arms sequentially and requires the stock checkpoint. It trains all layers unless you pass `--last-blocks 2`. `--steps 384 --batch 2` is one pass over the default training split. For a CPU smoke, build with `--count 8 --eval-count 4` and run with `--steps 2 --batch 1 --smoke-random-tiny`. Smoke uses the GPT-2 tokenizer but randomly initialised toy weights, so its accuracy means nothing. Output directories must be new or empty. Checkpoints are not saved unless you ask for `--save-checkpoints`.

Default origin is [pinned stock GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). For an offline run use `--model /path/to/gpt2-directory --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e`, with config/tokenizer/safetensors in that directory. The fork's [upstream baseline mirror](../../demo/models/GPT2-BASELINE.md) includes a digest check; rename that asset to `model.safetensors` only in the local model directory if needed. Another GPT-2-compatible fine-tune can enter the very same A/B training comparison with `--model`. Other architectures can enter as **authors**, not transparently as training initialisations. No remote model code is allowed by this trainer.

## Why quartets

Each riddle has four worlds: two proof states crossed with two prop-list states. Swap the assignments at the real endpoint and another terminal to change the right answer; swap only the order of a non-authoritative prop list to keep it unchanged. Choices, fact order and rendered word counts stay fixed inside each quartet. Half the worlds deliberately disagree with the prop-list cue. The route solver supplies all gold answers; a model or an editor doesn't get to pick them.

- **Answer-only** and **paired** get the same four rendered examples per quartet, the same starting weights, the same order/seed/step count and the same optimiser. Both use cross-entropy restricted to four answer logits. This comparison isolates the extra paired loss, not the effect of adding counterfactual examples in the first place. The paired arm additionally penalises failure to rank the correct answer ahead of the other proof state's answer by a margin, and disagreement between choice probabilities on hold pairs.
- Controls: the **graph oracle**, the **prop-list cue**, **always A**, and the **untrained-for-this-task starting checkpoint**.
- Dev uses unseen aliases with familiar skins/difficulty. Lexical test uses a different alias pool from dev and train. Transfer adds longer routes, a separate distractor route and new wording; it bundles these shifts and does not identify which caused any drop.
- Strict flip requires both answers on a proof-changing pair to be correct. Strict hold requires both answers on a proof-preserving pair to be correct. Both matter: an always-same response is not robust evidence. Report quartet success and accuracy where cue conflicts with proof, too. Paired deltas include quartet-resampled intervals; those are conditional on this generator and seed, not uncertainty over training seeds. Treat a pilot as a test of plumbing, then repeat at changed data and optimiser seeds before selecting a recipe. Do not tune on lexical/transfer test outcomes.

From [neurounner's Sprocket experiments](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/docs/NCR_001_SPROCKET_LEARNING_READBACK.md) we borrow the practical discipline of named model identities, masked supervision, matched controls, and saved receipts. The Sprocket fiction work also motivates separating the authoritative facts from the text a writer is allowed to invent. No neurounner code, training data, model bytes or held-outs are copied.

## Let Sprocket or a fine-tune write it

```sh
python riddles.py draft --seed 42 --ordinal 0 > draft.json
# Give its brief and quartet to the author; copy the reply into review_template.
# Save that object as review.json with decision=pending, then inspect all variants:
python riddles.py preview review.json --seed 42
# Edit, set reviewed_by and decision=approved, and assemble approved.jsonl:
python riddles.py build --out edited-data --seed 42 --approved-jsonl approved.jsonl
```

Use the existing [Sprocket author checkpoint](https://huggingface.co/kandivault/sprocket-500m) at `eb157d4ddddc4619e661d4a2426bb2dd000fc668`; record **Chat subfolder vs root Instruct** explicitly in the provenance strings. Or use your fine-tune and record its exact revision. Keeping generation out-of-process means an author can be swapped without changing the training environment or sending data anywhere automatically.

Start with the example in [editorial-example.json](editorial-example.json) (authored example, not a Sprocket output). Authors can make the riddles fun by rewriting the intro, route clue, assignment and question as templates. Keep the required placeholders intact. The same prose is rendered into all four worlds, and the generated labels cannot be overwritten. The editor checks that the templates still mean “follow the route from the start to its endpoint,” do not give away the answer, and read naturally aloud. The validator checks placeholders, provenance, word bags, edit structure and the graph; it **cannot establish prose meaning**. For a genuine new riddle mechanic rather than a reskin, define a new symbolic solver and matched edits before adding prose.

Only training quartets accept reviewed prose. Frozen dev/lexical/transfer data, model weights, and private author transcripts should not be committed. The repository is public. Store author name/revision and approval only if that metadata is okay to publish; an approved JSONL can stay local.

## Receipts

The trainer writes one JSONL per arm and evaluation split, plus `summary.json` with dataset file hashes, model identity, answer token IDs, loss samples, wall time, by-depth/by-skin scores, and paired deltas. No game hooks.

See the [exact-stock CPU pilot](receipts/stock-pilot/README.md) for the first measured result.
