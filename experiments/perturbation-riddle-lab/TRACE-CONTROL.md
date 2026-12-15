# Proof-trace positive control

The first exact GPT-2 pilot got zero strict flips. Before changing a language model or collecting more prose, this experiment asks a narrower question: can our assay recognise a trained system whose answer really follows a learned route state?

## Test design

Use the existing riddle quartets. Compile their **symbolic fields**, not the story text, to an unordered list of directed edges and terminal records. Randomise the slot IDs independently per quartet. A small model learns a soft lookup over record source keys and rolls that pointer distribution forward six times. The number of steps is fixed; no gold proof length, trail, answer or stopping location enters the forward call. Terminal records act as self-loops. The terminal-item lookup and graph record types are **built-in inductive biases**, not evidence that the net discovered a general reasoning algorithm. The prop-list cue remains available as a learned output bias.

Compare the same model and training-order seed across an untrained control, answer loss, answer + paired loss, and answer + paired + per-hop route target. Assess strict flip, strict hold, quartet success and cue-conflict accuracy, with separate lexical and longer/reworded transfer splits. The text templates themselves don't affect this structured model. Compare across training seeds; the corpus is fixed unless `--data-seed` changes.

### Causal challenge

Training flips swap terminal assignments. The separate challenge instead swaps two edge destinations so the query travels to a different terminal, leaving assignments, answer choices and decoy cue intact. Count correct flips before intervention. On those cases transplant the final pointer state from the opposite route, with the receiver's terminal readout untouched, and count correct answer transfer. Report zero-state, start-state-only and unrelated-state controls. This verifies that the learned state causally selects the answer in this **explicitly scaffolded** architecture; it is not evidence about the Sophontic or GPT-2 latent state.

## Run

From the lab directory, with the existing requirements:

```sh
python trace_control.py --out runs/trace-control --seeds 123 124 125
```

No transformer weights or author model are downloaded for this experiment. The next language-model experiment should use an explicit waypoint target then test when that scaffold is hidden or replaced, rather than treating structured routing success as proof that the natural-language problem is solved.
