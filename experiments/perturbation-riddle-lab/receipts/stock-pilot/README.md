# Stock GPT-2 CPU pilot, 2026-12-15 UTC

**Outcome: working pipeline, no learning result.** Matched A/B used the exact stock checkpoint (`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`), the last two blocks and final layer norm trainable, one pass over 96 train quartets, 48 updates with two quartets per batch, and 16 held-out quartets per split. Both training arms began at exactly the same answer-only loss on the first batch. Six unit tests and both random-model end-to-end smokes (unedited and editorial) passed. No Sprocket-generated material or other fine-tune was used in this run.

| Split | Answer-only accuracy | Paired accuracy | Strict flips, either trained arm | Strict holds, answer-only / paired |
|---|---:|---:|---:|---:|
| Dev | 28.125% | 25% | 0/32 | 8/32 / 6/32 |
| Lexical | 28.125% | 28.125% | 0/32 | 9/32 / 9/32 |
| Transfer | 21.875% | 21.875% | 0/32 | 7/32 / 7/32 |

Neither trained arm solved a complete quartet. The graph oracle solved every quartet. The prop-list shortcut had 50% per-example accuracy but 0 strict flips, holds, or cue-conflict successes; stock predicted A on all evaluation cells. The pilot does not show a benefit from the paired loss, nor does it rule one out at larger scale. Exact per-quartet predictions, metrics, timing and hashes are in this folder. No model weights were saved.

Reproduce with data seed 42 and trainer seed 123:

```sh
python riddles.py build --out pilot-data --seed 42 --count 96 --eval-count 16
python train.py --data pilot-data --out stock-pilot --steps 48 --batch 2 --last-blocks 2 --threads 4 --device cpu
```
