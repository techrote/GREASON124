# Stock GPT-2 behavioral eligibility — 2026-12-30 (Draft/HOLD)

Base: `3acfc1a2df1ab5f2fd8b36907360d5a0289a0e4b`. The existing frozen receiver/donor preflight and pair/scorer code remain unchanged. This is **actual unmodified stock model inference**, not a synthetic score, trained model result, activation intervention or transfer attempt.

## Identity and execution

Original `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; all four files fetched directly from that immutable Hugging Face revision and SHA-256 verified before model loading:

| File | SHA-256 |
|---|---|
| model.safetensors | 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707 |
| config.json | 0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4 |
| tokenizer.json | 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6 |
| tokenizer_config.json | 5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f |

The exact frozen table digest is `ac3a2ec254be870f104ebaca0bacc3d4bcaa0c79353e76f8c1dd5c66bc3e909c`. The new adapter invokes the unchanged preflight and independently reconstructs its canonical table before scoring. All 1,024 actual token sequences were distinct 57-token prompts at relay splice index 41 (zero-based): 768 receiver suffix prompts and 256 donor twins across 128 prefixes. Both answer completions are validated for every prompt. The unchanged preflight found all 128 deliberate upstream mutations.

CPU float32 inference on Dot cloud, Python 3.12.16, Torch 2.7.1+cpu, Transformers 4.53.3, tokenizers 0.21.4 and safetensors 0.6.2, batch 16, 8 CPU threads. Exact local stock safetensors only, no remote code, no extra adapters, no gradients, eval/inference mode, tied input/output embeddings verified. Forward uses final-token logits via the stock model's `logits_to_keep=1`; neither logits nor model are transformed. The input tensors contain only the verified token IDs (no gold or record identities). Extract the two **raw** logits at token 645 (no) and 3763 (yes). No generation, temperature, fine-tuning, correction, intervention, alternate threshold or eligible-case filtering. 72.871 seconds wall for the adapter campaign including model load and output persistence. All 11 local adapter tests passed including the actual tokenizer test; the unchanged scorer's six assertions also pass. Replaying the unchanged scorer on the frozen receipt exactly reproduced the summary digest.

## Observed stock behavior

**All 1,024 of 1,024 restricted two-way no/yes choices favored yes.** This is not a statement that yes had the highest logit across the whole GPT-2 vocabulary. There were no ties. Margins yes-minus-no: min 0.9399033, median 1.7649651, max 2.5665359. The per-token model distribution is not interpreted as calibrated confidence.

| Family | Prefixes | Receiver correct pointwise /384 | All six receiver outputs correct /64 | Both donor answers correct /64 | Eligible directional pairs /56 |
|---|---:|---:|---:|---:|---:|
| fit | 64 | 192 | 0 | 14 | 0 |
| holdout | 64 | 192 | 0 | 18 | 0 |
| total | 128 | 384/768 | 0/128 | 32/128 | 0/112 |

The 32 complete donor twins are exactly the rows whose true relay and independent answers are both yes. No mask0 response was correct, whereas all mask1 responses were correct. Per family, the correct counts in slot order (pass0, pass1, inverse0, inverse1, mask0, mask1, donorRelay, donorIndependent), each out of 64:
- fit: 28, 28, 36, 36, 0, 64, 28, 32.
- holdout: 36, 36, 28, 28, 0, 64, 36, 32.

The frozen scorer retained 56 distinct pairs (40 one-bit apart, 16 two-bit) and all 16 unpaired prefixes in the original denominator. Zero of 56 pairs were eligible in both directions (the scorer strata count this as zero of 112 repeated directions). All 1,024 raw pairs are retained, with no failed donor replacement or selected subdenominator.

**Disposition:** this exact unpatched stock model and prompt protocol supply no eligible complete receiver/donor transfer contrast. A representation intervention is **untestable**, not a negative claim about successful or failed causal transfer, GPT-2's general reasoning, or Sophontic. The useful next gate is a separately preregistered format contrast (e.g. balanced few-shot or alternative answer-token format), chosen only on fit prompts, then frozen before evaluating a distinct held vocabulary/logic set. Do not reinterpret this run by shifting the logit threshold, selecting a favorable subset or training on these held outputs.

## Reproduce and audit

Use a clean local directory holding only the four pinned model files. Install CPU Torch 2.7.1, Transformers 4.53.3, safetensors 0.6.2 and tokenizers 0.21.4. Run from this experiment directory:

```sh
STOCK_TOKENIZER_PATH=/path/to/stock-model/tokenizer.json python test_stock_inference_adapter.py
node stock-behavior-eligibility.cjs --self-test
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 python stock_inference_adapter.py \
  --model-dir /path/to/stock-model --output stock-scores-replay.json --threads 8 --batch 16
node stock-behavior-eligibility.cjs stock-scores-replay.json > stock-summary-replay.json
```

The recorded evidence does not depend on network inference or Actions. Exact floating values can vary with numerical runtime/hardware; report any identity or eligibility discrepancies separately rather than silently accepting a different result.

- `stock-scores.json`: raw synthetic-fixture group IDs and actual two-way model logits, model file hashes/runtime and frozen preflight receipt; 90,594 bytes; SHA-256 `c59f707752239fb988ed406ccd479078fba40861737c8f8894eda3df88fb962b`.
- `stock-summary.json`: unchanged scorer output; 9,541 bytes; SHA-256 `33df5a55077b4eab768449d600ddbe62c43eed0a7c9c52ffd03fd2f8be80a343`.
- No model/tokenizer weights, dependency environment or local machine data belong in Git. No hosted workflow was dispatched or training performed; this is scoped stock behavior evidence only.

## Receipt-recovery replay (same 2026-12-30 schedule)

The transient cloud workspace was reset after the first inference, so the exact pinned run was repeated solely to restore the receipt. The original adapter and preflight/scorer source blobs were restored byte-for-byte; no new experimental condition. CPU-only, offline, same runtime, same batch and threads; wall 65.569s.

Replay raw SHA-256: `c59f707752239fb988ed406ccd479078fba40861737c8f8894eda3df88fb962b` (90,594 bytes); byte-identical to first run.
Replay scorer summary SHA-256: `33df5a55077b4eab768449d600ddbe62c43eed0a7c9c52ffd03fd2f8be80a343`; byte-identical to first run.
Choices: 1024/1024 favored yes; 0 ties. Yes-minus-no margins min 0.9399033, median 1.7649651, max 2.5665359. Counts: `{"donors_both_correct": 32, "eligible_directional_pairs": 0, "eligible_in_both_directions": 0, "prefixes": 128, "receivers_complete": 0, "ties": 0}`.
All eleven local adapter tests, including the real tokenizer case, and six original scorer assertions passed again. The raw files now reside in persistent Library transfer; no weights, private data, training or new CI.
