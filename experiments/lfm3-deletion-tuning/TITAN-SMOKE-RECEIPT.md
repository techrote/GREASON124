# TITAN RTX: bounded LFM3 deletion-tuning smoke

- Model: `LiquidAI/LFM3-1.7B@1da06bec6a819da10b54c67e5c90972b46d81871` (post-trained text model). Safetensors SHA-256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`; tokenizer JSON SHA-256 `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`; expected pinned architecture/config Git blob hashes verified before import.
- Local NVIDIA TITAN RTX (24 GiB), Windows, driver 581.80; private Torch 2.11.0+cu128 and installed Transformers 5.24.0. CUDA works, no native BF16, so test used FP16 with FP32 mask logits and eager attention, not Barber’s precision/hardware.
- First attempt stopped before weights loaded: the CUDA wheel saw an incompatible optional system torchvision (`torchvision::nms does not exist`). The successful text-only script at `44b6259a3480927ac27c2357d4424d4c54f0f971` hides unrelated optional media extensions only within its process. Nothing was uninstalled and no persistent system runtime defaults changed.
- Run: `python smoke.py --checkpoint <verified local full snapshot> --device cuda --steps 4`; launcher had a 180 s timeout and CUDA allocation fraction 0.60. Four optimizer updates, alternate two short fixed token sequences, one layer’s 8,192 candidate gate weights. Original parameter version and no-gradient guard passed. Real hard all-keep and exact restoration match original logits, deliberate deletion visibly changes logits, and hard-mask serialization round-trips in process. Peak PyTorch allocator counters 3,364 MiB allocated / 3,436 MiB reserved, not total GPU process or full-run footprint. 9.20 s includes loading and four steps, excludes downloads and package install.
- This is a runtime and math smoke, **not** evidence of transfer or full-mask feasibility. 2,439 sign crossings in a selected subset after four smoke steps are not a calibrated sparsity result. No trained model or mask is published; no Wordle benchmark, held-out graph evaluation, or full-mask training ran. A clean process round-trip of a trained artifact remains a later gate.

```jsonl
{"stage": "synthetic", "exact_all_keep": true, "exact_restore": true, "signed_deletion_delta": 6.0, "mask_only_gradient": true}
{"stage": "real_forward", "revision": "1da06bec6a819da10b54c67e5c90972b46d81871", "device": "cuda", "dtype": "torch.float16", "layer": 12, "sampled": 8192, "exact_keep_maxdiff": 0.0, "known_deletion_maxdiff": 0.0390625, "restore_maxdiff": 0.0, "seconds": 8.45}
{"stage": "step", "index": 1, "loss": 2.8441288, "gradient_max": 0.005412124563008547}
{"stage": "step", "index": 2, "loss": 3.4744706, "gradient_max": 0.0017660820158198476}
{"stage": "step", "index": 3, "loss": 2.8332884, "gradient_max": 0.006790695246309042}
{"stage": "step", "index": 4, "loss": 3.467128, "gradient_max": 0.0024374311324208975}
{"stage": "summary", "revision": "1da06bec6a819da10b54c67e5c90972b46d81871", "steps": 4, "device": "cuda", "dtype": "torch.float16", "base_unchanged": true, "hard_mask_roundtrip": true, "mask_deleted": 2439, "mask_subset": 8192, "peak_allocated_mib": 3364, "peak_reserved_mib": 3436, "seconds": 9.2, "torch": "2.11.0+cu128", "gpu": "NVIDIA TITAN RTX"}
```
