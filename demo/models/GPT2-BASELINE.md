# Vanilla GPT-2 124M comparison checkpoint

This is the exact **unmodified base weight file** pinned in the [Sophontic v1.0.0 model manifest](manifest.json), not the released Sophontic fine-tune and not the Foundation COCONUT comparison checkpoint.

| Identifier | Value |
| --- | --- |
| Model | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) |
| Revision | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| Source | [model.safetensors](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors) |
| File size | 548,105,171 bytes |
| SHA-256 | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| License and notice | [Modified MIT, OpenAI](GPT2-LICENSE); [attribution](../../ATTRIBUTION.md) |

The fork mirrors the original binary in its [baseline release](https://github.com/techrote/GREASON124/releases/tag/gpt2-124m-baseline-607a30d), with the license and checksum. It is not stored in ordinary Git history. To use the mirror from the fork root:

```sh
gh release download gpt2-124m-baseline-607a30d -R techrote/GREASON124 --pattern gpt2-124m.safetensors --dir demo/models/weights
python demo/models/fetch_gpt2_baseline.py --verify-only
```

To fetch directly from the source instead:

```sh
python demo/models/fetch_gpt2_baseline.py
python demo/models/fetch_gpt2_baseline.py --verify-only
```

The fetcher verifies the original bytes, then places them in the ignored weights directory. It does not install packages or load remote model code. A bad existing file is left untouched.

**Cross-comparison:** Use the same prompts, pair IDs, judge, device, precision and batch size across candidates. The [official plain GPT-2 adapter](pytorch/vanilla_gpt2_format_rescue.py) ranks the two boolean answer-token logits and does not run latent updates. This is format rescue and is not directly equivalent to unrestricted text generation. The released Sophontic adapter uses four latent updates plus its readout. Foundation COCONUT is a separate trained comparison in [the manifest](manifest.json). Report each readout policy and record model latency separately from downloads, loading, frame delivery and game simulation.
