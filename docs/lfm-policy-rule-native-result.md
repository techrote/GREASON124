# Native six-shot rule interpretation did not generalize

[Successful corrected job](https://github.com/techrote/GREASON124/actions/runs/49610433137/job/152777932941) · [all scored margins](https://github.com/techrote/GREASON124/actions/runs/49610433137/artifacts/16915060162) · source `10f8cf2cdc38b36c4646154c2d48f6800e3e1ff6`.

Same isolated policy-direction task, using the actual checkpoint's token probabilities instead of a trained readout. Compare bare prompts, six balanced direct examples, and six balanced compositional examples; run both 0/1 label mappings and average the signed scores. The companion rule is never supplied at inference. Verified 11/11 fresh template pairs have opposite correct choices and identical word bags, before scoring; two premises constructions overlap, so 11 is a pair count, not 11 independent semantic families.

| Strict pairs, averaging label mappings | Previously tested 18 | Prior mixed 8 | Fresh 11 |
| --- | ---: | ---: | ---: |
| Zero-shot | 1/18 | 2/8 | 0/11 |
| Six direct demonstrations | 1/18 | 0/8 | 2/11 |
| Six compositional demonstrations | 2/18 | 1/8 | 0/11 |

The best fresh result is **2/11**, insufficient for an automatic precedence selector. Scores depend on numerical labels and prompt form; demonstrations do not repair this recipe. The initial fixtures failed the equality guard and the next attempt failed a tokenizer assumption; those attempts produced no scores. The completed scorer uses each candidate's actual tokenization, including the shared whitespace-token prefix, then compares the two differing final tokens. No evidence here of reliable standalone order/rule understanding.
