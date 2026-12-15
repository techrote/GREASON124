# Factorized 350M-assisted chain reader: 320/320 complete quartets

[Exact job](https://github.com/techrote/GREASON124/actions/runs/49531055106/job/152495155205) · [full results](https://github.com/techrote/GREASON124/actions/runs/49531055106/artifacts/16871819886).

Both combinations of frozen-LFM trust with either cue-only or fused direction got 64/64 complete quartets on **each** of five route sets. That is 320/320 quartets and 1,280/1,280 worlds, including 42–56- and 58–72-hop sets with new confirmed/trust wording and 32 rumour entries per world. The two longer sets share grammar and use different topology seeds and depth bands; they are not two independent language families. Zeroed direction scores yielded zero flips. The two factorized arms rejected every injected undirected fork and cycle (80 each).

The LFM contribution that earned its place here was recognizing untrusted source language. Adding LFM to direction, once the trust head was shared, did not change the measured answers: simple position-aware direction features were enough on these templates. This is a qualified result for *denoising an assumed single chain*, not evidence of native 72-hop proof computation and not general-purpose directed path certification.

The distinction matters on contradictory arrows. A deliberate oracle witness in [test_chain_authority.py](../experiments/perturbation-riddle-lab/test_chain_authority.py) has identical undirected topology in all three variants: coherent chain, directed dead end, and directed fork. Endpoint voting answers all three; the authoritative-directed checker abstains on the latter two. No game code was changed.
