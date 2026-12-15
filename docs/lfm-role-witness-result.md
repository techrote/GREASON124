# Tiny fit witness: memorization verified, transfer still poor

[Exact job](https://github.com/techrote/GREASON124/actions/runs/49513136632/job/152432798687) · [full per-slot evidence](https://github.com/techrote/GREASON124/actions/runs/49513136632/artifacts/16865447137).

The terminal feature contrasts from slots 0 and 1 were zero in these prompts, slot 2 was rank 1, and slots 3–16 reached rank 8 on the fitted eight examples. This rank did not reliably align with the target: slot 16's fixed ridge readout fitted 8/8 but scored 4/8 on replacement names, 4/8 on held-out formulations, and 3/8 on both changes. Warm-starting that same readout and training four low-rank blocks for 24 steps kept the fit at 8/8 and produced 5/8, 3/8 and 4/8 respectively. Gradient norms 0.171→0.023 show the training path was live. These tiny diagnostics are not calibrated evidence that a layer generalizes.

The interface can learn a very small set, but neither full-acquisition nor transfer qualified. Change the inductive bias rather than restart the same loop: compare a position-aware, trainable relation stage with and without frozen LFM evidence using strictly matched generated grammars, data volume, and trust treatment. Avoid inferring a localizable latent proof circuit from representation rank.
