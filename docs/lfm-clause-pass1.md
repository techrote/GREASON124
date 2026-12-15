# LFM2 directional clause curriculum, pass 1

[Exact hosted run](https://github.com/techrote/GREASON124/actions/runs/49432466393) · [Modified last-block tensor and raw predictions](https://github.com/techrote/GREASON124/actions/runs/49432466393/artifacts/16828619726)

The pinned LFM2‑350M received one natural-language relation at a time, with entity names consistently renamed to first-mention Alpha and second-mention Beta. Its task was to choose forward, reverse, or non-authoritative. The hard graph evaluator then assembled directed edges and either followed them or abstained on conflicts/cycles/missing terminals. It did not feed an answer or a gold next stop to the LFM. This is a **hybrid** learned clause reader plus exact traversal, not end-to-end language-model reasoning.

After 72 last-block updates, the model went from **0 to 48/48 strict flips** on the prior compound split (12–15 hops). However it scored **0/48** on a genuinely new compound wording family and **0/48** on the long familiar split, mostly abstaining on conflicting graphs. Short familiar was 18/48 and short decoy-heavy was 24/48. One strong holdout is not robust success. Pass 2 widens the primitive relation vocabulary and trains against both confirmed and rumour forms, keeps the original evaluation, and adds a new blind compound wording family. The original whole-riddle LFM comparison is a separate run.
