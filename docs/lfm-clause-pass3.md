# LFM clause reader pass 3: targeted error replay

[Hosted run](https://github.com/techrote/GREASON124/actions/runs/49434980703) · [Restorable trained last block and evaluations](https://github.com/techrote/GREASON124/actions/runs/49434980703/artifacts/16829844641) · [Permanent compact receipt](lfm-clause-pass3.json)

After 96 warm-start replay updates, the LFM hybrid reached 64/64 strict flips and 64/64 holds on six evaluation sets: short familiar, long familiar, decoy-heavy, first unseen-short, first compound, and the first rewrites of compound. Long familiar reaches 8–11 hops. The two solved compound sets run 12–15 hops. Some tasks formerly classed as blind became development once failures had been diagnosed and their clause idioms were replayed. Do not claim these retests are independent evidence.

The held-out alternate wording set at 12–15 hops still got 0/64, all predictions abstaining due conflicting parsed edges. The separately frozen 28–36-hop / 32-rumour task also got 0/128, all cases without a valid path. This remains well behind the structured classifier on hardest wording/length. Pass 4 explicitly makes the original blind36 wording developmental and tests a different frozen 36-hop wording set while keeping the original six regression splits. The source copy is last-block-only; the solver underneath still performs deterministic routing.
