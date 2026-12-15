# LFM clause reader pass 2: why it still failed to transfer

[Training run](https://github.com/techrote/GREASON124/actions/runs/49433194086) · [Last-block artifact](https://github.com/techrote/GREASON124/actions/runs/49433194086/artifacts/16831055012) · [Clause-decision diagnostic](https://github.com/techrote/GREASON124/actions/runs/49434660265/job/152168371444)

The 168-update fine-tune got **64/64 strict flips** on the earlier 12–15-hop compound split, **36/64** on new familiar instances, **46/64** on the short decoy-heavy split, and **0/64** on each of familiar-long, fresh-compound, and blind-compound. The original stock classifier got zero strict flips on every split. Failures on the new 12–15-hop wording sets were graph conflicts and abstention, not wrong eventual answers that happen to look plausible.

Remote readback of clause predictions found a concrete failure: the tuned model misread “Immediately after Alpha, you reach Beta” as Beta → Alpha despite seeing that family in training, and similar departure and one-way corridor phrasings also reversed or were marked untrusted. A single systematically wrong relation across a long route can create repeated graph conflicts. The next run warm-starts from these exact replacement parameters and replays diagnosed forward errors against reverse and unverified contrasts. Those old blind splits now count as development. The new external check is the structured track's already-frozen 64-quartet, 28–36-hop / 32-rumour benchmark, with no exact confirmed clause templates added to replay. It was not opened when selecting this LFM replay curriculum.

This remains a learned LFM clause parser plus exact graph execution, not a claim that raw direct LFM can reason through the same passage.
