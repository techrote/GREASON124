# Fail-closed certificates for branching route puzzles

[Exact CI](https://github.com/techrote/GREASON124/actions/runs/49598575959/job/152735255054) · [stress results](https://github.com/techrote/GREASON124/actions/runs/49598575959/artifacts/16907382990) · source `719205969bc9e249499310bd89dfbde70ac68c56`.

This is a reusable deterministic verifier for already structured facts, not a learned or natural-language reader. A route can be certified only if every reachable branch terminates at one explicitly declared end. It returns a reproducible witness path or refuses with an alternate endpoint, a reachable open leaf, a reachable cycle, or exceeded node/edge budgets. A disconnected decoy never counts as evidence. A reachable loop fails even if it has an exit, because indefinite continuation remains possible.

The implementation matched a separate exhaustive path oracle on 2,700 small random graphs, and the fixed stress cases checked distinct branches, rejoining branches, dead ends, loops, two resource-budget failures and irrelevant disconnected loops. The 512 successive branching-and-rejoining points represent 2^512 valid paths in the baseline; the verifier visits the graph, not all possible paths. The baseline took about 1.5 ms in one Python check on the hosted CPU, not a latency guarantee.

Builder's contract: list every possible edge, independently selectable per node, and mark trusted ends. Do not model unresolved natural-language interpretation as certain, or correlated cross-vertex choices as independent if that changes the answer. Candidate graph extraction and authority remain the model failure point. Conditional policies must be resolved or supplied separately before relying on the result. No game repos or integrations changed.
