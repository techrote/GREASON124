# Realtime gate-control pilot

**Disposition:** Standalone research, not a CyberSand integration. No changes to CyberSand or ASTROMECHA. The [Sophontic demo](https://www.youtube.com/watch?v=DiklpJYqHH8) motivated a transfer test, not a claim about real-time control or general capability. See the fork's [upstream issue index](../../rag.md).

## What ran

- **Source:** upstream v1.0.0, commit `7dd05721ea53f70b3c59e8a6bd9289398d2b426e`. Both actual safetensors matched the published SHA-256. The official archive verifier also passed, covering 3,000 curriculum pairs / 30,000 recorded answer events; that check is distinct from running inference.
- **Fresh witness:** both models got the identical 24 released prompts (first pair of each of six families at levels 1 and 10). This is a smoke sample, not a full re-run.
- **Transfer witness:** eight seed-124 four-hop, two-branch gate scenarios. Each produces a base prompt, a swap of intermediate edges that must change the gate, and a disconnected reroute that must not change it. Terminal edges and premise vocabulary are unchanged by the intermediate swap. Tested both a type-membership wording and a terminal-property wording. This is a small static reasoning fixture, not a fluid solver, dynamic trajectory, agent training or a generalization proof.
- **Execution:** single-item inference, three warmup prompts, two CPU threads, EPYC 9V74 cloud slice, PyTorch 2.12.0+cpu. The tested models used their public adapters: Sophontic unrestricted token readout and stock GPT-2 constrained boolean format rescue. That readout difference is explicit, not an architecture-only A/B. Timings exclude load and game simulation. Use the [receipt](receipt.json) for exact witnesses and limits.

| Candidate | Fresh released answers | Novel answers (per wording) | Strict flips / holds (per wording) | Warm CPU p95: membership / property |
| --- | ---: | ---: | ---: | ---: |
| Sophontic 124M | 24/24 | 12/24 | 0/8 · 4/8 | 1,026 / 1,311 ms |
| Vanilla GPT-2 124M | 12/24 | 12/24 | 0/8 · 4/8 | 248 / 280 ms |
| Flat first-hop heuristic | — | 12/24 | 0/8 · 4/8 | <0.01 ms |
| Deterministic graph traversal | — | 24/24 | 8/8 · 8/8 | <0.01 ms |

Both models produced valid booleans and missed a 50 ms trial budget on every new decision. The oracle and flat baseline were also checked at 64 groups each on two seeds/depths. Traversal passed all 128 flips and all 128 holds; first-hop shortcut passed none of the flips. No claim about Windows/TITAN RTX latency, downstream rendering cost or trained transfer. For this particular task replacing the graph traversal with a model makes the controller worse.

## Control seam worth retaining

`gate_guard.gd` ran 10/10 headless tests under Godot 4.7.2. It validates advice against the current epoch, snapshot revision, newest request, legal action set and an illustrative three-tick deadline. It starts in shadow mode and uses the deterministic fallback on an invalid, expired, superseded or duplicated answer. The simulated clock and manually injected responses exercise acceptance semantics only; **there is no model IPC or physics loop attached to this fixture**.

For a game experiment, snapshot a compact, typed neighborhood at completed native ticks; at most one outstanding request and no synchronous inference on the game thread. The worker returns intent/utility for a few allowlisted actions, not steering inputs or writes into game state. Game owns validation, bounds, timing, fallback and actuator smoothing. Mark unsafe/unknown/changed observations as fallback, and measure end-to-end p50/p95/p99, stale/reject counts, tick time and outcome against a deterministic controller before enabling it. No arbitrary generation required.

**Next task that could justify learning:** a simulated maintenance/utility agent in a wet cavern: choose a short waypoint or wait while the flood changes, under partial observations and delayed effects. First record replayable sensor windows and actions from native game scenes. Compare a simple topology-and-threshold policy, a tiny learned recurrent or graph policy trained from scratch, and a checkpoint-derived head only if it improves held-out outcomes at the same compute budget. Test topology swaps, unseen layouts, distractions and delays. Keep ASTROMECHA optional and limit first reuse to non-combat navigation and docking intent. Do not substitute this toy gate benchmark for those game trials.

## Re-run

```sh
cd experiments/realtime-control
python gate_probe.py --pairs 64
python gate_probe.py --pairs 64 --depth 6 --seed 125
godot --headless --script gate_guard.gd
# Python 3.12 with upstream PyTorch adapter dependencies; no model bytes copied here.
python gate_probe.py --pairs 8 --upstream /path/to/upstream-v1.0.0 --checkpoint /path/to/sophontic.safetensors
python gate_probe.py --pairs 8 --upstream /path/to/upstream-v1.0.0 --base-checkpoint /path/to/gpt2-124m.safetensors
```

See [exact GPT-2 baseline](https://github.com/techrote/GREASON124/blob/925bb8c0ac6f60150fe71ceeed004c51ee4457a3/demo/models/GPT2-BASELINE.md) for the verified fetcher. The terminal-only LM projection and causal prefix reuse are possible follow-up speed controls, not tested improvements. Keep an unmodified runner as the parity reference before optimizing or quantizing.
