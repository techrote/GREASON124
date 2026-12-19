# Post-calibration mask churn under exactly tied choices

**2026-12-19 · archive-only diagnostic · Draft/HOLD.** Starting audit branch `157e315ecf878681e8dc1cccb187d43545d31eee`. The separate 25% matched language/application campaign still has no result; its cancelled run has zero artifacts. This diagnostic is not a replay of that campaign.

## Source and calculation

The verified [same-host recalibration archive](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320) is ZIP SHA-256 `e24d80176c227de259a9f9fab1d40515c9f9ff49da040095381a010ffce60382`; decoded `controlled-recalibration.json` SHA-256 `a6ee0afbe2ffede18300aae814c109aeb97d9339127a328d9d2a15839792983d`. These are the previously recorded same-host calibration arrays, not trained tensors or held-out routes. The 25%-drop masks are rethresholded from the archived vectors.

Hold the canonical initial mask fixed. Let `H` be experts with post score strictly above the kth score, `T` exactly tied at that score, `r = k - len(H)`, and `O` the old retained IDs. A legal post mask keeps all of `H` and selects exactly `r` from `T`. Minimum churn selects old IDs first within `T`; maximum chooses new IDs first. With `a = len(T ∩ O)` and `b = len(T - O)`, min swaps are `k - len(H ∩ O) - min(a,r)`, max swaps are `k - len(H ∩ O) - max(0,r-b)`. Canonical sorts by descending score then ascending ID. Check the selected sorted score vectors are identical; count assignments separately using the archived post-calibration hit vector.

| Experts kept | Routed block | Min / canonical / max swaps | Post-calibration hits of old mask | Hits of score-equivalent replacements |
|---|---:|---:|---:|---:|
| 24 / 32 | 20 | 1 / 5 / 8 | 6,671 / 8,768 | 8,768 / 8,768 |
| 24 / 32 | 21 | 0 / 5 / 8 | 8,768 / 8,768 | 8,768 / 8,768 |
| 16 / 32 | 20 | 4 / 4 / 4 | 6,644 / 8,768 | Not reported here |
| 16 / 32 | 21 | 2 / 3 / 3 | 8,759 / 8,768 | Not reported here |

At 25% drop, 9 of the 10 canonical swaps in blocks 20 and 21 are unnecessary to achieve the exact same post score vector and full **calibration** hit capture. In block 20, retaining tied IDs 20, 21, 23, 30 instead of canonical zero-hit entrants 3, 6, 10, 16 leaves only expert 1 mandatory. The entire old block-21 mask remains legal. This does not imply those tied experts are equivalent on unseen tokens, nor that block 20's old mask alone is as good.

## Next measured gate

Add overlap-first as a predeclared candidate, not a new pruning default. Against canonical and the original mask, compare both newly recruited and displaced expert IDs on the same held-out dense route trace; keep document strata and total hits visible. Only after that run paired NLL and the independently scored app cases using restored identical tuned tensors. Save the small set of trained tensors plus a pinned base and token digest before the expensive scoring phases. No model inference, training, CI dispatch, mainline merge, or held-out quality conclusion in this diagnostic.
