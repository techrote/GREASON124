# Same-input recalibration isolates seven actual router mask changes

[Completed controlled job](https://github.com/techrote/GREASON124/actions/runs/49595292471/job/152723486442) · [full layer receipts](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320) · source `60da709800c637b8e84d04055b4ef55a6e64eb96`.

All three calibration passes used the same 32 unpadded, cached token sequences with SHA-256 `687768ef95f7cf9a0f8d2ce3ca36cd4cee0bc05ac71fd1b7e35f5117e738b9b1`, seed 23, same un-compacted BF16 model and same process. Runtime hooks directly observed routed blocks 0 through 21 in order, then the trainable output norm.

| Comparison | Blocks affected | Retained expert replacements at 50% |
| --- | --- | ---: |
| Initial vs no-update repeat | None; all 22 blocks exactly equal for hits, scores and masks | 0 |
| Repeat vs after 24 matched route updates | Blocks 20 and 21 only, 27 and 29 experts respectively with changed counts | 7 (4 and 3) |

Upstream blocks 0–19 remained exactly equal for all recorded quantities after training. This is a clean within-run case where late router tuning moves expert selection locally. It does **not** validate the earlier archival cross-run five-block movement or show that the seven new experts make the model better. The next application comparison must use the same trained state with and without this recalibrated mask, with no weights published.
