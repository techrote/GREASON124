# LFM REAP replay audit — Draft / HOLD

## Adverse receipt (retained)

- The unsuccessful 50% replay was [49617510910 / 152803425261](https://github.com/techrote/GREASON124/actions/runs/49617510910/job/152803425261), source `e5ab0b8d14517a4cba6aa73a3d846f34ccb9bb28`; failed-run artifact [16916458282](https://github.com/techrote/GREASON124/actions/runs/49617510910/artifacts/16916458282), uploaded ZIP SHA-256 `d41413a3febe892d2b07e461bf12ca695a9ceb603d00c2630ceeccf325b6d845`.
- Successful 50% calibration control [49595292471 / 152723486442](https://github.com/techrote/GREASON124/actions/runs/49595292471/job/152723486442), source `60da709800c637b8e84d04055b4ef55a6e64eb96`, [artifact 16907087320](https://github.com/techrote/GREASON124/actions/runs/49595292471/artifacts/16907087320). ZIP digest in download log `e24d80176c227de259a9f9fab1d40515c9f9ff49da040095381a010ffce60382`; replay reports decoded control JSON digest `a6ee0afbe2ffede18300aae814c109aeb97d9339127a328d9d2a15839792983d` and matching calibration ID digest `687768ef95f7cf9a0f8d2ce3ca36cd4cee0bc05ac71fd1b7e35f5117e738b9b1`.
- The archived payload writer emitted masks/evidence and routing/update counts, not trained tensors or optimizer/loss history; the replay guard's numerical reference is a literal in Python, not read from that archive. Actual archive losses below are from the producing job’s log. Both jobs report Ubuntu image `20261129.15.1` and CPU Torch 2.7.1; both sources set intra-op threads 4 and interop threads 1. The original logs do not establish identical CPU ISA or actual BF16 operator dispatch. Do not attribute the mismatch solely to hardware, nor use matched calibration IDs as a surrogate for identical training trajectory.

| Step | Literal guard | Archive producer log | Failed replay log |
|---:|---:|---:|---:|
| 4 | 1.3219538927 | 1.4151247740 | 1.3693380356 |
| 8 | 1.2288138866 | 1.1420383453 | 1.2776339054 |
| 12 | 1.3173931837 | 1.4824622869 | 1.3188226223 |
| 16 | 0.9580200911 | 0.9580200911 | 0.7699488401 |
| 20 | 0.9729161859 | 0.9885329604 | 0.9609246254 |
| 24 | 1.2398200035 | 1.2398200035 | 1.3528010845 |

Literal agrees with producer at 2/6; replay agrees with neither vector at 0/6 under the original 1e-5 threshold. No language or application scoring in that replay. Successful 50% same-host calibration control found zero swaps on repeated no-update calibration and 4+3 expert swaps in the last two blocks after training, not an application result.

Separate [75% order panel](https://github.com/techrote/GREASON124/actions/runs/49591287785/job/152709087976), same fixed mask and 190 held-out language tokens: prune→train 4.661308 mean NLL/105.77435 PPL; train→prune 4.738005/114.20611. This is a tiny language panel at 75%, not a verdict about recalibration or 25%.

## New one-job contrast

[49687447923](https://github.com/techrote/GREASON124/actions/runs/49687447923) at `ab5250b580fe300ab6ec07903c8d331de6b1567e`, ordinary `ubuntu-26.04` on public GREASON124, no larger runner. Exact invocation and preflight are in `.github/workflows/lfm-reap-same-state-25-0050.yml`. Pins LiquidAI/LFM2.5-8B-A1B-Base at `6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8`. Same-process test: calibrate twice with no update, run 24 updates once, recalibrate, score fixed→recalibrated→fixed using the same live trained tensors, hard-check restore consistency, report original/fresh NLL and PPL and independent grammar app quartets with no-model prefix/all-forward and abstention controls. Panel scope: two short language panels and six held-out quartets, not general reasoning. No historical identical-weights or cross-run speed claim. This note does not record a campaign result.

## Outcome — 2026-12-16 04:50 UTC

**Cancelled; no matched comparison result.** [Workflow](https://github.com/techrote/GREASON124/actions/runs/49687447923) and [job 153052317819](https://github.com/techrote/GREASON124/actions/runs/49687447923/job/153052317819) identify exact source `ab5250b580fe300ab6ec07903c8d331de6b1567e`. GitHub's job registry records the following UTC times:

| Step or state | Observed |
|---|---|
| Job start | 00:52:09 |
| Exact runtime set up | success, 00:52:13–00:52:51 |
| Pinned model fetch | success, 00:52:51–00:54:20 |
| Matched scoring | failure, 00:54:20–01:17:07 (22m 47s) |
| Artifact upload (configured always) | skipped at 01:17:07; run registry has zero artifacts |
| Job final disposition | cancelled; registry completion 01:39:09 |

The scoring step stopped **before** its scripted 29-minute timeout and before the 42-minute job limit as measured from job start. The later job finalization time is not evidence that scoring itself hit either limit. The GitHub job log endpoint returns `404 BlobNotFound` on repeat, and the single check annotation is not accessible through the current connection. No retained receipt identifies the last model phase or cancellation initiator. Do not assign root cause to time, memory, hardware, or an unstable mask from this metadata. In particular, neither a successful weight fetch nor a cancelled scoring job establishes any language, route, mask, or resource score.

**Keep the prior evidence separate.** The hard-coded replay guard agreed with its claimed producer at only two of six logged checkpoints. The producing ZIP did not include trained weights to re-identify numerically. The earlier same-host 50% no-update control passed (zero swaps) and actual tuning changed four plus three selections in the two final MoE blocks, which supports the need for a matched hypothesis, not a result for 25%.

**Disposition: no blind rerun.** A later separately scoped attempt should retain setup/identity before long scoring, emit phase timestamps and write compact mask/training/language/application progress after each completed stage, and enforce a scoring cutoff with explicit CI upload reserve. Predeclare identical language documents and route quartets for both masks, preserve the no-model and nuisance controls, and report only completed matched rows. If reducing the hard-to-afford third full fixed pass, use a declared fixed scoring sentinel plus exact live-tensor restoration (label the repeat scope as smaller). Do not treat an inference/synthetic smoke as a pretrained efficacy result.
