---
title: Source-only sentence-boundary pilot, 50 cases (synthesis only)
type: experiment
tags: [synthesis, consensus, sentence-boundary, pilot, v4]
sources:
  - ../outputs/trajectory_reviews/archives/source-only-sentence-boundary-50cases-20260907-023037/pilot_summary.json
  - ../outputs/trajectory_reviews/archives/source-only-sentence-boundary-50cases-20260907-023037/case_comparison.csv
  - ../codes/gigaspeech/future_sampling/sentence_boundary_helpers.py
created: 2026-09-07
updated: 2026-12-20
---

# Source-only sentence-boundary pilot: 50 cases

> **Outcome (added 2026-12-20):** the boundary flags tested here (source-only sampler context, sentence anchor, sentence-end completion with matched punctuation) shipped in the v4 35k run and recovered COMET at all four latencies ([[consensus-method-evolution]], Change 2); the prompt change followed in [[2026-09-suffix-icl-v3-50cases]]. "No 40K follow-up is authorized here" below is the 2026-09-07 scope. The three-hour monitor and the repair job chain below (10340823_2, 10344232, ...) are the state at the time; launcher 10344232 was replaced by 10345373 ([[2026-09-east-qwen36-teacher-results]]). Predecessor: [[2026-09-boundary-pilot-three-cases]].

## Scope and status

**Completed and independently verified on 2026-09-07 UTC:** all 100 outputs
(50 paired cases) passed the frozen guard; report job `10340813` completed.
See the results and viewer sections below. Do not resubmit this pilot.

Submitted on 2026-09-07 UTC (2026-09-06 EDT) at the user's request. This is
**synthesis-only**, not a 50-example training run and not a new 40K run.
No production outputs or frozen training arguments were changed.

- Run: `source-only-sentence-boundary-50cases-20260907-023037`.
- Selection job: `10340739`, completed successfully.
- Timing array: `10340752`, tasks 0-3, two L40S GPUs each, at most eight GPUs.
- Exact-output validation/report job: `10340813`, after successful timing array.
- Scheduling: `preempt/preempt_qos`, `--requeue`, eight-hour requested limit,
  one-hour requested minimum; preempt windows may still be shorter.
- CPU jobs use `preempt/preempt_cpu_qos`.
- Ordinary `Nice=0`; no privileged priority or QoS escalation was attempted.

Initial runtime check: array task 0 started on `babel-q9-24`; all three model
services passed health checks in approximately 192 seconds combined startup wait.
The other three tasks were pending for normal Priority. No pilot result is claimed
complete from scheduler state alone.

Remote run manifest:
`/home/haolingp/slurm_runs/source-only-sentence-boundary-50cases-20260907-023037/run_manifest.json`

Output root:
`/data/user_data/haolingp/data_synthesis/outputs/gigaspeech/consensus_decoding_pilots/source-only-sentence-boundary-50cases-20260907-023037`

## Fixed cases and comparison

Exactly 50 unique cases from the frozen first-40K synthesis input pool: three
diagnostic anchors (original rows 10, 70, 33) plus 47 cases sampled by shuffled
round-robin source groups with seed 42. The selection spans 48 source recording
IDs, but all are audiobook data, not a cross-domain benchmark. Selection and
original row mappings are pinned in `selection/cases.json` with TSV SHA-256s.

Each case has two arms, so the required complete output count is **100**:

| Arm | Sampler context | Prefix window | Sentence-end behavior |
| --- | --- | --- | --- |
| baseline | observed English plus committed Chinese | current dataset unit | original final-chunk completion only |
| source_only_boundary | observed English only | current observed English sentence | skip futures, directly complete translation, match terminal punctuation |

Treatment flags:

```sh
--targeted-sampler-context source-only
--future-source-window-mode sentence-anchor
--sentence-end-completion
--sentence-end-boundary-mode conservative
--sentence-end-punctuation match-source
```

Both arms retain Qwen3.8 + Gemma samplers, Qwen3.6 translator, 20 candidates per
sampler, seed 1015, strict voting, and one case at a time per worker. Both fail
on sampler API errors rather than converting outages into apparent READ decisions.
The new arm does not enable `until-closed` or sentence-aware future joining.

This compares the complete bundle, not an isolated causal test of removing
Chinese. Shared sampler seeds do not make translation/probe inference bit-stable.

## Boundary behavior and limitations

The sampler receives the observed current English sentence, independent of
`src_text_full` item boundaries. It never receives unobserved reference text.
The window is capped at 128 words and cannot recover context from earlier rows.
No committed Chinese is included in the treatment sampler prompt **or seed**;
the translator still receives full observed source context and committed Chinese.

Recognized English sentence ends map to Chinese period, exclamation mark or
question mark. Direct completion requests that mark. A deterministic post-step
normalizes only the newly emitted delta's trailing punctuation, preserving closing
quotes. Empty source chunks do not trigger fresh sampling in the treatment.

Already-committed text is immutable. Conflicting historical punctuation and empty
translations are explicitly audited, not silently rewritten or labeled repaired.
Token-truncated boundary completions fail rather than receive a fabricated ending.
The conservative detector defers abbreviations, initials, ellipses and digit-final
periods. These choices can miss real boundaries; inspect them in the pilot.

Closing punctuation is not a guarantee against unsupported content or repetition.
All raw boundary deltas and corrections are stored in `boundary_audit` and logs.

## Reliability and verification

The earlier three-case job `10335059` ([[2026-09-boundary-pilot-three-cases]], the Predecessor of this pilot) remains preserved and incomplete (7/15
verified outputs). This new run does not overwrite it or trust its DONE markers.

The harness now exits on TERM/INT and failed timing pipelines. It validates
actual ID, source, full trajectory, actions, prediction concatenation, timing step
settings and verbose evidence before writing completion markers or skipping work.
Interrupted/corrupt attempts are archived, not deleted. Runtime copies are pinned
by SHA-256 in the new manifest; the remote checkout was pulled with `--ff-only`.

Local verification: 28 tests passed; the 24 deployed helper/timing/guard tests
also passed on Babel's login-node Python. Shell syntax and git whitespace checks
passed. This does not substitute for GPU runtime validation.

Expected report artifacts after all 100 outputs validate:

- `pilot_summary.json`: complete per-case results and summary counts.
- `case_comparison.csv`: predictions, references, READ/WRITE counts, char-BLEU
  and word-based LAAL for both arms, including regressions.
- `row_<pilot-row>/<arm>/task_00/per_utt/<utt-id>.json`: complete trajectories.
- Corresponding verbose logs retain raw/selected futures and filter summaries.

Pilot LAAL is word-based, **not milliseconds** and not LongYAAL from speech
evaluation. Do not infer a downstream Simul-tst improvement from these scores.
Review unsupported additions, omissions, repeated text, sentence boundaries and
WRITE bursts before deciding whether to scale. No 40K follow-up is authorized here.

## Follow-up: per-chunk input audit and viewer

At the user's request, the local timing step now additionally emits `[FutureSampling]`
events with exact input prefix, context mode, prepared window, and called/skipped
reason, also stored in `sampling_audit`. This is logging only. It is **not deployed
over the already-frozen 50-case runtime**; that runtime already prints every
prepared prefix and the branch markers needed to distinguish actual sampling
from sentence-end/final/empty-source skips. No pilot job is restarted for logging.

The viewer parser supports both formats. It never labels an unused prepared
window as model input. A zero-future sampling call remains distinct from a skipped
call. The table retains `src_text_full` at the top, new English chunks, actual
sampler prefix, translator context, Chinese delta and cumulative Chinese. Expanded
inputs retain whitespace and display raw/adjusted boundary deltas and conflicts.
No sentence-aware join is silently reconstructed using a different rule.

After all 100 outputs pass the pilot guard/report, build separate 50-case bundles
using `build_review_bundle.py --pilot-arm baseline` and
`--pilot-arm source_only_boundary`, both with `--require-complete` and the frozen
selection TSV. Use a new review root; preserve existing viewers and raw outputs.
The existing three-hour monitor is responsible for importing and presenting these
completed results. Local timing/helper tests: 29 passed; viewer parser tests: 10
passed. Browser QA uses historical data and explicit test fixtures, not invented
50-case results. Desktop and mobile browser checks passed: no JavaScript errors,
exact whitespace preservation, skipped/direct-translation states, unknown inputs,
and raw/adjusted boundary deltas. Existing viewers were not replaced with QA data.

## Reference-job repair and GPU ordering

During submission, EAST train `10329385_2` failed after 34 seconds on
`babel-o9-16`, before training steps, with an NCCL shared-memory attach error.
The logs and original job remain intact. The suspect node is excluded from this
pilot and the exact training retry, without claiming a confirmed hardware cause.

- Exact unchanged training retry: `10340823_2`, afterany `10340752`.
- EAST eval launcher `10329386`: afterok `10340823` plus afterany `10340752`.
- Simul generation `10329388`: afterok `10340823`.
- Other downstream jobs remain in place; broken old training dependencies were replaced.

Training still uses exactly 12,500 examples, selection seed 42 and the unchanged
`scripts/train/train_consensus_s.sh` LoRA recipe. Its SHA-256 is
`7bc6668c1522612b69ebbec7860c4544b3bc768c15e65f1f61dacc6c3d1dc9aa`.

The pilot has precedence over the reference training retry as requested. Its
eight GPUs cannot overlap that retry or the subsequent 16-GPU EAST evaluation.
Later EAST evaluation (16) and Simul generation/MetricX (8) retain the 24-GPU cap.
Before any pilot replacement, re-audit live jobs and rewire these guards as needed;
an old satisfied afterany dependency must not allow a replacement to exceed the cap.

## Completed results: 2026-09-07

Both arms have exactly the same 50 selected IDs and 1,234 chunk steps each.
The frozen guard verified IDs, source, settings, complete trajectories, actions,
prediction concatenation and verbose evidence for every output. All 100 audio
clips were extracted successfully for the two review bundles.

| Synthesis diagnostic | Baseline | Source-only boundary | Change |
| --- | ---: | ---: | ---: |
| Mean per-case char-BLEU | 45.0183 | 46.9456 | +1.9273 |
| Mean word-based text LAAL | 7.3273 | 6.2348 | -1.0925 |

These are not corpus BLEU, milliseconds, or downstream speech results.
Of 50 pairs, BLEU increased in 28, decreased in 18 and tied in 4. Text LAAL
decreased in 34, increased in 15 and tied in 1. Both improved in 21 cases.
Excluding the three hand-selected diagnostic anchors, the 47 stratified cases
had mean changes of +1.0153 char-BLEU and -1.1130 text LAAL. The headline mean
must not obscure the diagnostic-case selection or per-case regressions.

| Case | Baseline BLEU | New BLEU | Baseline text LAAL | New text LAAL |
| --- | ---: | ---: | ---: | ---: |
| AUD0000000003_1015, diagnostic | 24.1541 | 66.0193 | 9.8507 | 6.1429 |
| AUD0000000003_1125, diagnostic | 56.9100 | 63.6908 | 5.8776 | 7.4694 |
| AUD0000000003_1059, diagnostic | 58.6241 | 58.6241 | 6.7039 | 6.5066 |
| AUD0000000021_45, largest BLEU regression | 48.0506 | 30.3316 | 9.5955 | 8.0381 |
| AUD0000000029_52, largest LAAL regression | 28.0919 | 27.9902 | 3.0301 | 5.9877 |

The downloadable original CSV retains full precision. Observations from targeted
output inspection, not an
exhaustive human annotation of all 50 cases:

- In 1015 the baseline adds the phrase about fragments on the ground; the new
  output closes the first sentence directly without that phrase. This reproduces
  the intended structural fix, but does not prove general hallucination removal.
- In 1125 the new output has higher BLEU but later commits (higher LAAL), and
  quotation marks still warrant source inspection.
- In 0021_45 the new wording is less natural in several places despite earlier
  commits; its BLEU is 17.72 points lower. Punctuation handling does not fix all
  lexical/semantic errors.
- In 0081_118 the final predictions are identical while LAAL worsens from 5.28
  to 7.19. Final-text scores alone miss changed commit timing.

New-arm logs show 988 sampling dispatches, 126 non-final sentence-end skips,
70 no-new-source skips and 50 final-chunk skips. The baseline has 1,159
dispatches, 25 empty-prefix skips and 50 final skips. All 2,468 chunk input
states are accounted for, with no fabricated or unknown prefixes.
The 156 punctuation audits are 148 `unchanged` and 8 `already_closed`; no
post-hoc punctuation replacement occurred in this sample. This tests the bundled
prompt/anchor/direct-completion behavior, not evidence that deterministic
punctuation rewriting rescued these outputs. No new 40K run was launched.

## Completed review websites

- Comparison and all 50 paired scores: <http://127.0.0.1:8768/>.
- New method: <http://127.0.0.1:8768/source_only_boundary/#case=AUD0000000003_1015>.
- Baseline: <http://127.0.0.1:8768/baseline/#case=AUD0000000003_1015>.

These URLs are local only and require the local server. Existing 8766/8767
viewers are preserved. The new local bundle is
`/private/tmp/trajectory-viewer-source-only50-20260907`; the durable remote bundle
is `<run-home>/review`, and its source files/selection/report remain on BABEL.
The new comparison page includes all 100 result rows in a downloadable CSV,
explicit regression counts, matched-case links and regression-first sorting.
No Google Sheet values or historical results were edited.

Verification: 29 timing/helper/guard tests, 10 viewer parser tests, browser QA
on both actual 50-case arms at desktop/mobile sizes, and comparison-page checks
for all 50 pairs and regression sorting. Real 1015 has 15 rows and its chunk 4
is correctly labeled as a sentence-end skip. No JavaScript errors were observed.

## Reference evaluation repair: 2026-09-07

EAST training retry `10340823_2` completed with the unchanged recipe. Its export
is `v0-20260907-153451-hf`. The old, already-submitted eval launcher snapshot
truncated the comma-separated `CHILD_EXCLUDE` passed through Slurm `--export`
to just `babel-p9-32`; updating the repository did not update that snapshot.
ACL tasks `10343934_2` on `babel-o5-32` and `_3` on `babel-n5-32` produced no
segment instances and repeatedly stalled in shared-memory broadcast for over
50 minutes. Only those tasks were cancelled.

- Exact ACL repair: `10344229`, logical tasks 2/3 (1920/2880), same export,
  Standard prompt and inference arguments, full 25-node exclusion list.
- Existing ACL 960/3840 outputs are preserved. Eval `10343935` now depends on
  the repair; original healthy Simul-tst inference `10343936` and eval `10343937`
  are unchanged. No inference algorithm changes were made.
- Pending Simul baseline launcher `10329393` was replaced by `10344232` with
  the current script and semicolon-encoded full exclusions. Its dependencies
  remain Simul training `10329392` and EAST gate `10329387`; gate `10329394`
  was rewired before cancelling the obsolete pending launcher.

Repairs were submitted held, dependencies rewired, old tasks stopped and GPU
usage checked before release. Simul generation remains throttled to eight;
the total cap remains 24. Treat the new `babel-o5-32` exclusion as a runtime
SHM precaution, not proof of faulty hardware. Latest IDs are appended to the
root and child manifests; keep the three-hour monitor for unfinished baselines.
