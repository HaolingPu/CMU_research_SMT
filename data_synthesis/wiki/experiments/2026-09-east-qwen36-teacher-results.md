---
title: EAST Qwen3.6 teacher control - 12,500 examples, both evaluation sets
type: experiment
tags: [east, teacher-control, qwen36, evaluation, regression, latency]
sources:
  - scripts/train/train_consensus_s.sh
  - scripts/infer/infer_slurm.sh
  - scripts/infer/infer_slurm_simultst.sh
  - scripts/infer/eval_all_ckpts.sh
  - scripts/infer/eval_all_ckpts_simultst.sh
  - ../outputs/teacher_baseline_audits/2026-09-07-east-12500/verified_scores.json
created: 2026-09-07
updated: 2026-12-20
---

# EAST Qwen3.6 teacher: completed results

> **Note (added 2026-12-20):** the five `scripts/` paths in `sources:` were removed from `main` on 2026-12-12; they resolve in git tag `archive/mac-feature-home-checkout-20261212`. BLEU in the tables below is the pre-2026-09-14 OmniSTEval score, in which hypotheses were NFKC-normalized but references were not (4-8 BLEU per system, unequal; see [[checkpoint-evaluation]]); XCOMET-XL and LongYAAL are unaffected. The evaluation audio is the pre-"final audio" version (intro music not cut; the final-audio rule dates from 2026-11-17).
>
> **Outcome (added 2026-12-20):** the Simul-MuST-C Qwen3.6 teacher control was later trained (checkpoint `v0-20260908-082137-hf`) and evaluated: ACL BLEU 38.0 / 43.6 / 44.5 / 44.4, XCOMET-XL .670 / .726 / .735 / .732; Simul-tst BLEU 40.2 / 45.1 / 45.6 / 45.7, XCOMET-XL .773 / .813 / .818 / .819 (rows in [[2026-09-ambiguity-fsetv2-40k]]; training manifest 12,196 rows). The "Remaining pipeline and safeguards" section below is the 2026-09-07 state. A related cancelled ablation on the same synthesis: [[2026-09-east-lowonly-qwen36]].

## Cross-reference (2026-09-23)
The teacher swap's BLEU gain on EAST (+1.5…+3.1 on Simul-tst at 1920-3840 ms, 0.0 at 960 ms; −0.8…+1.0 on ACL; this page's delta table) did **not** transfer to Hibiki: rebuilding Hibiki with the same Qwen3.6
translator gained only +0.6…+0.8 (Simul-tst; corrected 2026-12-20 from "+0.8…+1.2", per that page's `corpus_scores.tsv`) / −0.2…+1.6 (ACL), see [[2026-09-hibiki-qwen36-translator-control]].
Note also that the sheet / profiler / plot rows for EAST-even and Simul-MuST-C are the Qwen3-30B `empty_turn_end`
checkpoints; the Qwen3.6 reruns here kept the stock loss and were not retrained.

## Scope and interpretation

The EAST Qwen3.6 teacher experiment completed training and both full evaluation
sets. This is not the ambiguity/future-consensus method, and it does not contain
the later source-only sentence-boundary changes. As of 2026-09-07 the Simul-MuST-C teacher control
was still generating data, so the two-method control study was not complete (outcome: see the note under the title).

Compared with historical EAST, changing the teacher improved BLEU at larger
chunks, especially on Simul-tst-COMMON, but did not improve 960-ms BLEU and reduced
XCOMET-XL at every operating point on both datasets. It is not an across-metric
improvement. Values below are saved full-set longform scores, not StreamLAAL or
the 50-case synthesis diagnostics in [[2026-09-source-only-boundary-50cases]].

**Important causal limitation:** training count, seed, LoRA recipe and latency
strata are fixed, but training IDs are not all held fixed. The finalizer retained
6,386 template rows and replaced 6,114 rows from the same latency strata after
the unchanged filters. Thus the comparison measures the teacher replacement
through the synthesis/filtering/selection pipeline, not a pure teacher change
on 12,500 identical training inputs. No repeated-training seeds or significance
test were run. Do not attribute the entire ambiguity improvement to the teacher,
or the remaining difference exclusively to the consensus algorithm.

## Verification and training

- Training `10340823_2` completed; export `v0-20260907-153451-hf`.
- The saved EAST manifest contains exactly 12,500 rows. Low/medium/high bands are
  4,166 / 4,166 / 4,168. High includes multipliers 3 through 12, not only 3.
- Seed 42, EAST threshold 3.0 and the unchanged Qwen3-Omni-30B LoRA recipe remain
  in place. Script SHA-256:
  `7bc6668c1522612b69ebbec7860c4544b3bc768c15e65f1f61dacc6c3d1dc9aa`.
- Saved training-manifest SHA-256:
  `56956f22254fb2ec79e40ff8038504010a899dcb38c98c7f546ff27b2f784a83`.
- Low: 2,394 template matches + 1,772 replacements. Medium: 1,969 + 2,197.
  High: 2,023 + 2,145. The retargeted valid pool contains 67,491 rows.
- ACL eval `10343935`, Simul-tst eval `10343937` and gate `10329387` completed.
  ACL repair `10344229` reran only 1920/2880; completed 960/3840 were preserved.
- All four chunk sizes have exactly five ACL recordings and 27 Simul-tst
  recordings, with the expected source paths/order and unique recording IDs.
  All raw predictions are nonempty. Prediction-length/timing-array sizes agree,
  CU timing is finite and monotonic, and it does not extend beyond duration plus
  one chunk. The collector reported zero validation errors across all 24 score
  rows for the three checkpoints below.
- Each ACL evaluation has 468 resegmented references; each Simul-tst evaluation
  has 2,853. The full reference-text hashes agree across all three checkpoints
  within each dataset. The Simul-tst set remains the July 11 diagnostic-grade
  monotonic-reference rebuild, not a paper-exact official reference reproduction.

## ACL 6060

LongYAAL is computation-unaware (CU), in milliseconds, lower is better.
Empty counts are resegmented reference sentences, not missing recording files.

| Method | Chunk ms | BLEU | chrF | XCOMET-XL | LongYAAL CU ms | Empty / 468 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical EAST | 960 | 39.3604 | 32.6658 | 0.6909 | 1260.5780 | 0 |
| EAST Qwen3.6 | 960 | 38.5763 | 32.3819 | 0.6809 | 1261.4211 | 0 |
| Ambiguity 12.5K | 960 | 40.7779 | 36.4538 | 0.7671 | 1431.1613 | 0 |
| Historical EAST | 1920 | 43.5915 | 36.4092 | 0.7442 | 2061.3692 | 0 |
| EAST Qwen3.6 | 1920 | 43.6064 | 36.6103 | 0.7332 | 2054.4564 | 0 |
| Ambiguity 12.5K | 1920 | 47.4101 | 40.4499 | 0.7906 | 2126.2125 | 0 |
| Historical EAST | 2880 | 45.4171 | 38.0381 | 0.7682 | 2791.3573 | 0 |
| EAST Qwen3.6 | 2880 | 46.3496 | 38.9173 | 0.7578 | 2783.6167 | 0 |
| Ambiguity 12.5K | 2880 | 48.4794 | 41.3071 | 0.8027 | 2756.1194 | 0 |
| Historical EAST | 3840 | 46.8303 | 39.3649 | 0.7891 | 3532.8571 | 0 |
| EAST Qwen3.6 | 3840 | 47.8410 | 40.0822 | 0.7811 | 3437.3991 | 0 |
| Ambiguity 12.5K | 3840 | 48.4153 | 41.6074 | 0.7987 | 3243.0008 | 0 |

## Simul-tst-COMMON

No failing talks or low-latency points have been removed. Ambiguity's pathological
latencies and low BLEU remain in the official full-set comparison.

| Method | Chunk ms | BLEU | chrF | XCOMET-XL | LongYAAL CU ms | Empty / 2853 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical EAST | 960 | 40.1084 | 34.5336 | 0.7654 | 1106.8986 | 15 |
| EAST Qwen3.6 | 960 | 40.0837 | 34.0888 | 0.7554 | 1125.3744 | 18 |
| Ambiguity 12.5K | 960 | 23.9180 | 29.4102 | 0.8000 | 9976.2001 | 96 |
| Historical EAST | 1920 | 43.7494 | 37.2448 | 0.8169 | 1899.7833 | 20 |
| EAST Qwen3.6 | 1920 | 45.2962 | 38.1111 | 0.8065 | 1870.6806 | 18 |
| Ambiguity 12.5K | 1920 | 31.7957 | 33.2333 | 0.8280 | 16478.1055 | 163 |
| Historical EAST | 2880 | 44.2387 | 37.5477 | 0.8374 | 2619.9031 | 17 |
| EAST Qwen3.6 | 2880 | 46.5334 | 39.1974 | 0.8324 | 2572.9877 | 21 |
| Ambiguity 12.5K | 2880 | 39.8659 | 36.1209 | 0.8303 | 29549.3038 | 21 |
| Historical EAST | 3840 | 43.5802 | 37.2173 | 0.8455 | 3242.9713 | 19 |
| EAST Qwen3.6 | 3840 | 46.6880 | 39.4374 | 0.8426 | 3113.1825 | 20 |
| Ambiguity 12.5K | 3840 | 42.1952 | 36.8921 | 0.8455 | 3774.5613 | 60 |

Neither historical nor new EAST has a raw talk with over 100 repeated shh
characters at these operating points; ambiguity has 6 / 3 / 1 / 0. This narrow
detector is not a general hallucination or repetition certification. See
[[2026-09-ambiguity-12500-tst-failure-audit]] for the underlying failure evidence.

## Teacher-change deltas

New EAST minus historical EAST. Positive BLEU/chrF/XCOMET is better;
negative LongYAAL is better. All rows are retained, including regressions.

| Set | Chunk ms | Delta BLEU | Delta chrF | Delta XCOMET | Delta LongYAAL CU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACL | 960 | -0.7841 | -0.2839 | -0.0100 | +0.8431 |
| ACL | 1920 | +0.0149 | +0.2011 | -0.0110 | -6.9128 |
| ACL | 2880 | +0.9325 | +0.8792 | -0.0104 | -7.7406 |
| ACL | 3840 | +1.0107 | +0.7173 | -0.0080 | -95.4580 |
| Simul-tst | 960 | -0.0247 | -0.4448 | -0.0100 | +18.4758 |
| Simul-tst | 1920 | +1.5468 | +0.8663 | -0.0104 | -29.1027 |
| Simul-tst | 2880 | +2.2947 | +1.6497 | -0.0050 | -46.9154 |
| Simul-tst | 3840 | +3.1078 | +2.2201 | -0.0029 | -129.7888 |

> **Superseded for Simul-tst (note 2026-12-20):** the "Ambiguity 12.5K" rows are the looping 12,500-example checkpoint trained without the turn-end loss fix; with the w0.2 fix the same data gives Simul-tst BLEU 42.70 / 44.88 / 45.86 / 45.42 ([[consensus-method-evolution]]; cause of the loops: [[2026-09-train-test-horizon-gap]]).

Ambiguity still beats the new EAST on ACL BLEU and XCOMET at all four chunk
sizes, but is worse on Simul-tst BLEU and LongYAAL at every chunk size. Its
XCOMET ranking on Simul-tst is mixed. Different synthesis data coverage and
targets prevent treating this cross-method comparison as an isolated mechanism
ablation. Keep [[2026-07-simul-tst-common-rescore]] historical results unchanged.

## Remaining pipeline and safeguards

*State on 2026-09-07; finished later (see the Outcome note under the title). The job chain and the three-hour monitor below are no longer active.*

At the 12:09 UTC heartbeat, Simul generation tasks 0-7 were complete and 8-15
running. After proving no other GPU work remained and all downstream GPU stages
depended on generation completion, the throttle was raised from 8 to 16 so all
16 remaining logical tasks may run. Pending tasks 16-23 received the full current
25-node exclusions. Healthy running tasks were not cancelled. At the coverage
snapshot 204,988 unique raw JSON filenames existed; that is progress, not a
completed exact-ID audit. GPU usage remains at most 16 for this generation stage,
below the account-wide cap of 24. MetricX stays at throttle 8.

Old pending coverage gate `10331846` only checked counts/unique output IDs and
enforced schemas before historical quality filtering. It was replaced with
`10344933`, using the same exact-TSV/readable-JSON/filename-identity audit already
used successfully for EAST. Schema and recorded-generator errors are counted
for the unchanged downstream quality filters; missing/unexpected IDs and
unreadable/misidentified objects still fail. No quality threshold was relaxed.
Prepare `10329389` was rewired before cancelling the old pending gate.

The remaining chain is generation `10329388` -> coverage `10344933` -> prepare
`10329389` -> MetricX `10329390` -> finalize `10329391` -> train `10329392` ->
eval launcher `10344232` -> gate `10329394`. Both test sets remain requested.
Do not submit duplicate generation/training or restart completed EAST work.
The three-hour monitor remains active until the full controlled comparison is
delivered. No new 40K experiment or Google Sheet change was made.

## Evidence and artifacts

- Root manifest: `/home/haolingp/slurm_runs/qwen36-teacher-baselines-20260906-qwen36-teacher-r2/run_manifest.txt` and `east/`, `simul_must_c/` children.
- Checkpoint root: `/data/user_data/haolingp/ckpts/infinisst-omni/`.
- New EAST: `gigaspeech-zh-consensus-east-even-qwen36-teacher-20260906-qwen36-teacher-r2-n12500-seed42-s-bsz4/v0-20260907-153451-hf`.
- Historical EAST: `gigaspeech-zh-EAST-even-s-bsz4/v0-20260601-001001-hf`.
- Corrected ambiguity: `gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4/v2-20260906-174211-hf`.
- Scores: `<checkpoint>/evaluation/<dataset>/en-zh/seg<N>/segmentation_output/scores.tsv`. Full JSON evidence also retains CA latency and other metrics, not just the CU table shown here.
- Read-only collector: `<run-root>/collect_scores_20260907_1209.py`; evidence JSON: `<run-root>/east/verified_scores_20260907_1209.json`.
- Local evidence: `data_synthesis/outputs/teacher_baseline_audits/2026-09-07-east-12500/verified_scores.json`.
- Training selection evidence: `<run-root>/east/logs/finalize_10329384.out` (retarget report and exact-count confirmation).
- Evaluator logs: `scripts/infer/slurm_logs/eval_longform_10343935.out` and `eval_simultst_10343937.out`, OmniSTEval 0.1.7, zh tokenizer, char level, XCOMET-XL.

Related: [[east]], [[checkpoint-evaluation]], [[2026-09-ambiguity-12500-tst-failure-audit]], [[2026-09-source-only-boundary-50cases]], [[2026-07-simul-tst-common-rescore]], [[2026-09-east-lowonly-qwen36]].

## 2026-09-07 13:17-13:25 UTC recheck

The read-only collector was rerun from compute node `babel-s5-32`. All 24 score
file hashes still match the earlier audit; reference hashes, raw recording
coverage and timing consistency checks pass with zero validation errors.
The EAST 12,500-row manifest and frozen training-script hashes are unchanged.
Fresh evidence: `data_synthesis/outputs/teacher_baseline_audits/2026-09-07-ref-recheck/verified_scores.json`.

Two caveats deserve explicit visibility beyond the headline BLEU table:

1. **Raw synthesis quality/selection.** EAST's exact coverage log records
   565,640 JSONs: 226,964 pass its all-latency schema check, 338,162 fail schema
   validation, and 514 contain generator errors. The displayed examples are
   empty/unpaired low-latency English/Chinese segments. These are diagnostic
   counts before unchanged historical filtering, not evidence that malformed
   examples reached training. Preparation retained 178,001 trajectories with
   zero source-content or source/target-array-length mismatches. MetricX then
   retained 118,575 of 534,003 latency entries at threshold 3.0 (low 21,403,
   medium 39,912, high 57,260). Entries and utterances are different units.
   This extensive selection, including the 6,114 final template replacements,
   limits teacher-only causal claims. Do not relax filters or silently change
   the already completed experiment to make its results look better.
2. **Computation-aware latency.** The main tables use CU, not CA. Saved CA
   latency is much larger for both teachers, so acceptable CU policy latency
   does not establish real-time end-to-end operation. Hardware/runtime and
   output-duration effects were not isolated in this audit; do not assign a
   specific cause from scores alone.

| Dataset | Chunk ms | Historical EAST LongYAAL CA ms | Qwen3.6 EAST LongYAAL CA ms |
| --- | ---: | ---: | ---: |
| ACL | 960 | 78063.2455 | 79585.9896 |
| ACL | 1920 | 76740.3143 | 61363.3677 |
| ACL | 2880 | 73130.6001 | 63292.4306 |
| ACL | 3840 | 49714.9474 | 49012.4091 |
| Simul-tst | 960 | 101577.0440 | 100389.4907 |
| Simul-tst | 1920 | 78020.9105 | 78935.7204 |
| Simul-tst | 2880 | 68658.4001 | 92020.9526 |
| Simul-tst | 3840 | 64846.5150 | 67470.3229 |

Simul-MuST-C generation had 294,687 unique raw JSON filenames at the recheck,
with 8 completed and 16 active array tasks. The actual input has **565,640
unique TSV IDs**, verified with CSV parsing and an ID counter (not 565,632).
Modulo task assignment covers the remainder correctly. Filename progress is
about 52.1%, not proof that every output has passed quality validation. Exact
coverage gate `10344933` still waits for generation and uses the actual TSV.

The pending Simul MetricX/training node exclusions were stale, and the submitted
evaluation launcher passed the full exclusion list only to inference, not to
the one-GPU final scoring jobs. This scheduling-only issue was repaired:

- Pending MetricX `10329390` and train `10329392` now use the full current
  exclusion list, plus live-drained `babel-n5-24` and the scoring script's
  previous `babel-t9-16` exclusion. Healthy running generation was not touched.
- Generic launcher now uses the same child scheduling arguments for all four
  submissions. A frozen updated launcher snapshot was submitted as **10345373**
  under `preempt/preempt_cpu_qos`, depending on the original train `10329392`.
- Gate `10329394` was rewired to `afterany:10345373` before cancelling the old
  still-pending launcher `10344232` and releasing the held replacement.
- Both ACL and Simul-tst inference/evaluation remain enabled with Standard
  inference prompts. Training is not restarted or modified. Existing 50-case
  v3 pilot uses at most 8 GPUs alongside Simul generation16, total at most24.
- Two mocked launcher tests passed, verifying all four child exclusions,
  requeue, QoS, Standard prompts and dependencies, plus ACL-only behavior.

Latest Simul tail: `10329388 -> 10344933 -> 10329389 -> 10329390 -> 10329391
-> 10329392 -> 10345373 -> 10329394`. There are no final new-teacher Simul
training/evaluation results yet. Do not mistake its Dependency state for a
failure or resubmit completed EAST work. All older metric tables above remain
unchanged.

## Updates
- 2026-10-16: v3c reproduction of EAST / Simul-MuST-C on the 12,500 shared rows, with a diagnosis of the low XCOMET. See [[2026-10-east-simulmustc-v3c-diagnosis]].
