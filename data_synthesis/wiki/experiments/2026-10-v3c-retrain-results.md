---
title: v3c retrain results - ST vs baselines and ablations (XCOMET, BLEU, MetricX, latency)
type: experiment
tags: [v3c, results, consensus, st, ablation, metricx, xcomet, hard-set, hibiki, word-align, east, salami]
sources:
  - /home/haolingp/slurm_runs/v3_train_20261010/ (read_scores_v3c.sh, after_cue_control.py, launch_when_trained.sh)
  - /home/haolingp/slurm_runs/faa_eval_clean_20261013/clean_scores_seg960.tsv
  - /home/haolingp/slurm_runs/metricx_v3c_20261016/ (metricx_v3c.py, metricx_v3c.sbatch)
  - /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/metricx_v3c_20261016/metricx_v3c_seg960.tsv
  - results page https://claude.ai/artifact/NM5rbecDyGob9eNEJovuZd
created: 2026-10-16
updated: 2026-12-20
---

# v3c retrain results (960 ms)

> **Retired (note 2026-12-20):** the v3 / v3c hard-ambiguity data was retired 2026-10-29; no model is trained or evaluated on it any more, v4 replaces it ([[2026-10-v3-retired]]). The v4 retrain is in [[2026-10-retrain-results-notes]]. Numbers below are history. unitfree5 / SimulSense-Free was dropped 2026-10-30 ([[2026-10-simulsense-free-case-study]]).

All systems are trained on the same cleaned 12,500-row hard-ambiguity training set (v3c: same English, same audio
clips) with the same recipe, and evaluated at 960 ms chunks.
- **Hard set:** only the cleaned 222-item version; the 288-item version is archived and not reported.
- **Reference-based systems:** the target text is the shared reference and only the timing differs. These are ST,
  WT, WA-hold, word-align, Hibiki and unitref.
- **EAST / Simul-MuST-C:** these write their own targets, see [[2026-10-east-simulmustc-v3c-diagnosis]].

Systems:
- **ST** — consensus timing ([[consensus-timing]]). Detection lists the ambiguous words. Six natural futures plus
  two targeted futures per reading vote, with ratio 0.05 for natural futures and 0.2 for targeted ones. Each listed
  word closes at the detection settled_chunk. See [[2026-10-ambiguity-sampler-v3]].
- **WT** — word-align timing plus targeted futures only, capped at word-align's text, closing at settled_chunk
  (code_v29, `--wordalign-cap`).
- **WA-hold** — word-align with everything from the ambiguous word's chunk up to its settled_chunk held back
  (no model).
- **word-align**, **Hibiki** ([[hibiki-baseline-vs-paper]]), **unitref** (another session's reference-based unit
  segmentation), **EAST** ([[east]]), **Simul-MuST-C** ([[salami]]).

## Main test sets — XCOMET / BLEU / LongLAAL (ms)

| System | ACL 60/60 | Simul-tst | RealSI |
|---|---|---|---|
| ST | **.784** / 47.1 / 1,867 | .849 / 44.3 / 1,646 | **.726** / 28.9 / 1,898 |
| WT | .777 / 46.3 / 1,766 | .839 / 43.5 / 1,404 | .707 / 28.9 / 1,638 |
| WA-hold | .770 / 46.1 / 2,391 | .834 / 44.0 / 1,548 | .692 / 27.4 / 1,636 |
| word-align | .764 / 45.0 / 1,894 | .830 / 42.9 / 1,411 | .693 / 27.9 / 1,896 |
| Hibiki | .777 / 46.8 / 5,096 | **.853** / 45.1 / 3,735 | .700 / 28.7 / 6,806 |
| EAST | .695 / 42.1 / 1,474 | .780 / 45.1 / 1,336 | .615 / 24.6 / 1,499 |
| Simul-MuST-C | .701 / 42.8 / 1,639 | .790 / 45.1 / 1,620 | .636 / 23.9 / 1,815 |

## Hard set (cleaned 222) and control set (100)

| System | XCOMET | BLEU | YAAL ms | sense correct | wrong | none | before cue ↓ | correct after cue ↑ | truncated | control XCOMET |
|---|---|---|---|---|---|---|---|---|---|---|
| ST | **.819** | **45.1** | 2,085 | **.667** | .248 | .086 | .559 | .338 | 1 | **.868** |
| WT | .801 | 44.6 | 1,913 | .622 | .279 | .099 | .586 | .302 | 3 | .857 |
| WA-hold | .774 | 42.3 | 1,794 | .541 | .360 | .099 | .676 | .212 | 9 | .845 |
| word-align | .757 | 40.9 | 1,568 | .414 | .464 | .122 | .851 | .027 | 2 | .837 |
| Hibiki | .679 | 36.6 | 4,009 | .626 | .212 | .162 | **.311** | **.477** | 74 | .701 |
| EAST | .666 | 35.0 | 1,540 | .392 | .518 | .090 | .905 | .005 | 0 | .787 |
| Simul-MuST-C | .697 | 37.1 | 1,730 | .423 | .428 | .149 | .829 | .023 | 1 | .815 |

Column definitions:
- **sense correct / wrong / none:** the first rendering of the ambiguous word matches the intended / the competing /
  neither sense's word list. The three add up to 1. "none" includes synonyms outside the list, omissions and
  truncations, so "correct" is a lower bound.
- **before cue:** the first rendering is emitted before the cue word is heard.
- **truncated:** output shorter than 0.7 × the reference.

## MetricX-24 (added 2026-10-16; lower is better)

MetricX-24 hybrid XL, reference mode (source + hypothesis + reference), same model and flags as the hard-set eval.
- **Main sets:** from the 960 ms resegmented outputs.
- **Hard set:** the cleaned 222 items, with the 15 edited references re-scored.
- **Control set:** all 100 items.

See [[metricx]].

| System | ACL 60/60 | Simul-tst | RealSI | Hard-222 | Control |
|---|---|---|---|---|---|
| ST | **2.80** | 2.15 | **3.61** | **2.67** | **1.98** |
| WT | 2.96 | 2.27 | 3.85 | 2.85 | 2.24 |
| unitref | 2.84 | 2.21 | 3.81 | 3.50 | 2.19 |
| WA-hold | 3.07 | 2.37 | 4.12 | 3.36 | 2.43 |
| word-align | 3.01 | 2.39 | 4.22 | 3.81 | 2.74 |
| Hibiki | 2.96 | **2.13** | 4.14 | 5.90 | 6.76 |
| EAST | 4.30 | 3.11 | 5.48 | 4.84 | 3.12 |
| Simul-MuST-C | 4.42 | 3.18 | 5.45 | 4.42 | 2.67 |

**How to read MetricX.** The scale is 0–25 and follows MQM-style error weights: roughly 1 point per minor error and 5
per major error, capped at 25.
- 2–3 means about two or three minor errors, or less than one major error, per sentence.
- 5–6 means about one major error per sentence.
- For scale: the old GigaSpeech data pipeline kept training rows with MetricX ≤ 3.0.

None of the scores is abnormally high:
- **RealSI** is higher for everyone (3.6–5.5): spoken simultaneous-interpretation audio and long-form resegmentation.
- **Hibiki** is high on hard and control (5.9 / 6.8) because of its truncations; it truncates 74 of 222 hard items.
- **EAST / Simul-MuST-C** are high because their monotone targets produce grammar errors.

MetricX ranks the systems almost exactly as XCOMET does.

## Ranking

ST > WT > WA-hold > word-align on the hard set (XCOMET, sense, MetricX) and on control XCOMET:
- **ST and WT** hold that order on every set and metric except RealSI BLEU (28.9 = 28.9); on Simul-tst Hibiki is .004
  XCOMET above ST at more than twice the latency.
- **WA-hold vs word-align** separate clearly only on the hard set. On the main sets they are within .001–.006 XCOMET,
  which counts as no difference, and word-align is ahead on a few cells: RealSI XCOMET (.693 vs .692) and BLEU (27.9 vs
  27.4), ACL MetricX (3.01 vs 3.07). WA-hold has the higher Simul-tst BLEU (44.0 vs WT 43.5).
- **EAST and Simul-MuST-C** are last everywhere.

Step-by-step on the hard set:

| Step | sense correct | XCOMET |
|---|---|---|
| word-align | .414 | .757 |
| + wait until settled_chunk (WA-hold) | .541 | .774 |
| + targeted futures instead of a blind wait (WT) | .622 | .801 |
| + natural futures (ST) | .667 | .819 |

## Punctuation-fixed EAST / Simul-MuST-C (2026-10-17)

The rows above are the first reproduction. With the old pipeline's punctuation fix (`fix_llm_raw`):

| System | ACL 60/60 | Simul-tst | RealSI | Hard-222 | Control | MetricX hard-222 |
|---|---|---|---|---|---|---|
| EAST + punct fix | .702 / 42.4 / 1,422 | .777 / 45.7 / 1,573 | .622 / 24.5 / 1,391 | .672 | .791 | 4.72 |
| Simul-MuST-C + punct fix | .727 / 45.3 / 1,653 | .807 / 48.1 / 1,639 | .658 / 25.3 / 1,767 | .716 | .834 | 4.01 |

- **Simul-MuST-C:** gains +.02 everywhere.
- **EAST:** unchanged.
- **Ranking:** unchanged; both remain last.
- **Results page:** reports the fixed rows.

Details: [[2026-10-east-simulmustc-v3c-diagnosis]].

SimulSense-Free (unitfree5) analysis and case study: [[2026-10-simulsense-free-case-study]].

## Related
- [[2026-10-ambiguity-sampler-v3]], [[2026-10-east-simulmustc-v3c-diagnosis]], [[metricx]], [[consensus-timing]],
  [[hibiki-baseline-vs-paper]], [[scoreboard]], [[comet-vs-bleu-ranking]]
