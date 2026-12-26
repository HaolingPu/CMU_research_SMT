---
title: "36 models at four latencies: plan, timing without detection, first results (since 2026-12-25)"
type: experiment
tags: [main-result, latency, multiplier, timing, baselines, hard-set, german, japanese, term-accuracy]
sources:
  - ../../multi_latency_20261225/
  - ../../multi_latency_20261225/eval/score/four_scores.tsv
  - ../../multi_latency_20261225/eval/score/health.tsv
  - ../../no_detection_20261225/PLAN.md
  - ../../r12_methods_20261225/README.md
  - ../../r12_fill_20261226/PLAN.md
  - ../../rules_check_20261225/README.md
  - ../../start_now_20261225/score/table_print.md
  - ../../second_step_20261225/README.md
  - ../../deja_timing_20261226/
  - ../../deja_build_20261226/
  - ../../deja_eval_20261226/README.md
  - ../../deja_test_20261226/README.md
  - ../../aries_timing_20261225/
  - ../../RUN_BOARD.md
created: 2026-12-26
updated: 2026-12-26
---

# 36 models at four latencies

**State: 2026-12-26, 15:02 PST.** This page holds what was decided in Haoling's call with Siqi (思琦) on 2026-12-25 (~15:00 PST) and everything done since. The meeting of 2026-12-22 (term accuracy, is the training signal strong enough) is on [[2026-12-training-signal]]; the test sets are on [[2026-12-fixed-test-sets]].

- **11 of 36 models are trained**, all Chinese: six on natural speech, five baselines on the hard data. Our own model on the hard data (`r12ndfx4_consensus`) is training. German and Japanese: 0 of 24, the data is being made.
- **On natural speech our method beats EAST and Simul-MuST-C clearly.** Against word alignment and both Hibiki versions the lead at equal delay is inside the error.
- **On the hard data the strongest rival so far is Hibiki lag 2** (term accuracy 66 to 75 on real speech), but it is also the slowest (3.9 to 4.7 s), and it **falls silent in long talks**.
- Whether our model on the hard data beats it is not known yet.

## Plan and decisions

| when (PST) | decision | who |
|---|---|---|
| 12-25 ~15:00 | Main result of the paper = **36 models**: 3 languages (Chinese, German, Japanese) x 2 kinds of training data (natural, hard) x 6 methods (consensus = ours, Hibiki lag 0, Hibiki lag 2, word alignment, EAST, Simul-MuST-C) | Haoling, Siqi |
| 12-25 ~15:00 | **One model gives four latencies**: a random chunk multiplier of 1 to 4 per training row, evaluation at 0.96 / 1.92 / 2.88 / 3.84 s. One model = one line in the figure | Siqi |
| 12-25 ~16:00 | German and Japanese get **10,000 rows per version** (5,000 synthesized + 5,000 real speech), not fewer. Large Sonnet jobs may run on Siqi's Bedrock account, budget about $300 | Haoling |
| 12-25 17:25 | **Every evaluation lets the model write from the first chunk on**; the old rule "no writing in the first 2.88 s" is gone for all systems and languages | Haoling, Siqi |
| 12-25 ~13:48, again ~17:29 | R12 without natural rows; about 2,000 natural rows come back only if talks or term accuracy suffer | Haoling |
| 12-25 19:45 | **No detection step before the timing** (section below) | Haoling, Siqi |
| 12-25 19:50 | **Loss: weight 1 on the waiting turns (`wait_window_w1`) for all six methods on hard data, 0.2 (`empty_turn_end_w0.2`) on natural data.** Same for German and Japanese. (For about 20 minutes the plan was 0.2 for the baselines; those jobs were cancelled before they started) | Haoling |
| 12-26 ~11:06 | The hard set must have 10,000 rows, 5,000 + 5,000; no training on 8,936 | Haoling |
| 12-26 ~13:05 | Scan GigaSpeech an eighth time, because German real speech is short | Haoling |

People check a sample on 12-27 / 28, numbers are frozen on 12-29, the ACL deadline is 2027-01-04. German is very tight for that date; Japanese will most likely miss it; Chinese is not affected.

## How one model gets four latencies

- **Training.** Every row gets one multiplier (1, 2, 3 or 4, about 2,500 rows each); that many 0.96 s chunks are merged into one turn, and their target texts too. The same row has the same multiplier in all six methods. The merge equals Siqi's own converter (commit c93f7f1) in all 99,243 rows checked; only the range differs (1-4 instead of 1-12). Arm names end in `x4`.
- **Recipe.** Qwen3-Omni, LoRA 32, learning rate 1e-4, 1 epoch, 342 iterations for 10,000 rows, about 32 minutes on two 80 GB cards.
- **Evaluation.** `infer_four.py` runs many recordings at once. Prompt, history (60 / 30 turns) and sampling are those of the old agent, with 30 x m tokens per turn. At 0.96 s it agrees with the old tool on ACL (XCOMET .793 against .795, LongYAAL 1.71 s both).
- **Fixed rules, checked on every row** (`rules_check_20261225`): last clip filled up to 960 ms, sentence-end completion on, one sentence per row, no test item in training. Old waves with the hold flag (w1 to w6, wft, wmg, German w_deu3 / 4, Japanese w_jau4) are not used.
- **At long chunks some items stop testing the wait**, because word and cue fall into the same chunk. Still hard at 0.96 and 1.92 s: all; at 2.88 s: 92 / 95 / 92 %; at 3.84 s: 77 / 87 / 74 % (real / synthesized / may-guess). Part of the rise of every line comes from this.

### What the first-chunk start changed (0.96 s, term accuracy, old -> new)

| model (trained at 0.96 s only) | real speech 157 | synthesized 119 |
|---|---|---|
| R11 (hard data) | 70.5 -> 71.4 | 69.5 -> 66.0 |
| consensus, natural | 52.5 -> 48.4 | 26.7 -> 24.2 |
| Hibiki lag 2, natural | 63.4 -> 57.1 | 40.3 -> 28.8 |
| word alignment, natural | 44.3 -> 38.1 | 19.3 -> 18.9 |

The natural models had gained from the forced wait. The model trained on hard data hardly needs it. **Numbers from before 12-25 17:25 PST must not be put next to newer ones.**

## Timing without detection

Until 12-25 Qwen3.8 looked for ambiguous words in every row before the timing. Now a hard row brings its own word, two meanings and cue chunk from the building of the sentence, and every other row has an empty list. The timing code is unchanged. Method: [[timing-pipeline]].

- **Why.** The detection had our word and cue right in only 43 % (older and synthesized rows) and 52 % (scan rows). At most 83.5 % of the natural rows had targeted futures although no ambiguous word was known there. It also cost about half of the GPU time.
- **Effect on 300 hard test rows:** written in the cue's own chunk 54.7 -> 72.9 % (synthesized) and 52.3 -> 67.4 % (real speech); average wait after the cue 0.76 -> 0.46 and 0.71 -> 0.52 chunks.
- **Effect on the natural model:** it writes 0.1 to 0.2 s earlier. Term accuracy is 1 to 3 points lower on real speech (inside the error) and 3 to 6 lower on synthesized items (beyond the error only at 2.88 s, -6.1 ± 5.2). Talks are about equal.
- Only our own method was timed again; the baselines never used the detection.

## Chinese training sets

| set | rows | synthesized / hard speech / easier speech | used by |
|---|---:|---|---|
| natural `v6f5sNat10Cp` | 10,000 | natural GigaSpeech | the five baselines |
| natural, new timing `v6f5sNat10Cpnd` | 9,659 | natural GigaSpeech | ours (`nat10ndx4_consensus`) |
| R12 `v6f5sR12Cp` | 10,000 | 5,282 / 3,268 / 1,450 | word alignment, EAST (10,000), Hibiki lag 0 and 2 (9,997), Simul-MuST-C (9,763) |
| R12, new timing `v6f5sR12Cpnd` | 8,936 | 4,751 / 2,808 / 1,377 | not trained |
| **R12, new timing, filled `v6f5sR12Cpndf`** | **10,000** | **5,000 / 3,623 / 1,377** | **ours (`r12ndfx4_consensus`)** |

- **Why 1,064 rows were lost:** the old 10,000 had been chosen among rows that passed the filters. The new timing is a new draw, and 10.6 % fail the same filters: word written before its cue 426, held back for nothing 409, 6 or more silent chunks 203.
- **Filling:** 2,000 sentences of scan 7 and 450 synthesized rows were timed; 1,373 passed, 1,083 were taken, hardest first.
- **To say wherever methods are compared:** 10.8 % of our rows are not in the baselines' files, and ours holds 641 instead of 477 rows that are hard for both readers. If our lead is small, the baselines should be trained on the filled rows too (Haoling's decision, open).

## Results on natural speech (Chinese)

Values at 0.96 / 1.92 / 2.88 / 3.84 s. Gemma first. 95 % half widths: Gemma about 2 on real speech, 2.5 on synthesized; term accuracy about 6 to 7 (157), 6 to 8 (119), 4 to 5 (296).

**Gemma, hard sets**

| model | real speech 157 | synthesized 119 | may-guess 296 |
|---|---|---|---|
| **consensus (ours)** | 67.3 / 73.7 / 75.5 / 76.5 | 60.6 / 64.4 / 67.9 / 69.9 | 73.6 / 79.0 / 80.8 / 82.7 |
| consensus, old timing with detection | 68.5 / 74.1 / 76.2 / 77.3 | 61.9 / 66.0 / 69.9 / 71.3 | 74.4 / 79.6 / 81.9 / 83.6 |
| Hibiki lag 2 | 73.2 / 76.5 / 78.3 / 78.7 | 66.4 / 70.4 / 72.6 / 74.7 | 78.7 / 82.1 / 84.3 / 83.5 |
| Hibiki lag 0 | 62.1 / 69.5 / 70.8 / 73.4 | 57.3 / 61.5 / 64.2 / 66.4 | 69.7 / 75.4 / 79.2 / 81.6 |
| word alignment | 61.4 / 69.5 / 70.6 / 74.1 | 56.8 / 63.0 / 64.9 / 66.2 | 68.4 / 75.0 / 80.0 / 81.3 |
| Simul-MuST-C | 54.1 / 58.6 / 62.3 / 64.7 | 49.3 / 53.5 / 54.9 / 57.1 | 57.3 / 63.9 / 67.4 / 71.4 |
| EAST | 47.4 / 52.9 / 53.7 / 55.6 | 45.5 / 48.8 / 48.6 / 50.2 | 50.6 / 58.1 / 61.1 / 63.0 |

**Term accuracy** (157 and 119: both blind Sonnet readers say right; 296: word list), delay of the translation in brackets

| model | real speech 157 (delay, s) | synthesized 119 (delay, s) | may-guess 296 |
|---|---|---|---|
| **consensus (ours)** | 47.2 / 53.7 / 59.8 / 61.3 (1.78 / 2.31 / 2.82 / 3.28) | 22.3 / 24.4 / 33.0 / 34.5 (1.61 / 2.11 / 2.72 / 3.08) | 61.9 / 70.3 / 71.0 / 75.3 |
| consensus, old timing with detection | 48.2 / 56.3 / 61.4 / 63.1 (1.85 / 2.38 / 2.90 / 3.43) | 25.2 / 27.3 / 39.1 / 39.3 (1.82 / 2.33 / 2.91 / 3.28) | 62.6 / 71.9 / 74.4 / 76.4 |
| Hibiki lag 2 | 58.5 / 62.8 / 67.8 / 69.8 (3.29 / 3.65 / 4.33 / 4.27) | 32.8 / 42.9 / 49.8 / 49.8 (3.35 / 3.73 / 4.41 / 4.27) | 72.0 / 75.8 / 78.6 / 80.0 |
| Hibiki lag 0 | 40.8 / 49.7 / 52.8 / 55.8 (1.45 / 1.88 / 2.36 / 2.77) | 19.1 / 20.8 / 28.6 / 28.4 (1.47 / 1.86 / 2.33 / 2.73) | 59.2 / 65.1 / 69.8 / 73.1 |
| word alignment | 37.7 / 50.5 / 52.4 / 55.3 (1.38 / 1.88 / 2.38 / 2.87) | 22.3 / 23.3 / 27.9 / 26.1 (1.32 / 1.83 / 2.36 / 2.76) | 57.6 / 65.1 / 68.9 / 75.3 |
| Simul-MuST-C | 36.5 / 43.3 / 45.6 / 52.3 (1.70 / 2.19 / 2.74 / 3.14) | 17.4 / 16.6 / 21.8 / 23.7 (1.65 / 2.10 / 2.61 / 2.90) | 55.4 / 60.7 / 65.2 / 70.1 |
| EAST | 32.0 / 38.8 / 40.9 / 47.6 (1.41 / 1.98 / 2.43 / 2.86) | 19.3 / 21.0 / 18.9 / 22.3 (1.40 / 1.91 / 2.39 / 2.75) | 51.9 / 58.3 / 63.4 / 69.6 |

**Gemma, talks**

| model | ACL (LongYAAL, s) | TED (LongYAAL, s) | RealSI (LongYAAL, s) |
|---|---|---|---|
| **consensus (ours)** | 77.7 / 82.6 / 86.1 / 84.2 (1.78 / 2.37 / 2.89 / 3.38) | 79.1 / 82.6 / 82.8 / 83.4 (1.54 / 2.02 / 2.55 / 3.02) | 69.7 / 74.0 / 72.5 / 73.8 (1.66 / 2.23 / 2.80 / 3.21) |
| consensus, old timing with detection | 77.6 / 82.1 / 84.4 / 85.7 (1.71 / 2.36 / 2.93 / 3.43) | 79.6 / 82.5 / 83.3 / 83.2 (1.41 / 1.97 / 2.49 / 2.95) | 69.9 / 74.2 / 73.8 / 75.5 (1.61 / 2.19 / 2.68 / 3.16) |
| Hibiki lag 2 | 76.4 / 84.2 / 83.9 / 83.6 (3.27 / 4.02 / 5.64 / 5.10) | 80.0 / 82.8 / 82.5 / 83.2 (2.75 / 3.21 / 3.72 / 4.01) | 70.4 / 69.3 / 73.8 / 73.0 (3.03 / 7.26 / 3.75 / 4.11) |
| Hibiki lag 0 | 74.7 / 81.2 / 83.3 / 83.8 (1.83 / 2.36 / 3.10 / 3.32) | 77.3 / 81.5 / 82.4 / 83.1 (1.46 / 1.98 / 2.53 / 3.02) | 65.8 / 71.9 / 72.5 / 74.2 (1.50 / 2.05 / 2.64 / 3.12) |
| word alignment | 71.3 / 81.0 / 82.4 / 83.6 (1.45 / 1.99 / 2.62 / 3.03) | 77.3 / 81.7 / 82.2 / 82.7 (1.16 / 1.73 / 2.24 / 2.70) | 67.9 / 70.3 / 73.0 / 73.9 (1.34 / 1.86 / 2.37 / 2.83) |
| Simul-MuST-C | 63.0 / 68.4 / 71.9 / 73.9 (1.62 / 2.17 / 2.79 / 3.28) | 70.0 / 75.0 / 76.5 / 78.2 (1.32 / 1.89 / 2.51 / 2.96) | 56.6 / 62.3 / 65.2 / 66.5 (1.54 / 2.15 / 2.71 / 3.32) |
| EAST | 57.7 / 61.9 / 62.8 / 62.9 (1.37 / 2.00 / 2.50 / 3.01) | 66.5 / 69.7 / 70.3 / 70.7 (1.23 / 1.89 / 2.24 / 2.69) | 53.4 / 55.8 / 57.0 / 56.9 (1.34 / 1.88 / 2.37 / 2.90) |

**XCOMET, talks**

| model | ACL | TED | RealSI |
|---|---|---|---|
| **consensus (ours)** | 0.791 / 0.808 / 0.817 / 0.817 | 0.854 / 0.868 / 0.871 / 0.872 | 0.708 / 0.730 / 0.724 / 0.726 |
| consensus, old timing with detection | 0.790 / 0.805 / 0.814 / 0.823 | 0.854 / 0.870 / 0.872 / 0.873 | 0.707 / 0.729 / 0.721 / 0.739 |
| Hibiki lag 2 | 0.791 / 0.815 / 0.812 / 0.810 | 0.863 / 0.873 / 0.870 / 0.871 | 0.712 / 0.693 / 0.724 / 0.712 |
| Hibiki lag 0 | 0.784 / 0.805 / 0.808 / 0.814 | 0.850 / 0.867 / 0.871 / 0.874 | 0.677 / 0.713 / 0.709 / 0.719 |
| word alignment | 0.767 / 0.805 / 0.807 / 0.812 | 0.841 / 0.863 / 0.867 / 0.870 | 0.684 / 0.711 / 0.720 / 0.730 |
| Simul-MuST-C | 0.738 / 0.756 / 0.775 / 0.783 | 0.808 / 0.836 / 0.847 / 0.853 | 0.629 / 0.659 / 0.679 / 0.686 |
| EAST | 0.706 / 0.725 / 0.734 / 0.735 | 0.792 / 0.811 / 0.815 / 0.817 | 0.601 / 0.630 / 0.633 / 0.634 |

**Ours against the baselines at about equal delay** (term accuracy, paired over items, 95 %)

| against | real speech 157 | synthesized 119 |
|---|---|---|
| EAST (ours one chunk length shorter) | +8.4 ± 5.7, +12.8 ± 7.1, +12.2 ± 7.0 | +1.3 ± 5.4, +5.5 ± 5.4, +10.7 ± 7.0 |
| Simul-MuST-C (same chunk length) | +10.7 ± 5.1, +10.4 ± 5.5, +14.2 ± 5.6, +9.0 ± 5.7 | +4.8 ± 5.2, +7.8 ± 5.3, +11.1 ± 7.2, +10.7 ± 5.7 |
| word alignment (ours one shorter) | -3.3 ± 5.7, +1.4 ± 6.5, +4.5 ± 6.3 | -1.1 ± 5.4, -3.6 ± 5.3, +6.9 ± 7.2 |
| Hibiki lag 0 (ours one shorter) | -2.5 ± 5.0, +1.0 ± 6.0, +4.0 ± 6.7 | +1.5 ± 4.9, -4.2 ± 5.2, +4.6 ± 7.7 |
| Hibiki lag 2 (ours 3.84 s against its 0.96 s) | +2.8 ± 5.3 | +1.7 ± 7.1 |

At the same chunk length ours is ahead of word alignment on real speech at all four points, but it also writes 0.4 s later there. So on natural speech the claim is: clearly better than EAST and Simul-MuST-C, no worse than the others. Why the lead on talks is small: [[2026-12-fixed-test-sets]].

## Results on the hard data (Chinese, baselines only so far)

**Term accuracy** (delay in brackets)

| model | real speech 157 (delay, s) | synthesized 119 (delay, s) | may-guess 296 |
|---|---|---|---|
| Hibiki lag 2 | 66.4 / 68.9 / 72.7 / 74.9 (3.91 / 4.06 / 4.55 / 4.70) | 55.5 / 56.3 / 56.7 / 65.8 (3.83 / 4.09 / 4.53 / 4.64) | 79.4 / 81.3 / 82.5 / 83.0 |
| word alignment | 41.9 / 51.8 / 51.2 / 59.5 (1.44 / 1.93 / 2.42 / 2.85) | 17.6 / 25.6 / 31.7 / 33.8 (1.33 / 1.81 / 2.32 / 2.75) | 57.8 / 64.2 / 69.6 / 74.6 |
| Simul-MuST-C | 48.2 / 53.5 / 52.8 / 58.5 (2.30 / 2.75 / 3.18 / 3.55) | 23.1 / 22.5 / 27.9 / 30.0 (1.99 / 2.35 / 2.83 / 3.09) | 63.6 / 66.1 / 70.1 / 72.3 |
| EAST | 35.7 / 44.0 / 42.0 / 48.9 (1.49 / 2.03 / 2.49 / 2.90) | 20.8 / 24.8 / 26.9 / 29.6 (1.35 / 1.85 / 2.31 / 2.68) | 55.5 / 60.3 / 65.1 / 70.7 |

**Gemma, hard sets**

| model | real speech 157 | synthesized 119 | may-guess 296 |
|---|---|---|---|
| Hibiki lag 2 | pending | pending | pending |
| word alignment | 61.4 / 68.8 / 70.5 / 74.4 | 60.1 / 64.0 / 67.1 / 69.2 | 68.6 / 75.8 / 78.4 / 79.8 |
| Simul-MuST-C | 60.3 / 63.4 / 64.8 / 66.8 | 56.1 / 56.9 / 58.9 / 60.5 | 65.6 / 69.8 / 68.4 / 73.0 |
| EAST | pending | pending | pending |

**Gemma, talks** (Hibiki lag 2 left out, see the next section)

| model | ACL (LongYAAL, s) | TED (LongYAAL, s) | RealSI (LongYAAL, s) |
|---|---|---|---|
| word alignment | 73.2 / 79.5 / 79.3 / 81.9 (1.51 / 2.05 / 2.54 / 3.06) | 75.3 / 79.6 / 80.4 / 80.6 (1.21 / 1.75 / 2.23 / 2.72) | 66.4 / 71.4 / 72.2 / 72.9 (1.34 / 1.88 / 2.34 / 2.81) |
| Simul-MuST-C | 62.9 / 67.9 / 70.4 / 73.5 (1.73 / 2.21 / 2.80 / 3.34) | 70.4 / 74.5 / 77.1 / 78.0 (1.47 / 1.96 / 2.58 / 3.02) | 58.8 / 63.5 / 65.0 / 65.5 (1.61 / 2.19 / 2.69 / 3.18) |
| EAST | pending | pending | pending |

**Hard against natural training, same method, same chunk length** (term accuracy, paired, 95 %; data and loss weight both differ)

| method | real speech 157 | synthesized 119 | delay |
|---|---|---|---|
| Hibiki lag 2 | +7.9 ± 5.1, +6.1 ± 5.2, +4.9 ± 4.9, +5.1 ± 4.6 | +22.7 ± 7.1, +13.4 ± 7.0, +6.9 ± 6.1, +16.0 ± 7.3 | 0.2 to 0.6 s later on real speech |
| EAST | +3.7 ± 4.0, +5.3 ± 4.3, +1.1 ± 4.5, +1.3 ± 4.3 | +1.5 ± 5.5, +3.8 ± 6.0, +8.0 ± 6.0, +7.4 ± 5.8 | about the same |
| word alignment | +4.2 ± 5.0, +1.4 ± 4.8, -1.2 ± 4.0, +4.1 ± 4.6 | -4.6 ± 5.2, +2.3 ± 5.6, +3.8 ± 6.1, +7.8 ± 5.9 | the same |
| Simul-MuST-C | about +6 to +12 | about +6 | 0.2 to 0.6 s later |

- **Hibiki lag 2 gains on real speech only by waiting longer:** at equal delay the difference is -1.4 to +3.6. On synthesized items +5.7 to +12.6 stay.
- **Word alignment hardly learns to wait:** its targets follow the word at once; in 95 % of the hard rows they write the ambiguous word before its cue.

## Fault: Hibiki on the hard data falls silent in talks

Found on 2026-12-26 by looking at the outputs instead of the means (`multi_latency_20261225/eval/health.py`, reviewed).

| 42 talks per chunk length | 0.96 | 1.92 | 2.88 | 3.84 s |
|---|---:|---:|---:|---:|
| Hibiki lag 2, hard data: talks with a silence over 20 s | 35 | 33 | 18 | 13 |
| the same, share of all audio in such silences | 24 % | 22 % | 16 % | 14 % |
| Hibiki lag 2, natural | 15 | 8 | 9 | 6 |
| ours, natural | 8 | 7 | 7 | 6 |
| ours, natural, share of audio | 1.3 % | 1.0 % | 1.1 % | 0.9 % |

- 11 of its 168 outputs are silent for the last 30 s or more; three of them have no text at all. **Its talk scores and delays are not translation quality and are not used** (ACL XCOMET .737 / .728 / .744 / .663, delays up to 29.8 s). The hard sets are hardly touched: 37 empty outputs of 18,304.
- The unfinished lag 0 outputs on hard data show the same.
- **Likely cause, not tested:** weight 1 on the waiting turns. The summed loss weight on empty turn ends is 13,020 for Hibiki lag 2 (natural 4,509), 6,544 for lag 0, **10,279 for our filled set**, 5,732 Simul-MuST-C, 5,180 EAST, 2,033 word alignment. After 20 or more empty turns the next one is empty too in 98 % of the cases (natural Hibiki 92 %).
- **So our own hard model is checked for this first.** If it falls silent as well, the options are weight 0.2 for all six methods or about 2,000 natural rows in the set (Haoling decides). If only Hibiki does, a Hibiki control at 0.2 is worth a run, because a reviewer could say our loss broke the baseline.
- Other faults are rare. Loops of 40 or more repeats: 9 of 1,848 talk outputs, none in ours. The token limit is reached in under 1 % of the turns.

**Shape of the lines.** Quality rises steeply from 0.96 to 1.92 s and then flattens. Points that break a line all belong to Hibiki lag 2: every talk point of the hard version; natural RealSI at 1.92 s (one talk repeats a phrase 362 times, delay 7.3 s); natural ACL at 2.88 s (one talk silent for 84 s, delay 5.6 s). Other dips are inside or near the error. Figure: `multi_latency_20261225/eval/score/lines.png`.

## German and Japanese data

Pipeline for a hard row: two different words needed (two Sonnet readings) -> three Qwen3.8 translations -> must-guess -> B2 review -> English audio and word times -> timing without detection -> filters. Older state: [[2026-12-german-v6]].

| step | German | Japanese |
|---|---|---|
| speech words from the scans that need two words in the language (Siqi's Bedrock, $136) | 11,278 of 19,606 (58 %) | 19,091 of 24,722 (77 %) |
| sent to timing, synthesized rows | 7,548 | 2,857 so far |
| sent to timing, real speech | 7,591 sentences | none yet |
| timed and filtered | first wave: 1,986 of 3,744 pass | none yet |
| still being translated | 1,552 new sentences | 1,630 new sentences, the rest of 6,170 |
| natural rows waiting for the timing (Siqi's translations) | 18,909 | 16,931 |
| test-set candidates, nothing frozen | 131 synthesized (36 / 62 / 33), 90 real speech | 122 synthesized (30 / 63 / 29) |

- **Fewer German rows pass than Chinese ones** (synthesized 60.9 %, real speech 48.2 %; about 20 % write the word before its cue). The German translations of both meanings often share one word, so it is written early.
- **Expected for German:** about 5,300 synthesized rows with the 2,000 sentences written on 12-26, but only about 3,570 real-speech rows: **about 1,430 short**. Hence scan 8 (40,000 sentences now, 42,833 on 12-27, 54,740 only if still short).
- **Evaluation** for both languages is written and reviewed (`deja_eval_20261226`): same four latencies, ACL and TED. A trial with old models waits in the queue. The readers for term accuracy come when the test items are fixed.

## Where it runs

- **BABEL:** trainings, evaluations, translation. Its preempt queue was full for most of 12-26 and the login was closed for 8 hours.
- **aries (UCSB):** cards 3 to 7 (5 x A6000, 48 GB) since 12-25 evening, with Shiwei's OK; cards 0 to 2 belong to others. About 20 to 25 timed rows a minute. Training there works too: 4 cards, about 45 to 50 minutes for 10,000 rows, adapter copied to BABEL and exported there (tested on 600 rows). Its results agree with BABEL's on 290 test rows.
- **gemini and taurus:** not used (gemini's holder needs the cards, taurus is full).

## Open

1. Our model on the hard data: talks first (silence), then term accuracy at equal delay against Hibiki lag 2.
2. Hibiki lag 0 on the hard data: evaluation running. Gemma of Hibiki lag 2 (hard sets) and EAST: pending.
3. Should the five baselines be trained on the filled rows as well?
4. German real speech: does scan 8 close the gap of about 1,430 rows?
5. German and Japanese test sets: size and choice.

## Sources
- [[2026-12-fixed-test-sets]], [[2026-12-training-signal]], [[2026-12-test-rule-and-weight-findings]], [[timing-pipeline]], [[2026-12-german-v6]], [[2026-11-test-sets-and-eval-rules]], [[idea-log]]
- `RUN_BOARD.md`, entries of 2026-12-25 18:55 EST to 2026-12-26 18:03 EST
