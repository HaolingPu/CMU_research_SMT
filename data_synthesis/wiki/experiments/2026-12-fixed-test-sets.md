---
title: "The four fixed test sets (final 2026-12-25): what they are, where they are, what may not change"
type: experiment
tags: [test-sets, evaluation, hard-set, term-accuracy, baselines]
sources:
  - ../../testset_plan_20261222/final_test_sets/build.py
  - ../../testset_plan_20261222/DATA_PLAN.md
  - ../../testset_plan_20261222/synth_more_20261223/README.md
  - ../../testset_plan_20261222/set1_strict/RULE.md
  - ../../testset_plan_20261222/set2_strict/RULE.md
created: 2026-12-23
updated: 2026-12-26
---

# The four fixed test sets

> **Newer results (2026-12-26): [[2026-12-36-models-four-latencies]]** has the models at four latencies on these sets (157 / 119 / 296 + talks), all with writing from the first chunk on. The scores below are from models at one chunk length (0.96 s), most of them with the old 2.88 s start: never put them next to each other.

**Haoling, 2026-12-23 ~22:05 PST: "我现在这四套测试集都定好了，定好以后就不要再碰了."** From then on no item is added, removed, re-cut or re-translated. (One exception since: the items the base model cannot translate left on 2026-12-25 by Haoling's decision, see the section below.) Anything a later scan finds is training data. The four sets are reported apart, never pooled.

**FINAL since 2026-12-25 15:55 EST (Haoling ~12:55 PST: "那你觉得这个 test set 现在数量够了吗？够的话，我们就定死了吧"): set 1 = 157, set 2 = 119, set 3 = 296, plus the talks.** No refill, and the 155 removed items do not go into training. The table below gives the sizes of 12-23, before that last step.

| set | what | items | near / middle / far | question |
|---|---|---:|---|---|
| **1. Real speech, a guess gets it wrong** | one GigaSpeech sentence each | **215** | 78 / 84 / 53 | main table: does the model wait for the cue and then write the right meaning? |
| **2. Synthesized, a guess gets it wrong** | written sentence + TTS | **200** (121 + 79 added on 12-23) | 63 / 63 / 74 | the same question, more far items |
| **3. Real speech, hard, but a guess may be right** (真人语音难题（可能猜对）) | from the older 388-item set | **317** | 100 / 126 / 91 | are easier ambiguous words still right? |
| **4. Talks** | ACL 60/60 dev 5, simul-tst-COMMON (TED) 27, RealSI en-zh 10 | 42 talks | | overall quality and delay |

**Two evaluation settings; never in one table without a label (Haoling, 2026-12-25 17:25 PST: "都用新设置").** *Old start*: our models may not write in the first 2.88 s. *New start*: they may write from the first chunk on; every evaluation from now on uses it, for all systems and languages. **Every score of our own models on this page is old start** unless a table says otherwise (Babelfish and Hy-SimulMT run their own schedule). New start, term accuracy on sets 1 / 2: R11 71.4 / 66.0 (old 70.5 / 69.5, both changes inside the noise), natural Hibiki 57.1 / 28.8 (old 63.4 / 40.3), natural word alignment 38.1 / 18.9 (old 44.3 / 19.3); R11's lead over word alignment 33.3 / 47.1 (old 26.2 / 50.2), over Hibiki 14.3 / 37.2 (old 7.1 / 29.2). Natural consensus still runs. `CMU_research_SMT/start_now_20261225/score/table_print.md`.

Gap = chunks of 960 ms between the end of the ambiguous word and the end of the cue: near 2, middle 3-4, far 5-7.

## The rule for sets 1 and 2

1. The cue begins after 2.88 s of audio (MFA). The models heard 3 chunks (2.88 s) before they first wrote when the sets were made (old start; not any more since 2026-12-25), so an earlier cue would be no test of waiting.
2. The cue comes 2 to 7 chunks after the ambiguous word.
3. A guess is wrong: two blind readers give the right meaning under 50 % of listeners on average, and two blind translators who hear only the words before the cue both write the wrong meaning.
4. With the whole sentence there is one meaning only, and the Chinese of the other meaning is a real error (two readers).

**What "a guess is wrong" does and does not mean.** The guessers are Sonnet. Four new blind translations per item were right in 8.3 % (set 1) and 9.7 % (the 121 of set 2). It is not a proof that no model can guess: our natural-speech model's early words are right in 27 % on real and 9 % on synthesized items ([[2026-12-test-rule-and-weight-findings]]). All readers are AI; two people check a sample on 12-27/28. An item they doubt is marked, not removed.

## Files

| | place |
|---|---|
| **final items (read-only)** | `CMU_research_SMT/testset_plan_20261222/final_test_sets/known_20261225/set1_real157.jsonl`, `set2_synth119.jsonl`, `set3_real296.jsonl`; sha256 `e3e9aa7c3adad84e`, `93a2ba8be43b4441`, `3456062a8e29d774` (first 16) |
| items of 12-23 (read-only) | `CMU_research_SMT/testset_plan_20261222/final_test_sets/set1_real215.jsonl`, `set2_synth200.jsonl`, `set3_real317.jsonl`; sha256 `050bf8bf70a57f86`, `5d82e39ebc0031d9`, `964cacbfb7c30c52` (first 16) |
| audio of sets 1-3 (own speech + 5 s of zeros, read-only) | BABEL `/data/user_data/haolingp/data_synthesis/outputs/gigaspeech/eval_datasets/final_test_sets_20261224/<set>/wav_spd_1.0/`, with `source.txt`, `target.txt`, `ids.txt`, `SHA256SUMS` |
| talks | `talks_pad2s_20261028/acl_pad2s.source`, `talks_final_20261029/tst_final.source`, `talks_pad2s_zh_20261028/realsi_pad2s.source` |

## Which model may be scored on what

- **Natural-speech models and published baselines: everything.** The natural 10,000 rows share no sentence, no 8 words in a row, no recording and no word + cue with sets 1 and 2.
- **Set 2 and the hard models trained before 12-24** (weights 0.2, 1, 3, 5): only 142 of the 200 (`set2_200/ids_present_models.txt`). The other 58 were training rows or share a word + cue with one.
- **Set 1 and those models:** 10 of the 215 are training rows of the W9 set; tables also give the 205 others.
- **The next hard training set** leaves out every row that shares something with a test item: `speech_scan_sonnet_20261223/test_items/overlap_real_speech.tsv` (set 1) and `synth_more_20261223/leave_training.txt` (set 2, 89 rows).

## Results so far (2026-12-25, 12:08 PST; pending: Hy-SimulMT on set 1, Hibiki lag 0)

Term accuracy in %, right = both blind Sonnet readers say RIGHT; mean over draws (ours 8 on set 1, 4 on set 2; Babelfish one greedy output). In brackets: mean seconds of speech heard when a character is written (the 5 s of silence at the end not counted). Full tables with near / middle / far, word lists and intervals: `testset_plan_20261222/final_test_sets/score/table_print.md`.

| system | set 1, real speech (215) | set 2, synthesized (all 200) | set 2, the 142 the hard model may be scored on |
|---|---:|---:|---:|
| natural speech, word alignment | 34.4 (6.72) | 11.0 (5.84) | 12.9 (5.65) |
| natural speech, future consensus | 40.2 (7.16) | 16.4 (6.37) | 17.6 (6.19) |
| natural speech, future consensus, 10,000 rows (new) | 40.5 (7.14) | 17.8 (6.35) | 20.8 (6.16) |
| natural speech, word alignment, 10,000 rows (new) | 34.5 (6.79) | 12.6 (5.87) | 14.6 (5.70) |
| natural speech, Hibiki, 10,000 rows (new) | 48.5 (8.33) | 26.2 (7.45) | 31.9 (7.29) |
| natural speech, Simul-MuST-C, 10,000 rows (new) | 32.2 (6.90) | 10.6 (5.99) | 11.3 (5.82) |
| Babelfish-SimulST | 42.8 (7.32) | 16.0 (6.41) | 19.7 (6.26) |
| Hy-SimulMT (one greedy output, writes in blocks of 1.6 s) | pending | 12.0 (6.21) | 12.7 (6.03) |
| natural speech, future consensus, writes 0.96 s later | 45.8 (7.94) | 24.5 (7.14) | 28.2 (6.96) |
| hard data, loss weight 1 | 50.3 (7.92) | not allowed | **59.3** (7.22) |
| **R11** (new hard set, 10,000 rows, real speech : synthesized 1 : 1, loss weight 1) | **56.6** (8.19) | **55.1** (7.54) | 55.3 (7.31) |
| natural speech, future consensus, writes 1.92 s later | 52.4 (8.47) | 32.6 (7.64) | 35.7 (7.45) |
| natural speech, Hibiki | **52.4** (8.35) | 29.8 (7.50) | 35.7 (7.32) |

- **R11 (v6f5sR11Cp, trained 2026-12-25)**: 5,000 synthesized hard rows, 4,000 speech rows with a marked word (2,238 hard, 1,762 easier), 1,000 natural. One training; the two readers agree on 96.4 % of its outputs. `train_scans_20261224/score/` (`table_print.md`, `r11_checks_print.md`).
  - **Against future consensus on 10,000 natural rows:** +16.1 (+10.9 to +21.0) on set 1 (near +20.4, middle +17.6, far +7.5, the last not clear) and +37.4 (+31.4 to +43.4) on set 2 (near +28.2, middle +38.5, far +44.3).
  - **Against Hibiki lag 2 on the same number of natural rows:** +8.1 (+3.8 to +12.3) on set 1 and +28.9 (+22.8 to +35.1) on set 2, at about the same delay (8.19 against 8.33 s heard; 7.54 against 7.45 s).
  - **Against the older hard data (weight 1):** +6.2 (+2.9 to +9.5) on set 1, 0.27 s later; -4.0 (-9.0 to +0.7) on the 142 of set 2: real speech gained, synthesized did not clearly lose.
  - **Is it only waiting?** On set 1 natural speech held 1.92 s has 52.4 at 8.47 s: R11 is 4.2 higher (-0.4 to +8.7) and 0.28 s earlier, so on real speech the gain over plain waiting is not clear yet. On set 2 it is: +22.5 (+17.1 to +28.0).
  - **Is it only known words?** No. On set 1 the lead over natural speech is +16.8 on the 149 items whose word is a marked word of R11's rows and +14.6 (+5.5 to +23.9) on the 66 others (exploratory, made after the scores).
  - **Empty outputs:** 10 of 1,720 on set 1 and 23 of 800 on set 2 (natural consensus 0; older hard data 6 of 568 on the 142, R11 19). They count as wrong. On set 2 they sit on sentences that open with the ambiguous word (word 1 to 3: 18 of 132 outputs empty; later: 5 of 668): the model has written nothing yet, waits for the cue and then never starts. 3,365 of R11's 5,000 synthesized rows open with a copied short phrase; the rewritten openings (`synth_openings_20261224/`) may help, not tested.
  - **Why 55 and not the 70 of two days ago** (Haoling, 12-25): 67.3 / 70.0 were the older hard model (weight 1, seeds 1 / 2) on the first 150 synthesized items. The strict rule took 29 of them out; on those it had about 89 % and natural speech 56 % (computed from the averages). On the 121 that stayed the same model has 62.2 (60.7 when read again with the other systems), on the 142 59.3. R11 on the same items: 55.8 and 55.3, so the like-for-like difference is -5.0 (-10.5 to +0.6) and -4.0 (-9.0 to +0.7), not clear.
  - **Where these 4 points are** (142 items): 2.2 empty outputs (3.3 against 1.1 %), 1.8 a wrong word (38.9 against 37.1 %). It waits as well as the older model (121 items: 9.5 against 11.6 % wrong and before the cue). It has fewer synthesized hard rows (5,000 against 6,573); whether that is the cause is not tested. `train_scans_20261224/score/r11_vs_w1_print.md`.
  - **Loss weight 1 confirmed**: the training command has `--loss_scale wait_window_w1` and the plugin `wait_window.py` (`logs/train_v6f5sR11Cp_11646158.out`); all marks were right in the final file. The `loss_scale='default'` later in the .err file belongs to the export of the checkpoint.
  - **Talks (one training):** by Gemma level with future consensus on natural rows on ACL (-0.6, -2.4 to +1.2) and RealSI (-1.0, -2.9 to +1.0), a little lower on TED (-1.3, -2.0 to -0.6); 0.04 to 0.13 s later. Tables under Set 4.
- **Synthesized:** hard data leads natural Hibiki by 23.6 points (95 % interval 16.9 to 30.6) at about the same delay.
- **Real speech:** hard data and natural Hibiki are level (-2.1, -6.9 to +2.7); hard data is ahead on the 53 far items (+9.4, +1.4 to +17.7). At the same delay (natural speech held 0.96 s) hard data leads by 4.5 (+0.7 to +8.4). Hibiki equals natural speech held 1.92 s at about its delay: its score here can be explained by waiting alone.
- **Natural speech, 10,000 against 12,000 rows** (future consensus): no difference, +0.3 (-2.8 to +3.4) on set 1 and +1.4 (-1.5 to +4.4) on set 2, at the same delay. One training each. Word alignment repeats as well: 34.5 against 34.4 on set 1, 12.6 against 11.0 on set 2. Talks (BLEU / XCOMET / LongYAAL): ACL 47.9 / .788 / 1.69 s against 48.2 / .788 / 1.64 s, RealSI 27.8 / .710 / 1.62 s against 27.1 / .706 / 1.60 s; TED pending. Word alignment on 10,000 rows: ACL 45.4 / .783 / 1.57 s, RealSI 27.4 / .701 / 1.61 s.
- **Hy-SimulMT** on set 2: 12.0 (near 15.9 / middle 14.3 / far 6.8), not clearly different from natural speech (-4.4, -9.2 to +0.4); it writes the listed word before the cue has ended in 84 % of the cases. Hard data leads it by 46.7 (+39.4 to +53.7) on the 142. The two readers agree on 93.9 % of its outputs.
- **Babelfish** is level with natural speech on both sets; hard data leads it by 7.6 (+1.4 to +13.7) on real speech and 39.6 on the 142.
- **Simul-MuST-C** on the same 10,000 natural rows is the lowest: future consensus leads it by 8.3 (+4.0 to +12.6) on set 1 and 7.1 (+3.4 to +10.9) on set 2; it does not differ clearly from word alignment (word alignment +2.3, -1.9 to +6.3, and +2.0, -0.8 to +4.8). It writes the listed word before the cue has ended in 88 % and 95 % of the cases. The readers agree on 95.9 % of its outputs.
- **EAST** on the same rows: 30.3 (6.63 s heard) on set 1 and 11.9 (5.79 s) on set 2, below future consensus on both; the two readers agree on 97.1 % of its outputs.
- **Three timings on the same 10,000 natural rows:** Hibiki leads future consensus by 8.0 (+3.5 to +12.2) on set 1 and 8.5 (+4.1 to +13.1) on set 2, but writes 1.2 / 1.1 s later; future consensus leads word alignment by 6.0 (+2.0 to +9.9) and 5.1 (+2.2 to +8.0), 0.35 / 0.48 s later. The far items show no difference between the three.

### Set 4: talks, the natural models (BLEU / XCOMET / LongYAAL in s)

| system | ACL | TED | RealSI |
|---|---:|---:|---:|
| future consensus, 12,000 rows | 48.2 / .788 / 1.64 | 45.5 / .859 / 1.43 | 27.1 / .706 / 1.60 |
| future consensus, 10,000 rows | 47.9 / .788 / 1.69 | 45.3 / .858 / 1.44 | 27.8 / .710 / 1.62 |
| word alignment, 10,000 rows | 45.4 / .783 / 1.57 | 43.6 / .846 / 1.38 | 27.4 / .701 / 1.61 |
| Hibiki, 10,000 rows | 48.6 / .804 / 2.87 | 45.2 / .860 / 2.53 | 27.7 / .719 / 2.66 |
| Simul-MuST-C, 10,000 rows | 44.8 / .722 / 1.48 | 47.4 / .806 / 1.32 | 23.2 / .620 / 1.48 |
| EAST, 10,000 rows | 42.8 / .702 / 1.40 | 46.9 / .798 / 1.20 | 23.7 / .596 / 1.40 |
| Hibiki lag 0, 10,000 rows | 47.2 / .792 / 2.09 | 44.2 / .851 / 1.59 | 27.0 / .690 / 1.85 |
| R11 (hard set, 10,000 rows) | 47.8 / .784 / 1.72 | 44.4 / .849 / 1.57 | 26.9 / .695 / 1.74 |

One training each. Hibiki writes 1.0 to 1.2 s later than future consensus on the same rows.

**Gemma 4 (0-100, higher is better) and MetricX-24 (0-25, lower is better), models trained on 10,000 natural rows** (complete 2026-12-25, 01:40 PST). Cell: mean (SD); minus future consensus with the 95 % interval over sentences. Source: `tenk_20261223/talk_judges/table_talks_print.md` (CV there too).

| Gemma | ACL (468) | TED (2,853) | RealSI (346) |
|---|---:|---:|---:|
| Hibiki (lag 2) | 79.31 (20.4); +1.91 (-0.02 to +3.81) | 80.41 (22.5); +0.29 (-0.42 to +1.00) | 72.70 (19.0); +1.75 (-0.20 to +3.68) |
| future consensus | 77.40 (20.2) | 80.12 (22.3) | 70.95 (19.8) |
| word alignment | 74.98 (21.1); -2.43 (-4.29 to -0.54) | 77.29 (24.2); -2.83 (-3.60 to -2.08) | 68.32 (19.4); -2.63 (-4.62 to -0.58) |
| Simul-MuST-C | 60.44 (22.6); -16.96 (-19.20 to -14.69) | 68.97 (23.9); -11.15 (-12.04 to -10.28) | 56.21 (19.1); -14.73 (-16.89 to -12.61) |
| EAST | 57.04 (22.5); -20.36 (-22.56 to -18.10) | 66.41 (23.5); -13.71 (-14.60 to -12.81) | 51.90 (18.7); -19.05 (-21.28 to -16.83) |
| Hibiki lag 0 | 76.37 (21.3); -1.03 (-2.91 to +0.85) | 77.79 (23.5); -2.33 (-3.07 to -1.58) | 67.48 (21.3); -3.46 (-5.45 to -1.46) |
| R11 (hard set) | 76.84 (20.4); -0.56 (-2.38 to +1.24) | 78.82 (22.2); -1.30 (-2.00 to -0.61) | 69.98 (18.9); -0.97 (-2.90 to +0.98) |

| MetricX | ACL | TED | RealSI |
|---|---:|---:|---:|
| Hibiki (lag 2) | 2.48 (1.9); -0.21 (-0.36 to -0.06) | 1.95 (1.8); -0.03 (-0.08 to +0.02) | 3.49 (2.2); -0.24 (-0.46 to -0.02) |
| future consensus | 2.69 (2.1) | 1.98 (1.8) | 3.73 (2.4) |
| word alignment | 2.87 (2.2); +0.18 (+0.01 to +0.35) | 2.20 (2.1); +0.22 (+0.16 to +0.29) | 3.86 (2.4); +0.13 (-0.09 to +0.34) |
| Simul-MuST-C | 3.79 (2.5); +1.11 (+0.90 to +1.31) | 2.65 (2.3); +0.67 (+0.60 to +0.74) | 5.11 (2.8); +1.38 (+1.12 to +1.63) |
| EAST | 4.18 (2.8); +1.49 (+1.28 to +1.70) | 2.90 (2.4); +0.92 (+0.85 to +1.00) | 5.89 (3.0); +2.16 (+1.87 to +2.44) |
| Hibiki lag 0 | 2.71 (2.1); +0.02 (-0.14 to +0.18) | 2.10 (2.0); +0.12 (+0.06 to +0.18) | 3.99 (2.6); +0.25 (+0.03 to +0.48) |
| R11 (hard set) | 2.73 (2.1); +0.04 (-0.12 to +0.20) | 2.09 (1.9); +0.11 (+0.05 to +0.16) | 3.90 (2.4); +0.16 (-0.05 to +0.36) |

- **Against word alignment:** future consensus is better by Gemma on all three talks (+2.4 to +2.8), at 0.01 to 0.12 s more delay. With 12,000 rows the lead was larger (+4.5 to +5.7), so its size moves with the training.
- **Against Hibiki:** level on TED; on ACL and RealSI Hibiki is a little ahead (Gemma +1.9 / +1.8, intervals just reach 0; MetricX clear; XCOMET +.016 / +.009). It waits 1.0 to 1.2 s longer. With 12,000 rows Gemma showed no difference on any talk. Claim to use: "close to Hibiki's quality at about 1 s lower delay".
- **Hibiki without its wait (lag 0):** below future consensus on TED and RealSI (Gemma -2.3 and -3.5, clear; ACL -1.0, not clear) and still 0.15 to 0.40 s later. Its lead on talks and on ambiguous words comes from the 2-chunk wait.
- **Against EAST and Simul-MuST-C:** future consensus is far better on all three talks (Gemma +11.2 to +20.4), 0.1 to 0.3 s later. BLEU says the opposite on TED (Simul-MuST-C 47.4, EAST 46.9, consensus 45.3); XCOMET (.806, .798 against .858), Gemma and MetricX all put future consensus clearly ahead.

### Set 3: real speech, hard, but a guess may be right (317)

Term accuracy here is by the official word lists, not by the readers of sets 1 and 2, so the numbers of the two tables are not comparable. One output per item. `score/table_set3.py`, `score/table_set3_print.md` (the whole 388: `score/table_388_print.md`).

| system | term accuracy (word lists) | near (100) / middle (126) / far (91) | word written before the cue ended | Gemma mean / SD / CV |
|---|---:|---:|---:|---:|
| natural speech, word alignment | 61.2 | 64.0 / 59.5 / 60.4 | 71 % | 73.7 / 18.8 / 0.25 |
| Hy-SimulMT | 64.0 | 69.0 / 57.9 / 67.0 | 70 % | 75.8 / 17.8 / 0.23 |
| Babelfish-SimulST | 69.1 | 76.0 / 70.6 / 59.3 | 63 % | 83.4 / 15.4 / 0.18 |
| natural speech, future consensus | 69.7 | 75.0 / 65.9 / 69.2 | 62 % | 78.0 / 17.8 / 0.23 |
| hard data, loss weight 1 | 73.5 | 69.0 / 75.4 / 75.8 | 38 % | 80.5 / 16.1 / 0.20 |
| natural speech, Hibiki | **74.4** | 79.0 / 74.6 / 69.2 | 26 % | 83.3 / 14.9 / 0.18 |
| natural 10,000 rows, word alignment | 61.2 | 63.0 / 60.3 / 60.4 | 71 % | 73.9 / 18.5 / 0.25 |
| natural 10,000 rows, future consensus | 69.4 | 74.0 / 65.1 / 70.3 | 62 % | 78.8 / 17.4 / 0.22 |
| natural 10,000 rows, Hibiki | 75.4 | 80.0 / 77.0 / 68.1 | 26 % | 81.9 / 16.0 / 0.20 |
| natural 10,000 rows, EAST | 56.8 | 55.0 / 58.7 / 56.0 | 77 % | 56.6 / 17.8 / 0.32 |
| natural 10,000 rows, Simul-MuST-C | 59.3 | 59.0 / 57.1 / 62.6 | 73 % | 61.9 / 18.9 / 0.31 |

- Hard data and natural Hibiki are level in term accuracy (-0.9, -6.3 to +4.4); Hibiki has the better Gemma score (+2.9, +1.2 to +4.5) and writes about 0.6 s later (YAAL 1,093 against 489 ms).
- Future consensus beats word alignment on the same rows by 8.5 points (4.1 to 13.2) and by 4.3 Gemma points; it does not beat Hibiki.

## All measures on the final sets 1 and 2: six natural models, R11, Babelfish and Hy-SimulMT (2026-12-25, 14:40 PST)

Haoling asked for two tables on the same data: the six models trained on the same 10,000 natural rows, and R11 (hard set v6f5sR11Cp, wait weight 1). Added at Haoling's request 14:30 PST: the published systems Babelfish-SimulST and Hy-SimulMT. Same items, same audio (5 s of silence at the end); set 1 with 8 draws, set 2 with 4, the two published systems one greedy output per item. Term accuracy: Sonnet = two blind readers, both must say RIGHT; Qwen = Qwen3.8-27B with thinking; an empty output is wrong. Gemma / MetricX / XCOMET / COMET-22: mean over items, empty output = worst score. BLEU / chrF: corpus level, NFKC on both sides. Delay = YAAL on the speech only.

**Set 1, real speech (157 items)**

| system | term accuracy, Sonnet | term accuracy, Qwen | Gemma | MetricX (lower is better) | XCOMET | COMET-22 | BLEU | chrF | delay YAAL, s | first character, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R11 (hard data, last night) | 70.5 | 69.6 | 75.9 | 3.16 | 0.767 | 0.840 | 44.3 | 38.4 | 2.99 | 3.43 |
| natural, consensus | 52.5 | 51.9 | 70.6 | 3.36 | 0.742 | 0.835 | 42.8 | 37.0 | 2.21 | 2.97 |
| natural, Hibiki lag 2 | 63.4 | 63.8 | 75.4 | 2.95 | 0.773 | 0.846 | 44.3 | 38.4 | 3.83 | 5.46 |
| natural, Hibiki lag 0 | 46.7 | 47.3 | 66.0 | 3.77 | 0.717 | 0.820 | 40.9 | 35.2 | 1.88 | 3.45 |
| natural, word alignment | 44.3 | 45.5 | 65.8 | 3.84 | 0.715 | 0.820 | 39.1 | 33.6 | 1.83 | 2.89 |
| natural, Simul-MuST-C | 41.6 | 39.2 | 54.2 | 4.98 | 0.641 | 0.788 | 36.5 | 31.4 | 1.86 | 2.98 |
| natural, EAST | 39.6 | 38.5 | 49.7 | 5.89 | 0.610 | 0.765 | 34.4 | 29.8 | 1.75 | 2.89 |
| Babelfish-SimulST (published) | 53.5 | 52.9 | 77.4 | 2.28 | 0.820 | 0.855 | 34.1 | 31.3 | 2.35 | 2.59 |
| Hy-SimulMT (published) | 50.3 | 51.0 | 70.2 | 3.85 | 0.727 | 0.821 | 44.2 | 38.1 | 1.93 | 2.17 |

**Set 2, synthesized (119 items)**

| system | term accuracy, Sonnet | term accuracy, Qwen | Gemma | MetricX (lower is better) | XCOMET | COMET-22 | BLEU | chrF | delay YAAL, s | first character, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R11 (hard data, last night) | 69.5 | 71.6 | 76.5 | 2.96 | 0.776 | 0.849 | 50.2 | 43.2 | 3.07 | 3.37 |
| natural, consensus | 26.7 | 31.1 | 64.5 | 3.43 | 0.728 | 0.835 | 45.5 | 38.7 | 2.22 | 2.91 |
| natural, Hibiki lag 2 | 40.3 | 45.8 | 70.2 | 3.04 | 0.764 | 0.850 | 48.0 | 41.2 | 4.00 | 5.33 |
| natural, Hibiki lag 0 | 22.3 | 26.3 | 59.3 | 3.91 | 0.692 | 0.821 | 42.5 | 36.2 | 1.95 | 3.45 |
| natural, word alignment | 19.3 | 25.8 | 60.1 | 3.82 | 0.702 | 0.819 | 41.6 | 35.4 | 1.80 | 2.88 |
| natural, Simul-MuST-C | 17.0 | 22.1 | 50.6 | 4.87 | 0.638 | 0.794 | 37.9 | 32.3 | 1.82 | 2.98 |
| natural, EAST | 20.0 | 24.8 | 46.7 | 5.60 | 0.617 | 0.770 | 35.6 | 30.4 | 1.77 | 2.88 |
| Babelfish-SimulST (published) | 21.8 | 24.4 | 69.8 | 2.52 | 0.793 | 0.849 | 34.9 | 32.8 | 2.19 | 2.36 |
| Hy-SimulMT (published) | 17.6 | 27.7 | 61.0 | 3.90 | 0.696 | 0.818 | 44.0 | 37.6 | 1.98 | 2.11 |

R11 minus each model on set 1 (95 % interval over items):

| R11 minus | term accuracy, Sonnet | term accuracy, Qwen | Gemma | MetricX (lower is better) | XCOMET | COMET-22 | delay YAAL, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| natural, consensus | +17.9 (+11.9 to +24.0) | +17.7 (+12.0 to +23.4) | +5.2 (+3.6 to +6.9) | -0.20 (-0.44 to +0.05) | +0.025 (+0.013 to +0.036) | +0.006 (-0.003 to +0.013) | +0.80 (+0.67 to +0.93) |
| natural, Hibiki lag 2 | +7.1 (+1.8 to +12.1) | +5.8 (+1.2 to +10.5) | +0.5 (-1.1 to +2.1) | +0.21 (-0.02 to +0.46) | -0.006 (-0.017 to +0.005) | -0.006 (-0.014 to +0.002) | -0.83 (-0.96 to -0.70) |
| natural, Hibiki lag 0 | +23.8 (+17.6 to +30.3) | +22.3 (+16.2 to +28.3) | +9.9 (+8.1 to +11.7) | -0.61 (-0.85 to -0.35) | +0.051 (+0.038 to +0.063) | +0.021 (+0.012 to +0.029) | +1.11 (+0.97 to +1.26) |
| natural, word alignment | +26.1 (+19.8 to +32.3) | +24.0 (+18.1 to +30.2) | +10.1 (+8.3 to +12.0) | -0.68 (-0.93 to -0.40) | +0.052 (+0.039 to +0.064) | +0.020 (+0.011 to +0.029) | +1.17 (+1.03 to +1.32) |
| natural, Simul-MuST-C | +28.9 (+22.1 to +35.4) | +30.4 (+24.5 to +36.0) | +21.6 (+19.7 to +23.5) | -1.82 (-2.10 to -1.53) | +0.126 (+0.112 to +0.141) | +0.052 (+0.042 to +0.061) | +1.14 (+1.00 to +1.29) |
| natural, EAST | +30.9 (+24.6 to +37.5) | +31.1 (+25.1 to +37.3) | +26.1 (+24.0 to +28.2) | -2.73 (-3.06 to -2.41) | +0.157 (+0.141 to +0.173) | +0.075 (+0.065 to +0.086) | +1.24 (+1.09 to +1.40) |
| Babelfish-SimulST (published) | +17.0 (+9.4 to +24.8) | +16.7 (+9.4 to +24.7) | -1.6 (-4.2 to +1.0) | +0.88 (+0.60 to +1.20) | -0.053 (-0.072 to -0.035) | -0.015 (-0.025 to -0.006) | +0.63 (+0.48 to +0.80) |
| Hy-SimulMT (published) | +20.1 (+12.6 to +27.9) | +18.6 (+11.1 to +26.5) | +5.7 (+3.1 to +8.5) | -0.70 (-1.03 to -0.36) | +0.041 (+0.023 to +0.059) | +0.020 (+0.009 to +0.030) | +1.06 (+0.90 to +1.22) |

On set 2:

| R11 minus | term accuracy, Sonnet | term accuracy, Qwen | Gemma | MetricX (lower is better) | XCOMET | COMET-22 | delay YAAL, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| natural, consensus | +42.9 (+34.9 to +51.1) | +40.5 (+33.2 to +47.9) | +12.0 (+9.1 to +14.9) | -0.47 (-0.87 to -0.04) | +0.048 (+0.029 to +0.068) | +0.014 (-0.001 to +0.027) | +0.85 (+0.71 to +1.01) |
| natural, Hibiki lag 2 | +29.2 (+21.0 to +37.6) | +25.8 (+17.4 to +33.8) | +6.3 (+3.5 to +9.1) | -0.08 (-0.44 to +0.32) | +0.013 (-0.006 to +0.030) | -0.001 (-0.016 to +0.011) | -0.92 (-1.08 to -0.74) |
| natural, Hibiki lag 0 | +47.3 (+39.7 to +55.3) | +45.4 (+38.0 to +52.9) | +17.3 (+14.3 to +20.2) | -0.95 (-1.37 to -0.51) | +0.085 (+0.066 to +0.103) | +0.029 (+0.013 to +0.042) | +1.13 (+0.98 to +1.27) |
| natural, word alignment | +50.2 (+43.1 to +57.4) | +45.8 (+38.7 to +52.9) | +16.5 (+13.5 to +19.5) | -0.86 (-1.29 to -0.40) | +0.074 (+0.053 to +0.095) | +0.030 (+0.015 to +0.043) | +1.28 (+1.13 to +1.43) |
| natural, Simul-MuST-C | +52.5 (+45.0 to +60.3) | +49.6 (+41.8 to +57.4) | +25.9 (+23.2 to +28.8) | -1.91 (-2.34 to -1.45) | +0.139 (+0.119 to +0.159) | +0.055 (+0.040 to +0.068) | +1.24 (+1.09 to +1.42) |
| natural, EAST | +49.6 (+41.6 to +57.8) | +46.8 (+38.9 to +54.8) | +29.9 (+27.0 to +32.7) | -2.64 (-3.12 to -2.13) | +0.159 (+0.138 to +0.181) | +0.080 (+0.064 to +0.094) | +1.30 (+1.14 to +1.47) |
| Babelfish-SimulST (published) | +47.7 (+39.3 to +55.7) | +47.3 (+39.1 to +55.3) | +6.7 (+3.0 to +10.3) | +0.44 (+0.03 to +0.86) | -0.016 (-0.040 to +0.006) | +0.001 (-0.014 to +0.013) | +0.89 (+0.72 to +1.06) |
| Hy-SimulMT (published) | +51.9 (+43.1 to +60.5) | +43.9 (+34.9 to +52.5) | +15.5 (+11.8 to +19.3) | -0.94 (-1.42 to -0.45) | +0.080 (+0.055 to +0.104) | +0.032 (+0.014 to +0.047) | +1.09 (+0.92 to +1.28) |

- **Term accuracy:** R11 is first on both sets by both judges. Sonnet and Qwen agree on 92.9 % of 12,659 outputs and give the same order at the top (R11, Hibiki lag 2, consensus, Hibiki lag 0).
- **Whole sentence:** on set 1 R11 and Hibiki lag 2 are equal (Gemma +0.5, interval -1.1 to +2.1; BLEU 44.3 both; MetricX and XCOMET no clear difference), and R11 writes 0.83 s earlier. On set 2 R11 is ahead on Gemma (+6.3) and level on MetricX and XCOMET.
- **Published systems:** Babelfish is at the level of natural consensus on term accuracy (53.5 / 21.8, consensus 52.5 / 26.7) and 17.0 / 47.7 below R11; its whole sentences are at least as good as R11's on set 1 (Gemma 77.4, interval of the difference contains 0; MetricX, XCOMET and COMET-22 clearly better). Hy-SimulMT: 50.3 / 17.6, below R11 on every judge, first to write (2.17 / 2.11 s). On set 2 Qwen gives Hy 27.7 where the two Sonnet readers give 17.6: the largest gap between the judges.
- **BLEU and chrF favour our models:** the references are checked Qwen translations and our training targets are Qwen's too. Babelfish has the lowest BLEU of all on both sets (34.1 / 34.9) but the best MetricX and XCOMET. Do not compare Babelfish or Hy with ours by BLEU here.
- **Delay:** R11 pays 0.80 to 0.85 s against natural consensus. Its delay is a little too small in the tables: 52 of its 1,256 outputs on set 1 and 26 of 476 on set 2 write nothing before the speech ends and have no YAAL (Hibiki lag 2: 31 and 9; the others 0 to 7).
- The model that only writes 1.92 s later (natural consensus, same weights) reaches Gemma 77.4 on set 1, 1.5 above R11 (0.0 to 3.1): on real speech much of the gain is waiting. On term accuracy R11 is 3.4 above it, not clear.

Files: `CMU_research_SMT/train_scans_20261224/judges_final/` (`PLAN.md` with the rules written before the scores, `two_tables.py`, `two_tables_print.md` with SD and CV, `table_sets12_print.md` with the published baselines); a separate Sonnet review recomputed Sonnet's term accuracy, Gemma, BLEU, chrF and YAAL of all seven models without a difference; MetricX, XCOMET and COMET-22 come out the same from `table.py`, Qwen's from a second count of four models.

## Has R11 only learned to wait? Natural model at the same speed (2026-12-25, 14:45 PST)

Haoling's question. The natural consensus model (12,000 rows) was held 1 or 2 chunks of 0.96 s before every write; it knows nothing about ambiguous words. Mixing the two neighbouring waits gives a natural model exactly as slow as R11. Term accuracy, Sonnet:

| | set 1, real speech (157) | set 2, synthesized (119) |
|---|---:|---:|
| natural, no extra wait (YAAL 2.19 / 2.24 s) | 52.5 | 24.2 |
| natural, waits 0.96 s more (3.19 / 3.26 s) | 60.1 | 37.0 |
| natural, waits 1.92 s more (3.99 / 4.02 s) | 67.0 | 48.3 |
| natural as slow as R11, by speech heard when writing | 64.0 | 45.6 |
| natural as slow as R11, by YAAL | 58.6 | 34.6 |
| **R11 (2.99 / 3.07 s)** | **70.5** | **69.5** |
| R11's lead at the same speed, by speech heard | +6.5 (+1.1 to +12.0) | +23.9 (+17.0 to +31.0) |
| R11's lead at the same speed, by YAAL | +11.9 (+6.3 to +17.5) | +34.9 (+27.3 to +42.5) |

- **Not only waiting.** The lead at the same speed is above 0 on both sets by both delay measures. By the stricter one (speech heard; it also counts outputs that only write after the speech ended, which YAAL leaves out) waiting explains 11.5 of R11's 18.0 points over natural speech on set 1 (about two thirds) and 21.4 of 45.3 on set 2 (about half).
- Against the natural model that waits 1.92 s more and is slower than R11: +3.4 (-2.2 to +8.8) on set 1, not clear; +21.2 (+13.9 to +28.8) on set 2.
- **A trained model that waits:** Hibiki lag 2 hears as much speech as R11 when it writes (8.44 against 8.33 s; 7.53 against 7.57 s) and is 7.1 (1.8 to 12.1) and 29.2 (21.0 to 37.6) below it.
- **Where the lead comes from** (items with a usable word list): R11 writes the word before the cue has ended in 27 % / 16 % of the outputs, the natural model at 0.96 s more wait in 45 % / 52 %. Once the cue has been heard R11 is right in 89 % / 95 %, the waiting natural models in 80 to 84 % / 65 to 71 %. So R11 waits at the right words, and uses the cue better, clearly so on synthesized speech.
- Limits: one training run per model; the hold is applied to the 12,000-row natural model (without a hold it equals the 10,000-row one on set 1, 52.5 both, and is 24.2 against 26.7 on set 2); near / middle / far alone are not clear on set 1.

Files: `CMU_research_SMT/train_scans_20261224/equal_speed/` (`PLAN.md`, `equal_speed.py`, `equal_speed_print.md` with near / middle / far).

## The natural models against each other at the same speed (2026-12-25, 15:08 PST)

Term accuracy, Sonnet; s = speech heard when a character is written. "Consensus as slow" = the 12,000-row consensus model held before every write and mixed to that model's speed (section above). A model faster than consensus has no such value: consensus cannot be made faster.

| 10,000 natural rows | set 1: s | set 1 | consensus as slow | set 2: s | set 2 | consensus as slow |
|---|---:|---:|---:|---:|---:|---:|
| consensus | 7.23 | 52.5 | - | 6.40 | 26.7 | - |
| Hibiki lag 2 | 8.44 | 63.4 | 65.4: +2.0 (-1.7 to +6.0) | 7.53 | 40.3 | 44.7: +4.3 (-1.5 to +10.1) |
| Hibiki lag 0 | 6.94 | 46.7 | faster | 6.13 | 22.3 | faster |
| word alignment | 6.88 | 44.3 | faster | 5.94 | 19.3 | faster |
| Simul-MuST-C | 6.98 | 41.6 | faster | 6.06 | 17.0 | faster |
| EAST | 6.72 | 39.6 | faster | 5.85 | 20.0 | faster |

- **Consensus and Hibiki lag 2 are equal on hard words at the same speed.** The intervals hold 0 on both sets; with both trained on 12,000 rows the difference is -1.0 (-5.5 to +3.3) and +1.1 (-3.7 to +6.2). Hibiki's higher number in the plain table is its longer wait.
- **The four faster models:** consensus is 5.9 to 13.0 points above them on set 1 and 4.4 to 9.7 on set 2 (Hibiki lag 0 on set 2 not clear), but hears 0.25 to 0.55 s more. Rough estimate from consensus's own gain per second of waiting (9.7 points on set 1, 16.4 on set 2): on set 1 about 3 to 9 points would stay, on set 2 waiting could explain the lead over Hibiki lag 0, word alignment and EAST. Not measured: it needs these four models run with a hold.
- Written before the cue on set 1: consensus 66 %, Hibiki lag 2 34 %, lag 0 77 %, word alignment 81 %, Simul-MuST-C 85 %, EAST 93 %.

Files: `CMU_research_SMT/train_scans_20261224/equal_speed/natural_models.py`, `natural_models_print.md`.

## Change of 2026-12-25: items the base model cannot translate leave (157 / 119 / 296)

**Haoling, 2026-12-25 ~12:36 PST:** an item whose word the original Qwen3-Omni cannot translate even with the whole sentence leaves the test sets and may become a training row. This replaces "no item is removed" for this one rule only; the three lists of 12-23 stay as files, and the numbers over all items stay available.

Rule for every set: the original Qwen3-Omni gets the whole sentence, 4 draws from the speech and 4 from the text; an item stays when at least 2 of 4 are right from either one (both blind Sonnet readers). No output of our own models is used.

| set | before | stays | near / middle / far | leaves |
|---|---:|---:|---|---:|
| 1. real speech, a guess is wrong | 215 | **157** | 62 / 60 / 35 | 58 |
| 2. synthesized, a guess is wrong | 200 | **119** | 40 / 36 / 43 | 81 |
| 3. real speech, a guess may be right | 317 | **296** | 95 / 120 / 81 | 21 |

Term accuracy (sets 1 and 2: two Sonnet readers; set 3: word lists), all systems on 10,000 natural rows unless named otherwise:

| system | set 1: 215 -> 157 | set 2: 200 -> 119 | set 3: 296 | set 3 Gemma mean |
|---|---:|---:|---:|---:|
| R11 (hard data 1:1, loss weight 1) | 56.6 -> **70.5** | 55.1 -> **69.5** | 79.1 | 81.9 |
| natural, Hibiki lag 2 | 48.5 -> 63.4 | 26.2 -> 40.3 | 79.1 | 82.4 |
| natural, consensus | 40.5 -> 52.5 | 17.8 -> 26.7 | 73.3 | 79.2 |
| natural, word alignment | 34.5 -> 44.3 | 12.6 -> 19.3 | 64.9 | 74.8 |
| Babelfish-SimulST | 42.8 -> 53.5 | 16.0 -> 21.8 | 72.3 | 83.6 |
| natural, consensus, writes 1.92 s later | 52.4 -> 67.0 | 32.6 -> 48.3 | - | - |

- R11 minus Hibiki lag 2: +7.1 (+1.8 to +12.1) on set 1, +29.2 (+21.0 to +37.6) on set 2; before the change +8.1 and +28.9. No order of the main comparison changes.
- R11 minus the model that only writes 1.92 s later: +3.4 (-2.2 to +8.8) on set 1, not clear; +21.2 (+13.9 to +28.8) on set 2.
- The rule uses Qwen's failures, so it helps every model trained from Qwen a little against Babelfish and Hy-SimulMT. The paper should state the rule.
- **R11 with the whole sentence given first:** 82.6 on the 157 and 77.1 on the 119; on all items 68.4 and 61.9. On set 2, 51 % of the 200 items are right while streaming, 16 % only with the whole sentence, 33 % not even then.
- R11 on the first 150 synthesized items: 61.7 (55.8 on the 121 that passed the strict rule, 86.2 on the 29 that did not).
- **As training rows:** decided against (Haoling 2026-12-25 ~12:55 PST); the build scripts keep reading the 12-23 lists, so the removed items and rows close to them stay out. For the record: 155 different items leave; 147 could be used (`workers` shares its recording, `programmed`, `ladder` and `lay` contain a staying item's word and cue, and `machinery`, `have`, `printer`, `idealism` have the same word and meaning as an item that stays). One sentence per meaning is not expected to teach it: on the 50 removed items of the 121, the older hard models gain over natural speech +37 points where no hard row holds the meaning (27 items), +17 with 1 or 2 rows (17), +6 with 3 to 9 rows (6).
- **Refill:** 201 spare synthesized items passed all rules and the base model knows them (near 62 / middle 136 / far 3), one of them shares a word + cue with a staying item and 124 are rows of R11; 76 are free (28 / 48 / 0). Haoling: no refill.

Files: `CMU_research_SMT/testset_plan_20261222/final_test_sets/known_20261225/` (README there), scripts and tables `CMU_research_SMT/train_scans_20261224/known_sets/`, whole-sentence run `CMU_research_SMT/train_scans_20261224/whole_r11/`.

## Why the lead on the talks is small (explanation for the paper, 2026-12-25, 16:50 PST)

Haoling's question: hard rows should raise the long talks too, not only term accuracy; why do they not? Decision (Haoling, 2026-12-25): this goes into the paper as an explanation; the talk sentences with a hard word are **not** picked out for a comparison of their own. The talks are the check that the method is not worse on ordinary speech; the hard sets 1 and 2 carry the main claim.

**Numbers** (Gemma minus word alignment trained on the natural 10,000 rows, 95 % interval over sentences; one training run each):

| model | ACL | Simul-tst | RealSI | later than word alignment (LongYAAL) |
|---|---:|---:|---:|---:|
| consensus, natural rows | +2.4 [0.5, 4.3] | +2.8 [2.1, 3.5] | +2.6 [0.8, 4.6] | 0.12 / 0.06 / 0.01 s |
| R11, hard rows (consensus) | +1.9 [0.1, 3.8] | +1.5 [0.7, 2.3] | +1.7 [-0.1, 3.6] | 0.15 / 0.19 / 0.13 s |

Consensus with natural rows is also ahead on MetricX, XCOMET and BLEU on all three. **R11 on RealSI is not**: MetricX 3.90 against 3.86 (lower is better), XCOMET .695 against .701, BLEU 26.9 against 27.4, so there "level" is the most that can be said. On the same rows consensus had the higher Gemma score on all three talk sets in all seven pairs trained so far (+2.1 to +7.7). Word alignment on R11's or R12's hard rows is not trained yet.

**Why the lead is small**
1. **Words that need waiting are rare in ordinary speech.** The scans find such a word in about 5 of 100 GigaSpeech sentences. A gain of 26 points of term accuracy on them (R11 against word alignment on natural rows, set 1) is worth only about 0.2 to 0.4 Gemma points on a talk average (5 % x 26 % x 13 to 30 points per wrong sense). An estimate: the rate in the talks was not measured. The ACL SD between draws is 1.2.
2. **Consensus waits only where the sampled futures disagree.** It is not limited to ambiguous words (of 40 hand-read waits 23 were Chinese word order, 7 a word's meaning; older data). In ordinary speech they mostly agree: on natural rows 60 % of the characters are written in the same chunk as with word alignment, on the v6 hard rows 44 to 51 %. So the talks show neither much extra delay nor a large gain.
3. **A fixed longer wait buys 3 to 5 points there**: Hibiki lag 2 against lag 0, 0.8 to 0.9 s later, +2.9 / +2.6 / +5.2.

**Was it larger before?** On v4 (all synthesized rows, 3 seeds) +6.7 / +4.5 / +7.7. Since then our score rose by 1.3 / 2.6 / 1.1 and word alignment's by 5.6 / 4.3 / 6.1. The two natural trainings per method (10,000 and 12,000 rows) average +3.7 / +3.7 / +4.2; the table shows the smaller pair. More real speech in the training rows raises our talks (none 74.8 / 77.1 / 66.5, half 76.6 / 79.0 / 70.6, all natural 78.5 / 80.3 / 71.2; 12,000 rows each, one training) and lifts word alignment as well.

**What the paper can say:** "On ordinary talks, where few words depend on later context, future consensus is at least as good as word alignment by Gemma at nearly the same delay; its gain appears on the items that need later context." **What it should not say:** that consensus is best on the talks (Hibiki lag 2 is higher by 1.9 / 0.3 / 1.8 and 1.0 to 1.2 s later; Babelfish, trained on other data, is higher by 4.4 to 8.6), or that hard rows improve the talks (R11 is 0.6 / 1.3 / 1.0 below consensus on natural rows).

Files: `CMU_research_SMT/tenk_20261223/why_gap_small/` (README, `talk_pairs.py`, `talk_errors.py`, `compare_targets.py` and their prints).

## Open problem: word alignment is unstable on the talks (2026-12-25, set aside by Haoling)

Word alignment trained on 10,000 natural rows scores higher on the talks than on 12,000 (Gemma +1.4 / +1.4 / +2.9 on ACL / Simul-tst / RealSI); consensus does not (-1.1 / -0.2 / -0.2). 9,644 of the 10,000 rows are also in the 12,000, with the same targets. It may be run-to-run noise (three v4 seeds spread by 2.1 / 1.4 / 8.2), not shown: one training and one decode each. On Simul-tst word alignment also breaks down (two or more sentences in a row silent or in English): 53 and 19 of 2,853 sentences, consensus 0 and 0, Hibiki lag 2 0 and 6 (12,000 and 10,000 rows).

All of this is the old setting. **Decision (Haoling, 2026-12-25):** leave it for now, because the new trainings have four latencies and the model may write from the first chunk on; if the new results still show it, or a method does badly, train several times or look for the cause. Files: `CMU_research_SMT/tenk_20261223/why_gap_small/README.md` points 15 to 17.

## Known point

11 items are in set 1 and in set 3 (compliance, fuses, think, intrigues, memory, idealism, subscription, calendar, bumpy, queen, fuzzy). The older reading of the 388 said a guess can be right; the later search and both blind translators said it is wrong. The sets are never pooled, so no number counts an item twice.

## History

- 12-23 15:30 PST: set 2 = 121 items ("保留 121 题"); 16:09 set 1 = 215, everything else the scans find is training data; 21:45 set 3 named and fixed at 317; 22:05 set 2 grown to 200, all four fixed.
- Not reported any more: clean 222, GigaSpeech hard v3 401, hard v2, the mixed 171. The whole 388 goes to the appendix. The 57 older synthesized items are for tuning only.

## Sources
- [[2026-12-test-rule-and-weight-findings]], [[2026-11-test-sets-and-eval-rules]], [[2026-12-training-signal]]
