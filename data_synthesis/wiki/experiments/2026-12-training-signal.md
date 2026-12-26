---
title: Is the training signal strong enough for ambiguous words? (P0 from 2026-12-22)
type: experiment
tags: [p0, term-accuracy, training-signal, weighted-loss, hard-set, natural-arm, baselines]
sources:
  - ../../wait_weight_20261222/
  - ../../training_rows_check_20261222/score.py
  - ../../training_rows_6k_20261222/
  - ../../gs150_replacements_20261221/eval/results/RESULTS_gs150_20261222.md
  - ../../natwait_20261222/README.md
  - ../../baselines_siqi_20261222/README.md
created: 2026-12-22
updated: 2026-12-26
---

# Is the training signal strong enough for ambiguous words?

> **Continued on 2026-12-23: [[2026-12-test-rule-and-weight-findings]].** That page has the written rule for a hard test item, the second seed of weight 1 and weight 3, the
> whole-sentence test, what the weight does and does not change, and the corrected real-speech numbers. This page is the record of 2026-12-22.
> **2026-12-26:** all six methods get the hard data with weight 1 on the waiting turns. The first answers, and the danger of that weight (Hibiki falls silent in talks), are on [[2026-12-36-models-four-latencies]].

## The goal now (P0)

Haoling, 2026-12-22, after the meeting with Siqi: "现在的首要目标就像思琦说的，先搞清楚训练的 signal 到底够不够强、模型到底能不能学会这个
ambiguous case。这是最重要的，是 P0 级别的要求". It comes before new data, more baselines and pages.

1. **Is the training signal strong enough?** Does the loss teach the model to wait at an ambiguous word?
2. **Can the model learn ambiguous cases at all?** Does it get them right on the very rows it was trained on?

Why: on the 388-item GigaSpeech hard test the model trained on hard rows is only 3.6-3.9 points above the model trained on natural speech in
term accuracy. Siqi expects a far bigger gap. Results are wanted by 2026-12-25; the ACL deadline is 2027-01-04.

**Term accuracy** = the ambiguous word gets a Chinese word of the right meaning ÷ all scored items (called "sense rate" before 2026-12-22).

| name | what it is |
|---|---|
| NatCp | trained on 12,000 random GigaSpeech rows (natural speech), consensus-ST timing |
| NoXCp / NoXCps2 | trained on our 12,389 hard-set rows, two seeds; 5,474 of the rows are confirmed hard with a gap of 2 chunks or more |
| W9 w0.2 / w1 / w5 | the new 9,767-row set, three loss weights (experiment 3) |

## Status of the experiments (2026-12-22, 15:36 EST)

| # | experiment | answers | status |
|---|---|---|---|
| 1 | 388-item test, 10 systems | the problem | done |
| 2 | Where the loss goes, how often the targets wait | question 1 | done |
| 3 | Weighted waiting loss: 3 trainings on the new set | question 1 | trained; first test score of w1, the rest running or queued |
| 4 | Training rows, small check (231 rows) | question 2 | done, 2 models |
| 5 | Training rows, large test (6,000 rows, 6 models) | question 2 | first 2,000 rows of five models scored (17:55 EST), the rest queued |
| 6 | Siqi's two baselines (Babelfish-SimulST, Hy-SimulMT) | comparison | one-sentence trials pass; full runs queued |

## 1. The problem: 388-item test

Term accuracy in %, one training run per row of the table:

| model | all (388) | near (127) | middle (150) | far (111) | Gemma, all |
|---|---:|---:|---:|---:|---:|
| NatCp | 63.7 | 65.4 | 62.0 | 64.0 | 76.86 |
| NoXCp | 67.3 | 70.1 | 66.7 | 64.9 | 78.16 |
| NoXCps2 | 67.5 | 74.0 | 66.0 | 62.2 | 76.45 |
| NoX-Pad (no sentence-end completion) | 71.1 | 74.8 | 70.0 | 68.5 | 80.28 |

- NoXCp - NatCp = +3.6 points (95 % CI -0.8 to 8.0) and NoXCps2 - NatCp = +3.9 (-0.5 to 8.3): not significant. On far items there is no gain.
- NoX-Pad - NatCp = +7.5 (3.1 to 11.9), significant after Holm.
- On the older hard tests (620 single + same-sentence items) **the models mostly fail by writing too early**, not by choosing wrong after
  waiting:

| model | written before the cue | right when early | right when it waited | right, all |
|---|---:|---:|---:|---:|
| NatCp | 55 % | 53 % | 89 % | 53.2 % |
| NoXCp | 41 % | 53 % | 93 % | 62.1 % |
| NoXCps2 | 46 % | 57 % | 92 % | 60.3 % |

### Why does natural speech alone get 64 %? (2026-12-22 18:30 EST; scripts reviewed, wording corrected)

Haoling: a model never trained on hard rows should not reach 60 % on this test. Scripts and prints: `test_388_why_20261222/`.

1. **Two thirds of NatCp's score are right words written before the cue has ended.** 63.7 % = 43.6 points written before the cue and right + 20.1 points right after waiting. It
   writes 61 % of the items early (far: 81 %) and 71 % of those guesses are right (far: 76 %). A coin toss between two senses would give 50 %: the right
   sense is mostly the usual sense of the word, so no waiting is needed.
2. **Split by what an early guess gives** (guess = the early writes of two systems not compared here, Usil word-align and Usil Hibiki lag 0; the items
   stay as they are, this is a reading made after the scores were seen):

| model | guess right (193 items) | guess wrong (71) | unclear (124) |
|---|---:|---:|---:|
| NatCp | 88.1 % | **19.7 %** | 50.8 % |
| NoXCp / NoXCps2 | 88.1 / 88.1 % | 31.0 / 28.2 % | 55.6 / 58.1 % |
| G2Cp | 82.9 % | 36.6 % | 58.1 % |
| NoX-Pad | 89.6 % | 36.6 % | 62.1 % |

3. **Same split on the older GigaSpeech hard test (402 items), where W9 w1 is scored:**

| model | guess right (146) | guess wrong (73) | unclear (182) | guess wrong: written early |
|---|---:|---:|---:|---:|
| NatCp | 84.2 % | **8.2 %** | 53.3 % | 81 % |
| NoXCp / NoXCps2 | 84.2 / 78.8 % | 27.4 / 24.7 % | 63.2 / 59.9 % | 56 / 64 % |
| W9 w1 | 80.1 % | **38.4 %** | 65.4 % | 44 % |

   On the guess-wrong items W9 w1 - NatCp = +30.1 points (95 % CI 19.2 to 42.5), W9 w1 - NoXCp = +11.0 (1.4 to 21.9), - NoXCps2 +13.7 (4.1 to 23.3).
4. **How far the split can be read (after the Sonnet review).** Picking the items where a guess is wrong lowers every system that writes early, so the
   20 % / 8 % of NatCp is largely selection, not its accuracy on "items that need waiting". The numbers also move with the guesser (`guesser_check.py`,
   six choices): NatCp 16-28 % (388 items) and 8-16 % (older test). **W9 w1 is first with every choice, +10 to +30 points over NatCp;** NoXCp over NatCp
   goes from +19 to -6, and RndCp (6,538 random NoXCp rows) is no better than NatCp. So the gain of the old hard data is not settled; that of W9 w1 (new
   data and weight 1 together, one run) holds. Even W9 w1 writes 44-65 % of these items early. An independent split needs a guesser that is none of our models.
5. **Room on this test:** if NatCp's early writes were as good as its waited ones, it would get about 74 % (per distance group; 77.5 % over all items
   at once). This is arithmetic, not a forecast; 18 % of its outputs hold no listed word. The old hard-data models cut early writing only from 61 to
   49-54 %, in line with the 3-4 points seen.
6. The same holds for training rows: an early write of NatCp is right 83 % of the time on real speech and 41 % on synthesized rows, so the real-speech rows
   teach little waiting.

### Items whose right meaning is not the usual one (Haoling's idea, 2026-12-22 18:50 EST)

Haoling: pick the items where the meaning is not the common one and only a later cue gives it away; a natural-speech model should guess them wrong.
Rule fixed before the answers (`test_388_why_20261222/PLAN_uncommon_sense.md`): two blind Sonnet readers see only the words before the cue and both
meanings in random order; **uncommon** = both say at most 30 % of listeners would think of the right meaning, **common** = both at least 70 %.
The readers agree fairly well (correlation 0.69). No system output is used.

| items (each once, 388 test + older 402) | uncommon (51) | open (360) | common (244) |
|---|---:|---:|---:|
| NatCp | **39.2 %** | 62.8 % | 66.4 % |
| NoXCp / NoXCps2 (old hard data) | **52.9 / 56.9 %** | 64.7 / 63.1 % | 75.4 / 72.5 % |

- Uncommon: NoXCp - NatCp = +13.7 points (95 % CI 0.0 to 27.5), NoXCps2 +17.6 (5.9 to 31.4). Open items, more than half of both tests: +1.9 and +0.3.
- **Suggestive, not proof (Sonnet review: GO, all numbers recomputed).** The gap is not clearly special to these items: NoXCp also gains 9 points on the
  common ones; against all other items the extra gap is +9 (-6 to 24) and +15 (2 to 29). It holds in direction with limits of 25 / 35 / 40 %.
- **Stricter check of the 51 (2026-12-22 18:59 EST, `uncommon_test_20261222/`):** two new blind Sonnet readers ask whether the usual Chinese would be a real mistake and
  whether the word is still open before the cue. **32 of 51 pass** (13 lose because one Chinese word covers both meanings, 5 because the words before already decide, 1 for the
  meaning). On the 32: NatCp **28.1 %**, NoXCp **46.9 %**, NoXCps2 **46.9 %**; NoXCp - NatCp +18.8 (0.0 to 37.5), NoXCps2 - NatCp +18.8 (3.1 to 34.4). Same caution as above: small, and items where a
  guess is wrong lower every model that writes early.
- **More such items from never-trained speech:** 1,182 screened candidates give 67 uncommon ones, 22 pass the strict check, **17** remain after one per recording and at most 2 per
  word (near 13 / middle 3 / far 1; no text, recording or word-cue pair in training; script review GO). Strict total **32 + 17 = 49**. The 17 have no audio cut, reference or term lists yet,
  so no model has run on them. Next: a word-list search over the about 1 million GigaSpeech sentences nobody has scanned.
- **Written (synthesized) items, Haoling 2026-12-22 19:10 EST ("我们合成的那些没用到的 training data", cases a guess gets wrong; `uncommon_test_20261222/written/`):** 5,373 screened
  written rows are in no training set of NatCp, NoXCp, G2Cp or W9 -> 813 fit the rules (gap 2-7, cue after 2.88 s, no text, source pair or word-cue pair in training) -> 140 where both
  blind readers give the right meaning at most 30 % -> 63 pass the strict check -> **58 items** (near 28 / middle 21 / far 9). They have speech (TTS) and references already; six models
  run on them (job 11611274). They come from the same writer model and TTS as the hard training rows, so they are easier ground for the hard-data models than real speech: report them apart.
- **Table over all 121 scored items (2026-12-22 19:50 EST, all six models with the same inference code; 4 of the 17 new speech items are out: settling word one 960 ms chunk later).**
  Term accuracy by the word lists / with a blind re-reading of the outputs that hold no listed word:

  | items | NatCp | NoXCp | NoXCps2 | W9 w0.2 | W9 w1 | W9 w5 |
  |---|---:|---:|---:|---:|---:|---:|
  | speech (64) | 53.1 / 59.4 | 60.9 / 71.9 | 56.2 / 64.1 | 60.9 / 71.9 | 59.4 / 71.9 | 67.2 / 75.0 |
  | synthesized (57) | 33.3 / 36.8 | 57.9 / 64.9 | 52.6 / 61.4 | 63.2 / 70.2 | 61.4 / 73.7 | 68.4 / 77.2 |

  On synthesized items every hard-data model is far above NatCp (+19 to +35 points, no interval touches 0). On speech the gain is +3 to +14 and only w5's interval stays above 0 (lists).
  46 of the 64 speech items are near, where NatCp waits by itself on 65 %. On the 21 synthesized items whose meaning was never trained, the gain is not shown (W9 +5 to +14, intervals reach 0).
  Sampling noise: the 51 earlier items ran twice and 10 to 14 of them change (NatCp 39.2, then 47.1 %).
- **The 388 split in two by whether a listener could guess the meaning (Haoling, 2026-12-22 20:08 EST; mean share of the two blind readers below 50 % = cannot be guessed):**

  | real speech | NatCp | NoXCp | NoXCps2 | W9 w0.2 | W9 w1 | W9 w5 |
  |---|---:|---:|---:|---:|---:|---:|
  | can be guessed (317) | 69.7 | 71.0 | 71.6 | 71.0 | 73.5 | 77.3 |
  | cannot be guessed (71) | 36.6 | 50.7 | 49.3 | 47.9 | 63.4 | 66.2 |

  On the 71: w1 - NatCp +26.8 points (95 % CI 15.5 to 39.4), w1 - w0.2 +15.5 (4.2 to 26.8). The 317 guessable items hide this gap in the overall score. **Corrected by a blind re-reading of all outputs on the 71 (20:24 EST):** 49.3 / 57.7 / 52.1 / 53.5 / 66.2 / 70.4 %; w1 - NatCp +16.9 (5.6 to 28.2), w1 - w0.2 +12.7 (2.8 to 23.9); w0.2 and the old hard models are not clearly above NatCp. The word lists missed 10 right outputs of NatCp. Limits and other cut-offs: `test_388_why_20261222/PLAN_uncommon_sense.md`.
- **Eight draws per item replace the single-draw numbers above (2026-12-22 20:33 EST, `uncommon_test_20261222/repeat8/PLAN.md`):** the 71 and the 121 together, each item
  once = 171 hard-to-guess items: NatCp 44.0, w0.2 55.9, w1 60.9, w5 63.9 %. **w1 - w0.2 +5.0 (95 % CI 1.5 to 8.6)**, w1 - NatCp +16.9 (11.3 to 22.4; real speech +8.4,
  synthesized +33.8). On the 71 alone w1 - w0.2 is +6.2, not +15.5, and w1 - NatCp +11.8, not +26.8. Early writes fall 43 / 29 / 18 / 8 % and are right about half of the
  time; waited writes are right about 90 %. w1 writes 0.66 s later than w0.2. One training run per weight.
- W9 w1 on the older test: uncommon 55.3 % against NatCp 34.2 % (38 items, +21.1, 2.6 to 39.5).
- **There are few such items:** 21 of the 388 (near 11 / middle 7 / far 3) and 38 of the older 402. The sense lists also miss some good outputs there
  (交到他们手中, 被关在监狱里), so single items should not be read closely. About 150 items would be needed for an interval of about +-8 points.
- **First scores of the W9 models on the 388 set** (first 127 of the 254 new items, same items for all; scorer checked, 127 of 127 NatCp rows as
  official): NatCp 71.7, NoXCp 72.4, NoXCps2 75.6, W9 w0.2 75.6, **W9 w1 79.5 %**, W9 w5 78.7 %; written early
  57 / 46 / 54 / 47 / 33 / 17 %. W9 w1 - NatCp = +7.9 points (95 % CI 0.8 to 15.0), w5 - NatCp +7.1 (0.0 to 14.2), w1 - w0.2 +3.9 (-2.4 to 10.2). These 127 items are
  easier than the rest (NatCp 71.7 % here, 63.7 % on all 388). Not the whole test yet.

## 2. The waiting decision carries almost no loss

From the targets of the 12,653 labelled NoX rows with the timing before sentence-end completion (`nox_old_timing_print.md`):

- 5,279 rows (42 %) are not really hard, so they teach no waiting.
- In the 7,374 really hard rows, 15.7 % of the targets write the word before its meaning is clear (near 8.6 %, middle 19.7 %, far 29.2 %).
- The end token of an empty turn ("wait") has weight 0.2. The wait turns between hearing the word and writing it hold **1.4 % of a hard row's
  loss** (2.4 such turns a row).

How often the target waits until the detector's settling chunk (Qwen detection only; the words are not all hard):

| training set | near (2) | middle (3-4) | far (5+) |
|---|---:|---:|---:|
| NatCp | 77.0 % | 53.6 % | 32.5 % |
| NoXCp | 89.9 % | 82.3 % | 73.1 % |

## 3. Weighted waiting loss (Siqi's idea)

- **Loss:** from the chunk with the ambiguous word up to the chunk before its Chinese is written, the turn's end token gets a higher weight.
  Three runs on the same data: 0.2 (control, the old weight), 1 and 5. Natural rows get no extra weight.
- **Share of the loss on those tokens** (240 rows, checked in the training image): 3.5 % / 8.4 % / 31.3 % at 0.2 / 1 / 5.
- **New training set `v6f5sW9Cp`, 9,767 rows** (Haoling: "先用 9,000 行"): 7,813 clean hard rows and 1,954 natural rows (half long, half short).
  "Clean" = confirmed hard, gap of 2 chunks or more, and the target does not write the word early.

| hard rows | near (gap 2) | middle | far | all |
|---|---:|---:|---:|---:|
| real speech | 678 | 465 | 97 | 1,240 |
| synthesized | 1,647 | 3,773 | 1,153 | 6,573 |
| all | 2,325 | 4,238 | 1,250 | 7,813 |

- All three finished on Modal (363 steps, no NaN; last loss 0.73 / 0.78 / 0.91). The losses cannot be compared: a higher weight gives a higher
  number. The weight-5 loss is not renormalised, so its total loss is larger (gradient clip 1.0).
- Evals follow by themselves: 388 items, older hard tests, ACL, tst-COMMON, RealSI, and the 6,000 training rows.
- **First test scores (17:36 EST): w1 on the old GigaSpeech hard test (402 items).** The effect of the weight itself is open until the control w0.2 is scored.

| model | near (181) | middle (136) | far (85) | written early, all 402 |
|---|---:|---:|---:|---:|
| NatCp | 63.0 % | 52.9 % | 47.1 % | 43 % |
| NoXCp / NoXCps2 | 69.1 / 65.2 % | 63.2 / 58.8 % | 55.3 / 51.8 % | 31 / 36 % |
| W9 w1 | 69.6 % | 66.9 % | 56.5 % | 21 % |

  Over all 402 items w1 - NatCp = +9.7 points (95 % CI 4.7 to 15.2), w1 - NoXCp +1.7 (-2.7 to 6.2), w1 - NoXCps2 +5.7 (1.2 to 10.2).

## 4. Small check on training rows (231 rows, 203 scored)

NoXCps2 was trained on these rows; NatCp was not (1 of the 231 sentences overlaps its data).

| term accuracy | NoXCps2 | NatCp | difference (95 % CI) |
|---|---:|---:|---|
| all | 75.4 % | 58.6 % | +16.7 (9.9 to 23.6) |
| real speech (96) | 85.4 % | 83.3 % | +2.1 (-6.2 to 10.4) |
| synthesized (107) | 66.4 % | 36.4 % | +29.9 (19.6 to 40.2) |
| near / middle / far | 78.6 / 73.1 / 74.2 % | 65.7 / 53.7 / 56.1 % | |

- The model does learn something from the hard rows, but almost all of it on the synthesized ones. The natural model already gets the
  real-speech training rows right.
- **Even on its own training rows it still writes too early:** on the 151 rows whose target waits, NoXCps2 is early on 37 % (NatCp 60 %).
- When it waits it is right 92 % of the time, so translation ability does not look like the main problem.
- Limits: one model per side, 203 rows; 16-17 % of the outputs hold no listed word, partly because some lists are too narrow; the model may
  have memorised some answers.

## 5. Large test on training rows (6,000 rows)

Haoling: "不要只测 200 多道题 … 直接抽一半出来测 6000 题，就测 hard case 上面的".

- **Rows:** all 5,474 confirmed hard rows of NoXCp's set plus 526 real-speech rows that are only in the new set; real speech 1,300, synthesized
  4,700. 4,401 rows are in both sets, so all hard-data models can be compared on rows they all saw.
- **Models:** NoXCps2, NatCp, NoXCp, W9 w0.2 / w1 / w5.
- **Scoring:** right / wrong Chinese word lists written by Sonnet for the 5,769 new rows; 5,611 of the 6,000 rows can be scored (in the others
  both meanings have the same Chinese).
- **Check passed (2026-12-22 16:56 EST):** on the 231 shared rows the batched inference gives NoXCps2 74.4 % (203 scored), experiment 4 gave 75.4 %.
- **First part (rows 1-2,000), NoXCps2 only, no comparison model yet.** The 1,726 scored rows it was trained on:

| rows | n | term accuracy | wrong word | no listed word | written early | right when early | right when it waited |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 1,726 | 62.1 % | 15.4 % | 22.5 % | 41 % | 71 % | 90 % |
| real speech | 282 | 79.4 % | 7.4 % | 13.1 % | 51 % | 91 % | 92 % |
| synthesized | 1,444 | 58.7 % | 16.9 % | 24.4 % | 39 % | 67 % | 90 % |
| the target waits | 1,380 | 59.9 % | 16.4 % | 23.7 % | 36 % | 64 % | 91 % |

  - 62.1 % is a lower bound. Claude read 24 random outputs without a listed word (one reader, target visible): about 10 are good translations that
    the list misses (anvil -> 砧铁), 5 are unclear, 9 are wrong or leave the word out. Counting such words as right would give roughly 70 %.
  - Even so the model has clearly not learned all of its own training rows, and it writes too early on 36 % of the rows whose target waits.
  - The small check was too kind: half of its rows were real speech, here it is 16 %.
### Is it the data or the model? (2026-12-22 17:30 EST; scripts reviewed: GO)

Same first part, three models, the 1,423 scored rows that both hard sets train on (NatCp trained on none of them as a hard row):

| model | term accuracy | written early | right when early | right when it waited | no listed word |
|---|---:|---:|---:|---:|---:|
| NatCp | 42.4 % | 46 % | 47 % | 83 % | 29 % |
| NoXCps2 (old hard set) | 58.8 % | 36 % | 64 % | 90 % | 24 % |
| W9 w0.2 (new clean set, same loss) | 65.3 % | 25 % | 68 % | 92 % | 23 % |
| W9 w1 (new clean set, wait weight 1) | 68.2 % | 11 % | 68 % | 92 % | 23 % |
| W9 w5 (new clean set, wait weight 5) | 66.8 % | 3 % | 72 % | 93 % | 28 % |

W9 w0.2 - NoXCps2 = +6.5 points (95 % CI 4.1 to 8.9); real speech -1.5 (-8.0 to 5.0), synthesized +7.8 (5.1 to 10.4).

1. **Where the target waits (1,380 of 1,724 rows, 80 %), the settling chunk is right on the whole.** NatCp never trained on these rows: written 1 / 2 / 3
   chunks before the settling chunk its word is right 54 / 44 / 43 % of the time, at the settling chunk 82 %, after it 84-88 % (`why_low.py`). For gaps
   of 6 chunks and more the marks may be too late (few rows).
2. **The 344 rows (20 %) whose target writes before the settling chunk are not badly timed targets.** NatCp is right 79-90 % of the time before the mark
   there, so the mark is too late or the row is easy: these rows do not need the wait. (First written here as "the targets wait too little"; corrected
   after the Sonnet review.) The new set has none of them and fewer not-hard rows; that goes with the +6.5 points, but the sets differ in more
   than this, one training run each.
3. **The rest is not the timing of the targets:** on rows whose target waits correctly NoXCps2 gets 59.9 % and W9 w0.2 66.2 % (1,380 rows). Each row is
   seen once in training (one epoch) and the waiting turns have little loss.
4. **Waiting is only a part of what is left.** W9 w0.2 on those rows: wrong because early 7.6 %, wrong after waiting 4.4 %, no listed word 21.7 %. In
   30 of the last kind read by Claude about 17 are good words that the lists miss, 5 unclear, 8 wrong or left out. So a heavier waiting loss can win
   about 8 points here; the other real errors are wrong or missing translations, often of rare senses in odd synthesized sentences.

5. **The weighted loss does teach the waiting (first answer to question 1, on training rows).** Same data, wait weight 0.2 -> 1: written early 25 -> 11 %,
   term accuracy 65.3 -> 68.2 % (+3.0 points, 95 % CI 0.5 to 5.6; synthesized +3.7, real speech -1.5 with -8.0 to 5.0). The outputs without a listed
   word stay at 23 % and now make up most of what is missing. One training run per weight.

6. **Weight 5 waits too much.** Written early falls to 3 %, but term accuracy does not rise: 66.8 %, w5 - w1 = -1.4 points (95 % CI -3.9 to 1.1), w5 - w0.2 =
   +1.5 (-1.1 to 4.2). Of the 2,000 rows 30 have no output at all and 78 stop at under half of w0.2's length (w1: 2 and 7; w0.2: 0 and 0), e.g.
   "这份书面" and nothing more: the model keeps waiting until the audio ends. Mean delay 6.8 / 7.3 / 8.1 s for w0.2 / w1 / w5. So on the first part
   weight 1 is the best of the three, and early writing is no longer what limits term accuracy: on rows whose target waits, wrong because early is
   7.6 / 3.3 / 0.7 % and no listed word 21.7 / 22.5 / 27.0 %.

- **Next in line:** the 388-item test of the three W9 models (moved to the lab node 17:52 EST), then the other parts.

### Eight draws per item on the hard-to-guess items (20:35 EST)

One output per item is noisy (single draws of w1 - w0.2 ran from +1.2 to +13.5 points), so NatCp and the three W9 models each translated the 171
hard-to-guess items (the 71 of the 388 and the 121 uncommon ones, 21 in both) eight times. Word lists; the main comparison was named beforehand.

| items | n | natural speech (NatCp) | w0.2 | w1 | w5 | w1 - w0.2 | w0.2 - NatCp |
|---|---:|---:|---:|---:|---:|---|---|
| all | 171 | 44.0 % | 55.9 % | 60.9 % | 63.9 % | **+5.0 (1.5 to 8.6)** | +11.9 (7.2 to 16.7) |
| real speech | 114 | 51.2 % | 55.5 % | 59.6 % | 65.5 % | +4.2 (0.2 to 8.1) | +4.3 (-0.9 to 9.3) |
| synthesized | 57 | 29.6 % | 56.8 % | 63.4 % | 60.7 % | +6.6 (-0.4 to 13.6) | +27.2 (18.2 to 36.2) |

So both help: the hard data most, the heavier loss a little more on top. There is one training run per weight, so luck of the run is not excluded.
**Running since 20:34 EST:** weight 3, and a second seed of weight 1 (its distance from the first run is the yardstick for all these differences).

### Long talks: weight 5 does not collapse (ACL 60/60 dev, 21:42 EST)

| model | BLEU | COMET | delay (LongYAAL) |
|---|---:|---:|---:|
| natural speech (NatCp) | 48.2 | .788 | 1.64 s |
| w0.2 | 49.1 | .789 | 1.93 s |
| w1 | 49.0 | .784 | 2.04 s |
| w5 | 48.2 | .788 | 2.20 s |

Five talks, one training run each: no difference in quality to speak of. On the 388 single sentences w5 was 1.3 s later than w0.2; on talks 0.27 s.
Gemma scores for the talks are not there yet.

### All 6,000 training rows: weights 0.2, 1 and 5 (22:35 EST)

On the 4,672 scored rows both models were trained on (word lists):

| model | term accuracy | written early | right when it waited | no listed word |
|---|---:|---:|---:|---:|
| natural speech (NatCp), never saw them as hard rows | 45.0 % | 45 % | 84 % | 29 % |
| w0.2 | 66.1 % | 25 % | 93 % | 23 % |
| w1 | 68.6 % | 12 % | 94 % | 24 % |
| w5 | 68.7 % | 3 % | 94 % | 26 % |

- w1 - w0.2 = +2.5 points (95 % CI 1.2 to 3.9): +3.5 on synthesized rows (far +7.2), nothing on real speech (-1.3, -3.9 to 1.2).
- w5 - w1 = +0.1 (-1.2 to 1.6): on trained rows weight 5 waits more but is not more accurate (speech -0.9, synthesized +0.4).
- The policy is learned: weight 1 halves the early writing, and a waited word is right in 94 %.
- What is left is mostly the outputs without a listed word (24 %). **Most of them are right:** in a blind reading (480 outputs, two readers) 48 / 70 / 73 % of
  them have the right meaning for NatCp / w0.2 / w1. Estimated term accuracy on the trained rows: **60-64 / 80-84 / 82-87 %** (the lower end is a third,
  stricter reader). So the model does learn the ambiguous rows it is trained on; the 60-odd % came mostly from narrow word lists.
- Still wrong with weight 1: mostly rare meanings (adjutant = 秃鹳, charm = 粲夸克). These are training rows: new sentences are a different question.

### The models learn a behaviour, they do not memorise rows (22:42 EST)

- One epoch, LoRA rank 32. Only 0.3-0.5 % of the outputs on trained rows equal the training translation (NatCp 0.1 %).
- Having seen the sentence does not help (word lists, same loss weight 0.2): on the 884 rows that only the old hard set holds, NoXCps2 (trained on them) has
  77.4 % and W9 w0.2 (never saw them) 77.6 %. This is why training-row and test-set numbers look alike.
- Why weight 5 is not above weight 1 here: of 100 rows, weight 1 has only 3.7 early errors left to save. Weight 5 saves 2.7 of them and has 2.3 more outputs
  without a listed word.

### Weight 5 falls silent on long real talks (22:50 EST)

RealSI, 10 talks, one draw:

| model | BLEU | COMET | delay (LongYAAL) | characters | longest silence |
|---|---:|---:|---:|---:|---:|
| natural speech (NatCp) | 27.1 | .706 | 1.60 s | 13,353 | 8.6 s |
| w0.2 | 28.3 | .716 | 1.75 s | 12,995 | 6.7 s |
| w1 | 27.1 | .705 | 1.69 s | 13,114 | 8.6 s |
| w5 | 24.4 | .655 | 10.6 s | 10,122 | **247 s** |

- In 3 of the 10 talks weight 5 writes nothing for 142, 180 and 247 seconds, twice from the start, and then goes on. ACL 60/60 (5 talks) did not show this.
- So the section above ("weight 5 does not collapse") holds for ACL only. Weight 1 stays the main model.

### The 171 hard-to-guess items read by two AI readers (22:58 EST)

The word lists miss right translations in other words, so two blind Sonnet readers read all 5,292 different outputs (8 draws, 4 models; they agree on 98 %).

| items | score | natural speech | w0.2 | w1 | w5 |
|---|---|---:|---:|---:|---:|
| real speech (114) | word lists | 51.2 % | 55.5 % | 59.6 % | 65.5 % |
| real speech (114) | AI readers | 58.9 % | 64.1 % | 71.2 % | 76.3 % |
| synthesized (57) | word lists | 29.6 % | 56.8 % | 63.4 % | 60.7 % |
| synthesized (57) | AI readers | 30.0 % | 65.6 % | 76.8 % | 71.7 % |

- Real speech: w1 - natural +12.3 points (6.4 to 18.3), w1 - w0.2 +7.0 (3.1 to 11.0), w5 - w1 +5.2 (0.7 to 9.6). Synthesized: w1 - natural +46.7 (37.1 to 56.4).
- The lists understate the hard-data models more than natural speech, so the gaps grow with the reading.
- 36 of the 57 synthesized items have a word and meaning that the hard sets train on in another sentence (w1 83 %); on the other 21 w1 has 66 %, natural speech 26 %.

### Waiting at the ambiguous word, or slower everywhere? Both (23:12 EST)

| | natural speech | w0.2 | w1 | w5 |
|---|---:|---:|---:|---:|
| chance per chunk to write the word, answer not heard yet (388 items) | 53 % | 32 % | 13 % | 5 % |
| same, answer heard | 56 % | 55 % | 38 % | 21 % |
| same sentence with a clear word: written before the answer | 89 % | 69 % | 49 % | 16 % |
| same sentence with the ambiguous word: written before the answer | 77 % | 48 % | 26 % | 9 % |
| silent turns on RealSI talks | 23 % | 23 % | 24 % | 36 % |

- Learned: at equal time after the word, the hard-data models write it 2 to 4 times as often once the deciding word is heard; natural speech does not react to it.
- Also slower: w1 holds back half of the clear words too ("riverbank" in place of "bank"), w5 nearly all. The extra wait that is only at ambiguous words is +0.46 s at w0.2 (0.20 to 0.70), +0.33 s at w1 (-0.07 to 0.73).
- w1 writes early equally often on guessable and hard-to-guess items (44 / 45 %): no sign that it knows when it is unsure.
- Missing control: natural speech with a fixed extra delay at the same latency. Files: `waiting_or_slow_20261222/`.

### All six models on the 6,000 training rows (23:50 EST)

The old hard set's first seed is in, so all six models are complete. Word lists (not AI readers), the 4,190 rows that both hard sets train on, term accuracy in %:

| | natural | old hard set, seed 1 | old hard set, seed 2 | new set, w0.2 | new set, w1 | new set, w5 |
|---|---:|---:|---:|---:|---:|---:|
| all 4,190 | 42.0 | 62.7 | 59.5 | 64.7 | 67.7 | 68.1 |
| speech 498 | 67.1 | 76.5 | 72.7 | 74.3 | 74.1 | 74.1 |
| synthesized 3,692 | 38.6 | 60.9 | 57.7 | 63.4 | 66.9 | 67.3 |
| written before the cue | 44 | 27 | 34 | 23 | 10 | 2 |

- Every hard-data model is 17 to 26 points above natural speech on rows it trained on.
- Two seeds of the same old set differ by 3.3 points (1.8 to 4.8), as much as weight 1 against 0.2 (+3.1, 1.7 to 4.6). So the step from 0.2 to 1 on training rows needs the second seed.
- Files: `training_rows_6k_20261222/six_systems_all_parts.md`.

### Is it only waiting? Natural speech made to wait as long as weight 1

Control asked for by Haoling: the natural-speech model must wait a fixed extra 0.96 s ("held 1") or 1.92 s ("held 2") before every write. Held 1 then writes at 7.89 s on average, the
same as weight 1 (7.88 s). The 171 hard-to-guess items, 8 outputs each, two blind AI readers (Sonnet), term accuracy in %:

| | natural | held 1 | held 2 | w0.2 | w1 | w5 |
|---|---:|---:|---:|---:|---:|---:|
| mean writing time, s | 6.92 | 7.89 | 8.72 | 7.22 | 7.88 | 9.12 |
| all 171 | 49.3 | 56.8 | 61.1 | 64.6 | 73.0 | 74.8 |
| real speech 114 | 58.9 | 64.1 | 66.4 | 64.1 | 71.2 | 76.3 |
| synthesized 57 | 30.0 | 42.1 | 50.4 | 65.6 | 76.8 | 71.7 |

- At the same speed weight 1 is +16.3 points better (95 % interval 10.8 to 21.8); real speech +7.1 (0.8 to 13.1), synthesized +34.8 (25.2 to 43.7). Waiting alone explains about a
  third of the gain over natural speech (7.5 of 23.8 points; on real speech 5.3 of 12.3).
- Against held 2, which is 0.84 s slower than weight 1, real speech is +4.7 (-1.2 to 10.6): not clear on 114 items.
- The ambiguous word itself: weight 1 writes it 0.7 s later than held 1 and 0.3 s earlier than held 2, so weight 1 spends its waiting at that word.
- At the same speed weight 1 writes the word before the cue less often (18 against 27 % of the outputs) and is right more often after the cue (91 against 79 %).
- Files: `natural_held_20261222/PLAN.md` (rule written before the outputs, result), `score_held.py`, `harder.py`, `early_held.py`.

## 6. Baselines and data made today

- **Babelfish-SimulST and Hy-SimulMT** (Siqi's request) on all zh test sets at their shipped settings: 17 full runs queued. Babelfish is packed
  as one command that Siqi can run on the general partition (`baselines_siqi_20261222/for_siqi/`).
- **Rows timed today:** 1,411 real-speech pool rows (769 pass the filters, all near) and 2,762 older synthesized rows (2,300 pass).
- **Sonnet screen of 7,217 unused synthesized rows:** 4,973 hard; 3,324 left after the read for broken English.
- **On hold (Haoling):** Siqi's speech scan of 30,000 sentences.

## How to read the coming results (Claude's proposal, not agreed yet)

| result | what it would say |
|---|---|
| w1 or w5 clearly above w0.2 on the test sets | the signal was too weak; the weighted loss is the way on |
| w1 / w5 above w0.2 on training rows only | it learns the rows but does not generalise; look at the data |
| no change even on training rows | the policy is not learned at this capacity: larger LoRA rank, or train a few bottom and top layers fully (Siqi's next step) |

## Related
- [[2026-12-test-rule-and-weight-findings]] (2026-12-23, the next day)
- [[2026-12-progress-since-1215-meeting]] (the days before), [[2026-12-single-sentence-pivot]] (day-by-day log)
- [[2026-11-test-sets-and-eval-rules]], [[timing-pipeline]], [[ambiguity-data-synthesis]], [[idea-log]]
