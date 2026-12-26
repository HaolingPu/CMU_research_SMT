---
title: "Findings of 2026-12-23: the hard test rule, what the loss weight does, and which errors are left"
type: experiment
tags: [p0, test-sets, term-accuracy, weighted-loss, hard-set, natural-arm, scorers, speech-scan, baselines]
sources:
  - ../../testset_plan_20261222/PLAN.md
  - ../../testset_plan_20261222/DATA_PLAN.md
  - ../../testset_plan_20261222/set1_strict/RULE.md
  - ../../testset_plan_20261222/set2_strict/RULE.md
  - ../../testset_plan_20261222/set2_strict/scores_print.md
  - ../../testset_plan_20261222/cue_start_20261223/cue_start_print.md
  - ../../testset_plan_20261222/speech_by_weight/table_print.md
  - ../../testset_plan_20261222/w1_errors/PLAN.md
  - ../../testset_plan_20261222/w1_errors/whole/PLAN.md
  - ../../testset_plan_20261222/base_knows/RULE.md
  - ../../testset_plan_20261222/base_knows/split_speech_sonnet_print.md
  - ../../testset_plan_20261222/why_speech_high/PLAN.md
  - ../../testset_plan_20261222/scorer/table_print.md
  - ../../testset_plan_20261222/real_215/table_print.md
  - ../../testset_plan_20261222/real_215/same_time_print.md
  - ../../testset_plan_20261222/real_215/CHECKS.md
  - ../../speech_scan_sonnet_20261223/README.md
  - ../../tenk_20261223/
  - ../../RUN_BOARD.md
created: 2026-12-23
updated: 2026-12-23
---

# Findings of 2026-12-23: the hard test rule, what the loss weight does, and which errors are left

> The four test sets are fixed since 2026-12-23 22:05 PST: [[2026-12-fixed-test-sets]]. Set 2 now has 200 items; every number on this page is on its first 121.

This page continues [[2026-12-training-signal]] (2026-12-22, the P0 goal: is the training signal strong enough, can the model learn
ambiguous cases). It gives the state at the end of 2026-12-23; numbers that were corrected during the day stand here only in their final form
("Corrected today" at the end lists the old ones). Paths start at `CMU_research_SMT/`; T = `testset_plan_20261222/`.

## The findings in short

0. **Added the same evening: all 215 real-speech items are scored** (next section). Where a point below speaks of "the 31" or "the 72", the 215 replace it: weight 1 is still ahead of natural speech (50.3 against 40.2 %),
   but by 10 points, not 21, and about half of that is later writing.

1. **What a hard test item is, is now one written rule** (next section). The answer comes late in the sentence, a guess before it is wrong, and
   the model cannot have heard the answer before its first write.
2. **Hard data with loss weight 1 beats natural speech clearly on both hard sets.** Strict synthesized set (121 items): 62.2 against 18.0 %, +44.2 points
   (95 % interval 37.4 to 51.0). Strict real speech (31 of the 60 items have scores): 52.4 against 31.0 %, +21.4 (8.1 to 34.3).
3. **It is not only slower writing, clearly so on synthesized items, not yet on real speech.** Against natural speech held back to the same speed
   (held 1): +33.1 (26.9 to 39.5) on the 121; on real speech +8.9 (-1.6 to 19.8) on the 31, and +5.9 (-1.2 to 13.0) on all 72 scored items whose cue begins after 2.88 s.
4. **On synthesized items the loss weight teaches waiting, not meanings.** From 0.2 to 1 the gain is only on items whose meaning the base model already knows
   (+10.5, 4.7 to 16.7, on 69 items); on the other 52 it is -1.9 (-10.1 to 6.7), and weights 3 and 5 add nothing clear. **On real speech a larger weight still
   helps:** w5 - w1 = +10.9 (1.6 to 19.4) on the 31 items, at 1.2 s more.
5. **The errors left at weight 1 are of two kinds.** Written before the cue: timing, more waiting can repair them. Written with the cue heard and still wrong:
   on synthesized items no repair is seen from the whole sentence or from a larger weight (a moderate one is not excluded); on real speech the whole sentence does help (24 -> 41 %).
6. **Natural speech is no longer high on real speech once the items are strict:** 58.9 % on the first 114 items, 31.0 % on the strict ones. The first set held items with an
   early cue and items a guess gets right.
7. **Qwen3.8-27B can be the scorer of the paper:** it agrees with the two Sonnet readers on 93 to 94 % of the outputs and gives the same picture.

## All 215 real-speech items (evening of 2026-12-23)

8 draws, Sonnet = both blind readers say RIGHT, word lists on the 211 items with usable lists. Files in `T/real_215/`: `RULE.md`, `table_print.md` (all groups and intervals), `same_time_print.md`, `CHECKS.md`.

| system | Sonnet | word lists | base model knows (157) | does not (58) | near (78) | middle (84) | far (53) | seconds heard when writing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 40.2 | 30.3 | 52.5 | 6.9 | 49.7 | 34.8 | 34.7 | 7.23 |
| natural, held 1 | 45.8 | 33.9 | 60.1 | 7.1 | 56.2 | 42.3 | 36.1 | 8.20 |
| natural, held 2 | 52.4 | 39.7 | 67.0 | 12.7 | 64.1 | 51.3 | 36.8 | 9.03 |
| w0.2 | 45.7 | 35.7 | 58.3 | 11.6 | 57.4 | 40.9 | 36.1 | 7.49 |
| **w1** | **50.3** | 38.2 | 63.9 | 13.6 | 61.1 | 43.9 | 44.8 | 8.06 |
| w1, seed 2 | 51.7 | 40.9 | 65.0 | 15.9 | 60.9 | 47.2 | 45.5 | 8.06 |
| w3 | 56.0 | 44.7 | 70.9 | 15.7 | 65.2 | 49.6 | 52.8 | 8.74 |
| w5 | 59.9 | 46.8 | 75.7 | 17.2 | 67.6 | 56.1 | 54.7 | 9.32 |

- **Hard data beats natural speech:** w1 +10.2 (6.3 to 14.1), seed 2 +11.6 (7.7 to 15.6). Word lists: +7.8 (4.3 to 11.3) and +10.6 (6.8 to 14.5).
- **About half of it is later writing.** Against natural speech at the same listening time (straight line between its three speeds): w0.2 +4.0 (0.8 to 7.3), w1 +5.3 (1.7 to 9.0), seed 2 +6.7 (3.2 to 10.3), w3 +6.0 (1.9 to 10.0), w5 +5.2 (-0.4 to 10.8; slower than every natural version, so the line is extended).
- **A larger weight buys waiting:** w5 - w1 = +9.6 (6.2 to 13.2) at 1.26 s more, but at equal time w3 and w5 are not further ahead of natural speech than w1 is.
- **The gain that is not waiting sits in the far items:** at equal time w1 +8.7 (1.5 to 16.6), seed 2 +9.4, w3 +15.9 (7.9 to 23.9). Holding natural speech back does nothing there (34.7 -> 36.1 -> 36.8 %).
- **The 155 new items gain less than the 60 older ones.** At equal time w1 +2.0 (-1.8 to 5.9) on the new, +13.9 (5.2 to 22.7) on the older; seed 2 +3.0 and +16.4. Not explained. No dependence on coverage is seen: on the new items w1 - natural is +4.9 / +7.6 / +6.7 when the hard rows
  hold this meaning (36 items), only other meanings of the word (59), or not the word (60); intervals about 7 points to each side (`meaning_in_training_print.md`).
- **Overlap:** 10 of the 215 are themselves training rows of the hard set v6f5sW9Cp; without them natural 39.3, w1 48.8, seed 2 50.9, w5 58.8. The 96 items that share nothing with training, word + cue included: 33.6, 45.4, 47.9, 55.7.
- The 31 items scored earlier in the day come out the same in new draws (natural 31.5, w1 51.2): the smaller gap is the new items, not the run.
- Checks: a second agent rebuilt the accuracies of the first seven systems from the raw files without a mismatch; of 40 outputs where the scorers disagree Sonnet is right on 31, the lists on 6. The lists miss correct paraphrases. The time, coverage and equal-time cuts were made after the scores were seen; the same agent type rebuilt them too.
- Equal-time numbers depend a little on how the listening time is averaged. Per output (used here) against per character: w1 and seed 2 move by at most 0.8, w3 all +6.0 -> +5.0, w5 all +5.2 -> +3.5. Their intervals do not hold the noise between training runs.

## Why hard data does better on synthesized items than on real speech (night of 2026-12-23)

Question (Haoling): weight 1 has 62 % on the 121 synthesized items and only 50 % on the 215 real ones, although all were chosen as "not guessable". Files in `T/real_vs_synth/`: `PLAN.md`, `compare_sets_print.md`, `waiting_print.md`, `tts_test_print.md`, `sentence_causes_print.md`, `sentence_gap_print.md`, `disagreements_print.md`. Sonnet scores; synthesized 4 draws, real 8.

| system | set | right | wrong, written before the cue | wrong, written after it | wrong, word not found by the lists | share written before the cue (found words only) | right when written after the cue |
|---|---|---:|---:|---:|---:|---:|---:|
| natural | synthesized | 18.0 | 50.4 | 7.2 | 24.4 | 80 % | 48 % |
| natural | real | 40.2 | 38.8 | 6.9 | 14.2 | 70 % | 70 % |
| w1 | synthesized | 62.2 | 11.6 | 8.9 | 17.4 | 21 % | 81 % |
| w1 | real | 50.3 | 22.0 | 11.6 | 16.0 | 40 % | 73 % |
| w5 | synthesized | 61.6 | 2.3 | 13.8 | 22.3 | 5 % | 73 % |
| w5 | real | 59.9 | 10.0 | 15.7 | 14.4 | 18 % | 74 % |

- **Most of the gap is waiting.** On real speech w1 still writes the word before the cue in 40 % of the cases, on synthesized items in 21 %. Wrong early words make up 10.4 of the 11.9 points; swapping only the early share between the sets moves 6.8 to 8.4 points. With weight 5, which forces waiting, the two sets are level (61.6 / 59.9).
- **"Not guessable" does not make a model wait.** The rule says that two blind translators are wrong before the cue. It makes an early word wrong, not rare: w1's early words are right 26 % of the time on real items, natural's 27 % (synthesized: 8 and 9 %). This also lifts natural speech on the real set.
- **The voice is not the main reason.** The same 215 sentences read by the TTS and voices of the synthesized set: early share of w1 (both seeds) 40 -> 34 %, natural 70 -> 64 %; w1 beyond natural -0.7 points (-4.9 to +3.5). A voice effect as large as the gap (about 20 points) is excluded. The TTS outputs were scored for timing and by word lists only.
- **Distance, words before the word, frequency in training, punctuation do not explain it:** with all of them in a linear model a real item still has +19 points of early writing (+8.9 to +28.9; exploratory).
- **What is left, not proven: the model learned to wait in our kind of written sentence.** Of the 7,813 hard rows of v6f5sW9Cp 6,573 (84 %) are written by our pipeline, which also wrote the synthesized test items, and 1,240 (16 %) are real speech. Even on hard rows it was trained on, w1 writes earlier on real speech (about 29 % of the found words) than on written rows (about 12 %), while natural speech does not (about 59 and 65 %). Those real rows also teach less: natural speech alone gets 69 % of them right, against 39 % of the written ones.
- **Test of this:** a set with many more real-speech hard rows (scan 1 + scan 2 of the main session). Look at the early share on the 215 items, not only at the accuracy.
- **Scorer:** by word lists w1 has no clear gap (about 40 against 38 %). The lists are too narrow on synthesized items: 23 % of w1's outputs there are right for Sonnet with no listed word (real 10 %). Of 30 such outputs read by hand (not blind) 23 are clearly right in other words (obscurity 冷门, stole 盗了垒, transparency 幻灯片), 7 doubtful. Counting the doubtful as wrong on both sets leaves a gap of about 9 points instead of 12.
- Check: a second agent rebuilt all numbers from the raw files with its own code; no mismatch, no bug that moves a number.

### Are the 215 real items really not guessable? (2026-12-23, after Haoling's doubt)

Haoling: natural speech writes 70 % of the found words before the cue and is still right in 40 %; is every item a case where a guess is wrong? Files: `T/how_guessable/` (`PLAN.md`, `guess_table_print.md`, `loose_verdicts_print.md`, `lean_print.md`).

- **For a Sonnet guesser the two sets are equally hard.** Four new blind translations per item, two new blind readers: 8.3 % of the guesses are right on real items, 9.7 % on synthesized ones; 155 of 215 and 93 of 121 items are never guessed.
- **Our own model guesses real items better:** natural's early words are right 27 % of the time on real items and 9 % on synthesized ones; on the never-guessed items 21 and 4 %. The rule tests one guesser (Sonnet), whose guesses hardly change from draw to draw; it does not make an item impossible for another model.
- **Likely reason: the words before the cue mislead less on real speech.** Sonnet, asked how many of 100 listeners would take each meaning, puts 35 % or more on the right one in 52 % of the real items (36 % of the synthesized) and under 20 % in 15 % (34 %).
- **Where natural's 40.2 % comes from (shares of all outputs):** 14.1 right before the cue, 16.1 right after it, 9.9 right with no listed word (time unknown). 34 items hold 200 of the 243 right early outputs. The 70 % counts found words only; of all outputs 53 % are known to be early.
- **Generous verdicts are a small part:** 1.3 to 2.6 % of a system's outputs are called right although the word is on the item's wrong list (necessity 必要性, network 网络), about the same for all systems.
- **The comparison holds on the 155 never-guessed real items:** natural 35.6, w1 45.0, seed 2 46.8, w5 55.4; w1 minus natural +9.4 (+4.9 to +14.0), seed 2 +11.1 (+6.4 to +16.0); w1 minus natural written 0.96 s later +4.1 (-0.6 to +8.8), seed 2 +5.9 (+1.5 to +10.4).
- **Fewer early words bring few points, as expected:** with natural's own rates (27 % right when early, 70 % when late) and only the early share changed, 40 % early words give 49.8 % right (measured 50.3), 50 % give 46.6 (45.8), 18 % give 57.3 (59.9).
- No item leaves the set; the split was made after the scores had been seen and is for understanding only.

### One rule chose both sets: why is the gap to natural speech 44 points on one and 10 on the other? (2026-12-24)

Haoling, for 思琦. Files: `T/why_gap/` (`PLAN.md` written before the test, `gap_parts_print.md`, `whole_table_print.md`). Test: natural, weight 1 and its second seed on the 215 real items with the whole sentence in the first turn, 4 draws, two blind Sonnet readers (BABEL 11635200, inference only).

| weight 1 minus natural speech | synthesized (121) | real (215) | real, seed 2 |
|---|---:|---:|---:|
| streaming | +44.2 (37.4 to 51.0) | +10.2 (6.3 to 14.1) | +11.6 (7.7 to 15.6) |
| whole sentence heard first = knows the meaning better | +17.8 (11.6 to 24.2) | +1.5 (-1.7 to 4.9) | +2.3 (-0.9 to 5.5) |
| the rest = waits better | +26.4 | +8.7 (3.9 to 13.5) | +9.2 (4.5 to 14.2) |

- Whole sentence first, real items: natural 68.3, w1 69.8, seed 2 70.6 %; streaming costs them 28.1, 19.4 and 18.8 points.
- **On real speech the gain is mostly waiting, and w1 waits less there** (early share 40 against 21 % on synthesized items). **On synthesized items the hard data also teaches meanings**; on real speech natural already knows them about as well.
- The same difference is on the training rows: real-speech hard rows natural 68.9 -> w1 75.1 %, written ones 38.6 -> 66.9 % (word lists). So the choice of the test items does not make it.
- **Likely reason for the little waiting on real speech, not proven:** all 6,573 written training rows are hard, but only 1,240 of the 3,194 real recordings (39 %); the other 1,954 are ordinary speech. Haoling agrees with this reading (2026-12-23) and sets the question aside until the training with more real-speech hard rows.
- Limits: meaning / waiting is a subtraction and takes for granted that the two add up; one long clip is not the same as streaming without the need to wait. "The rest" for synthesized items has no interval.
- Check: a second agent rebuilt `whole_table_print.md` with its own code, no mismatch; another rebuilt `gap_parts_print.md`.

## The rule for a hard test item

Haoling's two points (2026-12-23): no cue in the first chunks, and a real hard case that cannot be guessed. Written out, with the checks behind it:

| # | condition | how it is checked |
|---|---|---|
| 1 | **The cue word begins after 2.88 s.** The models hear 3 chunks of 960 ms before their first write; an earlier cue is heard before any decision, so the item does not test waiting | MFA word times on the final audio (`T/cue_start_20261223/`) |
| 2 | **A guess is really wrong.** Two blind Sonnet translators see only the words before the cue; the item leaves if one reader calls one of the two translations right | `T/set1_strict/RULE.md`, `T/set2_strict/RULE.md`; before it, two blind readers put the chance of the right guess under 50 % on average |
| 3 | **The cue is at least 2 chunks after the ambiguous word** (near = 2, middle = 3 to 4, far = 5 or more) | same word times |
| 4 | **The whole sentence settles the meaning**, in the same sentence; the word is still open just before the cue; the sentence is readable | strict check: two more Sonnet readers must both agree |
| 5 | **The other meaning's Chinese is a real mistake**, not another wording | same strict check |
| 6 | **Nothing shared with training:** no recording, no equal or nearly equal sentence, no word + cue pair; one item per recording, at most two per word (three for make and take among the first 151). On a clash the training row leaves, not the test item. This holds for the new 10,000-row sets; see the note on the scored models below | `T/overlap/`, `T/DATA_PLAN.md` |
| 7 | **No output of a compared model chooses or removes an item.** Set 1 is frozen on 2026-12-26, before any final model is scored | - |

"Rare meaning" is the usual reason why a guess fails, but not the condition: the condition is that the guess is wrong.

Condition 1 in Haoling's words: "我们的 cue 绝对不能在这几个 chunk 里面，不能在模型还没说话的时候就被听到。这是我们 test set 和 hard case 的一个关键". Until 2026-12-23 the cue only had to
END after 2.88 s. Training rows could keep early cues (Haoling, 2026-12-20) until 2026-12-23 20:32 PST; since then **the cue of a hard training row must begin after 2.88 s too** ("对的, 也按2.88 s 算"). Training rows still do not have to meet conditions 2, 4 and 5.

**The sets under this rule**

| set | before | under the rule | near / middle / far | list |
|---|---:|---:|---|---|
| 1, real speech | 192 | **60** (192 -> 145 cue ends after 2.88 s and gap 2 -> 81 guess wrong -> 60 cue begins after 2.88 s) | 21 / 25 / 14 | `T/cue_start_20261223/strict_ids.txt` |
| 2, synthesized | 150 | **121** (all 150 obey the cue rule; 29 have a right blind translation) | 47 / 54 / 20 | `T/set2_strict/strict_ids.txt` |

- Set 1 grows by the speech scan before the freeze (see "Data" below). Two people check a sample on 12-27 / 12-28; six doubtful items are named in `T/set1_strict/RULE.md`.
- The older 388-item set stays frozen as it is; 38 of its items have a cue that begins before 2.88 s, and 317 of the 388 can be guessed (the readers put the chance at 50 % or more).
- Haoling chose the strict rule for set 2 after the scores on the 150 had been seen (the rule itself uses no model output), so report the 121 with the 150 beside it. The same holds for rule 2 on set 1.

## Scores on the strict sets

Term accuracy in %, right = both blind Sonnet readers say RIGHT. Natural = trained on 12,000 natural rows (NatCp). Held 1 / 2 = the same model, every write
held back by 0.96 / 1.92 s. w0.2 to w5 = hard set of 9,767 rows (v6f5sW9Cp) with that loss weight on the turn ends from hearing the ambiguous word to writing it.
One training run per row, w1 has two seeds.

| system | set 2, all 121 | base model knows the meaning (69) | it does not (52) | writing time, s | set 1, the 31 scored items | writing time, s |
|---|---:|---:|---:|---:|---:|---:|
| natural rows, word-align | 13.2 | 21.7 | 1.9 | 5.74 | - | - |
| natural | 18.0 | 27.9 | 4.8 | 6.28 | 31.0 | 6.51 |
| natural, held 1 | 29.1 | 44.9 | 8.2 | 7.35 | 43.5 | 7.53 |
| natural, held 2 | 35.7 | 56.5 | 8.2 | 8.22 | 43.5 | 8.27 |
| natural rows, Hibiki | 35.1 | 54.0 | 10.1 | 7.54 | - | - |
| w0.2 | 57.0 | 69.6 | 40.4 | 6.81 | 35.5 | 6.77 |
| **w1** | **62.2** | 80.1 | 38.5 | 7.53 | **52.4** | 7.51 |
| w1, seed 2 | 64.7 | 81.2 | 42.8 | 7.55 | 48.4 | 7.35 |
| w3 | 64.5 | 82.2 | 40.9 | 8.01 | 58.9 | 8.13 |
| w5 | 61.6 | 77.2 | 40.9 | 8.22 | 63.3 | 8.72 |

- Set 2 uses draws 1 to 4, set 1 all 8 draws. Qwen as the scorer gives the same order within about 1 to 5 points (`T/set2_strict/scores_print.md`, `T/set1_strict/scores_cue_start_print.md`).
- The 31 scored items are not a random part of the 60 (near 7 scored, 14 not). **Of the other 29 only 11 can be scored with the present models:** 10 were training rows of the hard set v6f5sW9Cp and
  8 were once dropped for sharing something with a training row. Of the 11, 7 share at most the word with the training sets; in the other 4 word and cue also meet in the text of a training row. The 18 need the models trained on the new sets (v6f5sNat10Cp, v6f5sW10Cp).
- In 7 of the 31 scored real-speech items the word and the cue also meet in the text of a training row. Without them (24 items): natural 27.1, held 1 41.1, w0.2 30.7, w1 45.3, w3 51.0, w5 58.9 %; w1 - natural +18.2 (5.2 to 31.8), w5 - w1 +13.5 (5.7 to 21.9).
- In 10 of the 121 synthesized items the word and its settling word also stand together in a training row of the scored models (3 of the 150 for natural, 9 for the hard set). Without them (111 items): natural 17.6, held 1 28.4, w0.2 56.1, w1 61.9 %; w1 - natural +44.4 (37.4 to 51.8).
- On set 2, Hibiki timing on natural rows is 17.1 points (11.0 to 23.6) above consensus timing on the same rows, 1.26 s later. "Consensus equals Hibiki, one second earlier" does not hold on items a guess gets wrong. Most of the gap is the later writing: against consensus held 0.96 s (7.35 against 7.54 s) Hibiki is 6.0 ahead (0.6 to 11.4).
- On real speech a larger weight still helps, Sonnet / Qwen on the 31: w3 - w1 +6.5 (0.4 to 12.9) / +7.3 (1.2 to 13.3), w5 - w1 +10.9 (1.6 to 19.4) / +10.5 (1.6 to 18.5); w5 - held 2 = +19.8 (8.9 to 31.0) at 0.45 s more. Its price: w5 falls silent on long talks (2026-12-22) and w3 pauses for 40 to 58 s in ACL / RealSI.

**Two columns in every table (Haoling: "Split the tables").** One number mixes two questions: does the system wait for the cue, and does the model know the rare
meaning at all. "Knows" = Qwen3-Omni as downloaded gets the word right in at least 4 of 8 draws with the whole sentence given at once, from the speech or
from the written sentence (judge Qwen3.8-27B; `T/base_knows/RULE.md`). No item leaves a set because of it. With other cut-offs the split moves (90 to 102 items "known" of the 150, 75 to
82 with speech or writing alone) and natural-row systems reach up to 22 % in the "does not know" part.

**Real speech in two columns** (first version, `T/base_knows/split_speech_sonnet_print.md`: the base model is judged by two Sonnet readers on draws 1 to 4, knows = 2 of 4 right; on the synthesized
items this gave the same label as Qwen on 142 of 150. Qwen's labels, job 11630647, replace it):

| system | strict, 31 scored | base model knows (23) | it does not (8) | cue begins after 2.88 s, 72 scored | knows (60) | does not (12) |
|---|---:|---:|---:|---:|---:|---:|
| natural | 31.0 | 40.8 | 3.1 | 51.7 | 59.4 | 13.5 |
| natural, held 1 | 43.5 | 56.5 | 6.2 | 59.5 | 68.8 | 13.5 |
| natural, held 2 | 43.5 | 56.0 | 7.8 | 59.9 | 69.6 | 11.5 |
| w0.2 | 35.5 | 45.1 | 7.8 | 56.2 | 64.0 | 17.7 |
| w1 | 52.4 | 66.3 | 12.5 | 65.5 | 74.4 | 20.8 |
| w1, seed 2 | 48.4 | 62.0 | 9.4 | 64.1 | 72.5 | 21.9 |
| w3 | 58.9 | 70.1 | 26.6 | 67.4 | 75.4 | 27.1 |
| w5 | 63.3 | 77.7 | 21.9 | 73.8 | 83.1 | 27.1 |

- On real speech the base model knows most meanings (60 of 72; synthesized 96 of 150), so the gain of the hard data is mainly there: w1 - natural +25.5 (8.7 to 42.4) on the 23.
- The "does not know" columns hold 8 and 12 items: no conclusion from them.

**No further sifting (Haoling, 2026-12-23 ~19:05 EST: "我们前面定的规则、Pass 的规则，就按照那个规则走就好了").** The sets are what the rule above gives: synthesized 121; real speech 215 (near 78 / middle 84 / far 53;
`speech_scan_sonnet_20261223/test_items/real_speech_items.tsv`): 218 passed (strict 60, scan 118, second search 40), three leave by "one item per recording, at most two per word". An extra reading by two more Sonnet readers, added by the sessions and not asked for, would have left 55 and 100; it is NOT used. Its files stay as a record
(`speech_scan_sonnet_20261223/test_items/gate/`, `T/set2_strict/last_reading/`); on the scored items that remain there the averages hardly move (natural 32.4, w1 51.5 on 17 real items; 25.0 and 65.9 on 55 synthesized ones).

## What the loss weight changes

- **0.2 -> 1:** on set 2 +5.2 (0.0 to 10.1) over all, +10.5 (4.7 to 16.7) where the base model knows the meaning, nothing where it does not. On the 114 real-speech items +7.0 (3.1 to 11.0), on the strict 31 +16.9 (8.1 to 26.6).
- **1 -> 3, 1 -> 5:** nothing clear on set 2 (+2.3, -3.7 to 8.1; -0.6, -6.8 to 5.2). On the 114 real-speech items, Sonnet / Qwen: w3 - w1 = +2.7 (-1.1 to 6.8) / +3.7 (0.4 to 7.2), w5 - w1 = +5.2 (0.7 to 9.6) / +6.4 (2.1 to 10.6).
- **114 real-speech items a guess gets wrong** (8 draws; chosen before the rule above: 72 of them are known to have a cue that begins after 2.88 s and a gap of 2 or more), Sonnet / Qwen: natural 58.9 / 58.8, held 1 64.1 / 61.8, held 2 66.4 / 65.2, w0.2 64.1 / 63.5, w1 71.2 / 68.3,
  seed 2 71.3 / 68.3, w3 73.9 / 72.0, w5 76.3 / 74.7.
- **388 items, word lists:** natural 63.7, w0.2 66.8, w1 71.6, w1 seed 2 75.3, w3 72.4, w5 75.3. On the 71 that cannot be guessed: 36.6 / 47.9 / 63.4 / 69.0 / 63.4 / 66.2 (single draws, noisy). w1 seed 2 - natural +11.6 (7.0 to 16.2).
- **What each column is for (agreed with Haoling, 2026-12-23): no item leaves the set because the base model does not know its meaning.** The "knows" column shows whether a system waits for the cue. The "does not
  know" column shows whether the training taught a rare meaning. On its 52 synthesized items: natural 4.8, held 1 8.2, w1 38.5 %; w1 - natural +33.7 (23.1 to 44.7), w1 - held 1 +30.3 (20.7 to 40.9). Waiting alone does not
  give these. Dropping them would also tie the set to one base model and shrink real speech further (8 of 31).
- **What the hard rows give beyond waiting:** on the 52 items the base model does not know, with the whole sentence heard, weight 1 is right on 44.2 % and natural speech on 17.8 % (+26.4, 15.4 to 38.0). So the hard data does teach
  some rare meanings. This split was made with the base model's own errors, so the size is uncertain. No clear relation with the number of training rows of the same meaning.

## The errors that are left at weight 1

150 synthesized items x 4 draws and 114 real-speech items x 8 draws, share of all outputs (`T/w1_errors/`):

| | right | written before the cue, wrong | written with the cue heard, wrong | empty or left out |
|---|---:|---:|---:|---:|
| synthesized, natural | 25.3 | 58.7 | 10.7 | 5.3 |
| synthesized, w1 | 67.3 | 11.5 | **18.3** | 2.8 |
| synthesized, w5 | 65.7 | 2.2 | 24.3 | 7.8 |
| real speech, natural | 58.9 | 30.2 | 9.5 | 1.4 |
| real speech, w1 | 71.2 | 16.1 | 11.2 | 1.3 |
| real speech, w5 | 76.3 | 6.9 | 13.4 | 3.3 |

About 55 % of w1's late errors on synthesized items keep the common meaning, 35 % are another wrong word.

**Whole-sentence test (Haoling: "跑这个测试").** All the speech in the first turn, then the model writes: does it still get the word wrong when it has heard everything?

| streaming -> whole sentence | natural | w1 | w1, seed 2 | base model, speech / writing |
|---|---:|---:|---:|---:|
| set 2, 121 items (Sonnet) | 18.0 -> 49.4 | 62.2 -> 67.1 | 64.7 -> 68.0 | 41.7 / 45.9 |
| the 150 items (Sonnet) | 25.3 -> 55.7 | 67.3 -> 71.5 | 70.0 -> 72.3 | 49.3 / 52.0 |
| 114 real-speech items (word lists) | 51.2 -> 73.7 | 59.6 -> 74.5 | 61.1 -> 73.8 | 65.4 / 58.8 |

- **Synthesized items: weight 1 is close to its own ceiling** (+4.2 points on the 150, -1.5 to 9.8). Natural speech gains 30 points: its loss there is mostly timing.
- **The 110 late errors (18.3 %)**, right share of the same items: drawn again 31 %, whole sentence 32 %, weight 3 31 %, weight 5 28 %. So no repair is seen from more waiting or a larger weight; a moderate gain is not excluded (+0.7, -8 to +10 by item).
  55 of them are on items neither weight 1 nor the base model knows, 18 on items only the base model knows, 37 on items weight 1 does know (unstable).
- **Early errors (11.5 %):** 26 % right when drawn again, 57 % with the whole sentence. That is timing.
- **Real speech is different:** with the whole sentence natural speech and weight 1 are equal (+0.8, -3.0 to 4.5), both gain, and late errors go from 24 to 41 %. There the room is still in the timing.
- The control that is still open: one judge (Qwen) on both sides of the "drawn again" comparison (job 11630153).

## Why natural speech scores so much higher on real speech (59 % against 25 %)

Haoling asked why a set "a guess gets wrong" still gives natural speech over 50 %. (`T/speech_vs_written/`, `T/why_speech_high/`)

1. **Early cues.** 46 of the 114 real-speech items have the cue before 3.84 s; natural speech has 74.2 % there and 48.5 % on the other 68. Every synthesized item has a later cue. This is about 10 of the 33.5 points.
2. **"Below 50 %" never meant zero.** The blind translators are right on 28 % of the 90 real items that obey the older cue rule and on 15 % of the synthesized ones. This led to condition 2 of the rule.
3. **Natural's 56.1 % on those 90** = 25 points written after the whole cue + 13 points written while the cue word was probably partly heard + 18 points real guesses, not clearly better than the blind translators (+3.7, -9 to +17).
4. The synthesized items also use rarer words (the right Chinese word is rare on 48 against 18 %).
5. Not leakage: the 90 real items share no recording and no 8 words in a row with natural's training rows.

**What the sifting does to natural speech on real recordings** (Sonnet, 8 draws):

| scored real-speech items | natural | w1 | w1 - natural |
|---|---:|---:|---|
| the first set, 114 | 58.9 | 71.2 | +12.3 (6.4 to 18.3) |
| cue ends after 2.88 s and gap 2 or more, 90 | 56.1 | 69.0 | +12.9 (6.4 to 19.9) |
| cue begins after 2.88 s, 72 | 51.7 | 65.5 | +13.7 (6.2 to 21.5) |
| and both blind translations are wrong: strict, 31 | **31.0** | **52.4** | +21.4 (8.1 to 34.3) |

On the strict 31 natural speech writes 83 % of its outputs before the cue has been heard; 22.2 of its 31.0 points are such early writes that come out right, 8.9 are right after the cue.
On the strict synthesized set it is 7.0 and 11.0 of 18.0.

## Three scorers

| | agrees with the two Sonnet readers | note |
|---|---:|---|
| Qwen3.8-27B with thinking | 93.3 % (synthesized, 5,676 outputs), 94.0 % (real speech, 6,921) | same picture on every comparison; proposed as the main scorer, Sonnet as the check |
| word lists | of 5,676 different outputs 1,115 (19.6 %) are right for Sonnet and wrong for the lists; w1 on the 147 items 42.7 with the lists, 66.7 with Sonnet | same order, but far too low; understate hard-data models more |
| two Sonnet readers with each other | 98 to 99 % | |

As *chooser* of the hard items open models are weaker: Qwen without thinking passes nothing in the strict check, so that step stays with Sonnet; w1 - natural on "cannot be guessed" is +26.8 with Sonnet's line, +19.2 with
Gemma's, +11.9 / +16.6 with Qwen's (388 items, single draws).

## Data and trainings (state 2026-12-23, evening)

- **Speech scan, still running, no final number of test items or training rows yet** (`speech_scan_sonnet_20261223/`; Sonnet, not our detection, finds the words): 30,016 GigaSpeech sentences -> 9,502 candidates with gap 2 or more -> 3,222 hard words -> 684 guessed wrong, 634 of them with a cue after 3 s -> 286 pass the strict check -> **141 with a wrong
  blind translation**. Audio, MFA, the 2.88 s rule, must-guess and the B2 check are still to come. Words that a guess gets right become training rows.
  59 of the 141 share a recording with a natural training row; whether those rows are swapped is not decided (Haoling).
- All readers and blind translators named on this page are AI (Sonnet or Qwen), not people.
- **Both Chinese training sets have 10,000 rows** (`tenk_20261223/`): natural v6f5sNat10Cp (5,000 long + 5,000 short; consensus, word-align, Hibiki, EAST, Simul-MuST-C on the same rows; Simul-MuST-C keeps 9,463) and hard v6f5sW10Cp (7,639 hard + 2,361 natural).
- **Submitted, waiting for GPUs:** the five natural trainings, then the second seeds of three. **Hard-set trainings wait for Haoling's word** ("难题先别开").
- **Test items have priority:** 415 natural rows were swapped and 236 hard rows left the training sets because they shared something with a test item.
- One leak in the frozen 388: POD0000012949_23_s0 is almost a sentence of NatCp; both models have it right, w1 - natural stays +8.0 without it.

## Decided by Haoling on 2026-12-23

| decision | words or place |
|---|---|
| The cue must begin after 2.88 s in every test item | quote above |
| Sift set 1 again so that a guess is really wrong | "重筛测试集 1" |
| The same strict rule for the synthesized set | "Yes, use 122" (the full rule gives 121, see `T/set2_strict/RULE.md`) |
| Tables show all items + base model knows / does not know | "Split the tables" |
| Test items have priority over training rows | `T/DATA_PLAN.md` |
| Sonnet picks all hard cases of the scan; guessed wrong -> test, the rest -> training | `T/DATA_PLAN.md`, last section |
| Five natural trainings now, hard-set trainings not yet, wait for BABEL (no Modal) | "难题先别开", "继续等 BABEL" |

## Open

- Why do the 155 new real-speech items gain so much less than the 60 older ones? The models trained on the new sets (v6f5sNat10Cp, v6f5sW10Cp) share nothing with the 215 and decide the final number.
- Weight 1 against natural speech at the same speed on real speech: answered, +5.3 (1.7 to 9.0) on the 215, mostly from far and older items.
- The late errors on rare meanings: a larger weight does not repair them. Idea, not agreed: more training rows per rare meaning.
- w0.2 has one seed only.

## Corrected today (do not quote the old numbers)

- "Whole sentence does not help weight 1" (67.3 -> 66.8): 13.8 / 16.8 % of its outputs had stopped in the middle of a sentence. After writing them on: 71.5.
- `T/outputs/{natcp,w9cpw1}_whole.jsonl` (job 11615622) are no ceiling: 603 and 397 of 1,368 outputs are empty.
- "Natural speech waits more often on real speech": this was only the early cues.
- w1 - held 1 on real speech: +7.0 on the 114 items includes 39 that break the present cue or gap rule and 3 without word times; on the other 72 it is +5.9 (-1.2 to 13.0), on the 90 of the older rule +3.5 (-2.8 to 9.7).
- "Set 1 = 203" and "192 items": superseded by the strict 60.
- "Every item obeys the rule" for the 192 of set 1: 47 did not (36 cue by 2.88 s, 40 gap 1).

## Related
- [[2026-12-training-signal]] (the day before), [[2026-11-test-sets-and-eval-rules]], [[2026-12-progress-since-1215-meeting]], [[idea-log]], [[timing-pipeline]], [[ambiguity-data-synthesis]], [[llm-as-a-judge]]
