---
title: Test sets and eval rules (zh, Nov-Dec 2026)
type: experiment
tags: [eval, test-sets, hard-ambiguity, latency, yaal, gigaspeech, rules]
sources:
  - ../../archive/testset_audit_20261115/AUDIT.md
  - ../../archive/HANDOFF_2026-10-28_retrain_eval.md
  - ../../hard_test_v2_20261122/README.md
  - ../../gigaspeech_hard_v3_20261201/README.md
  - ../../gigaspeech_hard_v3_eval_20261202/README.md
  - ../../gigaspeech_hard_v3_eval_20261202/RESULTS_mn.md
  - ../../gigaspeech_hard_v3_eval_20261202/RESULTS_far.md
  - ../../archive/natural_ambig_20261124/REPORT.md
  - ../../archive/mustc_diagnosis_20261201/REPORT.md
  - ../../archive/mustc_eval_20261126/launch_when_trained.sh
  - ../../v6s_arms_20261127/yaal_unpadded.py
  - ../../v6s_arms_20261127/RESULTS_5s_20261128.md
  - ../../archive/stall_diag_20261127/ASSESSMENT_far_speech_20261127.md
  - ../../archive/speech_synth_split_20261127/TRUNCATION_HARD222.md
  - ../../archive/score_exclude_20261130/
  - ../../archive/cpu_score_check_20261130/check_cpu_scores.py
  - ../../archive/cpu_score_check_20261130/logs/check_cpu_scores_11336704.out
  - ../../ablation_composition_20261206/multisent_20261208/joint_20261210/README.md
  - ../../ablation_composition_20261206/multisent_20261208/joint_20261210/launch_Usillong_evals.sh
  - ../../results_page_20261210/build_view_drop_hardv2.py
  - ../../trunc_sentence_check_20261215/test_topup_20261216/gsv3_by_class_README.txt
  - ../../single_item_audit_20261220/README.md
  - ../../single_item_audit_20261220/hard_subset_print.txt
  - ../../gap2_main_20261220/README.md
  - ../../gs_test150_20261221/clean222_screen/compare_1220_print.txt
  - ../../gs_test150_20261221/README.md
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-26
---

# Test sets and eval rules (zh, Nov-Dec 2026)

This page lists the Chinese test sets used from November to December 2026, and the rules for scoring them. It covers which
sets are frozen, which were dropped and why, the final-audio rule, speech-only YAAL (Yet Another Average Lagging, the
sentence-level latency), and what is left out of a score. All evals use 960 ms chunks. Gemma = the Gemma 4 31B judge with
the WMT26 GEMBA-ESA prompt (0-100, read first; see [[llm-as-a-judge]]).

> **Update (note 2026-12-20):** headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 ->
> 218 items, control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From
> 2026-12-20 the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak /
> not-hard items removed by id; item files unchanged). The table below is the state of 2026-12-13 and gives the size of each
> full test file; the headline subsets are in "Headline items (2026-12-16 to 12-20)" further down.
>
> **FROZEN (Haoling 2026-12-21): the clean-222 headline is the hard 176, final.** "我觉得就用 176 吧…这个就固定了".
> No re-labelling, re-auditing or swapping of these 176 ids unless Haoling explicitly asks; no open item remains on
> them. Check behind it: "Hard 176 frozen" below.

> **Update (2026-12-23): the rule for a hard test item is written down on [[2026-12-test-rule-and-weight-findings]]**: the cue word must BEGIN after 2.88 s (the
> first write), it is at least 2 chunks after the ambiguous word, two blind translators who see only the words before the cue get it wrong, and the
> whole sentence settles it. Under it the new real-speech set 1 has 60 items (it grows by the speech scan, frozen 2026-12-26) and the synthesized set 2 has
> 121 of 150. The hard 176 and the 388 below stay frozen as they are; 38 of the 388 have a cue that begins before 2.88 s.

> **Update (2026-12-26): the present rules.** Sets: real speech 157, synthesized 119, may-guess 296 and the talks ACL 5, TED 27, RealSI 10 ([[2026-12-fixed-test-sets]]). Since
> 2026-12-25 17:25 PST every system may write from the first chunk on (before: not in the first 2.88 s), and every model is scored at chunks of 0.96 / 1.92 / 2.88 /
> 3.84 s. A mean can hide a silent model, so the outputs are checked for silence and loops before a score is used (`multi_latency_20261225/eval/health.py`).
> Tables: [[2026-12-36-models-four-latencies]].

## The sets (state on 2026-12-13)

| set | speech | items | status |
|---|---|---|---|
| hard set, clean 222 | synthesized (TTS) | 222 (107 near / 115 far) | frozen 2026-11-15; every system |
| control set | synthesized (TTS) | 100 | every system |
| GigaSpeech hard v3, mn | real ([[gigaspeech]]) | 402 (middle 203 / near 199) | frozen 2026-12-02; every new system |
| GigaSpeech hard v3, far | real | 166 | released 2026-12-04; every new system |
| [[acl-6060]], [[simul-tst-common]], RealSI ([[2026-09-realsi-eval]]) | real talks | talks | every system |
| hard test v2 | 1,104 TTS + 598 GigaSpeech | 1,702 | built 2026-11-22; not run since 2026-12-10; off the page 2026-12-12 |
| MuST-C natural ambiguity (`mustc`) | real TED clips | 643 | added 2026-11-26; not used since 2026-12-01 (no rights) |

**Which sets a new system runs (Haoling 2026-12-10, "222 + v3"):** clean 222 + GigaSpeech hard v3 (mn + far) as the hard sets,
plus control and the three talk sets. Hard test v2 is no longer run; its old scores stay archived. Sources: RUN_BOARD
2026-12-10 20:55; `joint_20261210/README.md` decision 5; `launch_Usillong_evals.sh` = Usil's launcher without the hard v2 line.
Reasons given with the decision (not in a run file, not re-checked here): v3 overlaps v2's real half and gives the same
conclusions; v2 is the largest eval; on synthesized speech, Gemma gaps under about 2.5 points are not readable on the 222.
*(Note 2026-12-20: "222 + v3" is the set of files a system runs; what is reported from them is the headline subset in
"Headline items (2026-12-16 to 12-20)".)*

## Clean 222 hard set
- Built 2026-10-13 (RUN_BOARD, v3c entry) from the earlier 288-item hard set. Items whose cue came more than 6 s after the
  word were removed. Three review agents read every reference: 205 ok, 17 fixed (15 reference edits, 2 span-only), 0 deleted.
- Inference runs on the full 288-item audio; scoring keeps the 222 and uses the fixed references
  (`faa_eval_clean_20261013/score_clean.py`). **Never more than the 222 is reported**; 288-item numbers are never shown
  (`archive/HANDOFF_2026-10-28_retrain_eval.md`; see [[2026-10-31-dev-set-audit]]). *(Note 2026-12-20: since 12-18 the headline
  is the 218 single + same-sentence items of the 222, and since 12-20 the 176-item hard subset; see "Headline items" below.)*
- Audit 2026-11-15 (`archive/testset_audit_20261115/AUDIT.md`), asked for before v5 was scored:
  - overlap with the v5 training set: 0 (94 test lemmas; lemma, stem, word form, sentence and (lemma, cue) pair all 0);
  - mechanical check: 0 problems on 222 items;
  - hand review (5 agents): hard 191 ok / 19 minor / 12 problem; control 85 ok / 13 minor / 2 problem;
  - correct-list gaps: 11-13 correct outputs per system score "none". Counting them as correct moves sense accuracy
    (ST .631 -> .689, word-align .446 -> .500, Hibiki .649 -> .698); the ranking does not change.
- **Decision (Haoling 2026-11-15): frozen. No list or item changes.** v5 and later are scored with the same lists as v4.
- Limit: 94 lemmas only, too small to see 5-point sense differences (`hard_test_v2_20261122/README.md`, decisions D27 / D28).

## Headline items (2026-12-16 to 12-20)
Added 2026-12-20. This section holds the current scoring rule; the sections above describe the files as built.

**Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items, control 100,
GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20 the clean-222
headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard items removed by
id; item files unchanged).**

- **Item classes.** An item is *single* (the source is one sentence), *same-sentence* (several sentences, the word and its
  cue in one sentence) or *cross-sentence* (the cue is in a later sentence). Class rule: `row_class()` of
  `trunc_sentence_check_20261215/assembly_census.py` (a sentence ends at . ? ! outside abbreviations and initials).
- **GigaSpeech v3 split (Haoling 2026-12-16; `trunc_sentence_check_20261215/test_topup_20261216/gsv3_by_class_README.txt`,
  BABEL `test/gsv3_by_class_20261216/`).** Cross-sentence items are not deleted: they form an ablation set in their own
  folder. The v3 files and audio are not changed; every system still runs all 568 items and scoring reads the id lists
  (`ids.tsv`).

  | v3 class | near | middle | far | total |
  |---|---|---|---|---|
  | same-sentence (headline) | 181 | 136 | 85 | 402 (mn 317 + far 85) |
  | cross-sentence (ablation) | 18 | 67 | 81 | 166 |

  Only 3 of the 402 same-sentence items are single-sentence clips; the others are clips of 2+ sentences, because the v3
  miner cut each clip one sentence after the cue's sentence.
- **Clean 222 and control.** Clean 222 = 215 single + 3 same-sentence + 4 cross, so the headline is 218 items. Control 100
  is all single, so it is unchanged.
- **176 hard subset (Haoling 2026-12-20, "drop the weak and not-hard items";
  `single_item_audit_20261220/README.md`, `hard_subset_print.txt`).** Four Claude Sonnet readers (high effort), rules written
  first, read 218 single items (215 of clean 222 + 3 of GigaSpeech v3): 176 hard, 26 weak, 16 not hard; no wrong label or
  reference found. The 3 same-sentence clean-222 items were read under the same rules (2 hard, 1 not hard). Of the 218
  headline items of clean 222, 176 stay (174 single + 2 same-sentence) and 42 are removed (26 weak + 15 single not hard + 1
  same-sentence not hard = 26 weak + 16 not hard; `removed_easy.tsv`); the 4 cross items stay a separate ablation. The
  test files are not changed (the subset is an id list), and GigaSpeech v3 is not cut (its 399 same-sentence items were not
  audited). The readers saw the answer, so the 42 can be off in either direction (README, "Limits").
  Gemma (0-100) on the clean 222, headline 218 -> hard 176: NatCp (natural arm) 70.60 -> 67.61, NoXCp 75.77 -> 72.59,
  NoX-Pad 77.44 -> 75.76, Usil 77.41 -> 75.45, NoX-Pad Hibiki 79.34 -> 77.56 (`hard_subset_print.txt`). Gaps shift, e.g.
  NoX-Pad minus NatCp +6.84 -> +8.14; NoX-Pad minus its word-align +12.19 -> +13.31.
- **Hard 176 frozen (Haoling 2026-12-21: "就用 176 吧…这个就固定了").** Last check before the freeze: the whole clean 222
  through the Sonnet screen used for every training and test-top-up row (`trunc_sentence_check_20261215/test_topup_20261216/
  screen_prompt.txt`, one reader per item and wrong sense, $1.31; `gs_test150_20261221/clean222_screen/`). Screen hard = OPEN
  at the word or leaning to the wrong meaning; leaning to the right meaning = weak. Of the 218 headline items the screen calls
  181 hard, the 12-20 audit 176, both 167; the two agree on 195 of 218 (89 %). Of the hard 176, 167 are screen-hard and 9
  lean to the right meaning (`compare_1220_print.txt` lines 2 and 6). Research-Codex noted that 25 items with 2+ wrong senses
  can change screen label with the sense paired (the script keeps the first passing pair). Decision: the headline stays the
  12-20 hard 176 (`single_item_audit_20261220/hard_subset_ids.txt`), unchanged; the screen numbers are a check only.
- **Near-bucket rule decided 2026-12-20 (gap-2 main set, `gap2_main_20261220/README.md`, Rules 3).** At inference the first
  write comes after 3 chunks (2.88 s), so a cue heard before that never has to wait. Test near = gap 2 with the cue's MFA end
  after 2.88 s; gap-1 items are reported apart, not deleted from the files; middle and far are unchanged. Every clean-222 /
  hard-176 cue ends at 3.46 s or later, so the cue rule drops none of them. On GigaSpeech v3 the rule is applied to the
  existing outputs by id (`v3_near_rule.py`, review GO 2026-12-20, no re-run): of the 181 same-sentence near items, 113 are
  gap 1 and 68 gap 2, and the new near set (gap 2, cue after 2.88 s) has 49 items. Extra near items from the test top-up scan
  are still being built (README, "New near items").

## GigaSpeech hard test, 150 per group (list frozen 2026-12-21)
- Asked by Haoling 2026-12-21: about 150 real-speech items each for near (gap 2, cue after 2.88 s), middle (gap 3-4) and far
  (gap 5-7), every item hard; single or same-sentence only; training words allowed only with another cue; no training
  sentence or recording. Built in `gs_test150_20261221/` (README, `pick_150.py`, `final_pick.tsv`).
- Hard label = the same Sonnet screen as every training row: OPEN at the word or leaning to the wrong meaning; leaning to the
  right meaning (weak) is out. Sources: v3 cut B items + the screen passes of part_a, part_a near2, part_b, part_b2, part_b near2.
- **Frozen (Haoling 2026-12-21, "我的 test set 现在请你固定"):** main 150 / 150 / 150 (450 items, 450 recordings, mean 23.5-24.9
  words) plus ordered spares. Step 4 on BABEL (translation, reference, MFA, audio cut, 960 ms gap check) is still to run; an item
  it cannot build is replaced by the next spare of its group, nothing else changes.
- **Opus blind reading (Haoling 2026-12-21: "为什么不能用 Claude 开个 Opus 直接去读一下呀"):** the 581 rows no reader had read
  (main 280, spares 301) got the top-up's two blind readers (v3's rule 1: both must say ok) with Opus, $8.96: 515 pass. 32 main
  rows failed (far 16, near 11, middle 5; meaning not forced 19, same Chinese 14, decided at the word 10 reader answers) and were
  replaced by the next spare of their group. Main is still 150 / 150 / 150 (`gs_test150_20261221/final_after_reading.tsv`,
  `apply_reading_print.txt`); readers: Opus 268, Sonnet 182 (v3's and the top-up's). Far now has 12 v3 items that share a
  recording (not a segment) with training; far has 13 spares left. Paper wording: the readers see the words after the marked
  word, so this is not a strict prefix-only blind reading.
- **Now 388 items (Haoling 2026-12-21, "换成 388 题"): near 127 / middle 150 / far 111** (`gs150_replacements_20261221/`, README).
  Step 4 and the measured gaps had left 433 main items. 107 of them failed the strict check that v3 used as a hard rule (94: "not
  ambiguous before the cue"; the loose screen only asks for a chance of about 1 in 5) and left; 43 unused built rows that pass it and
  20 v3 spares came in (one of them for a sentence that was in the list twice). Every item now passes the strict check. Fixed before any score was seen; the 433-item eval was stopped.
- **First full results on the 388 items (2026-12-22), 10 systems:** [[2026-12-training-signal]]. From 2026-12-22 the "sense rate" is called **term accuracy**.

## Hard test v2 (built 2026-11-22, dropped 2026-12-10 / 12-12)
Source: `hard_test_v2_20261122/README.md`.
- Purpose: a larger second set next to the frozen 222. Lemmas may be in training ("seen words, unseen sentences").
- Pool: 6,366 timed v6 rows that failed the v4 timing filter (sentence and reference had passed must-guess and the Claude
  review; only the consensus-ST timing was poor), not in the v6 training release, sharing no sentence with v4 / v5.
- Three Claude Opus 5.5 rounds (sense word lists, gate, list repair) -> 1,785 pass -> **1,702 items: far 261 / middle 779 /
  near 662; 1,344 lemmas, at most 2 per lemma; synthesized 1,104 / GigaSpeech 598.** `reserved_ids.txt` (1,855 ids in the README; 1,857 after two speech rows were added, RUN_BOARD
  2026-11-22 ~22:50) lists rows
  a later v6 training release must exclude.
- Audio: clip + 2 s (`hard_v2_3k_pad2s_20261122_audio`), then + 5 s from 2026-11-27 (`hard_test_v2_pad5s_20261127`).
- Known limit: every annotation round is one model's judgement; a second audit found about 12 % bad items in its sample,
  and the final 1,702 were not audited again.
- Removed from the results page 2026-12-12 (`results_page_20261210/build_view_drop_hardv2.py`, version 1797096836-2f53).
  The page now shows 7 sets. Old scores stay in the reports and in `results.html` ([[2026-12-v6-results-notes]]).

## GigaSpeech hard test v3 (2026-12-01 to 12-04)
Source: `gigaspeech_hard_v3_20261201/README.md` (rules written 2026-12-01 before any reading).
- Distance by chunk: gap = chunk of the settling word - chunk of the ambiguous word; near 1-2, middle 3-4, far 5-6.
  The settling word is the median of three answers (two blind readers + an Opus pass); two of the three must fall in the
  same group. MFA times and the corpus word times must give the same group.
- Ambiguity: both blind readers say the senses need different Chinese and the word is still open; Opus passes v2's gate.
- mn frozen 2026-12-02 (`items_mn.jsonl`, 402). Final release `release_ETT2PM_20261204/`: far 166 / middle 203 / near 199
  = 568. Far stayed at 166, not 200, under the stop rule (Haoling 2026-12-04 14:00). Far cue: 3.97-6.22 s after the word.
- Eval (`gigaspeech_hard_v3_eval_20261202/`): 5 s audio; speech-only YAAL, corrected on 2026-12-04 (mn had missed it on 12-02).
- Limits (`RESULTS_mn.md`, `RESULTS_far.md`):
  - mn audit of 40 items: 31 OK / 9 doubtful / 0 wrong; no item removed. The far items have no audit on their page.
  - 118 of 402 mn items and 51 of 166 far items come from a recording that also gave rows to the v6 training set C. This
    may favour C-trained models.
  - 104 of 199 near items have both words inside the first model turn (2.88 s); they test little of the waiting decision.
- **Split by class (2026-12-16, after this section was written):** the 568 files are unchanged; scoring reads id lists
  (see "Headline items" above). Same-sentence 402 = near 181 / middle 136 / far 85; cross-sentence 166 = near 18 / middle 67 /
  far 81. So the headline far set is 85 items, not 166 (`gsv3_by_class_README.txt`).

## MuST-C: not used
- `mustc` (643 TED clips from MuST-C en-zh train) was added 2026-11-26 as an extra final-audio test
  (`archive/mustc_eval_20261126/launch_when_trained.sh`). Diagnosis: `archive/mustc_diagnosis_20261201/REPORT.md`.
- **2026-12-01: no rights to MuST-C (Siqi), so no new inference, scoring or reported numbers** (RUN_BOARD 2026-12-01 14:59).
  Nothing was deleted. Old launchers still list `mustc`; new launchers leave it out.
- Simul-tst COMMON uses the MuST-C tst-COMMON audio; Haoling kept the `tst` eval (RUN_BOARD 2026-12-06 00:10).
- Natural ambiguity is rare in talks: 62 candidates, 15 strong in 3,667 lines of the three talk sets
  (`archive/natural_ambig_20261124/REPORT.md`). So the hard sets stay built or mined.

## Final audio only
- Rule (Haoling 2026-11-17, RUN_BOARD line 12): every eval of every system uses the final audio. TED sets get the intro music
  cut and 2 s of silence at the end; ACL, RealSI, hard and control get + 2 s. The original audio is no longer used or reported.
- 2026-11-27 18:50: sentence sets moved to **5 s** of end silence (`make_pad5s.py`; folders `faa_zh_pad5s_20261127`,
  `faa_eval_ctrlpad5s_20261127`, `hard_test_v2_pad5s_20261127`). **Talks stay on 2 s.** 2 s and 5 s numbers are never mixed.
- Same audio for every system; a set is never changed for one method.
- Why 5 s (Haoling's idea 4 in `archive/stall_diag_20261127/ASSESSMENT_far_speech_20261127.md`): some systems were still writing
  when the 2 s audio ended. Talks are long-form, so the pad only changes their last sentence. Effect on truncated outputs
  (< 0.7 x the reference), hard-222, 2 s -> 5 s: v6f5 consensus-ST 10 -> 7, Hibiki 8 -> 5 (`RESULTS_5s_20261128.md` section 1).

## Speech-only YAAL
- The eval folders compute sentence YAAL over the padded source, so 5 s of silence stretches the ideal delays and YAAL drops
  below zero for fast systems. Haoling 2026-11-28: drop the pad from YAAL, keep it in the audio.
- `v6s_arms_20261127/yaal_unpadded.py` (identical copy in `ablation_composition_20261206/`): OmniSTEval's YAALScorer with
  the same inputs as `collect.py`, but source length = wav length - 5,000 ms. It checks that the last 5 s are exact zeros.
- Characters written after the speech ends are not in YAAL. So report next to it: the share of such characters, the end
  offset (last character - speech end), and the "no YAAL" count (empty output, or first character only after the speech).
- Check: its padded YAAL reproduces the eval folders exactly (e.g. v4 consensus-ST hard-222 -190.1 ms).
- Talks keep LongYAAL (computation-unaware) on the 2 s audio.

## What is left out of a score
- **Node exclusion, not item exclusion (`archive/score_exclude_20261130/`).** On babel-m5-32 torch reported "CUDA unknown error", and
  OmniSTEval / MetricX then scored on the CPU without an error. The node was added to `#SBATCH --exclude` in 11 zh scoring
  scripts plus 2 optional ones, installed 2026-11-30 06:43-06:44 (RUN_BOARD 2026-11-30 06:44). Only the exclude line changed.
- CPU check (`archive/cpu_score_check_20261130/check_cpu_scores.py`, job 11336704): limits average diff <= 0.0001, CPU - GPU mean
  <= 0.0001, largest segment <= 0.001. All 5 folders PASS (largest segment diff 0.0000013), so the stored XCOMET scores of
  jobs 11318430, 11335174 and 11304222 stay. Gap: no original per-segment scores exist, so cancelling errors are not ruled out.
- Item-level rules ([[2026-12-v6-results-notes]]): an empty output gets Gemma 0 or is judged as empty text; repetition loops
  are left out of Gemma on talks; "no YAAL" items are left out of speech-only YAAL; truncated = shorter than 0.7 x reference.

## Related
[[2026-11-hard-set-v5]] · [[2026-11-hard-set-v6-pipeline]] · [[2026-12-v6-results-notes]] · [[2026-10-retrain-results-notes]] ·
[[2026-10-v3c-retrain-results]] · [[2026-10-31-dev-set-audit]] · [[gigaspeech]] · [[mfa]] · [[llm-as-a-judge]] ·
[[simul-tst-common]] · [[acl-6060]] · [[2026-09-realsi-eval]] · [[babel-cluster]] · [[2026-12-single-sentence-pivot]] ·
[[2026-12-progress-since-1215-meeting]]
