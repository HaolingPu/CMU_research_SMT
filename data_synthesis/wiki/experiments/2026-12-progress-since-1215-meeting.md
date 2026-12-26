---
title: Progress since the 2026-12-15 meeting (zh)
type: experiment
tags: [progress, hard-set, silence, pad, sentence-end-completion, sonnet-screen, v7-writer, natural-arm, classification]
sources:
  - ../../trunc_sentence_check_20261215/phase1_20261216/PHASE1_RESULTS.md
  - ../../nox_pad_20261217/report_noxpad/RESULTS.md
  - ../../completion_retime_20261217/DESIGN.md
  - ../../completion_retime_20261217/nocross_20261218/RESULTS.md
  - ../../natural_arm_20261217/PLAN.md
  - ../../data_audit_20261216/PLAN.md
  - ../../data_audit_20261216/relabel/README.md
  - ../../data_audit_20261216/pool_screen_20261218/README.md
  - ../../data_audit_20261216/cross_screen_20261219/README.md
  - ../../data_audit_20261216/mix_A_20261218/README.md
  - ../../data_audit_20261216/DISTRIBUTION_20261219.md
  - ../../data_audit_20261216/writer_patch/README.md
  - ../../data_audit_20261216/v7r_post/README.md
  - ../../data_audit_20261216/wilson_v7w/README.md
  - ../../data_audit_20261216/speech_scan_20261219/README.md
  - ../../trunc_sentence_check_20261215/test_topup_20261216/README.md
  - ../../trunc_sentence_check_20261215/long_rows_20261215/README.md
created: 2026-12-19
updated: 2026-12-22
---

# Progress since the 2026-12-15 meeting (zh)

One page for everything done between the meeting with Siqi on 2026-12-15 and 2026-12-19 afternoon, with the live statuses
refreshed on 2026-12-20. It is a summary.
The day-by-day record, job ids and hourly checks are in [[2026-12-single-sentence-pivot]]. Paths are relative to
`CMU_research_SMT/`. All of it is zh.

The meeting set four points: show the zh main message first; train and test on single sentences; try an end-of-source
token against unfinished endings (Siqi's preference); take cross-sentence cases out of the main claim. The ACL deadline is
2027-01-04.

## Goal from 2026-12-22 (P0)

After the 2026-12-22 meeting with Siqi the first goal (P0, Haoling) is to find out **whether the training signal is strong enough and whether the
model can learn ambiguous cases at all**. Everything run on 2026-12-22 for it, with numbers and status: [[2026-12-training-signal]]. In short:
trained on hard rows, the model is only 3.6-3.9 points above the natural-speech model in term accuracy on the 388-item test; on its own training
rows it gets 75.4 % (natural-speech model 58.6 %, 203 rows); three models with a weighted waiting loss are trained and wait for their scores.
The sections below describe the state up to 2026-12-20.

## Current state (2026-12-20)

- Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows.
- Gap-2 set (Haoling 2026-12-20): near = gap 2 only, in test and training; the cue must end after 2.88 s (the first write at inference) in test only (Haoling 12-20 ~14:20 PST let training keep early cues: a training row's first turn is one chunk); the arm v6f5sG2Cp trains consensus ST only, its word-align / Hibiki wait for a /data cleanup (15:45 EST). Census 15:51 EST: 12,536 rows by the rules (near 3,195 / middle 5,578 / far 3,763; NoXCp 10,651 + v7 middle / far 1,885 before the v7 filters), screen-hard 7,918 (63 %). Haoling (12-20 ~13:10 PST): hard rows only, ~8,000 is enough: at most 7,918 rows (near 1,808 / middle 3,715 / far 2,395; real speech 1,006 = 13 %, synthesized 6,912); the 834 v7 near gap-2 rows are not added. Open: whether to time and add the untimed pool's hard speech (`gap2_main_20261220/README.md`, `g2_mix.py`). Targets (Haoling 12-20 ~13:40 PST): all hard; synthesized 2/3, speech 1/3; far and middle first, near a bit less: about 9,200 rows once the pool's hard speech is timed (`gap2_main_20261220/README.md`; ~12,400 with part_b, near ~33 %). Haoling 12-20 ~14:05 PST: "开始timing 只要是hard case 就timing": wave wpool, the 1,942 hard pool rows training can use (near gap 2 1,182, 358 of them with an early cue / middle 459 / far 301; `pool_retime_20261220/`). Test items: 1-3 sentences, mean length near training's (24.3 words on whole rows; ~27 at 2 : 1); plan in `test_cut_plan_20261220/PLAN.md` (GigaSpeech v3: keep the ambiguous sentence and the next one when the two have <= 30 words, 25.6 words, recommended; or the ambiguous sentence only, 22.7). Haoling 12-20 ~14:10 PST: "然后你也去同时 cut 一下 test cases": cut B; scripts in `test_cut_plan_20261220/build/` (being drafted). Test near gap 2: 115 part_a rows passed the blind reading; the item build (translation, must guess, B2, audio) comes before the Opus passes, as in v3.
- Test rules: Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items, control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20 the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard items removed by id; item files unchanged).
- German and Japanese: German and Japanese jobs were held 2026-12-15 and cancelled 2026-12-18 12:16 PST; they restart only with new submissions after the zh direction is fixed, and only on Haoling's word.
- v7r: wave `wv7r` timed on 2026-12-20 (FINAL_REPORT 1,136 rows; after TTS + MFA near 613 / middle 388 / far 135).
- v7w: Sonnet screen + naturalness read finished 2026-12-20 ~01:50 PST, kept 6,570 (near 3,276 / middle 1,864 / far 1,430; `data_audit_20261216/v7w_post/README.md`); wave `wv7w` merged 2,692 rows (near 1,330 / middle 984 / far 378) and its timing is running (detection 85 of 85; timing 2 of 34 at 15:51 EST).
- Test top-up part_b detection at 2026-12-20 15:51 EST: 783 shards done on our side (counts include shards copied from the other account), 雨林's run B 419 of 882.
- Natural arm NatCp: word-align baseline trained and scored on 2026-12-20, NatCp ahead on every set; Hibiki baseline training still pending; it stays queued (Haoling 2026-12-20).
- Phase 1 draw 2 was scored on 2026-12-16 (22:40 EST); its gate was never run (phase 1 on hold since 12-16 19:05 PST). The noise unit for arms without a draw 2 is still open.

## 1. What we changed in the recipe

Each change was tested as its own training arm (consensus-ST, 960 ms chunks, one seed, the same final audio).

| change | arm | result | status |
|---|---|---|---|
| Take cross-sentence rows out of training (the cue is in a later sentence than the word) | NoX (`v6f5sNoX`, 12,705 rows) | Does not by itself stop unfinished endings: not finished 1 chunk after the speech 22.6 %, same as arm B with cross rows (22.5 %) | Kept: main data has no cross rows; cross rows are a separate ablation |
| Silence step: 2 all-zero chunks after the speech, last target moved into them | NoXsil | 9.4 % unfinished (-13.2 points against NoX) | Works, but loses to Usil on Gemma, sense and latency guardrails |
| Silence chunks with nothing moved | NoXsil0 | 29.0 %, worse than no silence | Dropped: the gain comes from the move, not the zeros |
| **Pad the last speech clip of every training row to 960 ms** (as at inference), no silence step | **NoX-Pad** (`v6f5sNoXpad`) | **2.5 % unfinished** (NoX 22.6 %, Usil 8.9 %); Gemma equal to Usil on the 720 single + same-sentence items (+0.08) | Best end behaviour so far; the open alternative to Usil as main system (no decision recorded; see "Current state") |
| Sentence-end completion in timing: every sentence's Chinese is finished at its own full stop (`--hold-across-sentences` off) | NoXCp (re-timed wave `wnoxc`) | First inner full stop on time on 296 of 380 items (NoX-Pad 247); 4.6 % unfinished; but Gemma -1.59 against NoX-Pad (bound -2.65, guardrail fails) | Not adopted as a main arm itself; its timing recipe is used in the natural arm and, since 2026-12-19 ~23:15 PST (Haoling), for the new v7 rows and the ~12,000-row main set (gap-2 set built on NoXCp's 12,389 rows, 2026-12-20; hard rows only, at most 7,918, Haoling 12-20 ~13:10 PST) |
| Baselines on the same rows: no silence, padded last clip | word-align and Hibiki on NoX-Pad's rows | see section 5 | Done |
| End-of-source token | none | not built | Open |

Background for the silence and completion rows:
- In every v6 target the timing flag `--hold-across-sentences` switched sentence-end completion off. So a non-final
  sentence was finished at its own full stop in only 29-48 % of multi-sentence rows (synthesized 29 %, real speech 48 %;
  46.5 % where the cue is in the same sentence; word-align 99.5 %; `trunc_sentence_check_20261215/ASSEMBLY_zh.md`).
- Haoling 12-17: no "Usil-Pad" arm; silence and pad are different things. The natural arm and both its baselines have
  no silence step ("不要加静音").
- From 12-18 every headline test number leaves out cross-sentence items. Cross items have their own test set (166
  GigaSpeech items).

## 2. New data made

| data | what it is | size | state (12-19 afternoon; later changes in [brackets], 12-20) |
|---|---|---|---|
| `wnoxc` | the 12,705 NoX rows re-timed with sentence-end completion | 12,705 timed | done; NoXCp trained on 12,389 (316 multi-sentence rows left out: Chinese sentence marks do not match the English sentences) |
| `wms1` | natural long GigaSpeech rows (3+ sentences, 15-29.5 s) from Siqi's table, re-timed with completion | 4,998 timed | 1,943 pass the filters, fewer than the 2,500 wanted; Haoling's call (release them, top up, or change a filter) |
| `wnat2` (arm `v6f5sNatCp`) | pure natural arm: random GigaSpeech rows, not chosen for ambiguity, to test consensus-ST against word-align and Hibiki on ordinary speech | 20,000 long + 15,000 short rows drawn; the first 14,000 + 12,000 that pass the MFA gates go on | 12-20: trained on 12,000 rows (6,000 long + 6,000 short; Haoling 12-19); first Gemma look in `natural_arm_20261217/report_natcp/quick_gemma_natcp_print.txt` (pivot page, 12-20 07:17 EST); [12-20: word-align baseline trained and scored, NatCp ahead on every set (hard222 70.60 vs 63.77, control 84.70 vs 80.78, gsv3mn 72.25 vs 68.66, gsv3far 73.82 vs 68.61; ACL 78.54 vs 73.62, Simul-tst 80.34 vs 75.87, RealSI 71.16 vs 65.47); Hibiki training pending] |
| `v7r` | new synthesized rows from the fixed v7 writer (run on 雨林's account) | 15,990 requests → 6,259 same-sentence items → 2,584 kept as hard (near 1,463 / middle 684 / far 437) | done; no audio yet [12-20: wave `wv7r` (1,677 of 2,584 rows passed must-guess, 1,382 passed B2) merged 1,136 rows after TTS + MFA (near 613 / middle 388 / far 135) and was timed (FINAL_REPORT 1,136 rows)] |
| `v7w` | second v7 writer run (雨林's account) | 30,151 requests, 40 shards | 34 of 40 shards finished; then the Sonnet screen [writer COMPLETE 12-19 18:57 PST; Sonnet screen + naturalness read done 12-20 ~01:50 PST: kept 6,570 = near 3,276 / middle 1,864 / far 1,430 (`data_audit_20261216/v7w_post/README.md`); wave `wv7w` merged 2,692 rows (near 1,330 / middle 984 / far 378), timing started (detection 79 of 85, timing 0 of 34 at 14:56 EST)] |
| GigaSpeech test top-up | new same-sentence test items, mostly middle and far (goal +20 near, +65 middle, +115 far), mined from a tenth of GigaSpeech recordings | part_a 5,000 sentences; part_b 44,212 | part_a: 222 of 266 selected rows pass both blind readers. part_b detection: our shards 155, 雨林's run B 25 of 882 [12-20 14:56 EST: 746 and 407 of 882; counts include copied shards] |
| GigaSpeech cross-sentence test set | the cross items of the v3 test set, scored apart | 166 | done; all systems scored on it |
| Speech scan for training | 50,000 single GigaSpeech sentences (no test, dev or training recording) for Qwen detection, to find more real-speech middle / far rows | 50,000 | input built, branch `speech-scan-detect` pushed; waits for 思琦 to run it |

Rows of part_a / part_b that pass the screen beyond the test quota go to training (Haoling 12-19), with a leak rule per
chosen test item's recording.

## 3. Changes to the data pipeline

### A new filter layer: the Sonnet screen ("is it really hard")

The biggest change. A Claude Sonnet 5.5 reader (`claude -p`, effort high, no tools) reads only the marked word's sentence and
answers fixed questions. A row counts as hard ("wait") only if all three hold:
1. When the word is heard, both meanings are still possible (`at_the_word` OPEN or LEANS).
2. The two meanings need different Chinese words (`different_chinese` YES).
3. A later word in the same sentence settles the meaning, and it lies in a later 960 ms chunk than the word.

The wait distance k = the settling word's chunk minus the word's chunk. Other calls are "no wait" (fails 1, 2 or 3) or
"abstain" (garbled, unclear, the other meaning). It filters and never rewrites. About $0.005 per row.

Checked on the 180 rows that Codex and Claude both read: the rows it keeps are 79-89 % hard over three draws (on the 136
rows the two readers agree on). It missed the stricter bar of keeping 90 % of the hard rows. Haoling (12-16): about 80 % hard is enough,
and the rest is a limitation stated in the paper.

Where it runs now:

| rows | what the screen does |
|---|---|
| the 12,705 NoX training rows (`relabel/`) | corrects their labels: real bucket, or not hard |
| the 9,317 unused speech rows (`pool_screen_20261218/`) | finds which are hard |
| new writer output (v7r, v7w) | keeps only hard rows, before translation and TTS |
| the 9,498 cross-sentence rows (`cross_screen_20261219/`) | the same questions on a passage from the word's sentence to the cue's sentence |
| test top-up candidates (part_a, part_b) | keeps middle and far candidates and some near ones, then two blind readers |

A second read, the naturalness read, marks a row BROKEN when its English cannot be read. 382 of the 7,374 old wait rows
(5,937 synthesized + 1,437 speech) are BROKEN; 278 of them are old synthesized rows.

### Detection on single sentences, no lexicon

For new real-speech items the old lexicon miner was used up (v3: one far item from round 3). New route:
1. cut GigaSpeech into single sentences (no test, dev or training recording);
2. Qwen3.8 detection (`code_v31`: ambiguous word, the chunk where it is heard, the chunk where it settles);
3. keep candidates with a gap of at least 1 chunk;
4. the Sonnet screen.

Because each detection row is one sentence, the word and its cue are always in one sentence. Cost: about 7 GPU-h per
1,000 sentences.

### The v7 writer for synthesized rows

The audit found that 80 % of the old synthesized NoX rows (6,984 of 8,730) start with one of six phrases copied from the
planner's forms. The rows also share one shape: the cue sits in the first three words of the ending, rows are short, and far
rows are padded across a sentence end. The v7 writer (`writer_patch/`, version v7c):
- planner forms with no literal phrases and no time / place opener form;
- the opener ban (rule 4) deleted; 15 prompt examples (10 of the 13 old ones with new first words, plus 2 new ones);
- a natural length after the cue;
- far rows keep their padding inside the word's sentence.

Repetition gates (`gates.py`) check every batch against the speech rows.

### Steps after TTS and selection

- After TTS and MFA, each row's bucket comes from the real chunk of its settling word.
- Selection: at most one row per (lemma, sense, cue); at most one of each .i / .r twin pair.
- Bucket sizes follow supply; there is no forced 4,000 per bucket.

## 4. How the data is classified

Every row now carries four labels.

| label | values | used for |
|---|---|---|
| sentence structure | single sentence / several sentences with the word and cue in one sentence / cross-sentence (cue in a later sentence) | main data and headline numbers: single + same only. Cross: ablation and its own test set |
| hardness (Sonnet screen) | hard (wait) / not hard: settles in the word's own chunk, decided at the word, one Chinese word / abstain / BROKEN | hard rows teach waiting; not-hard rows are their own group, never counted as middle or far |
| distance k (settling chunk minus word chunk) | near 1-2 / middle 3-4 / far 5+ | the bucket; from the real chunk after MFA |
| source | real speech (GigaSpeech) / old synthesized (v6) / new synthesized (v7r, v7w) | the mix; old and new are tagged in `mix_A_20261218/synth_v1/synth_rows.tsv` |

Inventory of usable hard rows, single + same-sentence only (`data_audit_20261216/DISTRIBUTION_20261219.md`):

| source | near | middle | far |
|---|---:|---:|---:|
| speech (13,272 screened rows) | 3,838 | 715 | 237 |
| synthesized, old v6 (8,698 rows) | 2,588 | 2,010 | 1,061 |
| synthesized, new v7r | 1,463 | 684 | 437 |
| coming: v7w (12-19 estimate at v7r's yield) | ~2,400 | ~1,350 | ~1,000 |
| v7w actual after its Sonnet screen + naturalness read (12-20, text stage, before TTS; 2,692 rows remain after TTS + MFA: 1,330 / 984 / 378) | 3,276 | 1,864 | 1,430 |
| coming: 633 cross-screen rows that settle in the word's own sentence, after a sentence cut (speech / synthesized) | 385 / 125 | 33 / 34 | 0 / 0 |

Not-hard speech rows by reason (near / middle / far): own chunk 279 / 144 / 101; decided at the word 1,533 / 751 / 531;
one Chinese word 2,603 / 1,023 / 957; abstain 311 / 154 / 95. Cross-sentence hard rows (ablation only): 4,030, of them
speech 936.

Decisions on the classes:
- About 80 % hard among kept rows is enough (12-16).
- Old not-hard synthesized rows are kept and tagged, not dropped (12-19).
- Real-speech far rows may stay fewer than near and middle (12-19, "Accept fewer far"). Far is not filled with rows that
  fail the screen, because their timing target writes at once and teaches no far wait. Far comes mostly from synthesized
  rows. If equal buckets are wanted, near and middle are drawn down.
- Mix A (12-18) picked the speech side of the next training set: 4,477 rows (near 2,000 hard; middle 715 hard + 893 not
  hard; far 237 hard + 632 not hard). "One Chinese word" rows are held in reserve.

## 5. Results so far

Gemma (0-100) on the 720 single + same-sentence test items, with the end measures
(`completion_retime_20261217/nocross_20261218/RESULTS.md`, `nox_pad_20261217/report_noxpad/RESULTS.md`):

| system | Gemma, 720 items | unfinished 1 chunk after speech | speech-only YAAL (ms) |
|---|---:|---:|---:|
| Usil (main system, tentatively) | 77.91 | 8.9 % | 2181 |
| NoX | 76.34 | 22.6 % | 2339 |
| NoX-Pad | 77.98 | 2.5 % | 2290 |
| NoXCp | 76.52 | 4.6 % | 2198 |
| NoX-Pad word-align | 69.69 | | 1597 |
| NoX-Pad Hibiki | 79.36 | | 3912 (60 items without a YAAL) |

- NoX-Pad equals Usil on Gemma (+0.08) and finishes far more often. It is 109 ms slower, and its sense accuracy is lower on
  GigaSpeech items (-0.033) but higher on hard222 (+0.032).
- consensus-ST beats word-align on every set, Holm-significant: Usil by +5.0 to +11.7 Gemma points, NoX-Pad by +6.2 to
  +12.2. Word-align is 260-860 ms faster.
- NoX-Pad ties Hibiki on every set once cross items are out. Usil does not: it is -3.72 behind Hibiki on GigaSpeech v3 mn
  (Holm .0002). Hibiki is 1.2-2.4 s slower.
- Phase 1 draw 2 was scored on 12-16 (22:40 EST), but its gate was never run (phase 1 on hold); the noise unit for arms without a draw 2 is still open (NoX-Pad and NoXCp use a proxy unit).
- 12-20 (after this page's cut-off): the natural arm NatCp is lower than the hard-row arms on hard222 (70.60 vs NoXCp 75.77, Usil 77.41) and beats its own word-align baseline on every set; the clean-222 headline became the 176-item hard subset ("Current state"). Details in [[2026-12-single-sentence-pivot]].

## 6. Open, for Haoling (status 2026-12-20)

- Paper main system: Usil (tentative) or NoX-Pad? (The new 12k set already uses the NoXCp timing recipe, decided 12-19.)
- The end-of-source token: not built.
- wms1: 1,943 rows pass, under the 2,500 wanted.
- v7w: [done 12-20: screen + naturalness read kept 6,570; wave wv7w merged 2,692 rows and in timing.]
- The 633 own-sentence rows: cut to their sentence (decided 12-19), not done yet.
- The part_b test pick, then the list of leftover rows for training (part_b detection 746 + 407 of 882 at 12-20 14:56 EST).
- The speech scan: Haoling sends the prompt to 思琦 (no 12-20 record that it was sent).

## Sources
- [[2026-12-single-sentence-pivot]] (day-by-day record), [[2026-12-data-composition-ablation]], [[2026-12-long-rows]],
  [[2026-12-baselines-on-v6]], [[2026-11-hard-set-v6-pipeline]], [[ambiguity-data-synthesis]], [[timing-pipeline]],
  [[consensus-timing]], [[2026-11-test-sets-and-eval-rules]], [[gigaspeech]]
