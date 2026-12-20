---
title: Long training rows (zh, 2026-12) — H-long, Usil-long, Usil-xl
type: experiment
tags: [ablation, training-data, long-rows, multi-sentence, timing, v6]
sources:
  - ../../ablation_composition_20261206/multisent_20261208/README.md
  - ../../ablation_composition_20261206/multisent_20261208/report_Hlong_set/Hlong_set_report.md
  - ../../ablation_composition_20261206/multisent_20261208/inspect_20261209/FINDINGS.md
  - ../../ablation_composition_20261206/multisent_20261208/why_filtered_20261210/README.md
  - ../../ablation_composition_20261206/multisent_20261208/why_filtered_20261210/REPORT.txt
  - ../../ablation_composition_20261206/multisent_20261208/joint_20261210/README.md
  - ../../ablation_composition_20261206/multisent_20261208/joint_20261210/why_filtered/README.md
  - ../../ablation_composition_20261206/multisent_20261208/joint_20261210/why_filtered/why_filtered_joint_print.txt
  - ../../ablation_composition_20261206/report_Hlong/Hlong_report.md
  - ../../ablation_composition_20261206/report_Usillong/Usillong_report.md
  - ../../ablation_composition_20261206/checks_20261209/FINDINGS.md
  - ../../ablation_composition_20261206/long_rows_plan_20261212/PLAN.md
  - ../../ablation_composition_20261206/long_rows_xl_20261213/README.md
  - ../../ablation_composition_20261206/report_Usilxl/Usilxl_report.md
  - ../../ablation_composition_20261206/report_Usilxl/why_xl/README.md
  - ../../cache_ablation_20261214/REPORT_cache.md
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-20
---

# Long training rows (zh, 2026-12) — H-long, Usil-long, Usil-xl

Our training rows are short (one GigaSpeech clip around one planned ambiguous word, about 15 s); talks last minutes. At the
2026-12-08 SimulS2ST meeting Siqi suggested rows with several sentences, so the model learns where a sentence ends while speech
goes on. Three arms swap some real-speech rows for longer **grown rows**. Base arms (H, U, Usil) and the silence rule:
[[2026-12-data-composition-ablation]]. Paths are under `CMU_research_SMT/ablation_composition_20261206/`.

> **Outcome (added 2026-12-20):** none of the three long-row arms helped: H-long was a little worse than H; Usil-long and
> Usil-xl show small, not Holm-clear Gemma gains on the sentence sets (on Simul-tst their talk gains, +1.46 / +0.84, are beyond the decode noise but come with later writing) and are slower than Usil (section "Usil-xl result (2026-12-14)" below). A
> cache-length test (inference only) found no reason to build still longer rows (section "Inference cache-length ablation" below).
> All arms here were timed with `--hold-across-sentences`, i.e. sentence-end completion OFF; completion was switched on
> only for the NoX family from 2026-12-17 ([[2026-12-single-sentence-pivot]]). Main system: Usil, tentatively (Haoling
> 2026-12-14). NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use
> the NoXCp timing recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and
> the gap-2 main set (`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's
> 12,389 rows.
> **Test rules (note 2026-12-20):** Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items,
> control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20
> the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard
> items removed by id; item files unchanged). The tables on this page are older: they use all 222 items and cross-sentence items included.

## Terms

- **Grown row**: a reviewed speech row of arm H, extended by whole sentences of the same recording (gap ≤ 1 s between
  sentences, ≥ 3 sentences of 3+ words, the ambiguous word not repeated, no text shared with a test item, no overlapping audio
  between kept rows). It keeps its origin row's planned word, cue and reviewed sense; the cue gap is measured again with
  MFA (Montreal Forced Aligner, [[mfa]]) on the new cut. **Origin row** = the short row it grew from.
- **Re-cut-only row**: an origin row that already had ≥ 3 sentences and ≥ 15 s; only its audio cut and timing are new.
- **Timing rule "reference"**: the consensus timing ([[consensus-timing]]) writes a character once the sampled futures agree on
  it. A token they never agree on is written only at the end, with everything after it. The rule removes the row when that
  block lasts ≥ 2 chunks past where word-align would already write it. **"late"**: a word is settled too late.
- **"Still waits" check**: a grown row with a sentence before the clip is removed if its planned word no longer waits for the
  cue. Other filters as for arm C: filter D (drops rows with ≤ 4 source chunks or ≥ 80 % of the target in the last chunk;
  `CMU_research_SMT/hard_set_v6_design_20261117/V5_CHAIN_MAP.md`), no consensus-ST silence of 6+ chunks, and D8 (drops
  rows without one target step per chunk).
- **Cache cut**: on a talk the agent keeps up to 60 chunks (57.6 s) of history, then cuts to the last 30 (28.8 s)
  (`--max-cache-chunks 60 --keep-cache-chunks 30`). So after the first minute every step sees 29–58 s of history that often
  starts mid-sentence. Sentence test sets are shorter than 60 chunks and never cut.

## How the idea changed (2026-12-08 / 09, `multisent_20261208/README.md`)

- First plan: 4,000 random GigaSpeech rows with 3+ sentences from Siqi's manifest, as 1/3 of a 12,000-row mix (wave `wms1`).
  These rows carry only incidental ambiguity, and 1/3 of them would cut the hard rows from 12,000 to 8,000.
- 2026-12-08 ~23:50 Haoling chose instead to grow existing ambiguity rows by the sentence after or before. Count
  (`extend_count.py`): 3,928 of H's 6,000 speech rows can grow (near 1,218 / middle 1,275 / far 1,435), median 22.2 s (the build later kept 3,925 of them, see the table below; `multisent_20261208/README.md` lines 81 and 124).
- 2026-12-09 ~00:10 "Yes, switch": `wms1` stopped. ~00:50 the mix: H-long = H with each speech row that has a passing grown row
  swapped for it. She hoped for about 2/3 of the speech rows long.

## H-long (2026-12-09)

**Build.** The clip keeps its Claude-reviewed Chinese. Only the added English sentences are translated, each side alone
(Qwen3.8-27B-FP8 with thinking, 3 samples), and pasted around it. The added text gets no review. Then v6 timing (wave `wmg1`),
word-align, arm C's filters and the "still waits" check (`multisent_20261208/report_Hlong_set/Hlong_set_report.md`):

| step | removed | left |
|---|---|---|
| H's speech rows that can grow | | 3,925 of 6,000 |
| cut, MFA, gap re-measured, timed | 447 (word not aligned 341, gap out of range 99, no MFA time 7) | 3,478 |
| timing rules ("reference" alone 1,017, "late" 166, both 8) | 1,191 | 2,287 |
| filter D / reserved test ids / silence of 6+ chunks | 4 / 0 / 234 | 2,049 |
| "still waits" (rows with a sentence before only) | 528 | **1,521** |

- 1,521 swapped = 25.4 % of H's speech rows, 12.7 % of all 12,000 rows; 234 are re-cut-only, so only 1,287 are really longer
  (mean 22.3 s, 4.31 sentences). Of 1,254 rows with a sentence before, only 145 pass (11.6 %); without, 61.9 %. Last-chunk
  share: swapped rows .105, the rows they replace .165; H-long overall .261 (H .269).

**Results vs H** (`report_Hlong/Hlong_report.md`; one training; Gemma = Gemma 4 GEMBA-ESA judge, 0–100; latency =
speech-only YAAL on sentence sets, LongYAAL CU on talks; hard test v2 is archived since 2026-12-10):

| set | Gemma H → H-long (SD) | Δ (p) | XCOMET-XL Δ (p) | latency H → H-long (ms) |
|---|---|---|---|---|
| clean 222 | 73.52 → 73.21 (21.02) | −0.31 (.809) | +.0045 (.578) | 1974 → 1910 |
| control | 87.43 → 85.72 (13.77) | −1.71 (.248) | −.0090 (.317) | 1795 → 1691 |
| hard v2 | 73.03 → 71.67 (18.39) | −1.37 (.001) | −.0101 (.001) | 2340 → 2219 |
| GigaSpeech v3 mn | 73.96 → 72.89 (16.37) | −1.07 (.179) | −.0074 (.208) | 2326 → 2128 |
| GigaSpeech v3 far | 74.43 → 73.97 (15.99) | −0.46 (.730) | +.0002 (.984) | 2461 → 2307 |
| ACL | 76.63 → 75.95 (20.82) | −0.68 | .7834 → .7790 | 1738 → 1568 |
| Simul-tst | 79.01 → 79.41 (22.15) | +0.40 | .8526 → .8502 | 1424 → 1378 |
| RealSI | 70.63 → 69.17 (19.87) | −1.46 | .6869 → .6772 | 1573 → 1516 |

- Truncation is not fixed: 46 over the five sentence sets (H 50, Hsil 11); hard v2 37 (H 40, Hsil 10).
- H-long is faster (−46 to −198 ms) and a little worse; hard v2 sense .518 → .471. It is below Hsil on every sentence set.
  One latency point each, so how much of the loss the latency explains is unknown. Talk gaps are 0.4–2.2× the decode
  noise of a difference (`checks_20261209/FINDINGS.md`).

**Why it did not help** (`multisent_20261208/inspect_20261209/FINDINGS.md`, `checks_20261209/FINDINGS.md`):
- The long rows look sane: sentence ends written 0.91 chunks after the source end (short rows 1.05); the sense word written
  before the cue in 64.2 % vs 61.4 % of the short rows, so not earlier.
- But less text is held to the end of the row (last-chunk share .174 → .103), so the model writes earlier everywhere. On hard
  v2 it writes the sense word before the cue end more often (52.9 % vs 47.3 %) and is wrong more often among those (42.8 % vs
  38.6 %): 48 more wrong senses (wrong early, synthesized items: 177 vs 146, p .004; all items p .00075, Holm holds).
- The long rows (≤ ~31 chunks, always from a sentence start) are still shorter than the history a talk gives after the cache cut.
- A literature check (same file) found InfiniSST trains on ≤ 30-chunk rows, tests on longer windows with no loss (its Table 3),
  and no paper with a row-length ablation. Claude recommended stopping the long-row line on 2026-12-09 evening.

**Where the removed rows stalled** (`multisent_20261208/why_filtered_20261210/`). Re-timing the same text removes 4.4 %;
adding sentences removes 31–34 % for "reference". Of 1,013 grown rows removed, 605 stall in the added machine-translated
Chinese (46 right at the seam) and 408 in the clip's reviewed Chinese. The 528 "still waits" removals mostly reflect a strict
rule: in 413 the detection did not list the planned word in the origin row either; about 60 are due to the added sentence.
H's speech rows already hold 2+ sentences (2: 3,964, 3: 1,674, 4+: 362; 96.6 % have 。！？ inside the Chinese).

## Usil-long (2026-12-10 / 11)

Haoling 2026-12-10 (`multisent_20261208/joint_20261210/README.md`): translate the grown source as one text, review it with
Claude, let Claude fix minor errors. Her decisions:
1. compare **Usil-long vs Usil**; 2. Claude fixes minor errors only for rows that would fail every review try;
3. "still waits" removes only rows whose planned word waited in the origin row and no longer waits;
4. silence: keep Usil's own draw, so unswapped rows equal Usil's lines byte for byte; 5. hard sets: clean 222 + GigaSpeech v3.

**Build.** 3,205 grown rows (1,254 with a sentence before) + 273 re-cut-only rows (reviewed reference kept). Whole-source
translation (Qwen3.8-27B-FP8, thinking, 3 samples); "must guess" (word-align must write the planned word before the cue):
3,057 rows have such a translation. Claude review (Opus 5.5; pass = no major error, score ≥ 85, planned sense, span in the
text): 2,965 pass in tries 1–3. Fix step (Opus 5.5, medium effort) on rows with only minor errors: 15 more pass a fourth try,
so 2,980 (`CMU_research_SMT/RUN_BOARD.md`, 2026-12-10 16:02). Wave `wmg2` = 3,253 rows. After the filters **1,712 rows swapped** (28.5 % of the
6,000 speech rows, 9.5 % of the 18,000 rows, 19.3 % of the speech chunks): mean 22.1 s, 4.35 sentences, 23.6 chunks against
15.1 for the rows they replace. Filter losses (first failure over all 3,253 wave rows): "reference" 937, silence of 6+ chunks 304, "late" 172, decision 3 107.

**Results vs Usil** (`report_Usillong/Usillong_report.md`; one training each):

| set | Gemma Usil → Usil-long (SD) | Δ (p) | XCOMET-XL Usil → Usil-long | Δ (p) | latency (ms) |
|---|---|---|---|---|---|
| clean 222 | 77.37 (19.51) → 77.84 (19.96) | +0.47 (.672) | .8055 → .8162 | +.0107 (.110) | 1977 → 2075 |
| control | 87.91 (12.32) → 87.67 (12.60) | −0.24 (.821) | .8734 → .8687 | −.0047 (.476) | 1764 → 1829 |
| GigaSpeech v3 mn | 76.07 (15.09) → 77.55 (14.91) | +1.48 (.045) | .6777 → .6921 | +.0144 (.008) | 2296 → 2332 |
| GigaSpeech v3 far | 76.44 (14.50) → 79.03 (13.50) | +2.59 (.020) | .6608 → .6668 | +.0061 (.477) | 2326 → 2690 |
| ACL | 78.25 (19.71) → 77.17 (20.92) | −1.08 | .7929 → .7869 | | 1860 → 1978 |
| Simul-tst | 79.77 (22.58) → 81.23 (21.60) | +1.46 | .8593 → .8604 | | 1518 → 1596 |
| RealSI | 71.09 (19.48) → 72.17 (18.67) | +1.08 | .7002 → .7111 | | 1723 → 1803 |

- **Tests.** Paired sign-flip, 20,000 draws. Holm over the 4 sentence sets: neither Gemma gain stays below .05; XCOMET-XL on mn
  does (Holm .032). Talks get no paired test: ACL and RealSI are within decode noise; Simul-tst +1.46 is about 8× its decode
  noise (SD of a difference 0.18, `checks_20261209`). Training noise is unknown.
- **Latency.** Usil-long is slower everywhere: +36 to +364 ms speech-only YAAL, +78 to +118 ms LongYAAL. So no claim at
  matched latency. Clean 222 sense .608 → .644; truncations 3 over the four sets (Usil 0).
- **Where the extra latency is** (`report_Usillong/latency_breakdown/`). The grown rows' training targets are not later
  (character-level AL 1,858 vs 1,924 ms for their origin rows). On mn the gain sits in items within 1 s of Usil's latency;
  the 43 items > 1 s slower lose Gemma. Far has a real slow tail: 28 items > 1 s slower carry 45 % of far's Gemma gain
  (+6.89 each). The sense word is not written later in training either (far +0.14 chunk, p .82; `report_Usillong/sense_wait/`).
- **Reading.** H-long pointed down, Usil-long does not. This fits H-long's loss coming from its stitched, unreviewed
  references, not from long rows as such. It is not a clean test: the base arm differs (H vs Usil) and latency moved the
  other way.

## Why "reference" removes a third of grown rows (`multisent_20261208/joint_20261210/why_filtered/`)

- 938 of 2,980 grown rows (31.5 %) are removed with the flag "reference", 10 of them also flagged "late"
  (`why_filtered_joint_print.txt`). The report's 937 (`report_Usillong/Usillong_report.md`) counts something else: rows of
  all 3,253 whose only timing-rule flag is "reference", 928 grown + 9 re-cut-only (`inputs/filter.tsv`, `inputs/rules.tsv`). Fresh short speech rows lose 19–27 % per
  id block to the same rule, synthesized rows 12–14 %. Re-cut-only rows lose 3.3 %, but their reference had passed once.
- Length adds a little: 27.0 % at 16–20 chunks, 31.3 % at 21–25, 33.1 % at 26–30, 39.7 % at 31+ (68 rows).
- 848 of the 938 are "structural": the futures model gives the reference token a probability below 0.001 at every chunk
  (Chinese word orders it does not pick, e.g. a modifier before the noun, 被 … 吸引, an extra comma, a filler).
- The stall sits mostly in the clip: of 711 aligned removed rows, clip 436, sentence before 147, sentence after 128. The
  joint translation is not worse than a fresh short reference.
- Most of the loss is one never-agreed token blocking all later sentences: the median stall blocks 10 chunks, but has 0
  pointless chunks inside its own English sentence. A sentence-end release in the timing (write a sentence's pending Chinese
  once its English sentence ends) would keep a net ~200–390 more of the 2,327 aligned grown rows (upper-bound estimate). It
  changes the timing method, so it is Haoling's call; not taken.
  *(Superseded, note 2026-12-20: sentence-end completion was switched on after the 2026-12-15 meeting. Data plan v2 of 12-15 turned it on for re-timing; arm NoXCp, 12-17, re-timed the 12,705 NoX rows with it ("every v6 arm so far was timed with `--hold-across-sentences`, which turns sentence-end completion off"; RUN_BOARD line 6775). See [[2026-12-single-sentence-pivot]].)*

## Long-row plan (2026-12-12) and Haoling's change (2026-12-13)

`long_rows_plan_20261212/PLAN.md`. On 2026-12-11 22:33 Haoling wanted every baseline on Usil first; on 2026-12-12 she asked
for a plan only ("先规划一下就可以"). The plan (review GO after one NO-GO round):
- **Step 0**: noise between trainings: Usil and Usil-long, 2 more seeds each (only `--seed` and `--data_seed` changed).
- **Step 1**: no-GPU checks: talk quality by history length (0–29 vs 30–58 s in the first minute) and by history start (talk
  start vs after a cache cut); how many 30–58 s rows can grow; MFA and timing past the 30 s gate; tokens vs `--max_length 2048`.
- **Step 2**: 30–58 s rows ("Usil-xl"), built like Usil-long, starting from Usil-long's rows, compared with Usil-long; timing
  rule "reference" kept as is (the plan's recommended option (a); Claude kept it in the Usil-xl build, Haoling has not picked an option).
- **Step 3**: rows that start mid-sentence, only if step 1 showed a start effect.
- Readout fixed before data: talks are the main readout, 2–3 decodes per talk set, a talk difference counts only beyond 2.5×
  the combined training + decode noise, and ≤ 200 ms counts as the same latency for a verdict.

**2026-12-13, Haoling:** "不要不同 gpu 的测试，没必要 ... 我们多挖或者造一些长行，就行了，然后重新试一试 train", then
"好，数出来之后直接开始造". So step 0 (seed runs), the step 1 talk analysis and step 3 are dropped. Left: the count, the
build, one training and the usual evals. With one training per arm, a difference counts only when well beyond decode noise.

## Usil-xl: plan, build and state on 2026-12-13 (history)

> **Outcome (added 2026-12-20):** this section is the state of 2026-12-13. Usil-xl was built, trained and reported on
> 2026-12-14; its result is in the next section ("Usil-xl result (2026-12-14)"). Nothing below is still running.

`long_rows_xl_20261213/README.md`. The count (`long_rows_plan_20261212/grow_count_long.py`, all reviewed speech rows of waves
w3 / w4 / w5 / wft1 / wft2, 20,799 clips rebuilt):

| target / max | rows | from H | median | ≥ 30 s | ≥ 45 s |
|---|---|---|---|---|---|
| 20 s / 29.5 s (Usil-long's setting) | 11,836 | 3,928 | 22.3 s | 0 | 0 |
| **30 s / 58 s (chosen)** | 11,993 | 3,891 | 31.0 s | 7,549 | 178 |
| 45 s / 58 s | 11,539 | 3,730 | 35.6 s | 7,088 | 4,190 |

Decisions (Claude, 2026-12-13; Haoling can change them):
1. Grow to ≥ 30 s, never past 58 s (the longest talk history before the cache cut). 45 s gives fewer 30 s+ rows
   (7,088 vs 7,549) and doubles the timing cost of the longest rows.
2. Grow every reviewed speech row, not only H's: far and middle all, near up to 4,000 (H's first). (The 12-12 plan's step 2
   grew only Usil-long's rows and compared with Usil-long alone.)
3. Arm = Usil's 18,000 rows. Each of H's 6,000 speech rows is swapped for its own grown row if that passes review, timing and
   every filter; otherwise for a passing grown row of another wave row in the same bucket, under the lemma and (lemma, cue)
   caps. The 12,000 synthesized rows, the bucket counts and Usil's silence draw stay.
4. Same build as Usil-long (joint translation, must guess, Claude review + fix, v6 timing + word-align, filters), one training,
   evals on clean 222, control, GigaSpeech v3 mn + far, ACL, Simul-tst, RealSI; Gemma first; compared with Usil and Usil-long.

**State on 2026-12-13** (`CMU_research_SMT/RUN_BOARD.md`, 03:00): the grow step is done — **10,292 grown rows** (far 3,372 / middle 2,920 /
near 4,000; from H 1,423 / 1,267 / 1,201), median 31.1 s, 6,522 reach 30 s, 5,027 with a sentence before, 3,635 lemmas
(part `v6mg3`). At 03:46 the MFA gate step had finished: **8,552 rows pass** (far 2,726 / middle 2,651 / near 3,175 on
the grown cut), median 31.0 s, 5,372 over 30 s, 3,282 from H; 1,316 lost a word part in MFA. `jt_prepare.py items` gave
8,327 grown rows to translate (225 rows are only re-cut and keep their reviewed reference); the translation (192 shards) started.
Review, timing, filters, training and evals are not done. No results yet.

**State 2026-12-13 14:01** (RUN_BOARD): review done, 7,310 of 8,327 grown rows pass, so wave `wmg3` has 7,535 rows (7,310 grown + 225 re-cut only; far 2,500 / middle 2,376 / near 2,659). Detection done (236 / 236 shards); consensus timing running (about 756 rows timed, ETA about 2026-12-14 midday). Filter, tokens, training and evals are chained after it. The 10,292 above is the grown-row count before MFA and review; the final training set is Usil's 18,000 rows with H's 6,000 speech rows swapped for grown rows that pass review, timing and the filters, so its size was not known yet on 12-13 (final: 18,000 rows with 2,468 swaps, see the result section).

## Usil-xl result (2026-12-14)

Sources: `report_Usilxl/Usilxl_report.md` (report, 2026-12-14), `report_Usilxl/why_xl/README.md` (cause check, same day);
RUN_BOARD lines 6528 (report done) and 6548-6551 (training, filter, tokens). One training per arm, 960 ms, final audio.

**Build.** Wave `wmg3` = 7,535 timed rows; 2,509 pass every filter (from H 1,166, others 1,343). Arm Usil-xl = Usil's 18,000
rows with **2,468** of H's 6,000 speech rows swapped (41.1 %): 1,166 for their own grown row, 1,302 for a passing grown row
of another reviewed row in the same bucket (caps kept); the other 15,532 lines are byte for byte Usil's, silence draw is
Usil's. Grown rows aim at 30 s, at most 58.4 s. Token check: max 1,690 tokens, median 938, none over `--max_length 2048`.
Training 948 iterations (Usil 822, Usil-long 868).

**Gemma 4 (0-100), Usil / Usil-long / Usil-xl** (speech-only YAAL in ms on sentence sets, LongYAAL CU on talks):

| set | Gemma Usil / Usil-long / Usil-xl | xl - Usil (p) | YAAL Usil / long / xl |
|---|---|---|---|
| clean 222 | 77.37 / 77.84 / 77.39 | +0.02 (.990) | 1977 / 2075 / 2088 |
| control | 87.91 / 87.67 / 88.45 | +0.54 (.656) | 1764 / 1829 / 1904 |
| GigaSpeech v3 mn | 76.07 / 77.55 / 77.35 | +1.28 (.076) | 2296 / 2332 / 2316 |
| GigaSpeech v3 far | 76.44 / 79.03 / 77.04 | +0.60 (.564) | 2326 / 2690 / 2677 |
| ACL | 78.25 / 77.17 / 78.93 | no paired test | 1860 / 1978 / 1882 |
| Simul-tst | 79.77 / 81.23 / 80.61 | no paired test | 1518 / 1596 / 1642 |
| RealSI | 71.09 / 72.17 / 71.99 | no paired test | 1723 / 1803 / 1868 |

- **No Gemma pair is below p .05** (xl - Usil, xl - Usil-long). XCOMET-XL: clean 222 +.0177 (p .010, Holm over 4 sets .040),
  control +.0141 (p .019, Holm .057); xl - Usil-long control +.0189 (p .007, Holm .028).
- **Slower than Usil:** speech-only YAAL +110 (clean 222), +140 (control), +20 (mn), +351 (far) ms; LongYAAL +22 (ACL), +124
  (Simul-tst), +145 (RealSI) ms. Close to Usil-long (xl - long: +12, +75, -16, -13 ms on the sentence sets).
- **Talks:** ACL +0.68 and RealSI +0.90 are within decode noise; Simul-tst +0.84 is about 4.7 noise units
  ([[2026-12-seed-and-decode-noise]]), at +124 ms. Training noise is unknown.
- **Truncation** stays near zero (4 over the four sentence sets, one each; Usil 0, Usil-long 3).
- **Verdict:** Usil-xl gave nothing Usil-long did not already give, by the lead metric (Gemma); Usil is the fastest.
  The main-system choice after this report: Usil, tentatively (Haoling 2026-12-14; RUN_BOARD line 6520).

**Why the long rows did not help** (`why_xl/README.md`):
- Training targets are not later: Usil-xl's own grown rows have a character-level AL of 1,829 ms, -101 ms against the short
  rows they grew from (Usil-long: 1,858 vs 1,924 ms).
- Even Usil-xl barely trains in the long-history regime: 7,425 of 233,788 speech chunks (3.2 %) are heard with at least 30
  chunks of history; Usil 16 (0.0 %), Usil-long 46 (0.0 %). The timing rule "reference" removes longer rows more: pass rate 45 %
  at < 20 s, 31 % at 30-35 s, 11 % at 50 s+; rows of 45 s or more are 1.2 % of the pool.
- GigaSpeech v3 items are 14-16 s at the median, so the sentence sets cannot use a long history.
- On talks the small gain over Usil has no position pattern (the gain at the start of a talk is as large as later), so it is
  not a long-context gain; Usil-xl vs Usil-long pooled talks -0.28 Gemma (p .50).

## Inference cache-length ablation (2026-12-14 / 15)

Source: `cache_ablation_20261214/REPORT_cache.md` (report 2026-12-15, in Chinese); Haoling's plan of 2026-12-14. No training:
the same Usil checkpoint (960 ms, final audio) decoded again on the three talk sets with the agent's cache cut changed
(`--max-cache-chunks` / `--keep-cache-chunks`): 60/30 (original; history after a cut 29.8-57.6 s), 30/15 (15.4-28.8 s), 16/8
(8.6-15.4 s), plus Usil-xl at 16/8.
- **Quality:** on Simul-tst and RealSI, cutting the history from 30-58 s to 8-15 s leaves Gemma unchanged (within noise). Only ACL
  drops at 16/8 (about 2.3-3.5 Gemma; Usil 78.25 -> 74.82, Usil-xl 78.93 -> 75.38), "near the edge", not certain.
- **Latency:** shorter history writes later: LongYAAL +83-101 ms at 30/15 and +98-193 ms at 16/8, beyond noise on Simul-tst and RealSI.
- **Usil-xl does not depend more on long history** than Usil: both drop the same at 16/8 (interaction +0.20, p .63).
- **Decision in the report:** keep 60/30 for the main setting; no new GPU run; do not build 30-60 s+ rows for now. A rerun of
  60/30 is a fresh draw on ACL (40 of 468 sentences identical) and Simul-tst (280 of 2,853) but byte-identical on RealSI
  (10 of 10 talks), so that one is not a second draw.

## Open (updated 2026-12-20)

- Noise between two trainings is still unmeasured, so Usil-long's and Usil-xl's Gemma gains cannot be told from it.
- The sentence-end release in the timing was not taken for these arms; sentence-end completion came later with the NoX family
  (see the note under "Why "reference" removes a third of grown rows").
- Usil-xl rows still start at a sentence start; talk history after a cache cut often does not (step 3 dropped, 2026-12-13).
- Token budget: checked for Usil-xl (max 1,690 tokens, none over 2048).

## Sources
- [[2026-12-data-composition-ablation]] — the arms H, U, Usil and the silence rule
- [[2026-12-v6-results-notes]] — v6 Usil-long on the results page
- [[consensus-timing]], [[mfa]], [[gigaspeech]], [[streaming-inference]] (talk agent)
- [[2026-12-single-sentence-pivot]] — 2026-12-15 onward (natural long rows wms1, the single-sentence setting)
- [[2026-12-seed-and-decode-noise]] — noise units used for the talk gaps
