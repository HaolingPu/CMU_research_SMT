---
title: Data-composition ablation (zh, 2026-12) — S, H, T, U, silence arms, Usil
type: experiment
tags: [ablation, training-data, silence, real-speech, v6, gemma, latency]
sources:
  - ../../ablation_composition_20261206/README.md
  - ../../ablation_composition_20261206/PLAN.md
  - ../../ablation_composition_20261206/report_S/S_vs_B_C.md
  - ../../ablation_composition_20261206/diag_S_20261207/README.md
  - ../../ablation_composition_20261206/armH_20261208/README.md
  - ../../ablation_composition_20261206/silence_C_20261208/README.md
  - ../../ablation_composition_20261206/silence_H_20261208/README.md
  - ../../ablation_composition_20261206/silence_S0_20261208/README.md
  - ../../ablation_composition_20261206/union_SH_20261208/README.md
  - ../../ablation_composition_20261206/third_T_20261208/README.md
  - ../../ablation_composition_20261206/silence_U_20261209/README.md
  - ../../ablation_composition_20261206/report_HSsil/H_Ssil_vs_S.md
  - ../../ablation_composition_20261206/report_new4/new4_report.md
  - ../../ablation_composition_20261206/report_Usil/Usil_report.md
  - ../../ablation_composition_20261206/report_UsilB/UsilB_report.md
  - ../../ablation_composition_20261206/checks_20261209/FINDINGS.md
  - ../../ablation_composition_20261206/table_sil_20261210/table_sil.tsv
  - ../../ablation_composition_20261206/period_check_20261210/README.md
  - ../../ablation_composition_20261206/silence_example_20261209/examples.json
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-20
---

# Data-composition ablation (zh, 2026-12) — S, H, T, U, silence arms, Usil

In December 2026 we trained the same model on different mixes of training rows: what drives quality — synthesized (TTS)
rows, real GigaSpeech speech rows, the number of rows, or silence after the speech? The arm **Usil** (S's rows + H's speech
rows + silence) came out best and is the base of the later runs. Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has
been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe
(sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set
(`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows. Long-row arms
(H-long, Usil-long, Usil-xl): [[2026-12-long-rows]].
Paths are under `CMU_research_SMT/ablation_composition_20261206/` unless they start with `CMU_research_SMT/`.

> **Test rules (note 2026-12-20):** Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items,
> control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20
> the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard
> items removed by id; item files unchanged). The tables on this page are older: all 222 items, cross-sentence items included.
> **Timing caveat (note 2026-12-20):** every arm on this page was timed with `--hold-across-sentences`, i.e. sentence-end completion
> OFF (RUN_BOARD line 6775, 2026-12-17); see [[2026-12-single-sentence-pivot]].

## Terms

- **consensus-ST**: our method. The target is the fixed, reviewed reference; [[consensus-timing]] decides after which 960 ms
  source chunk each Chinese character is written. Every arm here is consensus-ST only.
- **Clue bucket** near / middle / far: 1–2 / 3–4 / 5–6 chunks between the planned ambiguous word and its cue (the later word
  that decides its sense). Every 12,000-row arm has 4,000 rows per bucket.
- **Gemma**: the Gemma 4 judge with the WMT26 GEMBA-ESA prompt, 0–100 per item, read first ([[2026-10-retrain-results-notes]]).
  **XCOMET**: XCOMET-XL, 0–1. A gap of about .005 XCOMET is no difference.
- **Speech-only YAAL**: YAAL (Yet Another Average Lagging) on the speech only, without the 5 s end pad
  (`yaal_unpadded.py`). **LongYAAL CU**: LongYAAL, computation-unaware, on the talks.
- **Truncated**: output shorter than 0.7 × the reference's characters.
- **Test sets** (final audio; sentence sets end in 5 s of silence, talks in 2 s): clean 222 (synthesized hard set), control
  100 (synthesized, not ambiguous), hard test v2 (1,702: 1,104 synthesized + 598 GigaSpeech; archived since 2026-12-10, new
  systems no longer run it), GigaSpeech hard v3 mn (near + middle clue, 402) and far (166), ACL 60/60, Simul-tst COMMON, RealSI.
  See [[2026-12-v6-results-notes]].

## Arms

| Arm | Rows | What changed |
|---|---|---|
| C | 12,000: 10,716 synthesized + 1,284 real speech | the v6 set chosen 2026-11-30 ([[2026-11-hard-set-v6-pipeline]]); reference point |
| B | 12,000 synthesized (only 2,503 far) | the earlier synthesized-only v6 arm |
| S | 12,000 synthesized | far = B's 2,503 + 1,497 new synthesized far rows (waves w6tfa / w6tfb) |
| H | 12,000: per bucket 2,000 GigaSpeech speech + 2,000 of S's rows | half real speech |
| T | 12,000: 4,000 of H's speech rows + 8,000 of S's | 1/3 speech; size-matched control for U |
| U | 18,000: all of S + H's 6,000 speech rows | 1/3 speech, 1.5× the rows (Siqi's idea) |
| Ssil | S + silence | fix option "C" for S's truncation |
| Ssil0 | S + 2 silent chunks, nothing moved | Siqi's control |
| Hsil | H + silence | |
| Usil | U + silence (5,400 rows moved) | **the best arm; the base of every later run** |

Eval names are `v6f5s<arm>_consensus_ST` (e.g. `v6f5sUsil_consensus_ST`). The **silence rule**
(`silence_C_20261208/add_silence.py`): every row gets 2 all-zero 960 ms chunks after the speech.
In a seeded 30 % of rows (seed 20261208) the last speech chunk's target moves into the first silent chunk. The second silent
chunk is always empty. Ssil0 uses the same chunks with 0 % moved (`silence_S0_20261208/add_silence_nomove.py`). U's and T's
union does not re-apply the per-lemma (16) and (lemma, cue) (3) caps (`union_SH_20261208/README.md`, `third_T_20261208/README.md`).

Recipe: one training script for all (LoRA 32, expert parallel 2, global batch 4, 1 epoch, `LOSS_SCALE=empty_turn_end_w0.2`;
`PLAN.md`), 960 ms chunks, **one seed per arm**. S was trained on Modal (2 × H100), as were C and the
baselines on C; every other arm of this ablation (H, T, U, the silence arms, Usil) on BABEL (2 GPUs). So every system has one latency point; no matched-latency curve exists, and each quality number below
is read next to its own latency.

## Timeline and Haoling's decisions

- 2026-12-02: train on different compositions — synthesized only, speech only, half / half (memory note `project_data_composition_ablation.md`).
- 2026-12-05: speech-only dropped (too few speech rows); S first, then half / half (`PLAN.md`). 12-06: tst-COMMON stays ("tst common也测").
- 2026-12-07: S truncates (below). Night: she approves the silence fix ("用 C 试") and arm H; 12-08 ~01:00: train on BABEL, not Modal.
- 2026-12-08 evening, after the SimulS2ST meeting: Hsil (hers), U (Siqi's question, she calls it "an ablation to do"), Ssil0
  (Siqi's control; she left it to Claude), T (hers: "这个 ablation 也可以试一下吧"). Same day: no more GigaSpeech mining.
- 2026-12-09 07:1x: Hsil is the best of 7 (`report_new4`). 12:01: she asks for Usil (`silence_U_20261209/README.md`). 19:0x:
  Usil = Hsil quality, faster. 23:2x: "run both" checks (`checks_20261209/`).
- 2026-12-10: baselines on Usil's 18,000 rows (word-align, Hibiki; then lag-0 Hibiki); new systems run only clean 222 +
  GigaSpeech v3 as hard sets; one table for Siqi (`table_sil_20261210/table_sil.html`); the missing final period is dropped.
- 2026-12-11 22:33: every baseline on Usil before new exploration; EAST and Simul-MuST-C on Usil finished 2026-12-12.

## Results

Sources: `report_S/S_vs_B_C.md` (C, S), `report_new4/new4_report.md` + `gemma_new4.tsv` (S, H, T, U, Ssil, Ssil0, Hsil),
`report_Usil/Usil_report.md` (Usil), `report_UsilB/UsilB_report.md` (Usil SDs). One 960 ms point per system.

**Gemma, mean (SD).** Hard v2 is archived.

| set | C | S | H | T | U | Ssil | Ssil0 | Hsil | Usil |
|---|---|---|---|---|---|---|---|---|---|
| clean 222 | 74.57 (20.41) | 76.03 (20.33) | 73.52 (20.71) | 73.89 (20.87) | 75.14 (21.71) | 78.16 (19.42) | 74.19 (21.91) | 75.54 (20.90) | 77.37 (19.51) |
| control | 87.95 (12.60) | 86.99 (14.26) | 87.43 (11.93) | 85.66 (14.06) | 87.54 (13.00) | 87.15 (13.05) | 81.15 (20.75) | 87.41 (13.69) | 87.91 (12.32) |
| hard v2 | 73.25 (17.07) | 71.89 (18.47) | 73.03 (18.41) | 73.25 (17.29) | 73.52 (18.33) | 73.90 (16.58) | 66.67 (22.21) | 75.28 (16.46) | 75.50 (15.89) |
| GigaSpeech v3 mn | 73.04 (16.29) | 69.96 (17.52) | 73.96 (16.67) | 73.85 (16.07) | 73.37 (16.59) | 71.05 (16.33) | 68.19 (19.67) | 75.78 (14.96) | 76.07 (15.09) |
| GigaSpeech v3 far | 73.25 (15.56) | 69.31 (16.55) | 74.43 (15.53) | 74.25 (15.21) | 73.77 (15.52) | 71.64 (16.51) | 68.37 (16.89) | 76.60 (14.20) | 76.44 (14.50) |
| ACL | 75.55 (21.36) | 74.79 (22.29) | 76.63 (21.09) | 76.53 (20.73) | 78.26 (20.08) | 75.97 (21.97) | 74.63 (21.98) | 78.23 (20.66) | 78.25 (19.71) |
| Simul-tst | 78.52 (22.63) | 77.06 (22.77) | 79.01 (22.16) | 78.76 (21.97) | 79.77 (21.85) | 78.44 (22.53) | 78.40 (22.93) | 79.87 (22.44) | 79.77 (22.58) |
| RealSI | 69.21 (20.65) | 66.54 (20.09) | 70.63 (18.86) | 67.68 (19.25) | 68.93 (21.05) | 68.49 (20.67) | 68.63 (20.37) | 71.90 (19.37) | 71.09 (19.48) |

CV = SD / mean is in `gemma_new4.tsv` and `gemma_Usil.tsv` (e.g. hard v2 CV: Usil .210, Hsil .219, U .249, Ssil0 .333).

**Latency**: speech-only YAAL (ms) on sentence sets, LongYAAL CU (ms) on talks.

| set | C | S | H | T | U | Ssil | Ssil0 | Hsil | Usil |
|---|---|---|---|---|---|---|---|---|---|
| clean 222 | 1965 | 2096 | 1974 | 1945 | 2052 | 2140 | 2154 | 2098 | 1977 |
| control | 1817 | 1867 | 1795 | 1792 | 1818 | 1920 | 1801 | 1872 | 1764 |
| hard v2 | 2318 | 2463 | 2340 | 2231 | 2287 | 2486 | 2374 | 2434 | 2336 |
| GigaSpeech v3 mn | 2239 | 2351 | 2326 | 2104 | 2154 | 2452 | 2324 | 2332 | 2296 |
| GigaSpeech v3 far | 2387 | 2483 | 2461 | 2287 | 2444 | 2676 | 2580 | 2448 | 2326 |
| ACL | 1785 | 1703 | 1738 | 1570 | 1701 | 2114 | 1920 | 1868 | 1860 |
| Simul-tst | 1450 | 1442 | 1424 | 1321 | 1450 | 1556 | 1494 | 1527 | 1518 |
| RealSI | 1573 | 1404 | 1573 | 1469 | 1618 | 1736 | 1755 | 1758 | 1723 |

**XCOMET-XL mean** (per-item SD / CV in `new4_vs_S_H.tsv` and `table_sil.tsv`; e.g. clean 222: Ssil .1381 / .168, Hsil
.1442 / .180, Usil .1378 / .171; talks have no per-sentence XCOMET, so no SD).

| set | C | S | H | T | U | Ssil | Ssil0 | Hsil | Usil |
|---|---|---|---|---|---|---|---|---|---|
| clean 222 | .8039 | .8054 | .7936 | .7939 | .7973 | .8200 | .7944 | .8022 | .8055 |
| control | .8687 | .8684 | .8738 | .8757 | .8788 | .8699 | .8442 | .8812 | .8734 |
| hard v2 | .7290 | .7276 | .7329 | .7331 | .7333 | .7370 | .6970 | .7428 | .7436 |
| GigaSpeech v3 mn | .6596 | .6462 | .6661 | .6668 | .6678 | .6540 | .6394 | .6795 | .6777 |
| GigaSpeech v3 far | .6454 | .6236 | .6443 | .6517 | .6434 | .6278 | .6168 | .6617 | .6608 |
| ACL | .7802 | .7814 | .7834 | .7861 | .7886 | .7795 | .7831 | .7920 | .7929 |
| Simul-tst | .8468 | .8404 | .8526 | .8463 | .8521 | .8504 | .8502 | .8580 | .8593 |
| RealSI | .6892 | .6794 | .6869 | .6688 | .6798 | .6969 | .6999 | .7041 | .7002 |

**Truncated outputs** (clean 222 / control / hard v2 / mn / far): C 2/0/20/3/3, S 3/0/50/5/2, H 2/0/40/6/2, T 0/2/19/1/0,
U 6/2/46/4/1, Ssil 0/0/11/3/3, Ssil0 12/6/165/17/3, Hsil 0/1/10/0/0, Usil 0/0/11/0/0. B: hard v2 21.

## What each comparison showed

p values below are paired sign-flip tests (next section), uncorrected unless Holm is named.

1. **S vs C and B** (`report_S/S_vs_B_C.md`). S ties C on the synthesized sets (XCOMET within .002) but is below C on real
   speech: Gemma mn −3.08, far −3.94; XCOMET mn −.0134 (p .035), far −.0218 (p .027). Best sense on clean 222 (.631 vs C .568,
   B .595). S is 50–145 ms slower than C on every sentence set, and **truncates**: hard v2 50 vs B 21 / C 20 (McNemar p 5.7e-5 /
   7.3e-5, `diag_S_20261207/README.md`), 35 of the 50 never write the ambiguous word.
2. **Why S truncates** (`diag_S_20261207/README.md`). No training row has silence after the speech, but every test item ends in
   5 s of zeros. S is behind at the speech end on 174 hard v2 items and writes the rest in the pad for only .62 of them (B .80,
   C .83). Holding more text (more long waits in S's new far rows) is the smaller part. The training data itself looked normal.
3. **Ssil vs S** (`report_HSsil/H_Ssil_vs_S.md`). Silence fixes it: hard v2 truncations 50 → 11, pad catch-up .621 → .952.
   Gemma +2.1 (clean 222), +2.0 (hard v2), +1.1 / +2.3 (mn / far), +1.2 to +2.0 (talks); XCOMET +.0146 (p .043) clean 222,
   +.0094 (p .001) hard v2. Cost: +23 to +193 ms speech-only YAAL, +114 to +411 ms LongYAAL (ACL 2114 vs 1703).
4. **Ssil0 vs Ssil** (`report_new4`). Silence without moved targets teaches "stop at silence": hard v2 truncations 165, hard v2
   end offset 56 ms (S 650, Ssil 589), XCOMET −.0400 (p < .001) hard v2, −.0255 (p .006) clean 222. So the gain on sentence sets comes from the
   moved targets. On ACL and Simul-tst about half of Ssil's talk latency rise comes from silence itself (ACL S 1703 → Ssil0
   1920 → Ssil 2114 ms).
5. **H vs S** (`report_HSsil`). Real speech helps on real speech: Gemma +4.0 (mn), +5.1 (far), +4.1 (RealSI); XCOMET mn +.0199
   (p .003), far +.0207 (p .049), hard v2 GigaSpeech half +.0276 (p < .001). H loses on clean 222 (Gemma −2.51, XCOMET −.0118,
   p .118). H is 22–123 ms faster on the sentence sets; talks −18 to +35 ms, RealSI +169 ms. H ≈ C everywhere.
6. **Hsil vs H** (`report_new4`). Gemma +2.0 (clean 222), +2.25 (hard v2), +1.8 / +2.2 (mn / far) at the same latency on
   GigaSpeech v3 (≤ 13 ms apart); XCOMET hard v2 +.0100 (p < .001), mn +.0134 (p .019). Talks +0.9 to +1.6 Gemma at +103 to
   +185 ms. Hard v2 truncations 40 → 10. Hsil was top Gemma on 5 of 8 sets among the 7 systems of that report.
7. **U vs H and T** (`report_new4`). U ≈ H: XCOMET |U − H| ≤ .005 on every sentence set, all p > .29. On the 1,104 synthesized
   hard v2 items U matches S (Gemma −0.28, p .627) while H alone is lower (−1.23, p .025; `report_Hlong/Hlong_report.md`). T
   (same 1/3 speech, 12,000 rows) is within 0.5 Gemma of H on 6 of 8 sets and 103–222 ms faster on hard v2, GigaSpeech v3 and
   the talks, but RealSI −2.95 and control −1.8. T's clean 222 (73.89) equals H's, so U's clean 222 gain looks like the extra
   6,000 rows, not the mix.
8. **Usil vs U** (`report_Usil`). Silence helps U too: Gemma +2.23 (p .084) clean 222, +1.98 (p < .001) hard v2, +2.70
   (p < .001) mn, +2.67 (p .017) far; truncations over the five sentence sets 59 → 11. Latency mixed (−118 to +159 ms).
9. **Usil vs Hsil** (`report_Usil`). Gemma within ±0.4 on hard v2 and GigaSpeech v3, +0.50 (p .663) on control (the report's prose says ±0.4 for
   control too; its table says +0.50); +1.83 on clean 222 (p .086).
   Usil is faster on every sentence set by 36 (mn) to 122 ms (far), and by 8–35 ms on the talks. Talk Gemma +0.02 / −0.10 /
   −0.81 is decode noise (`checks_20261209/FINDINGS.md`). Confound: Usil has 6,000 more synthesized rows and more steps.

Baselines on Usil's rows (`report_UsilB/UsilB_report.md`; [[2026-12-baselines-on-v6]], [[2026-12-v6-results-notes]]): consensus-ST beats
word-align on all 6 sentence sets (Gemma +4.79 to +11.63, Holm) but is 262–766 ms slower; Hibiki (lag 2) is ahead on 3 sets
(−1.35 to −2.99 Gemma, Holm) and writes 1.4–2.2 s later.

## Significance tests used

- **Paired sign-flip test** over items, 20,000 draws, two-sided, on per-item Gemma and XCOMET (the test of `score_clean.py`).
- **Holm** over sets where a family was fixed: 6 sentence sets per baseline in `report_UsilB`; 21 sign tests in `checks_20261209`.
- **McNemar** on truncation counts (S vs B / C, `diag_S_20261207`); **exact binomial sign tests** on discordant pairs for
  "wrong early" sense writes (`checks_20261209`).
- **Talks: no paired test.** A sentence-level test on talks is too optimistic: seed 1 vs seed 0 of the same Hsil model gave ACL
  Gemma −2.59 at p .003. Talk gaps are read against decode noise from 4 draws of Hsil: SD of a difference 1.70 (ACL) / 0.18
  (Simul-tst) / 1.17 (RealSI) Gemma and 46 / 25 / 19 ms LongYAAL. A rerun with the same seed is a new draw (2–9 % of
  sentences identical). Only Hsil − H on Simul-tst (+0.86, 4.8×) is clearly beyond the noise; LongYAAL gaps ≥ 100 ms are real.
- **Not measured**: noise between two trainings (one seed per arm) and decode noise on the sentence sets.

## Why silence works, and what speech rows teach

- Consensus-ST targets write the final mark only at the row's end. At test time 39 % of Usil's hard v2 outputs are still open
  when the speech ends; Usil writes in the first silent turn for 82 % of them (`period_check_20261210/README.md`). Adding a
  missing "。" would raise hard v2 BLEU by at most +0.12, so Haoling dropped that issue.
- A slide example (`silence_example_20261209/`, row `SYN0076002688_0`, "First we list the eagle ... birdie, followed by a par."):
  in the moved version the last piece "球，然后进行到下一项小鸟球，接着是标准杆。" is written in silent chunk 1.
- Speech rows write the ambiguous word's Chinese before the cue far more often: 59.9 % of H's speech rows vs 30.3 % of its
  synthesized rows (far cue 82.1 vs 44.5 %; `checks_20261209/FINDINGS.md`). Without silence this costs on synthesized test
  audio (wrong early writes H 146 vs S 101, p < .001, Holm holds). With silence that cost is no longer significant (Hsil 128 vs
  Ssil 113, p .17), and speech rows still cut wrong early writes on real speech (Hsil 68 vs Ssil 95, p .0016, Holm holds).

## Why Usil is the base for later runs

- Silence is needed, with moved targets (items 3, 4, 6, 8). *(Note 2026-12-20: this holds for these arms only. NoX-Pad, i.e. NoX = Usil minus cross-sentence-cue rows, no silence, last clip zero-padded to 960 ms, ties Usil on Gemma (-0.24) and finishes sentences better (not finished_1 2.5 % vs Usil 8.9 %; `nox_pad_20261217/report_noxpad/RESULTS.md`); it fails the sense, speech-only YAAL and Simul-tst talk checks against Usil. Usil-Pad (padding Usil's rows) was dropped 2026-12-17: Usil's silence chunks never pad its short last clip. See [[2026-12-single-sentence-pivot]].)*
- Usil equals Hsil (the previous best) on quality and is faster on every sentence set (item 9). The talks cannot separate them.
- Its U base keeps S's level on synthesized audio and H's level on real speech (item 7).
- Main system: Usil, tentatively (Haoling 2026-12-14, after the Usil-xl report). NoX-Pad has been the open alternative since
  2026-12-17; no later decision is recorded. (On 2026-12-12 the decision was still open: the paper draft asked Haoling.) Her
  choices up to then: every baseline was rebuilt on Usil's rows (2026-12-10 to 12-12), Usil-long was compared against "Usil = U +
  silence, the best arm" (`multisent_20261208/joint_20261210/README.md`), and German copied the Usil recipe
  (`CMU_research_SMT/de_usil_plan_20261210/PLAN.md`; German and Japanese jobs were held 2026-12-15 and cancelled 2026-12-18
  12:16 PST, and restart only with new submissions after the zh direction is fixed, and only on Haoling's word).
- Limits: one seed per arm; 18,000 vs 12,000 rows; one 960 ms latency point per system.

## Sources
- [[2026-12-v6-results-notes]] — the results page with Usil and its baselines
- [[2026-12-long-rows]] — H-long, Usil-long, Usil-xl
- [[2026-11-hard-set-v6-pipeline]] — how the v6 rows were built
- [[consensus-timing]], [[gigaspeech]], [[2026-10-retrain-results-notes]] (Gemma judge)
- [[2026-12-single-sentence-pivot]] — 2026-12-15 onward (phase 0/1: arms without cross-sentence rows)
- [[2026-12-progress-since-1215-meeting]] — summary from 2026-12-15 to 12-19 (NoX, silence, pad, completion, new data)
