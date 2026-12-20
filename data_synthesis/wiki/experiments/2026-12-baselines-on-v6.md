---
title: Baselines trained on the v6 rows (version C and Usil) against consensus-ST
type: experiment
tags: [baselines, v6, usil, word-align, hibiki, east, simul-must-c, gemma, latency, same-latency]
sources:
  - ../../v6s_arms_20261127/ (RESULTS_5s_20261128.md, HIBIKI_SAME_LATENCY_RULE.md, train_v6s_baselines_chain.sh)
  - ../../east_salami_v6sC_20261129/ (gen.sbatch, salami_gen.py, east_gen.py, post.sbatch, build_trajectories_punct.py)
  - ../../hibiki_lag0_v6sC_20261129/build.sbatch
  - ../../same_rows_C_20261129/split_report_east_20261130/report_seg960.txt
  - ../../results_page_20261130/src/yaal_unpadded_20261130_part3.tsv
  - ../../gigaspeech_hard_v3_eval_20261202/ (RESULTS_mn.md, RESULTS_far.md, mn_report/summary.tsv)
  - ../../ablation_composition_20261206/ (baselines_S/, gemma_new_20261208/, baselines_Usil_20261209/, east_salami_Usil_20261210/)
  - ../../ablation_composition_20261206/report_UsilB/ (UsilB_report.md, Usillag0_report.md, LAG0_SAME_LATENCY_RULE.md)
  - ../../ablation_composition_20261206/report_UsilES/UsilES_report.md
  - ../../hard_set_v6_design_20261117/DESIGN.md
  - ../../nox_pad_20261217/baselines_20261218/report_noxpadB/RESULTS.md
  - ../../natural_arm_20261217/report_natcp/quick_gemma_natcp_print.txt
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-20
---

# Baselines trained on the v6 rows (version C and Usil) against consensus-ST

Chinese (en→zh), 960 ms chunks, one training and one decode per system. Paths are relative to `CMU_research_SMT/`. In each
comparison the baselines train on the same rows as our method; only the targets change.

**Short answer.**
- Consensus-ST is clearly better by Gemma than word-align, EAST and Simul-MuST-C on every sentence set of both row sets, but
  writes later there: most verdicts are "trade-off", not "win at the same latency".
- Hibiki with its 2-chunk lag (lag 2) is clearly better on about half the sentence sets and writes 1.2-2.2 s later.
- Hibiki without the lag (lag 0) is below consensus-ST by Gemma on all 9 Usil sets (Holm-clear on 7); same latency only on
  hard-222, where consensus-ST wins (+8.37).
- No report allows an overall same-latency claim (needs 5 counted wins; the most any pair reached is 2, C against lag 0).

> **Later baselines (note 2026-12-20).** This page covers baselines on C's and Usil's rows (2026-11-28 to 12-12). Two newer
> sets are not in it:
> - **NoX-Pad rows** (12,705 non-cross-sentence Usil rows, no silence, last clip zero-padded to 960 ms; 2026-12-18,
>   `nox_pad_20261217/baselines_20261218/report_noxpadB/RESULTS.md`): consensus-ST is clearly better than word-align (Gemma
>   +12.02 / +7.38 / +6.00 / +6.86 on hard-222 / control / GigaSpeech v3 mn / far, Holm-clear; word-align 308-820 ms faster); equal to
>   Hibiki on most sets (Hibiki 1.3-2.4 s slower, a lower bound); talks: consensus-ST highest Gemma on all three. That file's own note:
>   its GigaSpeech and pooled numbers include cross-sentence items; the no-cross version is
>   `completion_retime_20261217/nocross_20261218/RESULTS.md`.
> - **NatCp rows** (natural arm, 12,000 rows = 6,000 long + 6,000 short natural rows, timing recipe NoXCp; 2026-12-20,
>   `natural_arm_20261217/report_natcp/quick_gemma_natcp_print.txt`): NatCp consensus-ST beats its own word-align on every set,
>   single + same-sentence items only: Gemma hard-222 70.60 vs 63.77 (+6.83), control +3.92, GigaSpeech v3 mn +3.59, far +5.21,
>   talks +4.92 / +4.47 / +5.69 (ACL / Simul-tst / RealSI); word-align is 231-425 ms faster in speech-only YAAL. **Hibiki on NatCp's
>   rows is still pending** (training not finished on 2026-12-20).
> Every baseline on this page was timed with `--hold-across-sentences` (sentence-end completion OFF) and, on Usil rows, with the
> 2 s silence rule; NoX-Pad / NatCp baselines have no silence and a padded last clip.
> **Main system (note 2026-12-20):** Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has been the open alternative since
> 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on,
> last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`,
> tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows.
> **Test rules (note 2026-12-20):** Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items,
> control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20
> the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard
> items removed by id; item files unchanged). The tables on this page are older: all 222 items, cross-sentence items included.

## Systems and recipes

- **consensus-ST**: our method; consensus timing ([[consensus-timing]]) decides after which chunk each reference piece is written.
- **Version C**: the v6 hard-ambiguity training set chosen 2026-11-30, 12,000 rows (10,716 synthesized + 1,284 real speech;
  [[2026-12-v6-results-notes]], [[2026-11-hard-set-v6-pipeline]]).
- **Usil**: the best data-composition arm and the base of the later runs (trained 2026-12-09; main system: Usil, tentatively,
  Haoling 2026-12-14; see the note at the top). It has 18,000 rows: arm S's 12,000 synthesized rows plus arm H's 6,000
  GigaSpeech speech rows. Every row ends with 2 silent 960 ms chunks; in 30 % of the rows the last speech target moves into the
  first silent chunk (`ablation_composition_20261206/report_Usil/Usil_report.md`).

| system | target text | timing of the text | trained on C | trained on Usil |
|---|---|---|---|---|
| word-align | the reference | each Chinese word as soon as its aligned English word is heard | BABEL, 2026-11-28 | BABEL, 2026-12-10 |
| Hibiki lag 2 | the reference | contextual alignment, spike removal, then +2 chunks (1.92 s), as in the paper ([[hibiki-baseline-vs-paper]]) | BABEL, 2026-11-28 | BABEL, 2026-12-10 |
| Hibiki lag 0 | the reference | the same alignments with `LAG_CHUNKS` 2 → 0, nothing else | Modal, 2026-11-29 | BABEL, 2026-12-10 |
| EAST ([[east]]) | written by an LLM | each segment at the chunk where its last English word is heard | Modal, 2026-11-29 | BABEL, 2026-12-11/12 |
| Simul-MuST-C ([[salami]]) | written by an LLM | the same, from SALAMI segmented pairs | Modal, 2026-11-29 | BABEL, 2026-12-11/12 |

Common recipe (`v6s_arms_20261127/RESULTS_5s_20261128.md` section 10, `ablation_composition_20261206/baselines_Usil_20261209/README.md`):
- **On C:** C's clips and order, multiplier 1, C's recipe (2 GPUs, EP 2, global batch 4, one epoch, loss scale
  `empty_turn_end_w0.2`); C itself trained on Modal 2 x H100.
- **On Usil:** Usil's rows, order and clips, Usil's train script (only `EXP_NAME` / `TRAIN_DATASET` changed), 2 GPUs, and the
  same silence script (`silence_C_20261208/add_silence.py`). Its 30 % is drawn among each method's rows with a non-empty last
  target, so the moved rows differ a little between methods.
- **EAST / Simul-MuST-C** (`east_salami_v6sC_20261129/`, Usil copy `ablation_composition_20261206/east_salami_Usil_20261210/`):
  paper prompts on Qwen3.6-35B-A3B-FP8 (thinking off, temperature 0.6, top-p 0.95, top-k 20), one SALAMI refill round, the
  punctuation fix of [[2026-10-east-simulmustc-v3c-diagnosis]], no quality filter. A row whose segments do not match the source
  is written whole at the last chunk: at least 7.2 % of EAST's C rows (mean last-chunk share still .223 vs C's .324).

## Rows with a target, and why rows are missing

| system | C (of 12,000) | Usil (of 18,000) | why rows are missing |
|---|---|---|---|
| consensus-ST, word-align | 12,000 | 18,000 | – |
| Hibiki lag 2 and lag 0 | 12,000 | 17,945 | 55 rows have no Hibiki trajectory: 19 synthesized (new far rows of wave w6tfb) + 36 speech |
| EAST | 11,998 | 17,996 | no output from the generation (Usil: 1 synthesized, 3 speech) |
| Simul-MuST-C | 11,868 | 17,557 | no usable SALAMI output after the refill (Usil: 33 synthesized, 410 speech = 6.8 % of H's speech rows) |

- **Rule** (Haoling 2026-11-22): a row one method cannot produce is left out of that method only.
- **Check D8** runs after timing (`hard_set_v6_design_20261117/DESIGN.md`): the row has the system's trajectory, and the joined
  trajectory equals the reference. C's release was frozen with D8 on consensus-ST, word-align and Hibiki, so all three have all
  12,000 rows. S's release was frozen with D8 on consensus-ST only, so on S (and Usil) a failing baseline row leaves that
  baseline. Hibiki aligned 1,478 of 1,497 new far rows (`RUN_BOARD.md`, 2026-12-07 15:50).
- **SALAMI failures:** an LLM call fails, or the English side of the pairs does not token-match the source (`salami_gen.py`).
- Counts: C from `RESULTS_5s_20261128.md` section 10; Usil from `UsilB_report.md` and `UsilES_report.md`.

## How the results are read

- **Test sets.** Hard-222 (the cleaned 222 only) and control (100), both synthesized speech. Hard test v2: synthesized 1,104
  and GigaSpeech 598; dropped for new systems on 2026-12-10, so EAST and Simul-MuST-C on Usil have none. GigaSpeech v3: mn
  (near + middle cue) 402, far 166. Talks: ACL 60/60, Simul-tst COMMON, RealSI. MuST-C (643) was in C's rule; dropped 2026-12-01.
- **Quality.** Gemma first (Gemma 4 GEMBA-ESA, 0-100; [[2026-10-retrain-results-notes]]), XCOMET-XL second (a gap ≤ .005 = none).
- **Latency.** Sentence sets (5 s end pad): speech-only YAAL (`yaal_unpadded.py`) and all-characters YAAL. Talks (2 s pad):
  LongYAAL, computation-unaware.
- **Same-latency rule** (`v6s_arms_20261127/HIBIKI_SAME_LATENCY_RULE.md`, written 2026-11-30 before lag-0's results):
  - A gap of at most 200 ms is "same latency"; on sentence sets both YAAL measures must agree, or there is no latency verdict.
    The band is a fixed choice: three v4 consensus seeds varied by 0.13 s in YAAL (400 dev items).
  - "Clearly better" = item sign-flip test, Holm p < .05 over the counted sets.
  - "At the same latency X is better than Y on N sets" only if Y wins nowhere and X has at least 5 counted same-latency wins.
    ACL never counts (5 talks; smallest talk-flip p .0625).
- **Talks.** UsilB and UsilES give no paired test on talks; a talk gap is read in units of decode noise (> 2.5 units = beyond
  the noise; [[2026-12-seed-and-decode-noise]]). The C report and the Usil lag-0 report (C's rule) also print talk p-values.

## Results on C's rows (Gemma mean (SD) · latency in s)

Sources: `RESULTS_5s_20261128.md` section 10; hard v2 halves `same_rows_C_20261129/split_report_east_20261130/report_seg960.txt`
and `results_page_20261130/src/yaal_unpadded_20261130_part3.tsv`; GigaSpeech v3 `gigaspeech_hard_v3_eval_20261202/` (summary.tsv,
RESULTS_mn.md, RESULTS_far.md). CV = SD / mean is in the same files.

| set | C consensus-ST | word-align | Hibiki lag 2 | Hibiki lag 0 | EAST | Simul-MuST-C |
|---|---|---|---|---|---|---|
| hard-222 | 74.57 (20.4) · 1.96 | 64.23 (21.9) · 1.55 | 80.29 (18.2) · 3.88 | 69.42 (21.8) · 1.86 | 55.00 (20.1) · 1.51 | 57.20 (20.0) · 1.61 |
| control | 87.95 (12.6) · 1.82 | 82.71 (16.1) · 1.51 | 88.40 (12.9) · 4.03 | 84.75 (14.8) · 1.87 | 73.98 (18.2) · 1.54 | 79.20 (16.4) · 1.62 |
| hard v2 synthesized | 73.76 (18.0) · 2.32 | 64.22 (18.3) · 1.55 | 76.83 (16.6) · 4.02 | 68.00 (18.0) · 1.99 | 51.58 (15.8) · 1.57 | 54.59 (16.4) · 1.68 |
| hard v2 GigaSpeech | 72.29 (15.2) · 2.32 | 65.55 (16.8) · 1.62 | 75.80 (15.6) · 3.74 | 69.18 (16.3) · 1.88 | 49.96 (13.8) · 1.52 | 53.23 (15.1) · 1.64 |
| GigaSpeech v3 mn | 73.04 (16.3) · 2.24 | 66.12 (17.2) · 1.57 | 76.51 (15.5) · 3.75 | 68.95 (17.7) · 1.90 | 51.38 (15.7) · 1.49 | 53.82 (15.9) · 1.55 |
| GigaSpeech v3 far | 73.25 (15.6) · 2.39 | 64.79 (15.9) · 1.75 | 75.36 (15.6) · 3.72 | 67.71 (16.9) · 1.91 | 50.38 (13.6) · 1.51 | 54.53 (14.2) · 1.65 |
| ACL | 75.55 (21.4) · 1.79 | 73.14 (23.6) · 1.53 | 77.91 (20.9) · 2.68 | 74.57 (24.2) · 2.26 | 57.14 (22.4) · 1.38 | 58.94 (22.8) · 1.60 |
| Simul-tst | 78.52 (22.6) · 1.45 | 76.14 (24.1) · 1.44 | 76.92 (23.8) · 2.60 | 76.82 (23.5) · 1.52 | 64.67 (23.7) · 1.20 | 66.64 (24.5) · 1.30 |
| RealSI | 69.21 (20.7) · 1.57 | 63.27 (23.7) · 1.78 | 69.78 (19.7) · 2.46 | 69.33 (20.3) · 1.68 | 51.64 (18.8) · 1.42 | 52.73 (20.1) · 1.38 |

What the C report allows (`RESULTS_5s_20261128.md` section 10: 8-set rule with MuST-C, without GigaSpeech v3):
- **word-align:** C is clearly better on every set (sentence sets +3.0 on MuST-C to +10.3; talks +2.4 / +2.4 / +5.9). It has
  0.3-0.7 s higher YAAL on the sentence sets, and equal or lower LongYAAL on Simul-tst and RealSI.
- **EAST / Simul-MuST-C:** C is clearly better on all 8 sets (+13.85 to +22.32 / +8.75 to +19.17). Both write earlier on all
  8 (0.2-0.9 s on sentence sets, 0.15-0.40 s on talks). Some talk gaps are inside 200 ms (Simul-MuST-C 0.15-0.19 s), but
  that report applied the verdict rule only to Hibiki.
- **Hibiki lag 2:** clearly better on hard-222, both hard v2 halves and MuST-C (1.2-1.9 s later); C wins Simul-tst by sentence.
- **Hibiki lag 0:** C wins at the same latency on hard-222 (+5.14, C 104 ms later) and Simul-tst (+1.69, C 70 ms faster);
  trade-off (C better, slower) on both hard v2 halves; tie on control and RealSI (XCOMET favours lag 0 by .011 on RealSI);
  latency measures disagree on MuST-C; ACL no clear difference, C faster. Lag 0 wins nowhere; C has 2 of the 5 counted wins
  needed, so **no overall claim**.
- **GigaSpeech v3** (outside that rule): C is above every earlier-writing baseline (Holm < .05; lag 0 +4.09 mn, +5.54 far).
  It is below lag 2 on mn (-3.48) and not clearly different on far (-2.11, p .28).

## Results on Usil's rows (Gemma mean (SD) · latency in ms)

Sources: `UsilB_report.md`, `Usillag0_report.md`, `UsilES_report.md` (final, reviewed); consensus-ST cells checked equal in all.

| set | Usil consensus-ST | word-align | Hibiki lag 2 | Hibiki lag 0 | EAST | Simul-MuST-C |
|---|---|---|---|---|---|---|
| hard-222 | 77.37 (19.51) · 1977 | 65.74 (21.90) · 1539 | 80.09 (18.65) · 3814 | 69.00 (21.75) · 1845 | 55.24 (18.81) · 1552 | 59.39 (20.60) · 1586 |
| control | 87.91 (12.32) · 1764 | 82.07 (18.15) · 1502 | 89.58 (11.67) · 3994 | 85.77 (16.43) · 2017 | 70.88 (17.90) · 1601 | 78.67 (16.79) · 1639 |
| hard v2 synthesized | 75.75 (16.52) · 2341 | 65.94 (18.51) · 1579 | 77.10 (16.33) · 3971 | 69.52 (18.27) · 2036 | not run | not run |
| hard v2 GigaSpeech | 75.05 (14.66) · 2328 | 70.26 (16.30) · 1562 | 78.04 (14.29) · 3739 | 71.69 (16.36) · 1904 | not run | not run |
| GigaSpeech v3 mn | 76.07 (15.09) · 2296 | 70.77 (16.93) · 1566 | 78.90 (14.31) · 3689 | 73.00 (17.45) · 1819 | 52.83 (14.52) · 1532 | 56.46 (15.62) · 1610 |
| GigaSpeech v3 far | 76.44 (14.50) · 2326 | 71.51 (16.35) · 1629 | 77.55 (13.59) · 3770 | 71.29 (16.69) · 1902 | 51.42 (13.93) · 1558 | 54.23 (12.71) · 1654 |
| ACL | 78.25 (19.71) · 1860 | 76.15 (21.42) · 1836 | 79.79 (21.56) · 4084 | 71.35 (27.97) · 2798 | 56.87 (21.94) · 1471 | 61.14 (22.08) · 1640 |
| Simul-tst | 79.77 (22.58) · 1518 | 77.25 (23.97) · 1394 | 79.37 (23.38) · 2779 | 76.78 (24.34) · 2375 | 65.01 (24.04) · 1270 | 69.62 (23.74) · 1445 |
| RealSI | 71.09 (19.48) · 1723 | 68.18 (19.61) · 1613 | 69.97 (19.69) · 3114 | 69.14 (20.56) · 2036 | 52.14 (19.34) · 1466 | 57.62 (19.29) · 1684 |

Hard-222 XCOMET-XL / sense correct: consensus-ST .8055 / .608, word-align .7575 / .387, lag 2 .8298 / .680, lag 0 .7680 / .459,
EAST .6728 / .423, Simul-MuST-C .7032 / .396. XCOMET agrees in sign with Gemma except on RealSI: vs lag 0 -.0036 (no
difference by the .005 rule) and vs lag 2 -.0107 while Gemma is +1.12. Control vs word-align is not significant (p .133).

Verdicts (ST = consensus-ST; Holm over each report's counted sentence sets). Sentence-set cells: "T" = trade-off, the better
(and slower) system first; "ST faster" = no clear quality difference, ST faster. Talk cells: latency verdict, Gemma gap (ST
minus baseline) and, in brackets, the gap in noise units; no talk test except for lag 0.

| set | word-align | Hibiki lag 2 | Hibiki lag 0 | EAST | Simul-MuST-C |
|---|---|---|---|---|---|
| hard-222 | T: ST +11.63 (438 ms slower) | ST faster (-2.72, p .027 fails Holm) | **ST wins, same latency (+8.37)** | T: ST +22.13 | T: ST +17.98 |
| control | T: ST +5.84 | ST faster | ST faster (+2.14, n.s.) | latency measures disagree (ST +17.03) | **ST wins, same latency (+9.24)** |
| hard v2 synthesized | T: ST +9.81 | T: lag 2 +1.35 | T: ST +6.23 | – | – |
| hard v2 GigaSpeech | T: ST +4.79 | T: lag 2 +2.99 | T: ST +3.36 | – | – |
| GigaSpeech v3 mn | T: ST +5.30 | T: lag 2 +2.83 | T: ST +3.08 | T: ST +23.24 | T: ST +19.61 |
| GigaSpeech v3 far | T: ST +4.93 | ST faster (-1.11) | T: ST +5.15 | T: ST +25.02 | T: ST +22.20 |
| ACL | same latency, +2.10 (1.2) | ST faster, -1.54 (0.9) | ST wins, ST faster, +6.90 (4.1), talk flip .063 | EAST faster, +21.38 (12.6) | Simul-MuST-C faster, +17.11 (10) |
| Simul-tst | same latency, +2.52 (14) | ST faster, +0.40 (2.2) | ST wins, ST faster, +2.99 (16.6) | EAST faster, +14.76 (82) | same latency, +10.15 (56) |
| RealSI | same latency, +2.91 (2.5) | ST faster, +1.12 (1.0) | ST faster, +1.95 (1.7, n.s.) | EAST faster, +18.95 (16) | same latency, +13.47 (11.5) |

Claims each Usil report allows:
- **word-align:** a trade-off on all 6 sentence sets (ST +4.8 to +11.6, slower by 262-766 ms). Same latency on the talks
  (24-124 ms), but with no talk test there is no formal same-latency verdict.
- **Hibiki lag 2:** clearly better on 3 of 6 sentence sets. It writes 1.4-2.2 s later on the sentence sets and 1.3-2.2 s
  later on the talks. Its "no YAAL" items (up to 25 of 222) are left out of its mean, so its true delay is a little higher.
- **Hibiki lag 0** (rule fixed beforehand in `LAG0_SAME_LATENCY_RULE.md`): ST wins 3 sets (hard-222 at the same latency;
  Simul-tst and ACL at a different latency), 4 trade-offs, 2 sets with no clear difference and ST faster. **Lag 0 wins none.**
  Its Gemma is below ST on all 9 sets (Holm-clear on 7) and below lag 2 on all 9 (-0.83 to -11.09). One counted same-latency
  win, so **no overall claim**.
- **EAST:** trade-offs on hard-222 and both GigaSpeech v3 sets (EAST 0.43-0.78 s faster); control latency measures disagree.
  **Simul-MuST-C:** one same-latency win (control, +9.24; ST 125 / 186 ms later), the rest trade-offs; talks never count here,
  so at most 4 sets could, and 1 does: **no overall claim**.
- Both LLM-target baselines are within 200 ms of word-align on the 4 sentence sets and 3.40-20.09 Gemma below it (not tested).
  BLEU disagrees on Simul-tst only: EAST 46.28, Simul-MuST-C 47.77, ST 45.49 ([[comet-vs-bleu-ranking]]).

## C rows against Usil rows

Row count and row mix change together (12,000 vs 18,000 rows, plus silence), so this is a description, not a test
(`UsilB_report.md` point 3, `Usillag0_report.md` point 5, `UsilES_report.md` point 4).
- **Every gap points the same way.** On the 5 hard sets: lag 2 over consensus-ST by 2.1-5.7 Gemma on C and 1.1-3.0 on Usil;
  word-align below by 6.7-10.3 and 4.8-11.6; lag 0 below by 3.1-5.8 and 3.08-8.37. On GigaSpeech v3 mn, EAST / Simul-MuST-C
  are below by 21.7 / 19.2 on C and 23.2 / 19.6 on Usil.
- **Real-speech hard sets gain for every method** (Usil minus C): consensus-ST +2.8 to +3.2, word-align +4.7 to +6.7, lag 2
  +2.2 to +2.4; on GigaSpeech v3 mn EAST +1.45, Simul-MuST-C +2.64.
- **Lag 0's latency rows moved:** within 200 ms of C on control, Simul-tst, RealSI; on Usil ST is faster there (+253, +857, +313 ms).
- **Interim run on arm S's 12,000 rows** (word-align 12,000, Hibiki 11,981): same pattern; hard-222 Gemma S / word-align /
  Hibiki 76.03 / 63.85 / 79.50 at 2096 / 1525 / 4010 ms (`gemma_new_20261208/gemma_new_systems.tsv`); no paired test recorded.

## Caveats

- One training and one decode per system; the sentence sets' run-to-run spread on v6 is not measured ([[2026-12-seed-and-decode-noise]]).
- On C, word-align and lag 2 trained on BABEL, the others on Modal. EAST / Simul-MuST-C gaps mix wording and timing.
- **Contradiction:** `checks_20261209/FINDINGS.md` says no sentence-level p-values should be added on talks; the later lag-0
  report still prints them (C's rule). Its talk flip and the noise units agree on Simul-tst; it calls ACL "not by talk".

## Related
[[2026-12-v6-results-notes]], [[2026-12-seed-and-decode-noise]], [[hibiki-baseline-vs-paper]], [[2026-11-hard-set-v6-pipeline]]
