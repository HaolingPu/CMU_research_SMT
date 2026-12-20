---
title: Retrain results, full notes (Chinese, German, Japanese)
type: experiment
tags: [retrain, results, v4, v3c, german, japanese, gemma, padding]
sources:
  - https://claude.ai/artifact/NM5rbecDyGob9eNEJovuZd
created: 2026-10-28
updated: 2026-12-20
---

# Retrain results, full notes (Chinese, German, Japanese)

The detailed notes, extra tables and diagnoses behind the retrain results page (https://claude.ai/artifact/NM5rbecDyGob9eNEJovuZd), moved here on
2026-10-28 so that the page keeps only the charts, the per-set tables and a short list of key points (Haoling). Numbers are 960 ms unless noted.
Related: [[2026-10-v3c-retrain-results]], [[2026-10-east-simulmustc-v3c-diagnosis]].

> **Status notes (added 2026-12-20):** this page is the October 2026 record, kept as history.
> - v3 / v3c was retired 2026-10-29 ([[2026-10-v3-retired]]); unitfree5 / SimulSense-Free was dropped 2026-10-30. Their rows stay as the v3c comparison column.
> - Every "+ 2 s" / "final audio" number here is the October audio (2 s of silence). For sentence sets (hard, control, GigaSpeech v3) the pad became 5 s on 2026-11-27; 2 s and 5 s numbers are never mixed, so these tables do not compare with the later 5 s tables. Talks keep 2 s. Rules: [[2026-11-test-sets-and-eval-rules]].
> - The hard-set tables are on the clean 222 items. From 2026-12-20 the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard items removed by id; item files unchanged). From 2026-12-18 headline test numbers use single + same-sentence items only; cross-sentence items are a separate ablation.
> - Gemma 4 (GEMBA-ESA, no reasoning) leads every table since 2026-12-08; XCOMET and MetricX are secondary ([[llm-as-a-judge]]).

## Chinese v4 (en→zh)

All five systems retrained on the frozen v4 hard-ambiguity set (12,500 rows, 1,759 lemmas, same recipe as v3c): ST, word-align, Hibiki (reference-based timing of the same references) and EAST / Simul-MuST-C (the LLM writes its own monotone targets; punctuation-fixed version, as in the v3c rows above). The control table is sorted by v4 XCOMET and its last column is the same system trained on v3c. (The hard-set table below holds only the v3c rows; the v4 hard-set XCOMET, sense, BLEU and truncation values are in the original → + 2 s table, and the v4 MetricX in the MetricX bullet.)

| v3c hard set (reference column; the v4 hard-set numbers are in the text below and in the + 2 s table further down) | XCOMET | BLEU | YAAL (ms) | Sense correct | Sense wrong | Sense none | Written before cue | Correct after cue | Truncated | MetricX |
|---|---|---|---|---|---|---|---|---|---|---|
| v3c ST | .819 | 45.1 | 2,085 | .667 | .248 | .086 | .559 | .338 | 1 | 2.67 |
| v3c word-align | .757 | 40.9 | 1,568 | .414 | .464 | .122 | .851 | .027 | 2 | 3.81 |
| v3c Simul-MuST-C (+punct fix) | .716 | 38.5 | 1,696 | .437 | .423 | .140 | .820 | .036 | 1 | 4.01 |
| v3c Hibiki | .679 | 36.6 | 4,009 | .626 | .212 | .162 | .311 | .477 | 74 | 5.90 |
| v3c EAST (+punct fix) | .672 | 35.4 | 1,527 | .419 | .450 | .131 | .865 | .005 | 0 | 4.72 |

Sense correct / wrong / none = the first rendering of the ambiguous word uses the intended / the competing / neither sense (they add up to 1). Correct after cue = correct sense AND written after the cue word is heard (after_cue_control.py, the script of the v3c table; it reproduces the v3c values .338 / .027 / .477). MetricX-24 hybrid XL, reference mode, 960 ms: main sets from the resegmented outputs, hard set with the 15 edited references re-scored (metricx_v4.py = metricx_v3c.py with the v4 checkpoint names; reviewed).

| Control set (100) | XCOMET | BLEU | YAAL (ms) | Sense correct | MetricX ↓ | v3c (XCOMET / MetricX) |
|---|---|---|---|---|---|---|
| 1 · ST | .864 | 45.3 | 1,872 | .91 | 2.05 | .868 / 1.97 |
| 2 · word-align | .851 | 42.5 | 1,523 | .86 | 2.37 | .837 / 2.74 |
| 3 · Simul-MuST-C (+punct fix) | .825 | 40.6 | 1,666 | .92 | 2.65 | .834 / 2.56 |
| 4 · EAST (+punct fix) | .787 | 36.7 | 1,568 | .87 | 3.04 | .791 / 2.97 |
| 5 · Hibiki | .703 | 31.3 | 4,155 | .88 | 6.17 | .701 / 6.76 |

- **Ranking unchanged from v3c.** ST is first on ACL, RealSI, the hard set and control; on Simul-tst Hibiki is .001 ahead of ST (a tie) at 2.3× ST's latency. The LLM-target baselines (Simul-MuST-C, EAST) are below ST on every set, as with v3c: Simul-tst .781 / .785 vs ST .846, hard set .706 / .677 vs .817.

- **v4 ≈ v3c in quality for ST, word-align, Hibiki** (XCOMET within ±.007 except word-align control +.014; ~.005 is no difference). Simul-MuST-C is lower than with v3c on ACL (−.017), Simul-tst (−.026) and RealSI (−.017); EAST is unchanged (±.008).

- **Why Simul-tst latency and quality dropped for EAST / Simul-MuST-C (and word-align):** a few talks fail, the rest is unchanged. The median per-sentence lag is the same as v3c (EAST 763 vs 759 ms, Simul-MuST-C 948 vs 980 ms); the rise of the mean is in the tail (99th percentile EAST 17.7 → 32.2 s, Simul-MuST-C 9.6 → 50.9 s), and 5 of 27 talks carry 96–104 % of it. Two failure modes: **(1) English copied from the source, no spaces** — Simul-MuST-C talk 0 starts 30 s late and writes "volunteers.somanyvolunteersonthescene…" for 33 sentences (mean lag 71 s); word-align talk 14 does the same (mean lag 12.5 s); Latin share of the Simul-tst output 5.7 % (Simul-MuST-C) and 5.6 % (word-align) vs 0.8–1.2 % for the other v3c / v4 systems, 48 / 51 sentences with a 12+ letter English run; **(2) silence** — EAST talks 24, 23 and 6 produce no output for 58, 22 and 11 sentences (empty outputs 19 → 107; v3c wrote them 14–30 s late). The obvious data properties do not explain it (cause still open): the targets carry no more English than v3c (Latin share .0038 vs .0039 EAST, .0028 vs .0034 Simul-MuST-C, .0004 word-align), their timing profile is the same, and v3c EAST also had English copying (3.2 % Latin). ST (1.2 %) and Hibiki (0.9 %) are not affected. Taking out the sentences that are empty, copied English or lagged by more than 20 s in either version, Simul-tst BLEU v3c / v4 is EAST 46.3 / 46.2 (all sentences 45.7 / 44.8), Simul-MuST-C 48.3 / 47.8 (48.1 / 46.6), word-align 43.1 / 42.4 (42.9 / 41.5): the drop is mostly these failures. For ST (44.4 / 42.3) and Hibiki (45.4 / 42.4) the drop stays without them, so for those two it is a change in wording, not failures. **Seed test (same v4 data, training seed 1 instead of 42; Simul-tst 960 ms):** the failures are gone. Simul-MuST-C: English copying 5.7 → 1.1 % of the output (48 → 13 sentences with a 12+ letter run), empty outputs 42 → 12, 99th-percentile lag 50.9 → 9.4 s, XCOMET .781 → .790, BLEU 46.6 → 47.2 (v3c .807 / 48.1). word-align: English copying 5.6 → 0.8 % (51 → 3 sentences), empty 44 → 23, 99th-percentile lag 17.2 → 8.8 s, XCOMET .823 → .830 (= v3c .830), BLEU 41.5 → 42.1 (v3c 42.9). So the English-copying / silence failures of the first v4 runs were chance in that one training run, not a property of the v4 data. One run per seed: a single training can fail on a talk, so a baseline needs more than one seed before it is compared.

- **Hard set:** ST − word-align = +.067 XCOMET, +.185 sense correct (both p < .001; v3c +.062 / +.252). ST's sense dropped .667 → .631 and word-align's rose .414 → .446, so ST's sense lead is smaller than with v3c. EAST and Simul-MuST-C write the ambiguous word before the cue in 87 % and 89 % of items (sense .410 / .419), close to word-align (.869 / .446), and almost never after it.

- **MetricX** (lower is better) gives the same picture: ST best on the hard set (2.61 vs word-align 3.79, Simul-MuST-C 4.23, EAST 4.76, Hibiki 6.02) and control; on ACL Hibiki 2.82 ≈ ST 2.90, on Simul-tst ST 2.19 ≈ Hibiki 2.20; word-align worst of the three reference-based systems on the talks; EAST / Simul-MuST-C worst overall (ACL 4.31 / 3.91).

- **RealSI:** ST is first (XCOMET .720, MetricX 3.69) at 1.85 s; Hibiki .697 needs 6.9 s; word-align .691 is the fastest of the three (1.5 s) but last; Simul-MuST-C .641 and EAST .626 are lower still. v4 ≈ v3c for the first three (−.006, −.003, −.003).

- **Correct after cue** (the ambiguous word written with the right sense after its cue): Hibiki .441 > ST .293 > word-align .014 = Simul-MuST-C .014 > EAST .000 — Hibiki waits longest (YAAL 3.9 s) but truncates 81 items; ST is lower than with v3c (.338).

- **BLEU is 1–3 points lower than v3c for ST, word-align and Hibiki** on ACL and Simul-tst (EAST and Simul-MuST-C: ±1.5), while XCOMET stays level. A drop shared by every method points to the data side (not one method); the cause is not found (training reference length, punctuation and surface statistics are the same as v3c; only n-gram overlap with the test references fell).

## Chinese v4 training-seed test: three seeds per system (2026-10-31)

ST, word-align and Hibiki retrained with seeds 2 and 3 (`--seed N --data_seed N`; seed 42 = the runs on the page), same data, flags and evaluation chain; Gemma and MetricX for all nine runs scored in shared jobs (the seed-42 rows re-scored; hard-set rows equal the page item by item). Mean ± SD over the three seeds (YAAL / LongLAAL in ms):

| Set | Metric | ST | word-align | Hibiki |
|---|---|---|---|---|
| Hard 222 | XCOMET | .811 ± .005 | .753 ± .005 | .671 ± .012 |
| Hard 222 | sense correct | .655 ± .034 | .423 ± .025 | .647 ± .016 |
| Hard 222 | Gemma | 76.7 ± 0.7 | 65.8 ± 1.5 | 49.5 ± 1.8 |
| Hard 222 | MetricX ↓ | 2.70 ± .10 | 3.79 ± .01 | 6.23 ± .22 |
| Hard 222 | YAAL | 2,154 | 1,613 | 4,004 (22 items without YAAL) |
| ACL | XCOMET / Gemma / MetricX ↓ | .786 ± .003 / 76.1 ± 1.2 / 2.80 | .759 ± .007 / 69.4 ± 1.0 / 3.29 | .788 ± .006 / 77.3 ± 0.9 / 2.80 |
| ACL | BLEU / LongLAAL | 46.5 / 1,848 | 43.2 / 1,768 | 47.2 / 3,786 |
| Simul-tst | XCOMET / Gemma / MetricX ↓ | .848 ± .002 / 77.5 ± 0.2 / 2.15 | .826 ± .003 / 73.0 ± 0.7 / 2.52 | .850 ± .003 / 77.4 ± 0.9 / 2.13 |
| Simul-tst | LongLAAL | 1,689 | 1,514 | 3,571 |
| RealSI | XCOMET / Gemma / MetricX ↓ | .719 ± .005 / 69.9 ± 0.7 / 3.63 | .676 ± .024 / 62.2 ± 4.7 / 4.52 | .708 ± .010 / 65.9 ± 2.7 / 3.98 |
| RealSI | LongLAAL | 1,877 | 1,663 | 5,339 (4,280-6,926) |
| Control 100 | XCOMET / sense / MetricX ↓ | .870 / .923 / 1.99 | .843 / .843 / 2.49 | .690 / .860 / 6.68 |

- **ST beats word-align on every set and metric by many SDs** (hard sense +.23, Gemma +10.9, XCOMET +.058; every ST seed above every word-align seed on the hard set), at +0.1-0.5 s latency.
- **ST vs Hibiki: tie on ACL and Simul-tst quality** (XCOMET within .003, Gemma within 1.2) at about half Hibiki's latency; ST ahead on RealSI (Gemma +4.1, MetricX -.35) and on the hard / control sets (Hibiki truncation); hard-set sense ties (.655 vs .647).
- **Not robust from seed 42 alone:** ACL BLEU (Hibiki 47.2 > ST 46.5; seed 42 was Hibiki's lowest); Hibiki RealSI latency (6.9 s at seed 42, mean 5.3 s, CV .26).
- **Stability:** ST has the smallest seed spread on most sets (RealSI XCOMET SD .005 vs .024 word-align, .010 Hibiki); word-align seed 2 is weak on RealSI (XCOMET .649, Gemma 56.7, complete 346 rows); Hibiki's latency varies most.
- Files: `~/slurm_runs/final_fill_20261029/seed_test/seed_summary.tsv`, `seed_values.tsv`; scripts `seed_metrics.sbatch`, `build_gemma_hard_seeds.py`, `seed_summary.py` (reviewed); trainings `v3_train_20261010/submit_seed_v4.sh`.

## Gemma 4 judge on the hard sets (Chinese and German)

Judge: google/gemma-4-31B-it, the WMT26 Findings Task 2 baseline "Gemma 4 Reference-based - No Reasoning" (GEMBA-ESA, two stages: MQM error spans, then a 0–100 score; prompts word for word; greedy, thinking off). Higher is better; empty outputs score 0. Correct / wrong / none = mean score on the items whose first sense word is correct / wrong / missing. Run: BABEL ~/slurm_runs/gemma_judge_20261027 (job 10956229). Choose "Gemma" under Metric to plot it; the hard-set tables above carry the same means.

| Hard set | System | Gemma ↑ | SD | CV | Correct sense | Wrong sense | None |
|---|---|---|---|---|---|---|---|
| German (224) | consensus (ST, word-cut) | 72.11 | 20.79 | .288 | 78.3 | 56.1 | 70.0 |
| German (224) | Simul-MuST-C | 64.79 | 18.71 | .289 | 75.1 | 52.3 | 64.1 |
| German (224) | word-align, seed 1 | 64.17 | 20.49 | .319 | 75.4 | 52.1 | 61.9 |
| German (224) | word-align | 63.71 | 19.94 | .313 | 75.1 | 50.6 | 62.7 |
| German (224) | Simul-MuST-C, seed 1 | 62.95 | 18.55 | .295 | 74.2 | 53.2 | 58.3 |
| German (224) | EAST | 60.79 | 18.82 | .310 | 70.9 | 50.1 | 59.0 |
| German (224) | Hibiki (word-cut) | 45.29 | 24.56 | .542 | 48.8 | 42.1 | 40.4 |
| Chinese (222) | consensus (ST) | 76.09 | 20.60 | .271 | 85.7 | 55.3 | 71.8 |
| Chinese (222) | word-align | 66.92 | 21.75 | .325 | 83.1 | 51.8 | 61.8 |
| Chinese (222) | Simul-MuST-C (+punct fix) | 58.64 | 18.86 | .322 | 70.0 | 48.8 | 58.6 |
| Chinese (222) | EAST (+punct fix) | 55.93 | 19.72 | .353 | 69.7 | 45.7 | 48.8 |
| Chinese (222) | Hibiki | 50.87 | 24.43 | .480 | 54.4 | 45.8 | 41.0 |

- **consensus is best in both languages**; paired sign-flip (10,000 flips) against every other system p < .001 (vs word-align +9.2 Chinese, +8.4 German).

- **A wrong sense costs about 22 points in German and 30 in Chinese**, so the judge sees the sense error that German XCOMET barely penalises.

- **Agreement with the other metrics** (German, per item, pooled over 7 systems, Spearman): Gemma vs XCOMET-XL .746, vs MetricX-24 .753 (XCOMET vs MetricX .821).

- **Hibiki**: its low mean comes from truncation (empty outputs score 0); with 2 s of trailing silence it rises to 73.1 (German) and 76.2 (Chinese), a tie with consensus (see the supplement below and the "+ 2 s silence" view).

- Gemma on the Chinese talk sets and control set (original, + 2 s silence, TED intro cut) and on the Japanese hard set: see the Chinese v4 supplementary section and the Japanese section below.

## Hard sets with 2 s of trailing silence (Chinese and German)

Every hard-set wav gets 2 s of zeros appended (original samples unchanged); same inference and scoring for every system. Cells read original → padded. The original-audio tables stay the main result. YAAL is shown for the padded run only: the source is 2 s longer, so it does not compare with the original YAAL, but it does compare across systems within the padded run. Gemma = Gemma 4 31B-IT judge, WMT26 GEMBA-ESA reference-based, no reasoning (0–100, higher is better).

| German hard set (224) | Gemma | Sense correct ↑ | XCOMET | MetricX ↓ | BLEU | Empty | YAAL padded (ms) |
|---|---|---|---|---|---|---|---|
| ST | 72.1 → 73.7 | .616 → .589 | .920 → .924 | 2.25 → 2.02 | 49.7 → 49.3 | 0 → 0 | 853 |
| Hibiki | 45.3 → 73.1 | .545 → .661 | .784 → .911 | 6.60 → 2.38 | 39.9 → 52.9 | 21 → 7 | 2,745 |
| word-align | 63.7 → 63.6 | .429 → .438 | .900 → .899 | 2.75 → 2.86 | 44.1 → 44.8 | 0 → 0 | 329 |
| word-align, seed 1 | 64.2 → 64.2 | .442 → .460 | .895 → .895 | 3.03 → 2.80 | 44.0 → 45.0 | 0 → 0 | 336 |
| Simul-MuST-C | 64.8 → 63.6 | .469 → .446 | .899 → .896 | 3.20 → 3.23 | 42.8 → 43.4 | 0 → 0 | 729 |
| Simul-MuST-C, seed 1 | 63.0 → 64.2 | .415 → .455 | .897 → .897 | 3.31 → 3.21 | 42.9 → 42.3 | 0 → 0 | 758 |
| EAST | 60.8 → 61.8 | .433 → .482 | .890 → .888 | 3.33 → 3.29 | 41.2 → 42.2 | 0 → 0 | 512 |

| Chinese hard set (cleaned 222) | Gemma | Sense correct ↑ | XCOMET | COMET-22 | BLEU | Truncated | YAAL padded (ms) |
|---|---|---|---|---|---|---|---|
| ST | 76.1 → 76.1 | .631 → .613 | .817 → .803 | .853 → .848 | 45.0 → 44.4 | 0 → 0 | 1,189 |
| Hibiki | 50.9 → 76.2 | .649 → .644 | .679 → .815 | .745 → .850 | 36.1 → 45.5 | 81 → 5 | 2,884 |
| word-align | 66.9 → 67.0 | .446 → .455 | .750 → .767 | .823 → .825 | 40.7 → 40.5 | 2 → 1 | 740 |
| Simul-MuST-C (punct) | 58.6 → 59.9 | .419 → .432 | .706 → .712 | .805 → .812 | 38.0 → 39.2 | 0 → 0 | 772 |
| EAST (punct) | 55.9 → 55.9 | .410 → .437 | .677 → .677 | .789 → .790 | 35.5 → 35.6 | 0 → 0 | 586 |

German runs: faa_de_20261021 → faa_de_pad2s_20261027; Chinese: faa_eval_v2sys_20261004 (clean 222) → faa_zh_pad2s_20261027. The Chinese clean table has no MetricX.

- **Only Hibiki moves much.** Its hard-set loss was end-of-input truncation: German empty outputs 21 → 7 (Gemma +27.8), Chinese truncated outputs 81 → 5 (Gemma +25.3). Every other system moves by at most 1.3 Gemma points.

- **Padded, ST vs Hibiki is a quality tie at less than half the latency.** Gemma: German +0.56 (p = .74), Chinese −0.07 (p = .96). ST still leads German XCOMET / MetricX; Hibiki leads sense (German .661 vs .589; Chinese .644 vs .613, p = .43) and BLEU. Hibiki's padded YAAL is 3.2× ST's in German and 2.4× in Chinese.

- **ST vs word-align holds either way:** Gemma +10.1 German, +9.1 Chinese (padded; both p < .001), as on the original audio (+8.4 / +9.2).

- Paired sign-flip test, 10,000 flips, items treated as independent.

### Noise check: is ST's + 2 s drop random? (2026-10-30, Haoling)

Same v4 ST export, unchanged scripts, three hard-set runs per audio: the run on the page (vLLM seed 0, like every eval), a plain rerun (seed 0) and a seed-1 run (a copy of the agent with `seed=` in `LLM(...)`, nothing else changed). Chinese on the cleaned 222 (scored as score_clean.py; the seed-0 rows equal the page's per-item scores), Japanese on its 216. Cells: page run / rerun seed 0 / seed 1.

| ST | Original audio | + 2 s silence |
|---|---|---|
| Chinese XCOMET | .817 / .817 / .812 | .803 / .810 / .808 |
| Chinese sense correct | .631 / .631 / .631 | .613 / .653 / .658 |
| Japanese XCOMET | .802 / .802 / .796 | .806 / .811 / .832 |
| Japanese sense correct | .560 / .560 / .588 | .537 / .574 / .593 |

- **The sense drop is random.** The page's + 2 s run is the lowest of the three; the other two + 2 s runs are above the original audio (Chinese .653 / .658 vs .631, Japanese .574 / .593 vs .560 / .588). Between two runs of the same audio, 29-43 items change their sense outcome, so a net ±.04 is ordinary.
- **Chinese XCOMET: at most a small real drop.** The page pairing is −.014 (p .049), the other two −.007 (p .28) and −.004 (p .61); the seed-to-seed change on one audio is up to .007. Japanese XCOMET is not lower with + 2 s in any run.
- **Single-run p values understate run-to-run noise.** Japanese + 2 s seed 1 vs seed 0: XCOMET +.025 with p = .002, same system and audio. Differences below ~.01 XCOMET or ~.04 sense between systems on the hard set need more than one run.
- **Seed 0 is deterministic on the original audio** (the rerun is byte-identical, Chinese and Japanese), **but not on the + 2 s audio**: the rerun differs from the 10-28 run from the first item on. Ruled out (`pad_audio_check`, job 10990968, and the logs): the padded wavs are untouched since 10-27 23:52 and are the original samples plus exactly 2 s of zeros (288 / 288); both runs read the same files; same scripts, same 2 × L40S, same vLLM 0.19.1 engine config and seed. The one difference is the node: every rerun that reproduced ran on t5-24 (originals t5-32 / n9-28), every + 2 s rerun and seed-1 run on p5-32 (originals m5-24 / p9-20). Likely (not tested): with tensor parallel 2 the all-reduce order depends on the node's GPU pair, a tiny numeric difference changes one sampled token, and the whole output follows. Either way it is more run-to-run noise, not a + 2 s effect.
- Files: `~/slurm_runs/final_fill_20261029/{rerun_st_hard,rerun_st_hard_seed,noise_check}.sbatch`, `compare_noise.py` (reviewed), tables `noise_check/noise_runs.tsv` / `noise_diffs.tsv`; outputs in `<ST export>-rerun1` / `-seed1`, systems `*_rerun1` / `*_seed1` in the four hard-set score folders. Not on the results page.

## Chinese v4: Gemma on the talk sets, + 2 s silence and TED intro cut (2026-10-28)

All five v4 systems, 960 ms. Supplementary audio is run the same way for every system and is reported next to the original audio, never instead of it. + 2 s = 2 s of zeros appended to every talk / control clip; intro cut = Simul-tst COMMON with each talk starting 1 s before its first speech segment (26 of 27 talks open with ~16 s of music), segment times shifted, no segment dropped. Gemma = Gemma 4 31B-IT, WMT26 GEMBA-ESA reference-based, no reasoning (0–100, higher is better); the judge prompt is the hard-set one (it calls the reference "High-quality machine translation reference"), also for the human talk references.

| Gemma mean (SD), original → + 2 s | ACL 60/60 (468) | Simul-tst (2,853) | RealSI (346) | Control (100) | Simul-tst intro cut |
|---|---|---|---|---|---|
| ST | 74.8 (22.4) → 75.1 (22.3) | **77.3** (23.3) → **77.3** (23.1) | **69.1** (20.8) → **70.0** (20.6) | **86.1** (14.5) → **85.0** (14.4) | **76.7** (23.7) |
| Hibiki | **76.6** (24.0) → **76.7** (23.9) | 76.4 (26.4) → 76.5 (26.4) | 63.0 (29.2) → 65.0 (28.0) | 46.5 (24.4) → 83.4 (20.3) | 76.5 (26.2) |
| word-align | 70.4 (24.1) → 69.7 (24.8) | 72.4 (27.0) → 71.3 (28.1) | 64.8 (22.6) → 65.1 (21.6) | 81.6 (17.7) → 81.8 (18.9) | 73.3 (25.7) |
| Simul-MuST-C (+punct fix) | 58.1 (22.2) → 56.9 (22.6) | 64.3 (26.2) → 65.8 (25.3) | 54.8 (19.2) → 55.1 (19.8) | 76.3 (17.9) → 78.6 (17.4) | 66.8 (23.6) |
| EAST (+punct fix) | 55.5 (22.2) → 55.9 (22.2) | 62.5 (26.2) → 62.2 (26.0) | 53.1 (19.6) → 52.4 (19.5) | 72.2 (18.7) → 72.2 (17.9) | 64.6 (24.1) |

| XCOMET / MetricX ↓, original → + 2 s | ACL XCOMET | ACL MetricX | Simul-tst XCOMET | Simul-tst MetricX | RealSI XCOMET | RealSI MetricX | Control XCOMET | Control MetricX |
|---|---|---|---|---|---|---|---|---|
| ST | .784 → .781 | 2.90 → 2.89 | .846 → .845 | 2.19 → 2.15 | .720 → .720 | 3.69 → 3.64 | .864 → .868 | 2.05 → 2.01 |
| Hibiki | .781 → .796 | 2.82 → 2.71 | .847 → .848 | 2.20 → 2.23 | .697 → .717 | 4.30 → 3.94 | .703 → .852 | 6.17 → 2.29 |
| word-align | .767 → .764 | 3.21 → 3.23 | .823 → .815 | 2.63 → 2.81 | .691 → .692 | 4.20 → 4.00 | .851 → .839 | 2.37 → 2.48 |
| Simul-MuST-C (+punct fix) | .710 → .711 | 3.91 → 4.03 | .781 → .790 | 3.11 → 2.96 | .641 → .645 | 5.06 → 5.05 | .825 → .834 | 2.65 → 2.53 |
| EAST (+punct fix) | .699 → .698 | 4.31 → 4.29 | .785 → .782 | 3.11 → 3.19 | .626 → .615 | 5.40 → 5.57 | .787 → .795 | 3.04 → 2.86 |

Latency of the padded run (LongLAAL on the talks, YAAL on control, ms): ST 1,744 / 1,685 / 1,840 / 1,005; Hibiki 4,036 / 4,100 / 5,242 / 3,077; word-align 1,787 / 1,842 / 1,502 / 642; Simul-MuST-C 1,517 / 1,854 / 1,656 / 827; EAST 1,454 / 2,251 / 1,374 / 631 (ACL / Simul-tst / RealSI / control). The source is 2 s longer, so compare these only within the padded run. Talk-set inference is not exactly repeatable: in the German padded runs the number of talks that start in English during the intro music changed between two runs of the same model (word-align 10 → 12), which silence at the end cannot cause. So small original → + 2 s changes on the Chinese talks (for example Simul-MuST-C Simul-tst LongLAAL 2.6 → 1.9 s) may be run-to-run variance and not an effect of the padding (not checked per talk). Hibiki's control-set gain is a real padding effect: it comes from finishing truncated outputs.

| Simul-tst, original → intro cut | XCOMET | BLEU | LongLAAL (ms) | MetricX ↓ | Gemma |
|---|---|---|---|---|---|
| Hibiki | .847 → .849 | 42.2 → 42.5 | 3,895 → 3,698 | 2.20 → 2.19 | 76.4 → 76.5 |
| ST | .846 → .843 | 42.2 → 42.8 | 1,697 → 1,539 | 2.19 → 2.21 | 77.3 → 76.7 |
| word-align | .823 → .826 | 41.5 → 42.0 | 1,655 → 1,305 | 2.63 → 2.51 | 72.4 → 73.3 |
| Simul-MuST-C (+punct fix) | .781 → .796 | 46.6 → 47.8 | 2,575 → 1,418 | 3.11 → 2.85 | 64.3 → 66.8 |
| EAST (+punct fix) | .785 → .786 | 44.8 → 46.2 | 1,998 → 1,227 | 3.11 → 3.05 | 62.5 → 64.6 |

- **Gemma on the talks ranks like XCOMET:** ST first on Simul-tst, RealSI and control; Hibiki 1.8 points ahead on ACL at 2.3× ST's latency; word-align third; Simul-MuST-C and EAST last (10–19 points below ST).

- **+ 2 s silence moves only Hibiki, and only where it was cut off:** control Gemma 46.5 → 83.4 (XCOMET .703 → .852, MetricX 6.17 → 2.29), RealSI Gemma +2.0 / XCOMET +.020. Every other system moves by at most 2.3 Gemma points and .012 XCOMET. ST stays first on the padded control set (85.0 vs Hibiki 83.4).

- **The intro cut mostly lowers latency:** EAST 2.0 → 1.2 s, Simul-MuST-C 2.6 → 1.4 s, word-align 1.7 → 1.3 s, ST 1.7 → 1.5 s, Hibiki 3.9 → 3.7 s. Quality moves little (largest: Simul-MuST-C +.015 XCOMET, +2.5 Gemma). Unlike German, the Chinese systems have no English-start failures on the music to remove.

- **Runs (BABEL):** padded talks `~/slurm_runs/talks_pad2s_zh_20261028` (ACL / Simul-tst audio from the German session's `talks_pad2s_20261028`, RealSI padded here); intro cut `~/slurm_runs/simultst_zh_trim_20261028` (the German session's trimmed wavs + shifted yaml); padded control `~/slurm_runs/faa_eval_ctrlpad_20261010`; MetricX `extra_metrics_zh_20261028/{pad2s,trim}`; Gemma `gemma_judge_20261027/{talks_zh,talks_zh_pad2s,talks_zh_trim}`. All scripts reviewed by a separate agent. Slurm requeued three finished jobs at exit and the restart cleared their logs (Hibiki ACL + 2 s and Simul-MuST-C Simul-tst + 2 s were rescued from backups, Hibiki Simul-tst + 2 s was rerun once, and the padded Gemma rerun was cancelled after a backup).

## German (en→de)

12,500-row German hard-ambiguity set; ST and Hibiki retrained with chunk cuts moved to word boundaries (word-cut). 960 ms unless noted. Latency: LongYAAL on ACL / tst-COMMON, YAAL on the hard set. German tst-COMMON uses the official MuST-C v2 en-de references (human, offline word order). German Simul-tst (table below) re-scores the same outputs against monotonic references built with the NAIST Simul-tst-COMMON recipe (as the Chinese Simul-tst), with GPT-5 since GPT-4o is retired.

German Simul-tst: same 960 ms outputs, re-scored on the 2,853-sentence Simul-tst-COMMON segmentation (Chinese build) against GPT-5 (gpt-5-2025-08-07) Salami-prompt references, NAIST prompt; 43 / 388 of NAIST's German interpreter edits apply. The reference is GPT-5's final output (grammatical German; 38 % of sentences reorder the Salami segments, mostly verb-final). Latency differs from tst-COMMON because the segmentation differs.

| Matched latency | Hard: ms | Sense ↑ | MetricX ↓ | XCOMET | BLEU | ACL: ms | XCOMET | BLEU | MetricX ↓ |
|---|---|---|---|---|---|---|---|---|---|
| ST 960 | 1,796 | .616 | 2.25 | .920 | 49.7 | 1,699 | .895 | 31.6 | 3.05 |
| word-align 1920 | 1,906 | .482 | 2.70 | .903 | 47.4 | 1,829 | .898 | 32.8 | 2.97 |
| ST 1920 | 2,661 | .661 | 2.38 | .912 | 51.8 | 2,505 | .910 | 34.5 | 2.75 |

| Supplementary: tst-COMMON, TED intro cut | Original XCOMET / BLEU / ms | Intro cut XCOMET / BLEU / ms | Talks starting in English | English function-word share |
|---|---|---|---|---|
| ST | .894 / 24.5 / 1,275 | .904 / 25.5 / 1,237 | 1/27 → 0/27 | .024 → .006 |
| word-align | .884 / 20.1 / 1,018 | .896 / 24.0 / 1,010 | 10/27 → 0/27 | .058 → .006 |
| word-align, seed 1 | .865 / 21.3 / 1,072 | .871 / 23.7 / 1,735 | 16/27 → 1/27 | .047 → .007 |
| Simul-MuST-C | .767 / 8.2 / 17,948 | .876 / 22.3 / 739 | 6/27 → 0/27 | .121 → .006 |
| Hibiki | .919 / 26.7 / 3,161 | .915 / 26.9 / 3,104 | 0/27 → 0/27 |  |
| EAST | .870 / 22.0 / 1,866 | .881 / 22.6 / 1,267 | 0/27 → — |  |

Each talk starts 1 s before its first speech segment (cuts 14.7–22.9 s, 1 talk unchanged); segment offsets shifted by the same amount; inference and scoring otherwise identical. Reported next to the original tst-COMMON, never instead of it.

**German final audio on tst-COMMON / Simul-tst (2026-10-29).** Final audio = the TED intro cut and 2 s of trailing silence in one run (`simul_tst_common_trimpad2s`; BABEL `~/slurm_runs/de_fill_20261028`, group trimpad: `submit_trimpad.sh`, MetricX `metricx_de_fill.trimpad.tsv`, Gemma `gemma_trimpad/summary.tsv`). Simul-tst re-scores the same outputs against the monotonic GPT-5 references. Latency LongYAAL (computation-unaware), comparable only within the final run. This is what the results page shows as "final" since version 66.

| Final audio, original → final | tst-COMMON XCOMET | BLEU | LongYAAL (ms) | MetricX ↓ | Gemma | Simul-tst XCOMET | BLEU | LongYAAL (ms) | MetricX ↓ | Gemma | Talks starting in English (final) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ST | .894 → .908 | 24.5 → 25.9 | 1,275 → 1,298 | 2.88 → 2.43 | 65.8 → 69.8 | .919 → .931 | 40.8 → 43.0 | 1,438 → 1,364 | 2.40 → 1.88 | 68.8 → 73.1 | 0/27 |
| word-align | .884 → .888 | 20.1 → 23.3 | 1,018 → 1,096 | 4.63 → 3.31 | 53.9 → 62.5 | .909 → .914 | 32.9 → 38.0 | 1,130 → 1,139 | 4.31 → 2.78 | 55.1 → 65.8 | 1/27 |
| Hibiki | .919 → .913 | 26.7 → 26.9 | 3,161 → 3,169 | 2.20 → 2.32 | 72.9 → 72.4 | .940 → .938 | 44.2 → 43.4 | 3,349 → 3,248 | 1.74 → 1.75 | 75.0 → 75.0 | 0/27 |
| Simul-MuST-C | .767 → .873 | 8.2 → 22.4 | 17,948 → 1,815 | 8.01 → 3.46 | 29.4 → 60.9 | .805 → .908 | 11.3 → 33.7 | 12,107 → 1,888 | 7.48 → 2.63 | 29.2 → 67.0 | 0/27 |
| EAST | .870 → .878 | 22.0 → 22.4 | 1,866 → 1,246 | 3.50 → 3.31 | 59.9 → 61.4 | .902 → .903 | 32.3 → 32.4 | 1,687 → 1,340 | 2.78 → 2.69 | 64.5 → 65.5 | 0/27 |

EAST and Simul-MuST-C here are the models without the punctuation fix; on the page the punctuation-fixed retrains replaced them on 2026-10-30 (see "German EAST / Simul-MuST-C with the punctuation fix" below). Talks starting in English: `~/slurm_runs/tst_de_20261021/diag_trim_20261026/lang_check.py` on the final-run `instances.log` (English function-word share .006–.007; word-align .021).

- **The final audio removes the English start** (word-align 10 → 1 of 27 talks, Simul-MuST-C 6 → 0), so Simul-MuST-C recovers (tst-COMMON XCOMET .767 → .873, latency 17.9 → 1.8 s) and word-align gains on BLEU, MetricX and Gemma. ST also gains (Gemma +4.1 / +4.4).
- **Ranking:** Hibiki and ST are first and second on every metric on both sets; Hibiki is at 2.4× ST's latency. Word-align, EAST and Simul-MuST-C are close to each other (Simul-tst Gemma 65.8 / 65.5 / 67.0).
- **ACL + 2 s (the final audio of ACL):** Hibiki's MetricX / Gemma, scored with this batch: 3.08 / 67.1 (ST 3.25 / 63.3, word-align 3.37 / 60.4).

Replaced on the page by the final run (kept here). Separate + 2 s run (`simul_tst_common_pad2s`, Hibiki's run cancelled) and intro cut only (`simul_tst_common_trimdiag`), XCOMET / BLEU / LongYAAL / MetricX / Gemma:

| System | tst-COMMON + 2 s | tst-COMMON intro cut | Simul-tst + 2 s | Simul-tst intro cut |
|---|---|---|---|---|
| ST | .907 / 25.6 / 1,230 / 2.44 / 69.6 | .904 / 25.5 / 1,237 / 2.50 / 69.6 | .931 / 42.2 / 1,400 / 1.95 / 72.7 | .930 / 42.7 / 1,383 / 1.94 / 72.5 |
| word-align | .866 / 18.8 / 1,256 / 5.06 / 50.3 | .896 / 24.0 / 1,010 / 2.69 / 65.7 | .898 / 30.9 / 1,240 / 4.45 / 53.1 | .919 / 39.8 / 1,085 / 2.18 / 68.7 |
| Hibiki | — | .915 / 26.9 / 3,104 / 2.23 / 72.6 | — | .938 / 43.7 / 3,240 / 1.75 / 74.9 |
| Simul-MuST-C | .763 / 10.8 / 28,061 / 7.78 / 33.7 | .876 / 22.3 / 739 / 3.44 / 60.7 | .802 / 15.5 / 19,015 / 7.30 / 33.7 | .910 / 33.3 / 746 / 2.61 / 66.9 |
| EAST | .874 / 22.1 / 1,255 / 3.29 / 61.1 | .881 / 22.6 / 1,267 / 3.22 / 61.9 | .904 / 32.6 / 1,444 / 2.64 / 65.6 | .908 / 33.0 / 1,344 / 2.60 / 66.1 |

The separate + 2 s run is not used: its tst-COMMON shifts (ST .894 → .907, word-align .884 → .866) come from how many talks start in English during the intro music, which differs between two runs of the same model (word-align 10 → 12 talks), not from the silence.

- **Hard set:** ST is best on every metric; sense .616 vs word-align .429 and Hibiki .545.

- **Matched latency:** word-align at 1920 ms (110 ms slower than ST at 960) still trails on the hard set (sense −.134, MetricX +.45). On ACL the two tie (XCOMET .898 vs .895, MetricX 2.97 vs 3.05): ST's general-set lead at 960 ms is latency, as in Chinese.

- **Hibiki** has the best ACL / tst XCOMET at 2.3–2.5× ST's latency; on the hard set it truncates (output 0.75 × reference, 21 empty).

- **Word-cut fix:** the consensus timing step cut chunks inside words and before commas; SimulEval joins chunks with a space ("wundersch önen", "betonte , dass"). Moving cuts to spaces raised ST hard-set XCOMET .901 → .920 at the same latency.

- **XCOMET under-weights a wrong German sense** (−.08 per item vs −.165 in Chinese); MetricX does not (+2.6 vs +3.1). Read the hard set by sense and MetricX.

- **Significance** (paired sign-flip, Holm over 14 tests): ST 960 vs word-align 960 on the hard set — sense, XCOMET, COMET-22 p < .01, MetricX p = .026; vs word-align 1920 — sense p < .001, COMET-22 p = .001, XCOMET p = .039, MetricX p = .054; vs Hibiki — sense p = .10, the other three p < .001. ACL sentence MetricX: vs word-align 960 p < .001, vs word-align 1920 p = .54 (tie). Items are treated as independent, so p is slightly optimistic.

- **Why EAST / Simul-MuST-C look fine on the German hard set but not the Chinese one:** sense is like word-align in both languages (de .433 / .469 vs .429; zh .410 / .419 vs .446). The Chinese XCOMET gap is form, not sense: on items where both they and word-align get the sense right, they trail word-align by XCOMET −.084 / −.071 in Chinese but −.004 / −.002 in German. English word order is far less wrong in German (postnominal relative clauses, sentence-final time / place), and German XCOMET barely penalizes what is wrong; MetricX still does (+.52 / +.44 on the same items, +16–21 % overall, as in Chinese). Simul-MuST-C fails on tst-COMMON (TED intro music, see below).

- **Seed test:** word-align seed 1 ≈ seed 42 (ACL .861 vs .872, hard set .895 vs .900, MetricX 3.03 vs 2.75). Its English output on tst-COMMON stays (English function-word share .042 vs .052; ST .022, Hibiki .006), so in German it is not a one-run accident.

- **Why tst-COMMON breaks some systems:** 26 of 27 talks open with ~16 s of intro music. Systems whose training data has almost no long runs of empty steps start in English on the music and stay in English for the talk (training rows with ≥ 8 empty steps → talks starting in English: word-align 1 → 10/27, Simul-MuST-C 3 → 6/27, ST 87 → 1/27, EAST 169 → 0, Hibiki 668 → 0). Cutting the intro removes it (word-align seed 1: 16/27 → 1/27); its low tst latency was partly from echoing English.

- **No overlap** between the hard set and the training data (0 shared sources / references / audio, max Jaccard .30, no shared 8-grams, all 111 test lemmas absent from training).

### German EAST / Simul-MuST-C with the punctuation fix (2026-10-30)

Haoling 2026-10-29: the same pipeline in all three languages, so German EAST and Simul-MuST-C get the original pipeline's punctuation fix (German marks), as Chinese and Japanese had, are retrained with one seed and are scored on every set. Systems `de_v4_12p5k_eastpunct` / `de_v4_12p5k_simulmustcpunct` (exports `gigaspeech-de-hard-v4-12p5k-{eastpunct,simulmustcpunct}-m1-s-bsz4-empty_turn_end_w0.2/v0-*-hf`). Launcher BABEL `~/slurm_runs/east_salami_de_20261025/launch_de_punct.sh`; talk MetricX / Gemma in `~/slurm_runs/de_fill_20261028` group punct (`fill_de.py`, `gemma_punct/`), collected by `gather_punct_de.sh` (job 10990940, log `logs/gather_punct_de_10990940.out`); hard set in `faa_de_20261021` / `faa_de_pad2s_20261027` (`faa_de_scores_seg960.tsv`), Gemma in `gemma_judge_20261027/outputs` and `pad2s/outputs`. These rows replace the unfixed ones on the results page since version 72; the unfixed rows are kept here.

XCOMET / BLEU / latency (ms; LongYAAL on talks, YAAL on the hard set) / MetricX ↓ / Gemma, unfixed → punct:

| Set | EAST unfixed | EAST punct | Simul-MuST-C unfixed | Simul-MuST-C punct |
|---|---|---|---|---|
| ACL | .857 / 25.2 / 1,541 / 4.07 / 59.1 | .861 / 27.2 / 1,525 / 4.07 / 58.8 | .865 / 25.8 / 1,738 / 3.88 / 59.4 | .864 / 26.2 / 1,539 / 3.95 / 59.7 |
| ACL + 2 s | .860 / 25.2 / 1,488 / 4.10 / 57.9 | .864 / 26.2 / 1,538 / 4.03 / 58.9 | .865 / 26.7 / 1,783 / 3.94 / 59.2 | .867 / 26.3 / 1,536 / 3.96 / 58.9 |
| tst-COMMON original | .870 / 22.0 / 1,866 / 3.50 / 59.9 | .876 / 23.8 / 1,611 / 3.24 / 61.9 | .767 / 8.2 / 17,948 / 8.01 / 29.4 | .731 / 6.2 / 6,711 / 9.17 / 27.1 |
| tst-COMMON final | .878 / 22.4 / 1,246 / 3.31 / 61.4 | .882 / 23.9 / 1,166 / 3.12 / 63.1 | .873 / 22.4 / 1,815 / 3.46 / 60.9 | .891 / 23.6 / 1,256 / 3.07 / 63.1 |
| Simul-tst original | .902 / 32.3 / 1,687 / 2.78 / 64.5 | .907 / 35.8 / 1,623 / 2.56 / 66.6 | .805 / 11.3 / 12,107 / 7.48 / 29.2 | .770 / 10.3 / 8,220 / 8.54 / 28.8 |
| Simul-tst final | .903 / 32.4 / 1,340 / 2.69 / 65.5 | .907 / 35.4 / 1,276 / 2.57 / 66.8 | .908 / 33.8 / 1,888 / 2.63 / 67.0 | .916 / 35.3 / 1,332 / 2.51 / 67.4 |
| Hard set (224) | .890 / 41.2 / 1,454 / 3.33 / 60.8 | .880 / 40.5 / 1,497 / 3.48 / 61.7 | .899 / 42.8 / 1,664 / 3.20 / 64.8 | .903 / 44.3 / 1,650 / 3.06 / 65.5 |
| Hard set + 2 s | .888 / 42.2 / 512 / 3.29 / 61.8 | .877 / 41.8 / 537 / 3.59 / 61.1 | .896 / 43.4 / 729 / 3.23 / 63.6 | .895 / 44.0 / 694 / 3.13 / 62.7 |

Hard-set sense correct, unfixed → punct: EAST .433 → .446 (+ 2 s .482 → .460), Simul-MuST-C .469 → .478 (+ 2 s .446 → .446). Talks starting in English (`lang_check.py` on `instances.log`): on the original tst-COMMON EAST 0 → 0 of 27, Simul-MuST-C 6 → 13 of 27 (English function-word share .121 → .222); on the final audio 0 of 27 for both.

- **Talks, final audio:** the fix helps both a little: tst-COMMON XCOMET EAST +.004, Simul-MuST-C +.018; MetricX −.19 / −.40; Gemma +1.7 / +2.2. Simul-MuST-C's latency also drops (tst-COMMON 1.8 → 1.3 s).
- **ACL:** BLEU rises (EAST +2.1, Simul-MuST-C +0.5); XCOMET, MetricX and Gemma do not move (within .004 / .07 / 0.3), so the ACL gain is mostly punctuation matching the references.
- **Hard set:** no clear change for Simul-MuST-C (original: MetricX −.14, Gemma +0.7; + 2 s: MetricX −.10, Gemma −0.9). EAST is a little worse on XCOMET and MetricX (original −.010 / +.15, + 2 s −.011 / +.30), with Gemma +0.9 / −0.7.
- **Original tst-COMMON:** Simul-MuST-C still starts in English on the intro music (13 of 27 talks). The count moves between runs of the same kind of model (word-align 10 vs 12 talks in two runs), so this is the intro-music problem, not the fix; the final audio removes it.
- **Ranking does not change:** ST is first among the systems at ST-like latency on every set. On the final talk audio Simul-MuST-C now ties word-align (tst-COMMON XCOMET .891 vs .888, Gemma 63.1 vs 62.5; Simul-tst .916 vs .914) at higher latency (1.26 vs 1.10 s); on ACL word-align stays ahead (.872 vs .864, MetricX 3.63 vs 3.95); on the hard set Simul-MuST-C has the higher sense (.478 vs .429) and Gemma (65.5 vs 63.7) but worse MetricX (3.06 vs 2.75) at 330 ms more latency.
- **Ops:** the first final-audio tst-COMMON inference of Simul-MuST-C-punct slowed down on babel-s9-32 (about 1,000 s per talk). A second copy on a link directory (`...-hf-run2`) finished first (2 h 18 min, 27 / 27 talks), and its output was moved into the export. The cancelled run's partial output is kept as `evaluation/simul_tst_common_trimpad2s/en-de/seg960_partial_s9-32`.

## Chinese v3c and ablations

| System | ACL 60/60 | Simul-tst | RealSI | Hard-222 | Control |
|---|---|---|---|---|---|
| ST | 2.80 | 2.15 | 3.61 | 2.67 | 1.98 |
| WT | 2.96 | 2.27 | 3.85 | 2.85 | 2.24 |
| unitref | 2.84 | 2.21 | 3.81 | 3.50 | 2.19 |
| WA-hold | 3.07 | 2.37 | 4.12 | 3.36 | 2.43 |
| word-align | 3.01 | 2.39 | 4.22 | 3.81 | 2.74 |
| Hibiki | 2.96 | 2.13 | 4.14 | 5.90 | 6.76 |
| EAST (+punct fix) | 4.22 | 3.20 | 5.42 | 4.72 | 2.97 |
| Simul-MuST-C (+punct fix) | 3.84 | 2.75 | 4.78 | 4.01 | 2.56 |
| unitfree5 | 5.34 | 5.27 | 8.19 | 4.83 | 3.07 |

MetricX-24 hybrid XL, reference mode (source + hypothesis + reference; 0–25, lower is better), 960 ms. Main sets from the resegmented outputs; hard set on the cleaned 222 items with the 15 edited references re-scored; control set 100 items. unitref is the other session's reference-based unit-segmentation system; unitfree5 is its reference-free variant (its talk-set and hard-set MetricX added 2026-10-29: final_fill_20261029, same model, NFKC). How to read it: the scale follows MQM error weights (about 1 point per minor error, 5 per major error), so 2–3 ≈ a couple of minor errors per sentence and 5–6 ≈ one major error; the old GigaSpeech data filter kept rows ≤ 3.0. RealSI is higher for everyone (spoken interpretation audio, long-form resegmentation); Hibiki's hard / control scores are high because of its truncations.

**Gemma on v3c (2026-10-29, final_fill_20261029; same judge and prompt as v4):**

| System | ACL 60/60 | Simul-tst | RealSI | Hard-222 |
|---|---|---|---|---|
| ST | 75.86 | 77.45 | 69.42 | 75.63 |
| WT | 73.73 | 75.74 | 67.70 | 74.37 |
| WA-hold | 72.77 | 74.86 | 65.20 | 70.59 |
| word-align | 71.95 | 74.00 | 64.50 | 65.06 |
| Hibiki | 74.59 | 77.54 | 63.71 | 52.92 |
| Simul-MuST-C (+punct fix) | 59.89 | 67.83 | 56.72 | 60.91 |
| EAST (+punct fix) | 56.21 | 63.77 | 52.34 | 56.11 |
| unitfree5 | 48.15 | 47.25 | 39.01 | 58.12 |

Same ranking as XCOMET: ST first or tied (Hibiki 77.54 vs 77.45 on Simul-tst), WT close behind, unitfree5 last on the talks.

### Hard ambiguity set (cleaned, 222 items) and control set (100)

Hard set = the cleaned 222-item version (cue ≤ 6 s; 15 references corrected and re-scored). Sense correct = the first rendering of the ambiguous word uses the intended sense (word-list match); wrong = it uses the competing sense; none = neither sense's word list appears (synonym outside the list, omitted, or truncated), so correct + wrong + none = 1. Written before cue = that first rendering is emitted before the cue word has been heard (share of all 222 items). Correct after cue = correct sense AND emitted after the cue. Truncated = output shorter than 0.7 × reference characters. Paired sign-flip test vs ST: word-align XCOMET −.062 and sense −.252 (both p < .001); Hibiki XCOMET −.140 (p < .001), sense −.041 (p = .30).

### Problems: punctuation in the LLM-written baselines (Simul-tst, 960 ms)

| Output | Marks per 100 chars | Sentences ending in 。？！ | 。？！ inside a sentence per 100 chars ↓ |
|---|---|---|---|
| reference | 9.1 | 94 % | 0.10 |
| ST | 9.4 | 69 % | 0.52 |
| word-align | 9.6 | 70 % | 0.56 |
| Simul-MuST-C | 2.6 | 25 % | 0.49 |
| Simul-MuST-C (+punct fix) | 6.1 | 72 % | 0.96 |
| EAST | 5.7 | 75 % | 0.82 |
| EAST (+punct fix) | 6.6 | 77 % | 0.90 |
| unitfree5 | 8.3 | 77 % | 0.80 |

Counted over the 2,853 resegmented sentences (instances.resegmented.jsonl, prediction vs reference). Marks = ，。？！、；：and their ASCII forms. Every streaming output has some full stops inside a reference sentence (resegmentation cuts at the reference boundaries), so compare against ST / word-align (0.52–0.56), not against the reference. ACL 60/60 shows the same pattern: marks per 100 chars reference 6.9, ST 7.3, Simul-MuST-C 1.9 (+fix 4.8), EAST 4.6 (+fix 5.2), unitfree5 6.7; inner full stops ST 0.23, Simul-MuST-C +fix 0.59, EAST +fix 0.38, unitfree5 0.42.

### 1 · Simul-MuST-C: punctuation missing; the fix adds full stops mid-sentence

Its targets carry almost no punctuation: 2.6 marks per 100 characters against 9.1 in the reference, and only 25 % of sentences end in a full stop. The original pipeline's fix (fix_llm_raw) brings the count up to 6.1, but it puts sentence-final marks inside sentences more often than any other system (0.96 per 100 characters, ST 0.52).

**Source #1755**

So they survived or they failed together, which means that if a community was very successful, all the individuals in that community were repeated more, and they were favored by evolution.

**Reference**

所以他们一起生存或一起失败,这意味着如果一个社区非常成功,那个社区的所有个体都会更多地被重复,并且他们受到进化的青睐。

**Simul-MuST-C**

所以它们幸存了下来或者它们共同失败了␣这意味着如果社区非常成功␣该社区中的所有个体都被复制得更多␣并且被进化所青睐␣

**+ fix, #607**

这些都是选择。你的孙辈或他们的孙辈将要拥有在他们面前。 (source: These are choices that your grandchildren or their grandchildren are going to have before them.)

### 2 · EAST: too few marks, and full stops inside sentences

5.7 marks per 100 characters (reference 9.1), and 0.82 sentence-final marks inside a sentence per 100 characters. The punctuation fix moves the count to 6.6 but makes the inner full stops slightly more frequent (0.90).

**Source #1253**

It was running the bankruptcy last fall because they were hacked into.

**Reference**

它正在宣告破产,在去年秋天,因为他们被黑客入侵了。

**EAST (+fix)**

它正在运营破产去年。秋天因为他们被黑客入侵了␣

The full stop splits "last fall" (去年 / 秋天), no comma anywhere, and no final mark. EAST without the fix gives the same split: 它正在管理破产去年。秋天因为他们被黑客入侵到.

### 3 · unitfree5: the right number of marks, but full stops at unit boundaries

Its mark count is close to the reference (8.3 vs 9.1), so it is not missing punctuation. The marks are in the wrong places: 0.80 sentence-final marks inside a sentence per 100 characters (ST 0.52), at the boundaries of its interpreting units.

**Source #125**

In a split second, I lost all sensation and movement below my pelvis.

**Reference**

在一瞬间,我失去了所有的感觉和骨盆以下的运动能力。

**unitfree5**

在瞬间。我失去所有感觉和运动在我骨盆以下。

The comma after the opening phrase becomes a full stop. Same pattern in #1755: …所有的个体在那个社区。被重复更多…

Highlighted: 。 a full stop the reference does not have there; ␣ where the reference has a mark and the output has none. All outputs are the 960 ms test outputs of the v3c-trained models.

### Takeaways

- **ST vs word-align**: higher quality on every test set at similar latency (ACL .784 vs .764, Simul-tst .849 vs .830, RealSI .726 vs .693); on the hard set it gets the ambiguous word's sense right far more often (.667 vs .414).

- **ST vs Hibiki**: equal or better quality at less than half the latency (ACL 1.9 s vs 5.1 s); on the hard set Hibiki truncates 74 of 222 items, ST 1.

- ST has the best hard-set XCOMET (.819) and the best sense accuracy (.667).

- **WA-hold** (word-align held until the detection settled_chunk): barely above word-align on the main sets and well below ST; on the hard set sense .541 vs ST .667 — waiting alone does not give ST's gain.

- **EAST / Simul-MuST-C** (reproduced with the Qwen3.6 translator config, paper prompts, no QE filter as in the papers): last on every set. Their targets are the LLM's own monotone (English-order) translations, not the reference. The rows shown use the original pipeline's punctuation fix (fix_llm_raw); before the fix: EAST ACL / Simul-tst / RealSI .695 / .780 / .615, hard .666, control .787; Simul-MuST-C .701 / .790 / .636, hard .697, control .815. The fix helps Simul-MuST-C (+.017 to +.026) and barely moves EAST.

- **MetricX** ranks the systems the same way as XCOMET: ST lowest (best) on ACL, RealSI, hard-222 and control; Hibiki ties it on Simul-tst (2.13 vs 2.15).

- **unitfree5** (SimulSense-style interpreting units without a reference; another session's baseline; **dropped 2026-10-30** (Haoling: its source paper is not publicly released, so it is not a baseline for our paper; numbers kept here as history)): the lowest quality on every set (ACL .650, Simul-tst .691, RealSI .503, hard .677) at the lowest latency (1.16–1.26 s). Its targets keep English word order and often read as word-by-word Chinese (repeated pronouns, untranslated words); hard-set sense .405, about word-align's .414.

- One latency point per system: this shows who wins at 960 ms, not full quality–latency curves.

## Japanese (en→ja)

- **Training set:** 12,500 rows, 1,868 words (v4 Japanese hard set, frozen 2026-10-26); the three systems use the same clips in the same order.

- **ST vs word-align:** at almost the same latency (LongLAAL 2.25 vs 2.39 s), ST is higher on every quality metric: XCOMET +.039, BLEU +2.0, chrF +2.7.

- **ST vs Hibiki:** ST has the higher XCOMET (.773 vs .759) and chrF; Hibiki has the higher BLEU (+2.0) at about 3× ST's latency (7.0 s) and has 2 empty outputs.

- **Only ACL 6060 and the hard set have Japanese references**, so there are no Japanese tst-COMMON or RealSI numbers. One training run per system, no significance test yet. Latency is computation-unaware (CU), in characters.

- **Japanese hard set (216 items):** the same English and audio as the Chinese cleaned 222. The Japanese references come from blind translation plus a Japanese sense list per word (12 agents), followed by an independent review (6 agents). The review dropped 6 neutral items, and every kept reference scores "correct". SimAlign: 204 of 216 are must-guess for word-align (FAA_P_012 has one SimAlign error and is kept). Haoling chose to keep the 216 and not extend the set with new English (2026-10-28). Run: BABEL `~/slurm_runs/faa_ja_20261028` (orig + `pad2s`, the Chinese padded wavs). Gemma: `gemma_judge_20261027/ja{,_pad2s}` (job 10971664). Scripts reviewed.

| Japanese hard set (216), original → + 2 s | XCOMET | BLEU (ja-mecab) | MetricX ↓ | COMET-22 | Sense correct ↑ | Sense wrong | Sense none | Written before cue ↓ | Correct after cue | Truncated | Gemma mean (SD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ST | **.802** → **.806** | **38.2** → **38.7** | **4.89** → **4.64** | **.879** → **.888** | **.560** → .537 | .306 → .319 | .134 → .144 | .602 → .630 | .255 → .208 | 7 → 2 | **67.6** (21.6) → **69.5** (19.7) |
| word-align | .759 → .768 | 36.2 → 36.6 | 5.50 → 5.55 | .869 → .872 | .431 → .375 | .444 → .463 | .125 → .162 | .838 → .819 | .032 → .019 | 3 → 2 | 62.0 (21.2) → 61.6 (19.3) |
| Hibiki | .617 → .793 | 27.0 → 37.4 | 9.17 → 5.12 | .753 → .861 | .542 → **.704** | .213 → .162 | .245 → .134 | .278 → .231 | .440 → .597 | 106 → 26 | 44.2 (26.8) → 67.2 (24.7) |

YAAL in ms over characters: original ST 2,408, word-align 1,883, Hibiki 4,439; padded 1,465 / 1,016 / 3,592 (compare the padded latency only within the padded run). Truncated = output shorter than 0.7 × reference characters. Gemma mean on items with the correct / wrong / missing first sense word, original: ST 78.1 / 53.6 / 55.8, word-align 76.4 / 49.3 / 57.3, Hibiki 51.6 / 43.2 / 28.7.

- **Japanese ACL 6060 (2026-10-29):** Gemma ST 68.95, Hibiki 67.92, word-align 63.41; final audio (+ 2 s) XCOMET / MetricX / Gemma: ST .767 / 4.39 / (Gemma finished 2026-10-30, value not recorded here), Hibiki .750 / 4.91 / 66.6, word-align .732 / 5.05 / 62.6. Simul-MuST-C ACL XCOMET .578 / .570, MetricX 7.84 / 7.93 (far below word-align; the cause is English word order, see the Japanese Simul-MuST-C bullet below). Japanese Simul-tst (GPT-5 monotonic references) word-align: XCOMET .789 / .785 (original / final), MetricX 4.83 / 4.90, LongLAAL 2,430 / 2,272 ms; the other systems are in the Simul-tst bullet below (all finished by 2026-10-30).
- **Chinese Simul-tst on the final audio (2026-10-29, simul_tst_common_final), XCOMET / BLEU / LongLAAL / MetricX / Gemma:** Hibiki .843 / 41.3 / 3,911 / 2.30 / 75.3; ST .840 / 42.9 / 1,556 / 2.23 / 76.4; word-align .829 / 41.8 / 1,264 / 2.47 / 73.6; Simul-MuST-C .797 / 47.9 / 1,459 / 2.84 / 66.6; EAST .786 / 46.3 / 1,202 / 3.03 / 64.6. Same ranking as the original audio; the intro cut mostly lowers latency.
- **Japanese Simul-tst (GPT-5 monotonic references), original → final:** Hibiki .819 → .813 (Gemma 66.5 → 65.6, LongLAAL 5,747 → 5,818), ST .816 → .818 (66.2 → 66.7, 2,172 → 2,064), word-align .789 → .785 (61.1 → 61.1, 2,430 → 2,272), Simul-MuST-C .684 → .681 (MetricX 6.29 → 6.30).
- **Why Japanese Simul-MuST-C scores low (corrected 2026-10-29 23:30): English word order, not punctuation.** The first guess (10:10) was the missing punctuation (training targets 3.8 marks per 100 characters, aligned outputs such as 「めの誤差分析…」). With the punctuation fix the outputs have punctuation but the scores do not rise (next bullets). The targets are translated chunk by chunk in English order, so the verb comes before its object (EAST-punct ACL: 「BPE埋め込みは改善するようですF1スコアで」, 「今日、私は話します動機についてこの研究の」), which is ungrammatical in Japanese (verb last) but reads fine in Chinese.
- **Why Japanese Simul-tst BLEU shows no Salami advantage (2026-10-30):** the references keep the Salami chunk order far less often than the Chinese ones. Final reference = joined chunks (punctuation and spaces removed): Chinese GPT-4o 78.1 % of 2,853 sentences (every chunk in order 80.0 %, mean character similarity .958), Japanese GPT-5 39.5 % (40.6 %, .833); GPT-5 moves the verb to the end (「私は / 打ちのめされました / 嫉妬で」 → 「私は嫉妬で打ちのめされました。」). So English-order Simul-MuST-C / EAST outputs miss the Japanese references (BLEU 27.0 / 24.8 vs ST 28.7), while in Chinese they match them (46.6 / 44.8 vs 42.2). Japanese BLEU (ja-mecab words) is on a lower scale than Chinese BLEU (characters); compare BLEU only within a language. Files: `data_synthesis/simul_tst_common/Simul-LLM.{sep.zh,zh}` and `ja_build_20261029/Simul-LLM.{sep.ja,ja}`.
- **Japanese EAST / Simul-MuST-C with the punctuation fix (2026-10-29, ja_eastpunct / ja_simulmustcpunct; `punct_sync_lang.py` "ja", the Chinese fix step by step with Japanese marks; one seed).**
  - Punctuation check (`~/slurm_runs/east_salami_ja_20261029/punct_diag_ja.py` → `punct_diag_ja.txt`): training-target marks per 100 characters EAST 4.23 → 4.68, Simul-MuST-C 3.77 → 4.59. Output sentences ending in 。？！ (ACL + 2 s / Simul-tst): unfixed Simul-MuST-C .18 / .17, EAST-punct .62 / .66, Simul-MuST-C-punct — / .70, ST .86 / .80; output marks per 100 characters 1.4–1.9 → 3.4–4.5 (references 5.4 / 6.9).
  - Scores, XCOMET / BLEU / LongLAAL or YAAL ms / MetricX / Gemma (chrF on the talks):
    - EAST-punct: ACL .581 / 23.4 / 1,575 / 7.51 / 39.4 (chrF 34.7); ACL + 2 s .576 / 23.6 / 1,568 / 7.56 / 39.4; Simul-tst .691 / 24.8 / 1,685 / 6.06 / 49.3; Simul-tst final .699 / 24.6 / 1,514 / 5.99 / 50.1; hard set .618 / 27.4 / 1,756 / 7.29 / 49.1 (sense .412, before cue .829); hard + 2 s .643 / 28.7 / 900 / 6.90 / 50.3 (sense .417).
    - Simul-MuST-C-punct: ACL .550 / 23.1 / 1,720 / 7.95 / 37.1 (chrF 35.8); ACL + 2 s .563 / 24.7 / 1,786 / 7.70 / 38.7; Simul-tst .708 / 27.0 / 1,775 / 5.69 / 51.9; hard set .670 / 29.0 / 1,949 / 6.46 / 53.6 (sense .407, before cue .856). hard + 2 s .672 / 29.4 / 1,111 / 6.57 / 53.4 (sense .398, before cue .796; page v68). Simul-tst final: restarted after the babel-w9-28 hang (2026-10-29 22:27, resubmit_sm_punct_ja 10985882), preempted once, finished 27/27 talks at 05:18 on 10-30 but requeued at exit (output checked: 27 unique talks, 0 empty; backup seg960.done_20261030), so the requeued job was cancelled and its scoring released: Simul-tst final .703 / 26.6 / 1,620 / 5.77 / 51.5 (chrF 34.6; page v69). All Japanese EAST / Simul-MuST-C punct cells are now on the page.
  - Target timing of the training data (checked 2026-10-30; `east_salami_ja_20261029/profile_ja_punct.txt`, `ambiguity_v3_20261010/profile_targets.py`, 12,359 shared rows; last = share of characters written in the final step, first = first write as a share of the steps, centroid = character-weighted mean step). EAST-punct last .236 / first .094 / centroid .520, Simul-MuST-C-punct .285 / .199 / .559, word-align .386 / .052 / .583. The Chinese v4 punct data (`east_salami_v4_20261021/profile_v4.txt`) are almost the same: EAST .229 / .097 / .517, Simul-MuST-C .256 / .186 / .547. So the Japanese baselines are not late or end-heavy, and their low quality is word order (above), not timing. The punctuation fix leaves the timing unchanged (`profile_ja.txt` within .001). Japanese word-align holds much more to the end than Chinese / German word-align (last .386 vs .208 / .153, centroid .583 vs .496 / .470): verb-final Japanese makes it wait for the English verb. Simul-MuST-C kept 12,361 of 12,500 rows (Chinese 12,487, German 12,463).
  - Unfixed Simul-MuST-C, the rows replaced on the page (v67): ACL .5775 / 25.66 / 1,989 / 7.843 / 38.90 (chrF 37.04); ACL + 2 s .5702 / 25.67 / 2,055 / 7.934 / 37.90 (chrF 36.72); Simul-tst .6842 / 24.74 / 1,920 / 6.290 / 48.49 (chrF 33.58); Simul-tst final .6814 / 24.60 / 1,769 / 6.301 / 48.18 (chrF 33.47); hard set .6792 / 28.85 / 1,968 / 6.517 / 53.40; hard + 2 s .6722 / 29.63 / 1,128 / 6.520 / 53.78. So unfixed → fixed Simul-MuST-C: XCOMET ACL −.028, ACL + 2 s −.007, Simul-tst +.024, hard set −.009; sense unchanged (.407). German, for comparison (German session): the fix moved German EAST XCOMET by +.004 to +.006 and BLEU by +1.5 to +3.5.
- **Japanese Simul-MuST-C (2026-10-29, east_salami_ja_20261029; Qwen3.6 SALAMI targets in Japanese, the LLM's own punctuation, one seed):** hard set original / + 2 s: XCOMET .679 / .672, BLEU 28.9 / 29.6, MetricX 6.52 / 6.52, COMET-22 .848 / .849, sense correct .407 / .407 (wrong .435 / .426, none .157 / .167), written before cue .815 / .810, correct after cue .028 / .023, truncated 4 / 2, YAAL 1,968 / 1,128 ms, Gemma 53.4 (SD 20.4) / 53.8 (SD 19.8): like word-align on sense, below it on quality. Japanese EAST: the first training failed on a wandb start-up timeout and was resubmitted; its fixed (punct) rows are below. ACL final audio (+ 2 s) XCOMET: ST .767, Hibiki .750, word-align .732 (original .773 / .759 / .734).

- **ST beats word-align on the Japanese hard set** at similar latency: XCOMET +.043, sense correct +.129, Gemma +5.6. word-align writes the ambiguous word before the cue in 84 % of items (ST 60 %).

- **Hibiki truncates on the original audio**: 106 of 216 outputs are cut short and 9 are empty, so its XCOMET is .617 and its Gemma 44.2, even though its sense is close to ST's (.542). With 2 s of silence it finishes most outputs. It then has the best sense (.704), but its XCOMET (.793) and Gemma (67.2) stay below ST (.806 / 69.5), at 2.4× ST's latency.

- ACL 6060 MetricX (2026-10-29, final_fill_20261029): ST 4.30, Hibiki 4.64, word-align 5.00 (Japanese scale is higher than Chinese). ACL Gemma and the final-audio ACL / Simul-tst runs finished by 2026-10-30 (rows above).

## Hibiki hard-set truncation is not the 30-token cap (2026-10-30)

The agent (`scripts/infer/infinisst_omni.py`) calls the model once more after the source ends (at most 30 new tokens) and
then finishes the output. Check on the cleaned 222, 960 ms (BABEL `slurm_runs/wa_ablations_v4_20261030/hibiki_cap_check.py`,
job 10992462; reviewed by a separate agent; truncation count reproduces the official 81):

| system, audio | truncated | final-call tokens (truncated) | owed chars at speech end (truncated, median) | final write ends a sentence (truncated) |
|---|---|---|---|---|
| v4 Hibiki, original | 81 | 0: 13, 1-9: 57, 10-19: 11, none >= 28 | 21 (30 tokens ~ 42 chars; 0 / 81 owe more) | 0 / 81 |
| v4 Hibiki, + 2 s | 5 | 0: 1, 1-9: 4 | 33 | 0 / 5 |
| v4 ST, original | 0 | (all rows: 2 / 222 at >= 28) | – | – |
| v4 word-align, original | 2 | 0: 1, 1-9: 1 | 30 | 1 / 2 |

- The model stops early in its last call although the owed text fits: it behaves as if more speech were coming.
  Same finding as the 2026-10-06 check on the old Hibiki (RUN_BOARD §20, `final_step_check.py`): the shared inference
  never signals the end of input; the Hibiki paper adds an explicit end-of-input token.
- With + 2 s the model writes during the silence (median 12 chars) and truncations fall 81 -> 5.
- Paper: analysis "Hibiki truncates at the end of the input" states this (Chinese only; German / Japanese not checked).
- Verified against the Hibiki paper (arXiv 2502.03382 §4.5, §4.2) and kyutai-labs/moshi `run_inference.py`: at the end of
  the input it sends an input EOS (all audio codebooks = 2048), then feeds silence frames and samples until the model's own
  text EOS (an EOS before the input ends is ignored). Our shared inference does neither: one final call, then close.

## Early writes of ST on the v4 zh release (2026-10-30, paper draft; the paper now targets ACL 2027)

Script `~/slurm_runs/signif_v4_20261030/earlywrite_v4.py` (BABEL; reviewed, run 10994576, same numbers as run 1 10994502). Release
`/data/group_data/li_lab/haolingp/data_synthesis/hard_ambiguity_v4/zh`, detection lists `wa_ablations_v4_20261030/v4_list_settled.tsv`.
12,493 of 12,500 rows have the intended sense string in the reference (7 dropped).

- Detection: planned word listed in 84.6 % of rows; of listed rows the settled chunk is before the cue 12.5 %, at 70.6 %, after 16.8 %, never 0.1 %.
  As shares of all rows: not listed 15.4 %, settled before the cue 10.6 %.
- Targets write the intended sense before the cue chunk: ST 28.6 % (near 17.5 %, far 44.4 %), word-align 96.8 %, Hibiki 35.9 % (near 13.6 %, far 67.6 %).
- ST early rows (3,575): not listed 36.2 %, settled before the cue 29.4 % (together 65.6 %), cue in a later sentence 14.4 % overlapping /
  10.0 % after the detection buckets. Cue in a later sentence: 558 rows, ST early in 515 (92.3 %).
- Models on the cleaned hard set (222, 960 ms, before the cue word ends): ST 59.5 % (near 48.6 %, far 69.6 %), word-align 86.9 %
  (88.8 / 85.2 %), Hibiki 40.5 % (7.5 / 71.3 %). Only ST writes early clearly more often than its targets. Target and test rates use
  different grids (chunk vs ms) and cue gaps, so the comparison is indicative. Paper: analysis.tex "three reasons" paragraph.

## Sources
- [[2026-10-v3c-retrain-results]]
- retrain results page, versions up to 52 (2026-10-28)
- `CMU_research_SMT/archive/HANDOFF_2026-10-28_retrain_eval.md` §6 (job ids, run dirs, rescues)

## See also
- [[2026-11-hard-set-v6-pipeline]] — v5 vs v4 on the final audio (2026-11-18): v5 ST same XCOMET, 5-10 points lower sense on clean 222 → v6 rebuild
