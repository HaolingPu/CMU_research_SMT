---
title: Seed and decode noise - how much a score moves between runs
type: experiment
tags: [noise, seed, decode, talks, gemma, significance, latency, rho]
sources:
  - ../../ablation_composition_20261206/checks_20261209/ (README.md, FINDINGS.md)
  - ../../ablation_composition_20261206/checks_20261209/talk_seeds/ (talk_seed_table.py, results/)
  - ../../ablation_composition_20261206/report_UsilB/ (UsilB_report.md, Usillag0_report.md, LAG0_SAME_LATENCY_RULE.md)
  - ../../ablation_composition_20261206/ (report_UsilES/, report_Usillong/, report_Usilxl/, report_new4/)
  - ../../cache_ablation_20261214/REPORT_cache.md
  - ../../trunc_sentence_check_20261215/phase1_20261216/PHASE1_RESULTS.md
  - ../../v6s_arms_20261127/HIBIKI_SAME_LATENCY_RULE.md
  - ../../archive/HANDOFF_2026-10-28_retrain_eval.md (section 7, rho sweep)
  - ../../RUN_BOARD.md (row "ρ sweep zh v4")
  - experiments/2026-10-retrain-results-notes.md, experiments/2026-10-even-mix-method-comparison.md
created: 2026-12-13
updated: 2026-12-20
---

# Seed and decode noise: how much a score moves between runs

Paths are relative to `CMU_research_SMT/`. Chinese (en→zh), 960 ms chunks. Two kinds of noise matter:
- **Decode noise:** the same trained model, decoded again. Every eval samples (temperature 0.6, top-p 0.95, top-k 20;
  [[hibiki-baseline-vs-paper]]), so each eval is one draw.
- **Training noise:** the same data, trained again with another seed (`--seed N --data_seed N`).

**Short answer.**
- On the talks, one draw to the next moves Gemma by an SD of 1.20 (ACL), 0.13 (Simul-tst) and 0.83 (RealSI). The SD of a
  difference between two draws, the **noise unit**, is 1.70 / 0.18 / 1.17 Gemma and 46 / 25 / 19 ms LongYAAL.
- **The same seed is not the same draw.** After a GPU-type change or a resumed job, a rerun shares only 2-9 % of its sentences
  with the first run.
- **Sentence-level paired tests on talks are too optimistic.** Two draws of one model differ at p .003 on ACL.
- **Reading rule:** a talk gap counts as beyond the noise above 2.5 units. So an ACL gain must exceed about 4.3 Gemma, a
  RealSI gain about 2.9, a Simul-tst gain about 0.45 (2.5 x the unit, computed here).
- Not measured on v6: training noise, and (for most arms) the sentence sets' decode spread. A second decode ("draw 2") of the four
  sentence sets exists only for the phase-1 arms A, B and T (2026-12-16; partly scored on 2026-12-20, noise unit for the other arms
  still open; [[2026-12-single-sentence-pivot]]).

## The talk seed check (2026-12-09)

**Why** (`checks_20261209/README.md`). Talks are decoded with sampling. vLLM 0.19.1's `LLM()` defaults to seed 0, and the shared
agent passes no seed, so every shared talk eval used seed 0. Haoling 2026-12-09: "Yes, run both" (this check and Check 1 below).

**Design.**
- One model: arm Hsil (`v6f5sHsil_consensus_ST`, arm H's 12,000 rows + the silence rule).
- Three talk sets: ACL (468 sentences), Simul-tst (2,853), RealSI (346).
- Four draws: run 0 = the shared eval (seed 0); run 0r = seed 0 again; runs 1 and 2 = seeds 1 and 2. The seed goes in through
  a copy of the agent with `--vllm-seed`.
- Gemma job 11457759 (one RealSI loop left out in run 0r). Table: `talk_seeds/talk_seed_table.py` (review GO, md5 a4f71725)
  → `talk_seeds/results/talk_seed_table.txt`. Noise only: no reported arm score uses these runs.

**Spread per set** (`checks_20261209/FINDINGS.md`):

| set | Gemma 0 / 0r / 1 / 2 | SD, 3 seeds | SD, 4 draws | CV, 4 draws | noise unit (SD x √2) | LongYAAL 0 / 0r / 1 / 2 (ms) | LongYAAL SD | unit (ms) |
|---|---|---|---|---|---|---|---|---|
| ACL | 78.23 / 78.02 / 75.64 / 76.76 | 1.30 | 1.20 | 1.6 % | 1.70 | 1868 / 1838 / 1803 / 1799 | 32 | 46 |
| Simul-tst | 79.87 / 79.75 / 79.64 / 79.92 | 0.15 | 0.13 | 0.2 % | 0.18 | 1527 / 1537 / 1535 / 1498 | 18 | 25 |
| RealSI | 71.90 / 71.64 / 71.04 / 70.03 | 0.94 | 0.83 | 1.2 % | 1.17 | 1758 / 1778 / 1746 / 1755 | 14 | 19 |

- Other metrics, SD over 3 seeds: BLEU 0.28 / 0.18 / 0.45; the COMET column of `scores.tsv` .0074 / .0006 / .0050.
- Simul-tst is the steady set because it is large: 2,853 sentences against 468 and 346.

## The same seed does not give the same draw

Share of sentences with the same output as run 0 (`FINDINGS.md`):

| set | run 0r (seed 0 again) | run 1 | run 2 |
|---|---|---|---|
| ACL | 9.4 % | 8.3 % | 7.7 % |
| Simul-tst | 8.5 % | 9.1 % | 9.7 % |
| RealSI | 2.3 % | 1.2 % | 1.2 % |

- Run 0 ran on A6000 nodes. Run 0r ran on L40S, 6000Ada and A6000 (`talk_seeds/results/infer_nodes.tsv`).
- Simul-tst and RealSI were preempted and resumed. A resumed run starts vLLM's generator from the seed again at the talk where
  it resumes.
- ACL was not preempted in either run (A6000 vs L40S), and still only 9.4 % of sentences match. A different GPU type alone
  gives a new draw.
- So run 0r is a fourth independent draw.
- **Counter-example (cache ablation, 2026-12-15, `cache_ablation_20261214/REPORT_cache.md`):** a 60/30 rerun of Usil gave a fresh draw on
  ACL (40 of 468 sentences identical) and Simul-tst (280 of 2,853), but on RealSI it was byte-identical to the shared eval (10 of 10 talks).
  So a same-seed rerun is usually, not always, a new draw. Its small gaps to run 0 (-0.21, -0.12, -0.22 Gemma) were luck.
- **Contradiction with older notes.** [[2026-10-even-mix-method-comparison]] says a plain seed-0 rerun "redraws the same
  numbers", and the check's own design treated run 0r as a hardware-only control. The 2026-10-30 hard-set check
  ([[2026-10-retrain-results-notes]]) found seed-0 reruns byte-identical on some nodes and not on others (cause not tested).
  Now: across GPU types, or after a resume, a rerun is a new draw.

## Sentence-level paired tests on talks are too optimistic

Paired Gemma sign-flip test between draws of the same model, 20,000 draws (`talk_seed_table.txt`):

| set | 0r - 0 | 1 - 0 | 2 - 0 | 2 - 1 |
|---|---|---|---|---|
| ACL | -0.21 (p .81) | **-2.59 (p .003)** | -1.47 (p .08) | +1.13 (p .22) |
| Simul-tst | -0.12 (p .73) | -0.22 (p .51) | +0.05 (p .88) | +0.27 (p .41) |
| RealSI | -0.22 (p .83) | -0.86 (p .37) | -1.87 (p .08) | -1.01 (p .25) |

- The same model, decoded twice, differs at p .003 on ACL. This holds under Holm over the 12 pairs.
- Why: a talk's sentences share one decoding history, so one early choice moves many sentences together. The sentences are
  not independent draws.
- Consequence (`FINDINGS.md`): add no sentence-level p-values on talks. A talk flip (one sign per talk) is safer but weak:
  ACL has 5 talks, so its smallest possible p is .0625 (`HIBIKI_SAME_LATENCY_RULE.md`).
- Sentence sets (hard-222, control, hard v2, GigaSpeech v3) keep per-item paired tests. Their items are separate utterances,
  but the tests still treat one draw as fixed, "the same risk, to a smaller degree" (`FINDINGS.md`).

## How the numbers are used

**Rule** (`UsilB_report.md`, `Usillag0_report.md`, `UsilES_report.md`). Divide a talk gap by the noise unit of its set:
- more than 2.5 units = beyond the noise;
- 1.5-2.5 units = near the edge;
- less than 1.5 units = within the noise.

Units never change a verdict of the same-latency rule (`LAG0_SAME_LATENCY_RULE.md`).

| set | Gemma unit | 2.5 units (computed) | LongYAAL unit | 2.5 units (computed) |
|---|---|---|---|---|
| ACL | 1.70 | 4.25 | 46 ms | 115 ms |
| Simul-tst | 0.18 | 0.45 | 25 ms | 63 ms |
| RealSI | 1.17 | 2.93 | 19 ms | 48 ms |

`FINDINGS.md` calls talk latency gaps of 100 ms or more real. By the 2.5-unit rule, ACL would need 115 ms, so a 100-115 ms ACL
gap is near the edge.

**Reported talk gaps in units** (Gemma gap, units in brackets; sources as named):

| gap | ACL | Simul-tst | RealSI |
|---|---|---|---|
| Hsil - H (`report_new4`) | +1.60 (0.9) | **+0.86 (4.8)** | +1.27 (1.1) |
| H-long - H (`report_Hlong`) | -0.68 (0.4) | +0.40 (2.2) | -1.46 (1.2) |
| Usil - U (`report_Usil`) | -0.01 (0) | +0.00 (0) | +2.16 (1.8) |
| Usil - Hsil (`report_Usil`) | +0.02 (0) | -0.10 (0.6) | -0.81 (0.7) |
| Usil-long - Usil (`report_Usillong`) | -1.08 (within) | **+1.46 (about 8)** | +1.08 (within) |
| Usil-xl - Usil (`report_Usilxl`, 2026-12-14) | +0.68 (0.4) | **+0.84 (4.7)** | +0.90 (0.8) |
| Usil consensus-ST - word-align (`report_UsilB`) | +2.10 (1.2) | **+2.52 (14)** | +2.91 (2.5) |
| Usil consensus-ST - Hibiki lag 2 (`report_UsilB`) | -1.54 (0.9) | +0.40 (2.2) | +1.12 (1.0) |
| Usil consensus-ST - Hibiki lag 0 (`Usillag0_report.md`) | **+6.90 (4.1)** | **+2.99 (16.6)** | +1.95 (1.7) |
| Usil consensus-ST - EAST (`report_UsilES`) | **+21.38 (12.6)** | **+14.76 (82)** | **+18.95 (16)** |
| Usil consensus-ST - Simul-MuST-C (`report_UsilES`) | **+17.11 (10)** | **+10.15 (56)** | **+13.47 (11.5)** |
| LongYAAL Usil - Hsil (`report_Usil`) | -8 ms (0.2) | -9 ms (0.4) | -35 ms (1.8) |

What this changed:
- **Ablation arms.** Among the arms only Hsil over H, Usil-long over Usil and Usil-xl over Usil, all three on Simul-tst (Gemma), are clearly beyond the noise, plus Hsil's 103-185 ms
  LongYAAL cost (beyond 2x). Usil against Hsil is noise on all three talks (Gemma, and its 8-9 ms latency gain on ACL and
  Simul-tst), so that choice rests on the sentence sets, where Usil was 36-122 ms faster at equal Gemma.
- **Baselines.** EAST, Simul-MuST-C, and lag 0 on ACL and Simul-tst are far beyond the noise; word-align on ACL and lag 2 on
  every talk are within it or near its edge ([[2026-12-baselines-on-v6]]).
- **Reports written after the check** (UsilB 2026-12-10, Usil-long 2026-12-11, UsilES 2026-12-12) print units, not talk p-values. The lag-0 report keeps item-flip and
  talk-flip p on talks (its rule was copied from C's): a conflict with "add none".

## What is not measured

- **One model.** The units come from Hsil and 3-4 draws, so they are rough; other arms may spread differently (`FINDINGS.md`).
- **Sentence sets.** Their decode spread on v6 is not measured for Usil and Hsil (a draw 2 exists only for the phase-1 arms A, B, T; see the top). A second seed of Usil and Hsil on hard v2 and GigaSpeech v3
  would show whether the 36-122 ms holds; not run, only if Haoling wants it.
- **Training noise on v6.** Not measured. `Usillong_report.md`: item-level p-values likely understate the noise between two
  runs, more so between two trainings.
- **Earlier v4 numbers as a guide** ([[2026-10-retrain-results-notes]]):
  - Decode noise on the hard set (2026-10-30, three runs of one v4 consensus-ST model): XCOMET moves by up to .007 between
    seeds. 29-43 items change their sense outcome, so ±.04 sense is ordinary.
  - Japanese + 2 s, seed 1 vs seed 0: XCOMET +.025 at p .002 for the same system and audio.
  - Rule then: gaps below about .01 XCOMET or .04 sense on the hard set need more than one run.
  - Training seeds (2026-10-31, seeds 42 / 2 / 3), Gemma SD on hard-222 / ACL / Simul-tst / RealSI: consensus-ST 0.7 / 1.2 /
    0.2 / 0.7; word-align 1.5 / 1.0 / 0.7 / 4.7; Hibiki 1.8 / 0.9 / 0.9 / 2.7. These hold training and decode noise together.

## Earlier: the rho seed check (2026-11-01 to 11-02)

Source: `archive/HANDOFF_2026-10-28_retrain_eval.md` section 7; `RUN_BOARD.md` row "ρ sweep zh v4". Run on BABEL in
`~/slurm_runs/rho_sweep_20261101/` (not read here).

- **Rho.** The consensus vote writes a reference token only if every sampled future f gives P_f(y) ≥ rho × max(P_true(y),
  0.02). Rho_n is for natural futures (0.05) and rho_t for targeted futures (0.2).
- **Dev set.** `dev_zh_v3`: 200 items (104 far, 96 near) that v4's frozen selection left out; 960 ms.
- **Noise yardstick.** Three consensus-ST training seeds (42 / 2 / 3) on the dev set give these SDs: XCOMET .0033, sense .010,
  Gemma 0.35, YAAL 0.095 s.
- **Rule, written before any dev result.** Switch away from rho_t 0.2 only if the winner beats it by more than 1 SD on two of
  XCOMET, sense and Gemma and is not more than 1 SD worse on the third; its YAAL may be at most 0.3 s higher.
- **Outcome.** Stage 1, stage 2 and the extra rho_n 0.1 row all keep (0.05, 0.2).
- **Seed check** (2026-11-02 03:57): two candidates retrained with seeds 2 and 3. Mean ± SD over 3 seeds:

| (rho_n, rho_t) | XCOMET | COMET-22 | sense | Gemma | YAAL (s) |
|---|---|---|---|---|---|
| (0.05, 0.2) = consensus-ST | .8786 ± .0033 | .8968 ± .0014 | .802 ± .010 | 85.93 ± 0.35 | 2.058 ± 0.095 |
| (0.1, 0.3) | .8785 ± .0025 | .8979 ± .0018 | .790 ± .026 | 86.34 ± 0.55 | 2.112 ± 0.064 |
| (0.2, 0.2) | .8836 ± .0014 | .8983 ± .0018 | .797 ± .010 | 87.04 ± 0.42 | 2.260 ± 0.062 |

- **Proposed reading** (a proposal for Haoling to confirm, not a rule): a candidate is better only if its 3-seed Gemma mean
  beats consensus-ST by about 0.6 (about 2 SE), and its XCOMET is not .005 lower.
- (0.1, 0.3) fails: Gemma +0.41. Its single-seed lead of about +1.0 was mostly seed luck.
- (0.2, 0.2) passes: Gemma +1.11 (3.5 SE), XCOMET +.0050. But it is 0.20 s slower.
- **Lesson.** A one-training lead of about 1 Gemma on a 200-item set can vanish with three seeds.
- **Decision.** `RUN_BOARD.md` still lists "Haoling picks ρ". No pick is recorded in the files read here.

## Checklist for new results

1. **Talks.** Give the Gemma gap in noise units. Claim "beyond the noise" only above 2.5 units (ACL above about 4.3 Gemma).
   Add no sentence-level talk p-values.
2. **Talk latency.** Treat gaps of 100 ms or more as real; ACL needs 115 ms by the 2.5-unit rule.
3. **Sentence sets.** Keep the item sign-flip with Holm, but remember it is one draw of one training. Small gaps (below about
   .01 XCOMET or .04 sense on hard-222) need a second run.
4. **Same seed.** Do not expect a rerun to repeat an eval. A different GPU type or a resumed job gives a new draw.
5. **Latency rule.** The 200 ms same-latency band is a fixed choice, near the seed spread of YAAL: 0.13 s over three v4 seeds
   (`HIBIKI_SAME_LATENCY_RULE.md`), and an SD of 0.095 s on the rho dev set.

Check 1 of the same folder (`FINDINGS.md`) is not about noise: arm H writes the ambiguous word before the cue in 59.9 % of
speech rows against 30.3 % of synthesized rows.

## Related
[[2026-12-baselines-on-v6]], [[2026-12-v6-results-notes]], [[2026-09-trained-model-significance]], [[2026-10-even-mix-method-comparison]]
