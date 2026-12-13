---
title: Timing-settings ablation and detection check on v4 (2026-11-04, stopped)
type: experiment
tags: [timing, ablation, detection, v4, epsilon, natural-futures, min-futures]
sources:
  - ../../archive/decoder_ablation_20261104/PLAN.md
  - ../../archive/detect_check_20261104/DETECT_ACCURACY.md
  - ../../archive/detect_ablation_20261104/PLAN.md
  - ../../archive/cue_distance_20261104/report.txt
  - ../../archive/cue_distance_20261104/sharp_cue.txt
  - ../../archive/disk_20261201/README.md
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-13
---

# Timing-settings ablation and detection check on v4 (2026-11-04, stopped)

On 2026-11-04 Haoling asked for two checks of the consensus timing step ([[consensus-timing]]) on the full v4 zh training
data (12,500 rows): (1) which values of three timing settings are best when a model is trained on the result, and (2) how
accurate the detection step (the ambiguity list) is. Both were stopped the same evening, when v5 data replaced v4
(RUN_BOARD line "Decoder ablation zh v4"). The timing settings stayed as they were; detection kept its method (v6 later changed only a prompt example).
The folder is `archive/decoder_ablation_20261104/` (the code calls the timing step "decoder"; see [[timing-pipeline]] for the step).

## Part 1: timing settings

**Question.** Three settings had only been screened on old v3 data (test50 / 1,000 rows, target timing only), never trained
on v4 (`archive/decoder_ablation_20261104/PLAN.md`):
- the number of **natural futures** (free continuations the sampler writes at each chunk): 6;
- the floor **ε** in the vote P_f(y) ≥ ρ_f · max(P_true(y), ε): 0.02. A token the true continuation finds unlikely
  (P_true < ε) must still reach ρ_f · ε under every future, so it is not written on the strength of tiny probabilities;
  a higher ε holds such tokens longer ([[oracle-future-vote]]);
- the **min-futures** rule: with fewer than 4 futures left after the diversity filter, the chunk waits (READ), `--min-futures 4`.

**Design** (one factor at a time; everything else = the ST setting: ρ_n 0.05, ρ_t 0.2, ε 0.02, 6 natural futures, min 4,
diversity filter on):

| Family | Arms | Where the trajectories come from | Reference |
|---|---|---|---|
| E (ε) | ε = 0, 0.005, 0.01, 0.05, 0.1 | exact replay of the ρ sweep's dump (job 11006245) | `v4_rho_rhon0p05_t0p2` (already trained) |
| M (min-futures) | m = 1, 2, 3, 5, 6; diversity filter off at m 4 | replay of a new dump **F6** = ST + `--dump-all-candidates` (`patch_dump_all.py`) | new training `v4_rho_dabl_f6_ref` |
| N (natural futures) | 3 and 10, each at m 4 and at m = round(4N/6) (2 and 7) | new dumps **F3** / **F10** | `v4_rho_dabl_f6_ref` |

- **Replay** (`replay_ablation.py`) re-runs the vote on the dumped futures and scores with a new setting, so a family needs
  one timing run, not one per arm. A real run would batch requests differently, and log-probabilities move slightly with the
  batch, so a token at the threshold could flip (review note in PLAN.md).
- 16 trainings were planned (5 + 7 + 4), each the v4 recipe of the ρ sweep (seed 42, multiplier 1, empty-turn-end weight 0.2),
  each followed by the dev eval.
- Review notes, before any result: with 3 natural futures and min 4, a chunk without an open listed word READs, so f3_m4
  would be late (f3_m2 is the scaled reading); "diversity filter off" also lets exact duplicates vote.

**Selection rule** (registered 2026-11-04 before any result; the ρ sweep's rule, `select_ablation.py`), per family, on dev
set v3 (200 items, 104 far / 96 near, 960 ms chunks):
1. Latency gate: YAAL ≤ the reference's YAAL + 0.3 s.
2. Rank eligible arms on XCOMET-XL, sense correct and Gemma; lowest mean rank wins.
3. Switch from the reference only if the winner is > 1σ better on at least two of the three and not > 1σ worse on the third.

σ = SD over the three ST training seeds: XCOMET .0033, sense .010, Gemma 0.35, YAAL 0.095 s. Family N would use the larger
of that and the SD over three seed-42 timing runs of ST.

**What ran** (RUN_BOARD line "Decoder ablation zh v4"):
- Family E replay, job 11043678: OK. The last-step share (share of target written in the last chunk) of the five arms spans
  .266 to .372 (ST .275). Which arm gave which value is not recorded locally (`eps_replay_summary.tsv` is on BABEL only).
  An earlier replay of another timing run (paper gap 32) gave .273 / .276 / .286 / .326 for ε 0.005 / 0.01 / 0.02 / 0.05
  (`archive/paper_fill_20261102/PAPER_CHANGES_20261102.md`): a higher floor leaves more for the last chunk.
- Family E trainings 11043702 / 04 / 07 / 09 / 11 with dev evals; three dev results arrived before the stop.
- Families M / N: smoke run 11043768 + check 11043769 reproduced 24 of 24 rows. The F6 dump timing was 58 of 63 tasks done
  at the stop. F3 and F10 never ran. No M or N training was launched.

**Dev results, 960 ms, dev set v3** (Gemma first; Δ in σ against the ε .02 reference):

| ε | Gemma | XCOMET-XL | Sense | YAAL (s) | Δ Gemma | Δ XCOMET | Δ sense | Δ YAAL |
|---|---|---|---|---|---|---|---|---|
| 0.02 (reference) | 86.26 | .8867 | .775 | 2.048 | – | – | – | – |
| 0.005 | 85.47 | .8737 | .790 | 1.955 | −2.3σ | −3.9σ | +1.5σ | −0.093 s |
| 0.01 | 85.78 | .8787 | .790 | 1.990 | −1.4σ | −2.4σ | +1.5σ | −0.058 s |
| 0.1 | 84.53 | .8716 | .775 | 2.095 | −4.9σ | −4.6σ | 0 | +0.047 s |
| 0, 0.05 | not recorded | | | | | | | |

The scores and YAAL are from RUN_BOARD; the σ columns are computed here from them and the σ values above.
- All three pass the latency gate. None meets the switch rule: each is ≥ 2.4σ lower on XCOMET, and Gemma is lower too.
- A lower ε writes a little earlier (−0.09 s at 0.005) and gets sense up by 1.5σ, but loses quality on both judges.
- A higher ε (0.1) is later and worse everywhere.
- ε 0 and ε 0.05: RUN_BOARD records their trainings as cancelled. The 2026-12-01 disk list shows four ε exports
  (0, .005, .01, .1), says the ε 0 model has no dev result on record and its LoRA is complete, and records that their
  weights were deleted that day (LoRAs kept) (`archive/disk_20261201/README.md`).

**Stop.** 2026-11-04 20:08, Haoling: "先把所有的工作都停了，尤其是那个 decode 脚本。因为我们本身就要重新换数据，换 V5 的数据" (stop
everything, above all the timing script; the data is being replaced by v5). Cancelled: F6 array 11043843, post 11043844, relay
11043846, trainings ε 0 (11043704) and ε 0.05 (11043707), dev waiters 11043705 / 08. No selection was made.

**Decision.** No setting changed. v5 and v6 kept 6 natural futures, ε 0.02 and min 4 (`fs_decode.sbatch`; [[timing-pipeline]]).
Later, the floor turned out to be behind most v6 end dumps: 27 of 36 sampled rows with ≥ 80 % in the last chunk would be
released earlier without it (`post_v6/st_inspect/analysis_dump80.md`). The dev results above show that changing ε alone
costs quality, and the v6 fix was row filters (the v5 timing rules, filter D, the silence limit), not a new ε ([[timing-pipeline]]).

## Part 2: detection check (same day)

**What is scored** (`archive/detect_check_20261104/DETECT_ACCURACY.md`, job 11043973, `out_v2/`). The detection step (Qwen3.8-27B-FP8,
thinking, 3 samples merged) on the 12,500 v4 rows. The answer key is the release annotation (planned word, senses, cue), which
the detector never sees.

| Question | Result |
|---|---|
| planned word in the list used for timing | **84.6 %** (10,578 of 12,500); per single sample 72.0 % |
| samples holding it: 0 / 1 / 2 / 3 of 3 | 15.4 / 11.3 / 15.2 / 58.1 % |
| misses (1,920 rows) | no sample names the word in 1,898 |
| precision (listed words that are the planned word) | 53.0 % (0.75 other words per row) |
| both senses among the readings | 84.0 % (80.1 % strict) |
| `settled_chunk` = the cue's chunk | **70.6 %**; early 12.5 % (far cues 20.5 %, adjectives 32.0 %), late 16.8 % |
| all three right (listed, both senses, settled at the cue) | **50.9 %** |
| missed or early on a rare-sense row (likely wrong guess) | 10.7 % of rows |
| timing replay: the planned word closes at the cue chunk | 57.4 % |

- Combining the three samples' `settled_chunk` differently only moves errors between early and late: upper median .706
  exact, smallest .713, largest .642; even the oracle pick among the three reaches .793.
- Read by eye (40 + 40 rows): about 30 of 40 missed words are real ambiguities; about 30 of 40 extra listed words are also
  really ambiguous, so the 53 % precision undercounts. Each extra word holds the timing until its `settled_chunk`.
- Verdict in the file: "Not accurate enough."

**Detection ablation D0-D3** (`archive/detect_ablation_20261104/PLAN.md`, registered before any result):
- D0 rerun of the current detector (noise); D1 8 samples with a vote threshold k; D2 prefix-only detection (the detector sees
  only the chunks so far); D3 `settled_chunk` from per-chunk reading probabilities (rules R1 / R2, threshold τ grid).
- Splits: tune 1,000 / confirm 1,000 rows, stratified, seed 0. Word-finder caps: ≤ 2.0 listed words per row and held chunks
  ≤ 1.25 × the release; replace only if the recall gain over D0 is > 2 SE. D3 must reach the release's exact settled rate.
- Re-detection cost for the final test: D1 210-320 GPU-h, D2 270-420 GPU-h.
- **Outcome.** Tune array 11044673 (25 tasks) started 11:55; stopped 19:51 (Haoling: "现在没有必要了，直接停掉", no need now),
  10 of 25 tasks done. D0-D2 have no scores on record. D3's tune output was complete and was scored on 2026-11-17: no setting
  reaches the release's exact settled rate .722; the best (undecided R2, τ 0.5) gets .515. So the guessed `settled_chunk`
  stays (`detect_ablation_20261104/arms_probs_only/score_tune_probs_only.txt` in the BABEL run folder; the Mac copy is `archive/detect_ablation_20261104/`).

**Detection prompt test** (2026-11-17, RUN_BOARD): `code_v31` (prompt with a cross-sentence "mouse" example) against `code_v30`
on 2,000 pool rows: settled at the cue .685 vs .684; later-sentence cues .673 vs .685; release 500 rows .724 vs .706, within
noise. No gain. Haoling nevertheless chose the new prompt with thinking on for v6 (DESIGN.md, answers 2026-11-18 01:00).

## Side result: how far natural cues are (2026-11-04 evening)

`archive/cue_distance_20261104/`: a Qwen3.6 judge on 30,000 word occurrences per corpus in four public corpora (three GigaSpeech
domains and MuST-C train). Hard occurrences (word alone ≤ .45, full context ≥ .90) are 1.4-1.6 % per corpus, 1,746 pooled
(1.5 %). Pooled median settle time 1.1 s; the cue comes later than 6 s in 17.9 %. 36 % of hard occurrences have one sharp
cue word, and 84 % of those come 1-2 words after the word (median 0.4 s). This fed the v5 near / mid / far buckets
(RUN_BOARD 2026-11-04 evening).

## What it means
- The timing settings in v5 / v6 (6 natural futures, ε 0.02, min 4) were never tested on a trained model beyond these
  three ε arms; M and N have no result.
- Detection recall and `settled_chunk` are known weak points; no fix was adopted. In v6 version C the planned word is listed
  in .708 of rows (synthesized .750, speech .361; `archive/v4_vs_C_20261130/README.md`).

## Sources
Under `/Users/haolingpu/Desktop/research/CMU_research_SMT/`:
- `archive/decoder_ablation_20261104/PLAN.md` (design, selection rule, σ, review notes); scripts in the same folder
- `RUN_BOARD.md`: line "Decoder ablation zh v4" (outcome, dev numbers, job ids); detection ablation lines of 2026-11-04 and
  the D3 score line of 2026-11-17; the detection prompt test of 2026-11-17
- `archive/detect_check_20261104/DETECT_ACCURACY.md`; `archive/detect_ablation_20261104/PLAN.md`
- `archive/cue_distance_20261104/report.txt`, `sharp_cue.txt`; `archive/disk_20261201/README.md`; `archive/paper_fill_20261102/PAPER_CHANGES_20261102.md` (gap 32)
- `hard_set_v6_design_20261117/DESIGN.md` (overnight answers 2026-11-18); `hard_set_v6_build_20261118/post_v6/st_inspect/analysis_dump80.md`

## Related
[[timing-pipeline]] · [[consensus-timing]] · [[oracle-future-vote]] · [[2026-11-hard-set-v6-pipeline]] · [[llm-as-a-judge]]
