---
title: Timing pipeline (as run, Nov-Dec 2026)
type: concept
tags: [timing, synthesis, v6, filters, baselines, detection]
sources:
  - ../../hard_set_v6_build_20261118/final_stage/
  - ../../hard_set_v6_build_20261118/post_v6/
  - ../../archive/hard_set_v5_timing_20261110/decoder_rules_v5.py
  - ../../v6s_arms_20261127/candidates_stall.py
  - ../../ablation_composition_20261206/multisent_20261208/
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-26
---

# Timing pipeline (as run, Nov-Dec 2026)

**Timing** is the data step that decides after which 960 ms source chunk each piece of a fixed, reviewed reference
translation is written ([[consensus-timing]]; not "decoding"). This page is the whole timing side of the hard-ambiguity
data as run from 2026-11-18 (v6) to 2026-12-13; the recipe change of 2026-12-17 is in "Since 2026-12-17" below. The data
side before timing is [[2026-11-hard-set-v6-pipeline]]; the
timing-setting and detection ablations of 2026-11-04 are [[2026-11-decoder-ablation-v4]].

> **Current recipe (note 2026-12-20).** Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has been the open alternative since
> 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on,
> last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`,
> tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows. The SX arm described below (with
> `--hold-across-sentences`) built every v6 arm up to 2026-12-16 (Usil among them).

> **No detection since 2026-12-25 22:45 EST (Haoling, after a call with 思琦).** Step 2 is replaced by a script: a hard row gets one
> entry (the word, two meanings and cue that came with its source), a natural or easy row an empty list. Steps 1 and 3 to 5
> are unchanged. Reason: the detection had our word and cue right in only 43 to 51 % of the labelled rows, and at most 83.5 % of
> the natural rows had targeted futures. Files and numbers: `no_detection_20261225/PLAN.md`.
> **Done since (2026-12-26):** natural set timed again (9,659 rows) and R12 (8,936 rows, filled to 10,000). The cue's own chunk is hit more often (54.7 -> 72.9 %
> synthesized, 52.3 -> 67.4 % real speech, 300 test rows); 10.6 % of the R12 rows failed the filters after the new draw. German waves are timed the same way.
> Results: [[2026-12-36-models-four-latencies]].

## The chain in one list
1. **Input table** (`<wave>_decode.tsv`): source chunks (`src_trajectory`) + reference per row; rows come in **waves**.
2. **Until 2026-12-25: detection** (`fs_detect.sbatch`) + **merge** (`fs_merge.sbatch`) → `list_settled.tsv` (ambiguity list + `settled_chunk`).
3. **Consensus timing, arm SX** (`fs_decode.sbatch`) → `timing/SX/per_utt/*.json`, one file per row.
4. **Baseline timing** on the same input table: word-align and Hibiki (job files in `final_stage/ref/`).
5. **Filters** → candidate ids → **freeze** (`post_v6/freeze_v6.py`: D8, duplicates, caps, seeded draw per gap bucket).

Steps 2-3 are the "final stage": `final_stage/final.sh <wave> setup | setup-check | status | report` (since wave w5,
2026-12-04, `final_drive.sh` calls `status` every 15 min), run on two BABEL accounts (D19-D23 in DESIGN.md). German /
Japanese waves use the ported copies `code_v31_de` / `code_v31_ja` with `--target-lang`.

## Wave names and where each row's files are

A wave is one batch of rows that goes through the final stage together. Each wave's outputs are on BABEL (compute nodes
only) under `/data/user_data/haolingp/v6_share/final_out/<account>/<wave>/`, where `<account>` is `haolingp` for this
account's share and `second` for the other account's share (read only). Per row: `timing/SX/per_utt/<utt_id>.json` (the
trajectories, actions, prediction, reference) and `timing/SX/verbose/verbose_<utt_id>.log` (the futures and the vote at
each chunk). Per wave: `FINAL_REPORT.txt`, `decode.tsv`, `list.tsv`. Row ids start with `SYN` in every wave, real speech
included (the speech rows reuse the id blocks of the TTS script), so the wave, not the id, says which speech a row has.

Verbose-log markers (printed by the timing code, `consensus_decoding_token_id_level_instruct.py`; `code_v31` adds the
cross-sentence ones), one block per chunk:
- `[NoNewSource]`: no new source word in this chunk, so READ without sampling.
- `[ListOpen]`, `[ListRequest]`: the ambiguous words still open, and the targeted request for futures per reading.
- `[Step 1-1]` / `[Step 1-2]`: futures sampled and accepted, then the futures kept (natural and targeted).
- `[Resolved]`, `[Hold]`: a word's reading is settled; tokens held back while a word is open.
- `[PrefixOnly]`: the heard source is the only voter.
- `[Step 4-5] consensus summary`: the vote, with the step where it stopped and why (for `ratio_veto`, the probabilities
  under the futures and under the true continuation).
- `[Step 6-7]`: the pending text and what is written (committed) at this chunk.
To jump to the votes: `grep -n "Step 4-5\|Step 6-7" verbose_<utt_id>.log`.

| wave | rows | speech | started (RUN_BOARD) |
|---|---|---|---|
| `canary` | 48-row test run | synthesized | 2026-11-20 |
| `w1`, `w2` | synthesized rows, parts a and b (`w1` 11,035 rows) | synthesized (TTS) | 2026-11-20 / 11-21 |
| `w2b` | a copy of the other account's `w2` (7,020 rows), taken over in D22, parked in D23 | synthesized | 2026-11-21 |
| `w3`, `w3b` | GigaSpeech speech rows (9,076 timed together) | real | 2026-11-21 |
| `w4`, `w5` | speech rows for the near bucket (`w5`: 5,094 gap-2 near rows; `w4` partly on the other account) | real | `w4`: not recorded; `w5`: 2026-12-04 |
| `w6tfa`, `w6tfb` | far rows (8,752 together) | synthesized | 2026-12-05 |
| `wft1`, `wft2` | far speech, tiers 1 and 2 | real | 2026-12-06 / 12-07 |
| `wmg1`, `wmg2` | grown long rows for H-long (`wmg1`, 3,478 rows) and Usil-long (`wmg2`, 3,253 rows) ([[2026-12-long-rows]]) | real | 2026-12-09 / 12-10 |
| `wmg3` | grown long rows for Usil-xl ([[2026-12-long-rows]]); 7,535 rows timed, FINAL_REPORT 2026-12-14 00:17 | real | 2026-12-13 |
| `wnoxc` | the 12,705 NoX rows re-timed with sentence-end completion (NoXCp; 12,389 trained after the finish step) | both | 2026-12-17 |
| `wms1` | natural long GigaSpeech rows (3+ sentences, 15-29.5 s), timed with completion; 4,998 timed, 1,943 pass the filters | real | see RUN_BOARD (12-15 / 12-16) |
| `wnat2` | natural arm NatCp: random GigaSpeech rows, 20,000 long + 15,000 short drawn; 12,000 trained (6,000 + 6,000); timing 325 tasks, done 2026-12-19 | real | 2026-12-17 |
| `wv7r`, `wv7w` | new synthesized rows from the v7 writer; `wv7r` 1,136 rows, all timed 2026-12-20 10:56 EST; `wv7w` 2,692 rows merged (near 1,330 / mid 984 / far 378), detection + timing running 2026-12-20 | synthesized | 2026-12-20 |
| part_a / part_b | GigaSpeech single-sentence detection scan for test top-up items (detection only, no timing) | real | see RUN_BOARD (12-16 / 12-17) |
| `w_deu1`-`w_deu4` | German ([[2026-12-german-v6]]) | both | 2026-12 |

## Step 2: detection (the ambiguity list)
- **What it does.** Qwen3.8-27B-FP8 reads the source as numbered chunks and names the ambiguous words, the chunk where
  each is heard, two or more readings (gloss + Chinese) and the chunk where the passage settles it (`settled_chunk`, or
  null). Thinking budget 3,000 tokens, 3 samples per row (`build_ambiguity_tsv.py`); 1 GPU, 32 rows per task, 25 min.
- **Merge rule.** Union of the 3 samples: per answer its first `MAX_WORDS` = 2 entries with ≥ 2 distinct Chinese
  readings, keyed by (heard chunk, lower-cased word) (`merge_detections` in `code_v31/ambiguity_list.py`).
  `settled_chunk` = the upper median of the samples' non-null values when they outnumber the nulls, else null
  (`build_settled_list_v6.py`, the 2026-10-12 rule unchanged).
- **Prompt `code_v31`** = `code_v30` + `patch_detect_cross.py`: "sentence" → "passage" and one example whose cue is in the
  next sentence (*mouse* 鼠标 / 老鼠, cue *wireless*). A 2026-11-17 test found no gain (at the cue .685 vs .684 on 2,000
  pool rows; RUN_BOARD 2026-11-17); Haoling chose `code_v31` anyway for v6 (DESIGN.md, overnight answers 2026-11-18).
- **Accuracy is limited.** On v4 the planned word was listed in 84.6 % of rows and settled at the cue's chunk in 70.6 %
  ([[2026-11-decoder-ablation-v4]]). On version C the planned word is listed in .708 of rows (synthesized .750, speech
  .361) against .846 for v4 (`archive/v4_vs_C_20261130/README.md`).

## Step 3: consensus timing (arm SX)
At each chunk the sampler writes possible continuations of the English (**futures**). Qwen3.6-35B-A3B-FP8 scores the
next reference token under each future and under the true continuation. The token is written only if **every** future
gives it at least ρ × yardstick, where the yardstick is max(P(token | true continuation), ε). The true continuation is the
yardstick, not a voter ([[oracle-future-vote]], update 2026-10-31). The last chunk writes whatever is left (a forced
commit). **ST** = this vote as in v4; **SX** = ST + `--hold-across-sentences` (below).

Settings actually in effect (`fs_decode.sbatch`; RUN_BOARD 2026-11-30 11:49; `archive/v4_vs_C_20261130/README.md`):

| Setting | Value | Meaning |
|---|---|---|
| natural futures (`--list-natural qwen --list-natural-n 6`) | up to 6, Qwen3.8 | free continuations |
| targeted futures (`--list-per-reading`, default) | up to 2 per reading of each open listed word, Qwen3.8 | continuations written toward each sense |
| ρ_n / ρ_t (`--anchor-ratio 0.05`, `--anchor-ratio-targeted 0.2`) | 0.05 natural, 0.2 targeted | ratio a future must reach |
| ε (`--anchor-ratio-floor 0.02`) | 0.02 | floor of the yardstick |
| min futures (`--min-futures`, default) | 4 | fewer than 4 futures left after the diversity filter → wait (READ) |
| `--close-at-settled` | on | a listed word stays open (keeps its targeted futures) while chunk < its `settled_chunk` |
| `--list-probe-hint` | on | a targeted future's probe is told "X means: <reading>" (st_inspect/analysis_dump80.md) |
| `--targeted-num-futures 20`, `--min-voters-ratio 1.0` | passed, **no effect** | the list-role and ratio-vote code returns before reading them |

Gemma-4-E2B is started but never called. No sampler seed is set and log-probabilities move with server batching, so runs
are not exactly reproducible (`archive/v4_vs_C_20261130/README.md`; `archive/decoder_ablation_20261104/PLAN.md`).

**Why these values.** They are the v4 ST values, unchanged:
- ρ: the 2026-11-01 ρ sweep's pre-registered rule kept (0.05, 0.2) (RUN_BOARD "ρ sweep zh v4"); a final pick between it
  and (0.2, 0.2) by Haoling is not recorded in the files read.
- 6 natural futures, ε 0.02, min 4: the ablation meant to test them on full v4 data was stopped on 2026-11-04 before
  any selection; its finished ε arms did not meet the switch rule ([[2026-11-decoder-ablation-v4]]).
- 2 targeted futures per reading: Haoling 2026-10-12 (RUN_BOARD 2026-11-30 11:49).

**Jobs.** 2 GPUs, 80 rows per task, 30-min limit from the driver; `--skip-existing` resumes; `--max-dropped-rows 10`.

## The cross-sentence timing fix (`--hold-across-sentences`, 2026-11-17)
- **The bug (v5).** v5 timed with `code_v27` and `--sentence-end-completion`: at a sentence end no futures were sampled
  and the rest of the sentence was written, so a word whose cue is in the next sentence was written before the cue. 25.6 %
  of v5 rows had such a cue (v4 4.5 %), 79 % of them wrote early: 2,108 of v5's 3,238 early rows (`archive/results/v5_hard_drop_diagnosis_20261117.md`).
- **The fix** (`patch_cross_sentence.py`; `code_v30` = `code_v27` + patch; `code_v31` adds the detection prompt): no
  sentence-end completion before the last chunk, and a listed word with a `settled_chunk` stays open, with its targeted
  futures, across sentence ends until that chunk (a word with `settled_chunk` null still closes at its sentence end).
  It can change 29.0 % of C's rows (synthesized 22.5 %, speech 83.3 %; `archive/v4_vs_C_20261130/README.md`).
- **Smoke test** (job 11188432, 24 v5 rows): 16 of 16 listed cross-sentence rows write the word at or after the cue (before
  0); 2 of 4 unlisted rows still write early; mean write chunk +0.45 (~430 ms). Left open: after the cue the rest of a
  finished sentence waits for the vote (of 20 rows: 13 finish in the cue chunk, 4 wait 1-2 chunks, 3 to the last chunk).
- **The cost of the fix (found 2026-12-15, added 2026-12-20).** In `code_v31` the hold flag skips sentence-end completion for
  every row (the condition is `sentence_end_completion and sentence_end and not hold_across_sentences`), cross-sentence rows
  or not. A non-final English sentence is therefore finished at its own full stop in only 29.0 % of the sentence ends of
  rows whose cue is in a later sentence, and 46.5 % of those of rows whose cue is in the word's sentence (word-align 99.8 %
  / 99.5 %; one chunk later 55.9 % / 72.8 %), over 8,670 multi-sentence rows of the Usil release
  (`trunc_sentence_check_20261215/sentence_end_finish.txt`; `completion_retime_20261217/DESIGN.md`).

## Since 2026-12-17: completion on, last clip padded (NoX-Pad, NoXCp)
Every v6 arm (S, H, U, Usil, T, NoX, NoXsil, NoXsil0, SwapX) was timed with `--hold-across-sentences`, so sentence-end
completion was off in all of them. On 2026-12-17 Haoling asked for two changes, tested one at a time on the 12,705 NoX rows
(Usil's rows without a cross-sentence cue):
1. **Pad the last speech clip to 960 ms**, as inference pads the last piece of the test audio (78 % of NoX rows had a shorter
   last clip, median 640 ms; in training such a clip got 2-10 audio tokens, at inference 12). Arm NoX-Pad
   (`nox_pad_20261217/`), no silence step: not finished 1 chunk after the speech 2.5 % (NoX 22.6 %, Usil 8.9 %).
2. **Sentence-end completion in timing** (`--hold-across-sentences` taken off, every other flag as Usil's rows; detection lists
   reused) and a finish step that moves any unfinished sentence into the chunk where its English sentence ends. Wave `wnoxc`
   (12,705 rows timed, 81.1 GPU-h), arm NoXCp (12,389 rows trained: 316 multi-sentence rows left out because the Chinese
   sentence marks do not match the English sentences): first inner full stop on time on 296 of 380 items (NoX-Pad 247),
   unfinished 4.6 %, but Gemma -1.75 against NoX-Pad (pooled, lower bound -2.70; no-cross -1.59, bound -2.65), so the
   guardrail fails (`completion_retime_20261217/report_nocp/RESULTS.md`, `nocross_20261218/RESULTS.md`).

NoXCp's timing recipe (completion on, last clip padded to 960 ms, no silence step) is nevertheless the recipe for new rows
(Haoling 2026-12-19 ~23:15 PST): the natural arm (`wnat2`, NatCp), `wv7r`, `wv7w` and the gap-2 main set. The arms before 12-17
(Usil among them) keep the SX timing described above. See [[2026-12-progress-since-1215-meeting]] for the results.

## Step 4: baseline timing on the same rows
- **Word-align**: `build_wordalign.py` (SimAlign + LaBSE word alignment, the ta12k code with the v3 timing fix),
  `wordalign_align.sbatch`, 8 shards of 1 GPU; a word is written once aligned ([[2026-09-wordalign-matched-utterances]]).
- **Hibiki**: `contextual_alignment_jieba.py` with Qwen3.6 as scorer, `hibiki_align.sbatch`, 16 shards. The paper's
  post-processing (spike removal, +2 steps) is applied in `collect_trajectories.py` = **Hibiki lag 2**. **Hibiki lag 0**
  (2026-11-29) drops the 2-chunk margin ([[hibiki-baseline-vs-paper]]). A failing row is repaired, not dropped (`repair_hibiki_row.py`).
- **Same rows.** D25 (2026-11-22): baselines train on the consensus rows; D31: "mostly the same rows is enough", a row one
  method cannot time is missing for that method only. The filters below decide once; the kept rows go to every method.
- **Why the same filtered rows.** The filter helps all three methods. Gemma change from v6 (unfiltered) to v6f5 (filtered),
  960 ms, ACL / tst-COMMON / RealSI / hard clean-222 / control: consensus-ST +3.4 / +2.7 / +4.7 / −1.8 / +0.3; word-align
  +2.4 / +1.3 / +1.0 / −1.9 / −1.4; Hibiki +3.6 / +3.9 / +5.4 / −2.2 / −4.4 (the v6 Hibiki model ran faster: ACL
  latency 2.57 vs 3.65 s). Filtered ST against unfiltered baselines would overstate ST (`archive/V6F5_SAME_ROWS_20261127.md`).
- **Target timing** (centroid = mean write position, 0-1; on C's rows): Hibiki lag 0 .540, consensus C .593, Hibiki lag 2
  .696 (`v6s_arms_20261127/HIBIKI_SAME_LATENCY_RULE.md`).

## Step 5: filters after timing
History (share = ST target share written in the last chunk). v6 was designed with **D8 only** (D11: stalls and end dumps
are the method's problems). v6 trained at share .457 (v5 .326, v4 .275; D26) → `zh_f80` (D30, share .384) → **v6f5**
(2026-11-26, full v5 filter, .326) → **arms B / C** (2026-11-27, + silence limit; C .323) → **C chosen** 2026-11-30
(12,000 rows). D29's `zh_filtered` (8,169 rows) was frozen, unused. Every later zh arm (S, H, Usil, grown rows) uses C's filters.

| Filter | Script | Removes a row when |
|---|---|---|
| **D8** (design decision 8, the trajectory check) | `freeze_v6.py`; also in the filter jobs | a system has no trajectory, the step count ≠ source chunks, or `"".join(trajectory)` ≠ the reference |
| **timing rules** | `archive/hard_set_v5_timing_20261110/decoder_rules_v5.py` (rules of the v4 cleaning, `v4_clean_20261018/decoder_rules_v4.py`) | `reference`, `late` or `missing` (below) |
| **filter D** (end-dump filter, option D of `TIMING_QC_20261114.md`) | `post_v6/candidates_f5.py` (from `freeze_v5.py`) | fewer than 5 source chunks, or the ST last piece ≥ 80 % of the reference |
| test reserve | `candidates_f5.py` | the row is reserved for hard test v2 (`reserved_ids.txt`) |
| **silence limit** | `v6s_arms_20261127/candidates_stall.py` | the ST target has 6+ empty chunks in a row between its first and last write |
| duplicates, caps, draw | `freeze_v6.py` | literal duplicate source; > 16 rows per lemma or > 3 per (lemma, cue); seeded draw per bucket |
| **"still waits"** (grown rows only) | `multisent_20261208/mg_filter.sbatch` (`jt_filter.sbatch`: decision 3) | a sentence was added before the clip and the planned word no longer waits (below) |

**The timing rules.** `diagnose_waits.py` lists **stalls**: tokens the futures never agreed on, flushed only at the end.
For each stall the "ready" chunk is where word-align writes that character (for the sense word: the later of that and the
cue chunk); chunks the stall blocks after it are **pointless**. Classes: `structural` (max P(token | true continuation)
< 0.001), `heard`, `byte`, `open_word` (a listed word still open), `justified` (no pointless chunk).
- `reference`: structural with ≥ 2 blocked and ≥ 2 pointless chunks; heard with max P_true < 0.02 and ≥ 2 pointless; byte
  with ≥ 2 pointless. In words: the vote stalls on the reference's own wording, not on the ambiguity.
- `late`: open_word with ≥ 2 pointless; or the planned word's list entry settles never or in the last 3 chunks, stays open
  ≥ 3 chunks and settles ≥ 2 chunks after the cue.
- `missing`: no ST, word-align or Hibiki trajectory. Waves without a Hibiki run put word-align in the Hibiki slot (only
  "missing" reads it; `filter_count_v6tfar.sbatch`, Haoling 2026-12-06).

**Counts for C** (`archive/v4_vs_C_20261130/README.md`; RUN_BOARD 2026-11-26 13:40): synthesized 22,734 timed → timing rules
−6,804 → filter D −436 → test reserve −95 → 15,399 → silence −529 → duplicates, caps, D8, draw → 10,716. Far speech
2,579 → 1,481 → 1,284 in C. The `reference` rule alone removes 12-14 % of fresh synthesized and 19-27 % of fresh speech
rows (`joint_20261210/why_filtered/README.md`).

**The "still waits" check** (2026-12-09). A row grown from a reviewed speech clip by adding sentences may get context
before the ambiguous word. It is kept only if the detection list names the planned word and settles it never or after
max(heard chunk, listed chunk). H-long (wave wmg1), rows left: 3,478 timed → timing rules 2,287 → filter D 2,283 →
silence 2,049 → still waits (145 of 673 rows with a sentence before pass) → 1,521 (RUN_BOARD 2026-12-09). For Usil-long
(wmg2) it was narrowed: out only if the word waited in its origin short row and no longer waits (107 rows; 2026-12-11).

## GPU cost per 1,000 rows

| What | Rows | GPU-h | GPU-h per 1,000 rows | Source |
|---|---|---|---|---|
| canary: detection (48 rows in 21 min) / SX timing (12.6 s per row on 2 GPUs) | 48 / 48 | – | about 7 / about 7 | `final_stage/README.md`; RUN_BOARD 2026-11-20 17:57 |
| detection test (`code_v31`) / v5 ST timing (`code_v27`) | 2,000 / v5 sets | 13.2 / 80 | 6.6 / about 6 | RUN_BOARD 2026-11-20 14:30 |
| final stage, zh waves w1 / w2 / w3b (this account's shares) | 4,414 / 4,679 / 5,446 | 69.1 / 66.3 / 89.5 | 15.7 / 14.2 / 16.4 | RUN_BOARD 2026-11-29 ~01:00 |
| final stage, wft1 / wft2 / w6tfb | 1,016 / 2,171 / 4,394 | 16.7 / 38.7 / 73.0 | 16.4 / 17.8 / 16.6 | RUN_BOARD 2026-12-06 22:42, 12-07 19:23, 12-07 04:56 |
| final stage, German w_deu2 / w_deu3 | 5,115 / 7,712 | 85.4 / 81.0 | 16.7 / 10.5 | RUN_BOARD 2026-12-13 02:35 |
| final stage, zh `wmg3` (grown rows up to 58 s) | 7,535 | 193.9 | 25.7 | RUN_BOARD 2026-12-14 00:17 |
| final stage, zh `wnoxc` (NoX rows re-timed with completion; detection lists reused) | 12,705 | 81.1 | 6.4 | RUN_BOARD 2026-12-17 23:40 PST |

In practice the whole final stage costs about 15.6 GPU-h per 1,000 rows (RUN_BOARD 2026-11-29), a little above the
canary's about 14 (7 detection + 7 timing; `final_stage/README.md`). Why it is higher, why w_deu3 is lower, and word-align /
Hibiki cost: not recorded.

## What is known to go wrong
1. **Detection misses and early settles** make the vote write before the cue, i.e. guess (accuracy above).
2. **The yardstick floor causes end dumps.** With ε = 0.02, a token whose P(token | true continuation) < 0.02 needs
   absolute P ≥ 0.001 under every natural future (0.004 targeted); below 0.001 even a perfect future fails, and the token
   waits for the forced last-chunk commit. In 36 sampled v6 rows with ≥ 80 % in the last chunk, 21 blockers had P_true
   < 0.001, and removing the floor would release 27 of 36 earlier. Causes: rare-sense term 11, low-probability synonym /
   filler / reordering 14, listed word with late or null `settled_chunk` 6, cue at the end 3, natural futures rewording
   a non-listed word 2 (`post_v6/st_inspect/analysis_dump80.md`).
3. **Long stalls are mostly not the ambiguity.** Of 36 sampled stalls of 4+ chunks only 14 are the expected wait for the
   cue; the rest come from the detection list with `close_at_settled` and the strict targeted ratio, and from reference
   wording the translator never predicts (`analysis_stall4.md`).
4. **The rule `reference` removes more long rows.** One never-agreed token blocks everything after it until the source
   ends, so a long row loses more. Usil-long's grown rows (wave wmg2) lose 31.5 % (938 of 2,980); by source chunks
   16-20 27.0 %, 21-25 31.3 %, 26-30 33.1 %, 31+ 39.7 % (68 rows). The stall sits in the original clip in 436 of 711
   aligned removed rows, so the added sentences are not worse. The median stall blocks 10 chunks, all pointless, yet has
   0 pointless chunks before its own English sentence ends. A sentence-end release would keep a net 200-390 more rows
   (upper bound; `joint_20261210/why_filtered/README.md`). *Outcome (added 2026-12-20):* this grown-row release was not built;
   the related sentence-end completion was run as NoXCp from 2026-12-17 (see "Since 2026-12-17"), and
   `long_rows_plan_20261212/PLAN.md` options a / b were overtaken by the single-sentence pivot.
5. **Long target silences teach the model to stop.** ST rows with a silence of 6+ chunks: v4 2.2 %, v5 2.2 %, v6 11.7 %,
   v6f5 5.0 %. Truncated outputs on hard clean-222: v4 0, v5 0, v6 12, v6f5 10. Most are far rows
   (`archive/stall_diag_20261127/DIAG_A.md`). This is why `candidates_stall.py` exists.
6. **Late first writes.** The first write is late in 1.5 % of v6 rows, plus about 1.9 % hidden behind filler first
   pieces ("嗯，呃，") from *Well / um* sources: about 3.4 %, near v4 (RUN_BOARD 2026-11-22 ~13:00; `analysis_late_first.md`).
7. **"Still waits" is strict, not a sign of changed detection.** In 413 of its 528 removed H-long rows the detection did
   not list the planned word in the origin short row either (`why_filtered_20261210/README.md`).
8. **The filters are method-relative**: the timing rules read ST's stalls and word-align's write chunk. They are applied
   once and the same rows go to every method (above).
9. **Unfinished sentences (found 2026-12-15).** With `--hold-across-sentences`, completion is off, so non-final sentences end
   at their own full stop in only 29.0-46.5 % of sentence ends (word-align 99.5 %); see "The cost of the fix" and
   "Since 2026-12-17".

## Sources
Under `CMU_research_SMT/` (BABEL copies under `~/slurm_runs/`):
- `hard_set_v6_build_20261118/final_stage/` (`README.md`, `code/fs_{detect,merge,decode}.sbatch`,
  `code/build_{ambiguity_tsv,settled_list_v6}.py`, `ref/{wordalign,hibiki}_align.sbatch`); `post_v6/` (`candidates_f5.py`,
  `candidates_f80.py`, `freeze_v6.py`, `repair_hibiki_row.py`, `st_inspect/analysis_{dump80,stall4,late_first}.md`)
- `archive/ambiguity_v3_20261010_v6_mirror/` (`README.md`, `patch_cross_sentence.py`, `patch_detect_cross.py`, `code_v31/ambiguity_list.py`)
- `hard_set_v6_design_20261117/DESIGN.md`; `archive/results/v5_hard_drop_diagnosis_20261117.md`; `archive/hard_set_v5_timing_20261110/`
  (`decoder_rules_v5.py`, `freeze_v5.py`, `TIMING_QC_20261114.md`); `archive/stall_diag_20261127/DIAG_A.md`
- `v6s_arms_20261127/{candidates_stall.py,HIBIKI_SAME_LATENCY_RULE.md}`; `archive/v4_vs_C_20261130/README.md`; `archive/V6F5_SAME_ROWS_20261127.md`
- `ablation_composition_20261206/` (`filter_count_v6tfar.sbatch`, `long_rows_plan_20261212/PLAN.md`, `multisent_20261208/`
  with `mg_filter.sbatch`, `why_filtered_20261210/README.md`, `joint_20261210/why_filtered/README.md`)
- `RUN_BOARD.md`, entries cited by date

## Related
[[consensus-timing]] · [[oracle-future-vote]] · [[2026-10-ambiguity-sampler-v3]] · [[2026-12-v6-results-notes]] · [[babel-cluster]]
