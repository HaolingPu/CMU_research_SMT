---
title: Hard ambiguity dataset v6 — pipeline and launch (zh)
type: experiment
tags: [hard-ambiguity, dataset, synthesis, timing, v6]
sources:
  - ../../hard_set_v6_design_20261117/DESIGN.md
  - ../../hard_set_v6_design_20261117/V5_CHAIN_MAP.md
  - ../../hard_set_v6_design_20261117/REVIEW_20261118.md
  - ../../hard_set_v6_build_20261118/
  - ../../archive/V6F5_SAME_ROWS_20261127.md
  - ../../v6s_arms_20261127/RESULTS_5s_20261128.md
  - ../../same_rows_C_20261129/
  - ../../archive/v6s_armD_20261129/
  - ../../archive/v6s_armD14k_20261129/REPORT_select_14k.txt
  - ../../v6s_dev_compare_20261129/results_20261130/report_dev400.md
  - ../../archive/v4_vs_C_20261130/README.md
  - ../../archive/word_judgments_20261130/
  - ../../archive/word_judgments_20261130b/
  - ../../archive/v6s_swap_20261130/RESULTS_DEV_20261201.md
  - ../../archive/topup_plan_20261130/
  - ../../archive/hard_set_v6t_20261130/README.md
  - ../../archive/hard_set_v6t_post_20261205/README.md
  - ../../near_quality_20261204/README.md
  - ../../archive/pipeline_bug_hunt_20261202/FINDINGS.md
  - ../../RUN_BOARD.md
created: 2026-11-18
updated: 2026-12-20
---

# Hard ambiguity dataset v6 — pipeline and launch (zh)

**Status 2026-11-18 10:00: running.** Writer half 1 (shards 0–79) and speech mining run on BABEL; half 2 (shards 80–159) is
packaged for a labmate's account. Chinese only, target **≥ 12,500 rows after every filter**, stop after [[consensus-timing]]
(no automatic training). The design notes with every decision are `hard_set_v6_design_20261117/DESIGN.md`; the exact v5 chain,
yields and gotchas are `hard_set_v6_design_20261117/V5_CHAIN_MAP.md`.

> **Update 2026-12-13 (supersedes the status above).** The build finished: 22,734 synthesized + 9,076 speech rows were
> timed by 2026-11-22. The "≥ 12,500 rows" target became 12,000 rows, 4,000 per gap bucket (D25), and training did run
> (D24 / D25). On 2026-11-30 Haoling chose **version C** (`hard_ambiguity_v6/zh_f5sC`, 12,000 rows) as the zh version.
> The pipeline as it ran, stage by stage: [[ambiguity-data-synthesis]]. New sections below: decisions D10–D32, the arms,
> the choice of C, v4 against C, the swap version, the top-ups after C, and the bug hunt.
>
> **Later (note 2026-12-20; the page above stops at 2026-12-13).** Main system: Usil, tentatively (Haoling 2026-12-14).
> NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp
> timing recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2
> main set (`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows.
> Version C is therefore the 2026-11 reference set and the base of the Usil family, not the current training set. What changed
> since 12-15 (single-sentence setting, v7r / v7w rows, natural arm): [[2026-12-single-sentence-pivot]] and
> [[2026-12-progress-since-1215-meeting]]. Headline test rules: [[2026-11-test-sets-and-eval-rules]].

## What a row is
An English utterance where an ambiguous word (e.g. *bank*) comes early, the context keeps two senses open, and a later word —
the **cue** — decides the sense; the two senses translate to different Chinese words. A system must write the word's
translation before the cue arrives (or wait). Used both as training data for the timing methods and as the source of a
hard test set (the test set itself, cleaned 222 items, stays frozen).

## Why v6 (v5 < v4)
v5 (frozen 2026-11-15, 10,400 rows: 8,232 synthetic + 2,168 mined speech) trained a weaker sense model than v4 (12,500 rows).
Final-audio scores at 960 ms (2026-11-18, `faa_zh_pad2s_20261027/clean_scores_seg960.tsv`, control `faa_eval_ctrlpad_20261010`):

| set | system | XCOMET | COMET-22 | sense correct | YAAL CU (2 s-padded source) |
|---|---|---|---|---|---|
| hard, clean 222 | v5 ST | .809 | .854 | **.559** | 1,040 ms |
| hard, clean 222 | v4 ST (3 runs) | .803 / .810 / .808 | .848–.851 | **.613 / .653 / .658** | 1,189–1,300 ms |
| hard, clean 222 | v5 word-align | .756 | .829 | .414 | 636 ms |
| hard, clean 222 | v5 Hibiki | .816 | .858 | .608 | 2,560 ms |
| control, 100 | v5 ST / v4 ST | .871 / .868 | .877 / .873 | — | 822 / 1,005 ms |

Overall quality is the same; **v5 loses 5–10 points of sense accuracy** (below all three v4 ST runs; vs v4 ST alone p 0.118).
v5 ST still beats v5 word-align by +.047 XCOMET / +.145 sense (p 0.000). Haoling's three suspected causes (2026-11-18):
1. **Cross-sentence early output** — the v5 timing ran `code_v27` with `--sentence-end-completion`: at a source sentence end the
   rest of the sentence was written without futures, so a word whose cue sits in the next sentence was written before its cue.
   25.6 % of v5 rows have the cue in a later sentence (v4 4.5 %); 79 % of those were written early. Fixed in `code_v30`
   (`--hold-across-sentences`, arm SX); smoke run 16 / 16 listed cross-sentence rows now wait for the cue.
2. **The detection call** (find the ambiguous words + settle chunk before timing, see [[2026-10-ambiguity-sampler-v3]]) was not
   tuned for multi-sentence passages.
3. **Less data** (10.4k vs 12.5k).

## Decisions (D1–D9)
- **D1** consensus-timing rules (reference stalls, late settle, end dumps) leave the dataset build: picking rows with our own
  timing method is circular; they move to the method part of the paper. *(Not followed for the chosen set: v6f5 and C, from
  2026-11-26, use the v5 timing rules and end-dump filter D again; see D11 and "Arms" below.)*
- **D2** the Qwen sense-pair (zh DIFFERENT / SAME) step is dropped; WordNet category grouping is enough.
- **D3** gate: p_full ≥ 0.8, ≥ 0.3 bit, cue = the word with the biggest jump, and the cue word gives ≥ half of the rise.
- **D4** late-settle / end-dump rows are kept (method weaknesses, studied in the method part). *(Superseded for C, as D1.)*
- **D5** no first-half (prefix) judge: every code-checked first half gets one ending per sense; the judge on the full
  utterance is the only ambiguity check.
- **D6** one ending retry when the code check fails or p_full < 0.8.
- **D7** speech: the merged Qwen3.8 check is dropped; same judge and gate as the synthetic source; the clip always runs through
  the sentence after the cue's sentence; spaCy POS check; blind re-audit of ~100 rows after B2.
- **D8** after timing, ONE row check: every timed system produced a trajectory and `"".join(trajectory)` equals the final
  reference (removes crashed, timed-out, truncated rows; end dumps pass).
- **D9** uncommon-sense pairs (two non-dominant senses) are kept: pair screen 0.320 vs 0.337 v6 gate items per request,
  groups with a row 40 % vs 38 %.
- Overnight answers (Haoling 2026-11-18 01:00): zh only; detection = the new cross-sentence prompt (`code_v31`) with thinking on;
  stop at timing; half 2 package in Li Lab group data, Haoling pushes the git repo herself. *(Superseded: "stop at timing"
  by D24 / D25; the half 2 package moved to `/data/user_data/haolingp/v6_share`, because Wilson's account is not in the
  `li_lab` group.)*

## Decisions D10–D32 (`hard_set_v6_design_20261117/DESIGN.md`, one line each)
- **D10** (11-18) No zh different-Chinese (sense-pair) check comes back; the lexicon's coarse categories are enough.
- **D11** (11-18) D8 stays the only check after timing; stalls, end dumps and late writes stay visible. *Not followed for the
  chosen set: v6f5 (11-26) and C put back the v5 timing rules and end-dump filter D, and C adds a silence cap. DESIGN.md
  never recorded this (`archive/pipeline_bug_hunt_20261202/FINDINGS.md` W5).*
- **D12** (11-18) spaCy part-of-speech step for speech mining (`pos_tag_v6.py`; mining rerun → `out_v6b`).
- **D13** (11-18) A request whose first half fails the code check gets one more first half (one round only).
- **D14** (11-18) Final set > 12.5k rows; far rows are few, so a far top-up later. *Size superseded by D25; the far top-up ran
  after C as v6t / v6tf.*
- **D15** (11-18) The cue is the settle word (section "Cue rule" below).
- **D16** (11-18) The run must give a complete hard set directly: curves for every decided row, curve backfill, tail chained.
- **D17** (11-18 15:42) B2 = Claude Opus 5.5; pass = no major error and score ≥ 85.
- **D18** (11-18) Wilson's handoff is the writer only (half 2, PR #212); every later step runs on Haoling's account.
- **D19** (11-20) Wilson's account also runs detection + timing for 3/5 of the rows.
- **D20** (11-21) Timing first for the synthesized waves w1 + w2 (22,734 rows); the speech wave w3 (9,076 rows) paused.
- **D21** (11-21) Wilson runs only the synthesized waves; the speech waves w3 + w3b run on Haoling's account; D20's pause ends.
- **D22** (11-21) Wilson's run stalled, so his w2 (7,020 rows) was copied to this account as w2b.
- **D23** (11-21) D22 reversed: Wilson resumed, keeps w1 + w2; w2b parked.
- **D24** (11-22) Train zh now on every kept synthesized row; de / ja translation stopped; Japanese moves to Wilson. *Replaced
  by D25 the same day.*
- **D25** (11-22) Train on 12,000 synthesized rows, 4,000 per gap bucket; consensus-ST first; baselines on the same rows.
- **D26** (11-22) Train v6 zh as frozen, although its consensus-ST last-chunk share is .457 (v5 .326).
- **D27** (11-22) A larger hard test set next to the frozen 222, from v6 rows no training set uses.
- **D28** (11-22) That set (hard test v2) has about 3,000 rows and may hold speech rows (as scored: 1,702 items,
  `v6s_arms_20261127/RESULTS_5s_20261128.md`).
- **D29** (11-22) Report no-filter and filter settings with every method on the same rows; `zh_filtered` (8,169 rows) built.
  *Replaced by D30.*
- **D30** (11-22) The filtered setting has 12,000 rows from the whole pool; only rows with ≥ 80 % of the consensus-ST text in
  the last chunk are removed; a short far bucket is filled with speech rows → `zh_f80`.
- **D31** (11-22) Mostly the same rows is enough: a row one method cannot time is still used by the others.
- **D32** (11-30 22:56) Write more zh rows now on Wilson's account, no small run; one Qwen3.6 check (natural English,
  different Chinese) filters the new set only.

## Pipeline
Shared steps 1, 3–7, 9; steps 2 and 8 differ by source.

| # | Step | Source 1: synthetic | Source 2: mined speech ([[gigaspeech]]) |
|---|---|---|---|
| 1 | Lexicon | `lexicon_v5c` (WordNet + wordfreq, zipf ≥ 3.0): 9,324 entries / 7,899 lemmas | same |
| 2 | Candidates | `plan_v6.py` → 119,110 requests (one group per unordered sense pair, 5 requests each; common 77,950 / uncommon 41,160); Qwen3.6 (thinking on) writes the first half → code check → one ending per sense (`.i` / `.r`) → code check | `mine_v6.py`: transcript search over GigaSpeech XL, v5 records reused as a cache; clip through the next sentence; drop when the word repeats in the clip |
| 3–4 | Judge + gate | Qwen3.6 letter log-probs per prefix (`judge_pairs.py full`), gate D3; one retry (D6) | same judge, MIN_BITS 0.3; source-1 cue rules + spaCy POS applied afterwards (open) |
| 5 | Reference ×3 | Qwen3.8 translates 3 times | same |
| 6 | Must-guess | SimAlign + LaBSE: the word must be translated before the cue | same |
| 7 | B2 review | Claude Opus 5.5 (`claude -p`, on the Mac; the v5 reviewer, effort high from the Mac's settings), WMT26 GEMBA-ESA + blind sense letter, tries 1–3; pass = no major error, score ≥ 85, planned sense ([[llm-as-a-judge]]; D17; v5: score > 90) | same |
| 8 | Audio | TTS + [[mfa]] | the real clip + MFA |
| 9 | Merge → detection → timing → D8 → caps | `merge_v5.py` (END-time gap 1–6 chunks), detection `AMBIGUITY_CODE_DIR=code_v31` thinking on, timing arm SX `CODE_DIR=code_v31`, word-align + Hibiki for comparison, D8 check, caps ≤ 16 per lemma / ≤ 3 per (lemma, cue) | same |

*(Row 9 as run for C adds, before the caps: the v5 timing rules, filter D, the hard test v2 reserve and the silence
cap; see [[ambiguity-data-synthesis]] §9.)*

### Changes from v5 in one list
No prefix judge; lower gate (v5: prefix open ≤ 0.707, retry at 0.9); uncommon pairs; no zh sense-pair step; no speech
merged check; clips always include the next sentence; END-time chunk gaps from the start; cross-sentence timing fix;
new detection prompt; one post-timing check instead of the timing rules (`decoder_rules_v5.py`) and end-dump filter. *(The last point held for the
first v6 release only; C uses D8 plus the v5 timing rules, filter D, the hard test v2 reserve and a silence cap.)*

## How it runs (2026-11-18)
- Code: `CMU_research_SMT/hard_set_v6_build_20261118/` = BABEL `~/slurm_runs/hard_set_v6_build_20261118/` (md5-checked),
  manifest `run_manifest.txt`.
- Package for both accounts: `/data/group_data/li_lab/haolingp/v6_build` (46 G: Qwen3.6-35B-A3B-FP8, the vLLM env with
  rewritten shebangs, nltk data, code, inputs, SHA256SUMS), built by `stage_package.sbatch` (job 11197635).
- Writer: `write_v6.sbatch`, one GPU per shard (~745 requests, ~6–7 h on an L40S), chain prefix1 → check → endings → gen →
  check → judge → retry → gen2 → check → judge → `end=`. Half 1: jobs 11197789 (canary, shard 0), 11198465 (1–50),
  11198466 (51–58), 11198782 (59–79); output `/data/group_data/li_lab/haolingp/v6_build_out/half1`. About 90 % of first
  halves pass the code check. Half 2: `HALF2_README.md`, shards 80–159, not started. *(Superseded: half 1 finished
  2026-11-20 12:08; half 2 ran on Wilson's account and was checked finished at 2026-11-20 14:10 (391.8 GPU-h; RB
  2026-11-20 12:08, 14:10; `de_usil_plan_20261210/notes_zh_recipe.md` §3).)*
- Mining: jobs 11197450 (canary, pass 2.4 % vs v5 1.88 %) + 11197605 (35 tasks); 33 / 36 done at 09:31.
- On [[babel-cluster]]: preempt_qos (24 GPUs / 100 submitted jobs per user); `/data` is not visible on the login node, so
  sbatch scripts live in home; Qwen3.6 does not start on RTX_PRO_6000.
- Next (not launched): `v6_step.py items` over both halves → steps 5–9. `decode_v5.sbatch` hard-codes `CODE_DIR=code_v27`,
  arm ST and `AMBIGUITY_CODE_DIR=code`; all three must change. *(Done: the tail ran 2026-11-19 to 11-21; detection + timing
  ran through `hard_set_v6_build_20261118/final_stage/final.sh` with `code_v31` / arm SX on both accounts; 31,810 rows timed
  by 2026-11-22 01:37.)*

## Yield (for planning)
*(Planning estimates of 2026-11-18. Superseded by the measured counts: 59,361 gate items, 40,525 must-guess, 27,659 B2
passes, 22,734 timed synthesized rows; 10,716 synthesized + 1,284 speech rows in C. Full table: [[ambiguity-data-synthesis]].)*
v5 synthetic: 117,062 requests → 34,217 gate items (29 %) → must-guess 27,541 → B2 13,870 → timed 13,812 → merged 12,266
→ rules 8,673 → final 8,232 (0.070 final rows per request; B2 is the biggest loss, ~50 %).
**v6 measured on the first 8 finished shards (2026-11-18 ~10:50, 5,960 requests): 0.262 gate items per request** (common 0.27,
uncommon 0.25), not the pair screen's 0.33 (the screen had a second prefix). 119,110 requests → ~31k gate items; with v5's
later rates and D8 in place of the rules, ~11k synthetic rows — fewer if B2 passes less without the DIFFERENT filter. 12.5k
needs the speech source (≥ 2–3k rows) or more synthetic rows. (An earlier estimate here, 13–14k from synthetic alone, used
the screen's rate.) First try vs retry: 0.119 vs 0.048 items per ending call; 25 % of the items are minimal pairs (both
endings of one first half pass); p_prefix < .2 for 56 % of items.

## Pilot review, 2026-11-18 afternoon (D17)
The tail was run on the 11 finished shards (8,195 requests): 2,486 settle-rule items → must-guess 1,919 (77.2 %) → B2.
- Reviewer Sonnet 5.5 high, rule "> 90" (v5's rule): try 1 523, try 2 +155, try 3 +71 → **749 rows (39.0 %)** → about
  12,100 synthetic rows for the full run (× 1.114 for the second writer pass, measured on one shard) before audio / gap / D8 / caps.
- Same reviews, rule "≥ 90": **986 rows (51.4 %)** → about 16,000; with v5's later rates (gap 88 %, caps 95 %) about 13,400
  final synthetic rows. 443 review records change verdict, all with score exactly 90.
- **Decision (D17, final 15:42): Opus 5.5, pass = no major error and score ≥ 85.** Haoling's rule is "no major error;
  minor errors are fine"; "> 90" was removing half of the references without a major error. Sonnet high was asked for
  first and dropped: the two Sonnet lines above show it scores lower without finding more major errors.
- Three tries with Opus on the same 240 rows: "> 90" 120 (50.0 %, the v5 rate), "≥ 90" 140, "≥ 85" 166 (69.2 %), no score
  rule 171 (71.3 %); Sonnet high "≥ 90" 118. Opus "> 90" keeps as many rows as Sonnet "≥ 90": the threshold decides the
  count. In v5's Opus reviews a row with a major error scores 58 at the median (70 at most), and of the 9,123 try-1 rows
  with no major error only 4,412 score > 90 (2,145 rows without any error line score 85-90). With "≥ 85" the full run
  should give about 21,500 synthetic rows before audio / gap / D8 / caps (v5 full under "≥ 85": 71.4 %). No --effort flag
  in the runner; the Mac's Claude settings give high.
- Reviewer effect, same 240 rows, rule "> 90": Sonnet high 30.8 %, v5's reviewer (Opus 5.5 default) 44.6 %. Major-error
  rows 31 vs 15; where only Opus passes (42 rows) Sonnet marked no major error (28 of them no error line at all, score
  85-90). So the lower rate is the reviewer's score scale, not worse data.
- Must-guess word: of the 749 passing rows, 284 have the settle word as the earliest of the three words; of the other 465,
  ≥ 314 also pass before the earliest word, ≤ 151 (20 %) only with the settle word. Kept on the settle word (D15).
- Not blind, my read of 40 passing sentences each: the pilot and v5 both have sentences whose two halves do not join
  grammatically (v5's known "writer English weak"), roughly a quarter of each sample.
- Audio + merge test (part v6p, 2026-11-18 evening; `tts_v6.sbatch`): the 1,245 pilot rows passing "≥ 85" on the stored
  Sonnet answers → MOSS-TTS (4 shards, 7-10 min each) → MFA → merge: 1,075 kept (86.3 %; v5 88 %). Lost: a word not
  aligned by MFA 85, no timing 7, cue more than 6 chunks later 74, same chunk 4. Buckets near 348 / middle 491 / far 236:
  22 % far rows against 10 % in v5, the effect of the settle cue (D14's far top-up may not be needed). Projection for the
  written rows of the full run: ~31,000 must-guess rows × 69 % × 86 % ≈ 18,500 before the trajectory check and the caps.
  *(Measured: 40,525 must-guess rows → 22,734 after audio. The far top-up was needed after all: after C's
  filters only 2,503 synthesized far rows were left.)*
Files: `hard_set_v6_build_20261118/reviews_pilot/` (`pilot_b2_report.txt`, `opus_check/`, `run_notes.txt`).

## Cue rule since 2026-11-18 noon (D15)
The cue is the **settle word**: the first word after the ambiguous word from which P(intended) stays ≥ .8 to the end of
that word's sentence (the speech miner's rule, now for both sources). A row passes when p_full ≥ .8 and P at the ambiguous
word and P before the settle word are both ≥ .3 bit below p_full. The biggest-jump word and the writer's named cue are
recorded only. Why (a Codex review, checked on data): right after the labelled cue P(intended) was < .5 in 9.9 % of the v5
B2-pass rows (14.2 % of the v6 pilot), and the settle word came later than the labelled cue in 36.7 % (46.6 %).
On 11 shards (8,195 requests): 2,108 rows under the old rule → 2,486 under the settle rule (0.303 per request; 31 % of
them in pairs); the distance from the word to the cue spreads to 2–16 words. Known limits: 5.9 % of settle cues are
function words; the judge (Qwen3.6, no thinking) can settle later than a person would (*blast … The resulting backlash
quickly exposed our flawed sustainability metrics*: backlash only reaches .36, the settle word is *sustainability*);
rows that settle before the writer's cue have no curve and are skipped. `v6_step.py items ... <settle|writer>`.

## Review 2026-11-18
`hard_set_v6_design_20261117/REVIEW_20261118.md`: no bug in the running code; open design points — nothing before B2 checks
that the two senses need different Chinese words (20 % of common-pair items sit on a pair the v5 check called SAME); only D8
after timing while v4 / v5 trained on rule-cleaned rows; few far rows (~5 % estimated: the 11-05 writer prompts, no far6 /
mid34); speech mining skips forms shared by two lexicon entries (1,878 of 7,899 lemmas) until a POS step exists.
*(Outcome: different Chinese → D10, no check; a Qwen3.6 check came back only for the v6t top-up (D32). Only D8 → D11, later
not followed for C. Far rows → D14, then v6t / v6tf. POS step → D12.)*

## Open (as of 2026-11-18; status 2026-12-13 in italics)
- spaCy POS filter on mined rows needs an install (Haoling's OK); counts reported with and without it. *Done (D12).*
- Detection prompt: an 11-17 test found no gain from `code_v31` over `code_v30`; Haoling chose `code_v31`. *Used for every
  v6 wave.*
- The cross-sentence fix leaves one TODO: after the cue, the rest of a finished sentence waits for the vote. *Addressed
  2026-12-17 / 12-18, not in the v6 arms of this page: on 2026-12-17 it turned out that `--hold-across-sentences` had switched
  sentence-end completion OFF in every v6 arm (a non-final sentence was finished at its own full stop in only 29.0-46.5 % of
  sentence ends, cue in a later / the same sentence; word-align 99.5-99.8 %). New rule: completion on, last clip zero-padded to 960 ms (NoX-Pad, NoXCp; see
  [[2026-12-progress-since-1215-meeting]]).*
- B2 runs only on the Mac; half 2's rows go through the same B2 run there. *Done (parts a + b, 2026-11-20).*

## What happened after 2026-11-18 (summary)
- 11-18 → 11-20: writer, both halves; speech mining (6,215,762 word uses judged, 145,851 pass).
- 11-19 → 11-21: gate items (59,361), translation ×3, must-guess, Opus B2 (27,659 synthesized + 10,627 speech pass), audio
  and merge.
- 11-20 → 11-22: detection + SX timing on two accounts: 22,734 synthesized + 9,076 speech = 31,810 rows (RB 2026-11-22 01:37).
- 11-22: v6 zh frozen and trained (D25, D26); from then on arms (next section) until 11-29.
- 11-30 ~10:35: Haoling chose C. 11-30 → 12-06: Qwen row check, swap version, v6t far top-up (for later arms, not C).
Stage-by-stage counts: [[ambiguity-data-synthesis]].

## Arms built to choose the final set
Every arm is a 12,000-row consensus-ST training set unless noted, frozen by `post_v6/freeze_v6.py` under
`/data/group_data/li_lab/haolingp/data_synthesis/hard_ambiguity_v6/`. "Last" = mean share of the consensus-ST text written at
the last chunk (v4 .275, v5 .326; RB 2026-11-26 ~14:30).

| arm (release) | frozen | rows: far / middle / near | rule beyond D8 + caps | last | fate |
|---|---|---|---|---|---|
| v6 (`zh`) | 11-22 11:44 | 4,000 each, synthesized | none (D11) | .457 | trained |
| `zh_filtered` | 11-22 | 8,169: 2,718 / 2,726 / 2,725 | v5 filter, subset (D29) | – | never trained (D30) |
| v6f80 (`zh_f80`) | 11-23 06:00 | 4,000 each; far has 594 speech | ST ≥ 80 % in last chunk out (D30) | .384 | trained |
| v6nm (`zh_nm`) | 11-25 20:19 | 0 / 6,000 / 6,000 | none | .455 | trained |
| v6f5 (`zh_f5`) | 11-26 | 4,000 each; far 2,783 synth + 1,217 speech | full v5 filter: timing rules + filter D | .326 | trained, 3 methods |
| A (`zh_f5nm`) | 11-26 14:30 | 0 / 5,918 / 6,082 | v5 filter | .344 | trained |
| B (`zh_f5sB`) | 11-27 18:45 | 2,503 / 4,749 / 4,748, no speech | v5 filter + silence cap | .341 | trained |
| **C (`zh_f5sC`)** | 11-27 18:45 | 2,503 synth + 1,284 speech / 4,107 / 4,106 | v5 filter + silence cap | .323 | **chosen** |
| D (`zh_f5sD`) | 11-29 19:23 | 12,942: 2,322 / 4,678 / 5,942 | C's + settle at .7 and ≥ .5 bit | .334 | dev: not taken |
| D14k (`zh_f5sD14k`) | 11-29 20:48 | 14,000: 2,322 / 5,736 / 5,942 | D + 1,058 unused speech middle rows | .324 | dev: not taken |
| swap (`zh_f5sCswap`) | 11-30 22:19 | as C; 2,026 rows swapped | Qwen-check passers swapped in | .321 | dev: keep C |

Sources: RB 2026-11-22 11:44 and 22:23, 11-23 06:37, 11-25 20:40, 11-26 ~14:10 and ~14:30, 11-27 18:45, 11-29 19:23 and
20:56, 11-30 22:19; `archive/v6s_swap_20261130/README.md` (the swap release sits in `v6_swap_experiment_20261130/`).

**Why each step.** v6 had the most end dumps (last .457) and was behind v4 / v5 on the talk sets, so v6f80 and v6f5 put a
row filter back (11-26, Haoling: "Fix timing first"). The filter lifted all three methods on the talk sets, not only
consensus-ST (`archive/V6F5_SAME_ROWS_20261127.md`: Gemma v6 → v6f5 consensus-ST +3.4 ACL, +2.7 Simul-tst, +4.7 RealSI; word-align
+2.4 / +1.3 / +1.0; Hibiki +3.6 / +3.9 / +5.4), so baselines must train on the filtered rows too. v6f5 models stopped writing
mid-sentence (hard-222: 10 truncations, v4 / v5 0; `archive/speech_synth_split_20261127/TRUNCATION_HARD222.md`), which led to the
silence cap of B and C (no consensus-ST target with 6+ empty chunks between writes). C adds far speech rows to B.

**Results of the arms** (`v6s_arms_20261127/RESULTS_5s_20261128.md` §3, §4, §7, §8; RB 2026-11-27 01:40 for v6). 960 ms;
hard-222 (clean 222 items) and control on the 5 s final audio, talks on the 2 s final audio. Gemma 4 GEMBA-ESA mean (0-100);
sense = first sense word correct; YAAL on the speech only (s); talks with LongYAAL (s).

| system | hard-222 Gemma / sense / YAAL | control Gemma | ACL Gemma / LongYAAL | Simul-tst | RealSI |
|---|---|---|---|---|---|
| v4 consensus-ST | 77.28 / .653 / 2.06 | 86.32 | 75.05 / 1.81 | 76.40 / 1.60 | 70.03 / 1.90 |
| v5 consensus-ST | 74.41 / .554 / 1.93 | 85.45 | 75.67 / 1.70 | 77.65 / 1.42 | 69.30 / 1.66 |
| v6 | not on 5 s audio | not on 5 s audio | 73.59 / 2.08 | 75.90 / 1.62 | 66.64 / 1.81 |
| v6f5 | 74.04 / .568 / 2.07 | 83.71 | 77.00 / 2.03 | 78.56 / 1.47 | 71.30 / 1.79 |
| A | 74.83 / .572 / 2.01 | 85.96 | 75.06 / 1.82 | 76.39 / 1.55 | 66.63 / 1.65 |
| B | 74.67 / .595 / 1.94 | 85.70 | 74.35 / 1.73 | 76.60 / 1.41 | 66.97 / 1.65 |
| C | 74.57 / .568 / 1.96 | 87.95 | 75.55 / 1.79 | 78.52 / 1.45 | 69.21 / 1.57 |

- C is the best of A / B / C on Gemma except hard-222, where the three tie. B vs C does not isolate the speech rows: C also
  has more far rows (3,787 vs 2,503) and is later than B on every set except RealSI (§5, corrected 2026-11-30).
- C vs v4 (paired sign flip, Holm over 8 sets, §9): only Simul-tst differs, C +2.12 (Holm .0004). Hard-222 Gemma −2.71
  (item p .027, Holm .19); hard-222 sense −.086 (p .006) is the one clear v4 lead. XCOMET hard-222 −.0115 (p .13).
- Same rows as C (§10): consensus-ST beats word-align on Gemma on every set (hard-222 +10.3; ACL / Simul-tst / RealSI
  +2.4 / +2.4 / +5.9), at 0.4 s more YAAL on hard-222 (1.96 vs 1.55 s). Hibiki leads on hard-222 (−5.7 for C) but writes
  1.9 s later (3.88 s); C leads on Simul-tst (+1.6). The points are not at matched latency; see [[2026-12-baselines-on-v6]].
- Arm D came from `same_rows_C_20261129/probe_threshold_20261129/REPORT.md`: P(intended) just before the cue has median
  near .52 / middle .57 / far .65, and in a blind audit of 70 items the rule "P before the cue ≤ .7" kept 16 of 30 items the
  annotators called clear before the cue (26 of 32 not clear). Haoling chose ".7 + .5 bit" (RB 2026-11-29 18:35).
- D14k's added speech rows looked weaker in a blind spot check: genuine for both annotators 21 / 50 vs 20 / 30 synthesized
  controls, Fisher p .04, "not a strong result" (`archive/v6s_armD14k_20261129/audit/REPORT.md`).

## Choice of version C (2026-11-30)
**Dev rule** (`v6s_dev_compare_20261129/README.md`, fixed 2026-11-29 before any score of D or D14k): 400 dev items
(`dev400_zh_pad5s_20261129`: 200 synthesized from dev_zh_v3, 104 far / 96 near; 200 real-speech rows kept out of D14k, 100
middle / 100 near, no far) on the 5 s final audio. A new set replaces C only if (1) its Gemma on all 400 is ≥ 1.6 points higher with the 95 % paired interval above 0;
(2) XCOMET and delay on all 400 are not worse than the limits; (3) no group (synthesized, far, near, speech) is worse than its
limits. Limits = the noise of two trainings of the same data, from three seeds of old dev scores
(`seed_noise/old_seed_noise.py`); a real loss smaller than a limit can stay unseen.

Result (`v6s_dev_compare_20261129/results_20261130/report_dev400.md`, 960 ms):

| | Gemma, all 400 | Gemma − C [95 %] | synthesized first sense | delay all (s) |
|---|---|---|---|---|
| C (12,000) | 80.44 | – | .575 | 1.983 |
| D (12,942) | 79.96 | −0.48 [−1.73, +0.78] | .635 | 2.017 |
| D14k (14,000) | 81.03 | +0.59 [−0.82, +1.98] | .630 | 2.264 (+0.281 vs C, limit .26) |
| v4 seeds 1-3 | 81.58 / 82.17 / 81.75 | – | .790 / .825 / .790 | 2.176 / 2.245 / 2.277 |

D fails check 1; D14k fails checks 1, 2 (delay) and 3 (speech delay). Proposal: keep C. **Haoling, about 10:35: "可以保留 C"**
(RB 2026-11-30 10:56). Also recorded: every baseline was already trained on C's rows (word-align, Hibiki, lag-0 Hibiki, EAST,
Simul-MuST-C), so keeping C needs no new training (RB 2026-11-30 10:56). Limits: one
training per set; dev_zh_v3 comes from v4 leftovers, so it favours v4 and is fair only between v6 sets (123 / 126 / 127 of
the 200 synthesized items share a lemma with C / D / D14k).

## v4 against C (diagnosis, 2026-11-30)
Haoling asked why C trails v4 on sense. `archive/v4_vs_C_20261130/README.md` (reviewed rounds 24-26; no training):
- Blind audit, 100 v4 + 100 C synthesized rows, two Sonnet annotators (`archive/word_judgments_20261130/`): genuine 80 vs 65
  (p .026); natural English 96 vs 39; both senses the same Chinese 2 vs 18 (exploratory). C's speech rows were not audited.
- v4 had steps C lacks: a naturalness score, a different-Chinese check in its word list, and two Claude passes over every row
  that deleted rows and fixed references. C's B2 never judges the English (D10 left the Chinese check out on purpose).
- Timing settings are the same except C's cross-sentence hold and detection prompt; extra wait 2.32 vs 2.33 chunks; word
  written only in the last chunk 2.6 % vs 8.7 %. Timing cannot be ruled out.
- A per-word check (`dev_link/`, annotators in `archive/word_judgments_20261130b/`) found no link between a word's share of problem
  rows and C's gap to v4 (83 words, slope +.048 [−.21, +.29], p .72). Reading: a plausible cause, not a proven one.
- Haoling 2026-11-30 13:45: no blind label check ("先不做"); C stays unchanged.

## Swap version (dev result 2026-12-01)
`archive/v6s_swap_20261130/`: C with 2,026 synthesized rows that fail the Qwen3.6 check (§ below) replaced by unused passing rows
(849 middle, 1,177 near; no unused far row); one consensus-ST training, dev400 only, rule fixed before the build.
Swap − C: Gemma −0.77 [−2.25, +0.69] on all 400; synthesized XCOMET −.0112 (past the .009 limit); speech delay +0.136 s
(`RESULTS_DEV_20261201.md`). Rule result 4: no clear difference, check 3 fails, **keep C**. It does not show the check is
useless: only 17 % of rows changed.

## After C: Qwen check, top-up plan, v6t far top-up, near-quality check
- **Qwen3.6 row check** (all 14,870 synthesized candidates of C's pool, thinking off; it only marks rows):
  7,411 pass both questions (49.8 %); after duplicates and caps 7,391 rows (far 1,185 / middle 2,863 / near 3,343), 4,609
  short of 12,000 (`archive/topup_plan_20261130/qwen_check_full/RESULTS.md`, `PLAN_MORE_ROWS.md`).
- **Top-up plan** (`archive/topup_plan_20261130/PLAN_MORE_ROWS.md`): write only for sense pairs that already gave a passing row; far
  is the bottleneck (a far request often yields a middle row). Target 1 = synthesized only, B's mix 2,503 / 4,749 / 4,748.
- **v6t** (D32, `archive/hard_set_v6t_20261130/README.md`): 65,672 requests for 5,432 pairs (3,112 lemmas) on Wilson's account; it
  stalled at 36 of 88 shards (RB 2026-12-03/04). **v6tf** (far only, 2026-12-04): the far requests of shards 36-87, 28,212
  requests in 38 shards, 207.4 GPU-h, complete 12-04 (RB 2026-12-04 00:55, 18:44).
- **v6t rows** (`archive/hard_set_v6t_post_20261205/README.md`): 39,212 items → Qwen check 21,493 pass (54.8 %) → no-repeat rules →
  21,174 (far 17,881 / middle 904 / near 2,389) → Wilson's translation + must-guess → 14,009 into B2 → 11,151 pass (79.6 %)
  → audio 8,752 rows (waves w6tfa 4,358, w6tfb 4,394) → C's rules removed 31.4 % → 1,497 new far rows used in arm S
  (RB 2026-12-05 22:41; 12-06 04:18; 12-07 05:25).
- **Near-quality check** (`near_quality_20261204/README.md`, 2026-12-04): script checks + 15 Sonnet reading desks on 3,421
  gap-2 and 1,100 gap-1 synthesized near rows; flagged 8.9 % and 10.2 %, mostly garbled English; near bucket = 3,112 gap 2 +
  888 gap 1 = 4,000; arm S used 3,954 picks + 46 spares (RB 2026-12-07 05:25). A hand read suggests the true garbled rate is
  about 10-12 %. Arms S / H / U / Usil: [[2026-12-data-composition-ablation]].

## Bug hunt (2026-12-02)
`archive/pipeline_bug_hunt_20261202/FINDINGS.md`: no finding changes the frozen C rows or a paper number. Worth a decision: the
consensus vote writes at most 12 reference tokens per chunk (latency only, size unmeasured); the Holm family of
`split_report.py`. Small: the writer still checks "under 18 words" and "cue ≥ 2 words after" (dropped 2026-11-10);
`mine_v6.py` checks word repeats only after the word; D8 on three methods dropped 4 far speech rows; C's build rule is in
RUN_BOARD (2026-11-26) but not in DESIGN.md.

## Sources
- Design and decisions: `hard_set_v6_design_20261117/{DESIGN,V5_CHAIN_MAP,REVIEW_20261118}.md`; build code
  `hard_set_v6_build_20261118/`; run log `RUN_BOARD.md` (cited as RB with entry date and time).
- Arms and choice: `v6s_arms_20261127/RESULTS_5s_20261128.md`, `archive/V6F5_SAME_ROWS_20261127.md`,
  `same_rows_C_20261129/probe_threshold_20261129/REPORT.md`, `archive/v6s_armD14k_20261129/audit/REPORT.md`,
  `v6s_dev_compare_20261129/{README.md,results_20261130/report_dev400.md}`, `archive/v4_vs_C_20261130/README.md`,
  `archive/v6s_swap_20261130/{README.md,RESULTS_DEV_20261201.md}`.
- After C: `archive/topup_plan_20261130/{PLAN_MORE_ROWS.md,qwen_check_full/RESULTS.md}`, `archive/hard_set_v6t_20261130/README.md`,
  `archive/hard_set_v6t_post_20261205/README.md`, `near_quality_20261204/README.md`, `archive/pipeline_bug_hunt_20261202/FINDINGS.md`.

## Related
[[ambiguity-data-synthesis]] (the pipeline as run, stage by stage) · [[timing-pipeline]] · [[2026-12-v6-results-notes]] ·
[[2026-12-german-v6]] · [[consensus-timing]] · [[2026-10-ambiguity-sampler-v3]] · [[2026-10-retrain-results-notes]] · [[2026-10-v3-retired]] ·
[[2026-10-31-dev-set-audit]] · [[hibiki-baseline-vs-paper]] · [[synthesis-pipeline]] · [[gigaspeech]] · [[mfa]] ·
[[babel-cluster]] · [[llm-as-a-judge]] · [[vllm]]
