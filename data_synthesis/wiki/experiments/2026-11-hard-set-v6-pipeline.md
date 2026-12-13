---
title: Hard ambiguity dataset v6 — pipeline and launch (zh)
type: experiment
tags: [hard-ambiguity, dataset, synthesis, timing, v6]
sources:
  - ../../hard_set_v6_design_20261117/DESIGN.md
  - ../../hard_set_v6_design_20261117/V5_CHAIN_MAP.md
  - ../../hard_set_v6_build_20261118/
  - ../../RUN_BOARD.md
created: 2026-11-18
updated: 2026-11-18
---

# Hard ambiguity dataset v6 — pipeline and launch (zh)

**Status 2026-11-18 10:00: running.** Writer half 1 (shards 0–79) and speech mining run on BABEL; half 2 (shards 80–159) is
packaged for a labmate's account. Chinese only, target **≥ 12,500 rows after every filter**, stop after [[consensus-timing]]
(no automatic training). The design notes with every decision are `hard_set_v6_design_20261117/DESIGN.md`; the exact v5 chain,
yields and gotchas are `hard_set_v6_design_20261117/V5_CHAIN_MAP.md`.

## What a row is
An English utterance where an ambiguous word (e.g. *bank*) comes early, the context keeps two senses open, and a later word —
the **cue** — decides the sense; the two senses translate to different Chinese words. A system must write the word's
translation before the cue arrives (or wait). Used both as training data for the timing methods and as the source of a
hard test set (the test set itself, cleaned 222 items, stays frozen).

## Why v6 (v5 < v4)
v5 (frozen 2026-11-16, 10,400 rows: 8,232 synthetic + 2,168 mined speech) trained a weaker sense model than v4 (12,500 rows).
Final-audio scores at 960 ms (2026-11-18, `faa_zh_pad2s_20261027/clean_scores_seg960.tsv`, control `faa_eval_ctrlpad_20261010`):

| set | system | XCOMET | COMET-22 | sense correct | YAAL CU |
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
  timing method is circular; they move to the method part of the paper.
- **D2** the Qwen sense-pair (zh DIFFERENT / SAME) step is dropped; WordNet category grouping is enough.
- **D3** gate: p_full ≥ 0.8, ≥ 0.3 bit, cue = the word with the biggest jump, and the cue word gives ≥ half of the rise.
- **D4** late-settle / end-dump rows are kept (method weaknesses, studied in the method part).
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
  stop at timing; half 2 package in Li Lab group data, Haoling pushes the git repo herself.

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

### Changes from v5 in one list
No prefix judge; lower gate (v5: prefix open ≤ 0.707, retry at 0.9); uncommon pairs; no zh sense-pair step; no speech
merged check; clips always include the next sentence; END-time chunk gaps from the start; cross-sentence timing fix;
new detection prompt; one post-timing check instead of the decoder rules and end-dump filter.

## How it runs (2026-11-18)
- Code: `CMU_research_SMT/hard_set_v6_build_20261118/` = BABEL `~/slurm_runs/hard_set_v6_build_20261118/` (md5-checked),
  manifest `run_manifest.txt`.
- Package for both accounts: `/data/group_data/li_lab/haolingp/v6_build` (46 G: Qwen3.6-35B-A3B-FP8, the vLLM env with
  rewritten shebangs, nltk data, code, inputs, SHA256SUMS), built by `stage_package.sbatch` (job 11197635).
- Writer: `write_v6.sbatch`, one GPU per shard (~745 requests, ~6–7 h on an L40S), chain prefix1 → check → endings → gen →
  check → judge → retry → gen2 → check → judge → `end=`. Half 1: jobs 11197789 (canary, shard 0), 11198465 (1–50),
  11198466 (51–58), 11198782 (59–79); output `/data/group_data/li_lab/haolingp/v6_build_out/half1`. About 90 % of first
  halves pass the code check. Half 2: `HALF2_README.md`, shards 80–159, not started.
- Mining: jobs 11197450 (canary, pass 2.4 % vs v5 1.88 %) + 11197605 (35 tasks); 33 / 36 done at 09:31.
- On [[babel-cluster]]: preempt_qos (24 GPUs / 100 submitted jobs per user); `/data` is not visible on the login node, so
  sbatch scripts live in home; Qwen3.6 does not start on RTX_PRO_6000.
- Next (not launched): `v6_step.py items` over both halves → steps 5–9. `decode_v5.sbatch` hard-codes `CODE_DIR=code_v27`,
  arm ST and `AMBIGUITY_CODE_DIR=code`; all three must change.

## Yield (for planning)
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

## Open
- spaCy POS filter on mined rows needs an install (Haoling's OK); counts reported with and without it.
- Detection prompt: an 11-17 test found no gain from `code_v31` over `code_v30`; Haoling chose `code_v31`.
- The cross-sentence fix leaves one TODO: after the cue, the rest of a finished sentence waits for the vote.
- B2 runs only on the Mac; half 2's rows go through the same B2 run there.

## Related
[[consensus-timing]] · [[2026-10-ambiguity-sampler-v3]] · [[2026-10-retrain-results-notes]] · [[2026-10-v3-retired]] ·
[[2026-10-31-dev-set-audit]] · [[hibiki-baseline-vs-paper]] · [[synthesis-pipeline]] · [[gigaspeech]] · [[mfa]] ·
[[babel-cluster]] · [[llm-as-a-judge]] · [[vllm]]
