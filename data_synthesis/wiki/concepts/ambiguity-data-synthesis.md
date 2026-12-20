---
title: Ambiguity data synthesis pipeline (v6, as run)
type: concept
tags: [hard-ambiguity, synthesis, pipeline, v6, timing, dataset]
sources:
  - ../../hard_set_v6_design_20261117/DESIGN.md
  - ../../hard_set_v6_design_20261117/V5_CHAIN_MAP.md
  - ../../hard_set_v6_build_20261118/   # review_v6.py, final_stage/README.md, post_v6/freeze_v6.py, DEJA_PLAN.md, fix_pilot_20261124/
  - ../../archive/v4_vs_C_20261130/README.md
  - ../../archive/gigaspeech_distance_split_20261201/REPORT.md
  - ../../archive/pipeline_bug_hunt_20261202/FINDINGS.md
  - ../../de_usil_plan_20261210/notes_zh_recipe.md
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-20
---

# Ambiguity data synthesis pipeline (v6, as run)

> **Since 2026-12-15 (note 2026-12-20).** This page is the pipeline as it ran up to version C and the December arms. Changes
> after the 2026-12-15 meeting are on [[2026-12-progress-since-1215-meeting]] (sections 2-4) and
> [[2026-12-single-sentence-pivot]]: single-sentence main data (cross-sentence rows out of the main set, kept as an ablation),
> the Sonnet "is it really hard" screen on every row source, the v7 synthesized writer (waves `wv7r`, `wv7w`), the natural
> arm, and the timing recipe NoXCp (completion on, last clip padded to 960 ms; [[timing-pipeline]], "Since 2026-12-17").
> Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has been the open alternative since
> 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on,
> last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`,
> tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows. The `--hold-across-sentences` timing of
> section 9 is the one every v6 arm up to 2026-12-16 used.

The whole data side of the hard lexical-ambiguity set, end to end, as it ran for Chinese (zh) from 2026-11-18 to the
release chosen on 2026-11-30: **version C** (`zh_f5sC`, 12,000 rows). How C was chosen, the arms and every decision:
[[2026-11-hard-set-v6-pipeline]]. The older EAST / SALAMI / future pipeline: [[synthesis-pipeline]]. The timing method's
design history: [[2026-10-ambiguity-sampler-v3]].

Paths are relative to `CMU_research_SMT/`; `BUILD/` = `hard_set_v6_build_20261118/`; `RB` = `RUN_BOARD.md` by entry date and
time. Design record: `hard_set_v6_design_20261117/DESIGN.md` (D1-D32). Chunk size everywhere: 960 ms.

## What one row is
An English utterance (at most 30 s). An ambiguous word (e.g. *bank*) is heard early. Two of its senses need different
Chinese words, and the words heard so far keep both open. A later word, the **cue**, settles the sense. A finished row has:
the English audio (synthesized or a real clip), word times from MFA (Montreal Forced Aligner, [[mfa]]), one reviewed
Chinese reference, the sense span in that reference (`zh_span`), a gap bucket, and one timed target (trajectory) per
training method: consensus-ST, word-align and Hibiki ([[hibiki-baseline-vs-paper]]). Two row sources share every step
except candidate finding and audio: **S** = sentences written by an LLM, then spoken by TTS (text-to-speech); **M** = real
speech mined from [[gigaspeech]].

## Stages at a glance

| # | Stage | Tool / model | Main script (under `BUILD/` unless noted) |
|---|---|---|---|
| 1 | Lexicon (both sources) | WordNet + wordfreq, code only | `inputs_mirror/lexicon_v5c.jsonl` |
| 2S | Writer + judge gate | Qwen3.6-35B-A3B-FP8 | `plan_v6.py`, `write_v6.sbatch`, `v6_step.py items` |
| 2M | Mining + judge gate | spaCy, Qwen3.6 | `pos_tag_v6.py`, `mine_v6.py` |
| 3 | Translation ×3 | Qwen3.8-27B-FP8, thinking on | `tail_submit.sh` → `translate_v5.sbatch` |
| 4 | Must-guess check | SimAlign + LaBSE | `must_guess_v5.py` |
| 5 | Claude review (B2), tries 1-3 | Claude Opus 5.5 (`claude -p`, Mac) | `review_v6.py`, `reviews*/run_b2_all.sh` |
| 6 | Audio, MFA, merge | MOSS-TTS (S) or clip cut (M); MFA | `tts_v6.sbatch`, `merge_v5.py` |
| 7 | Detection + timing | Qwen3.8 (+ Qwen3.6 scorer) | `final_stage/final.sh` |
| 8 | Filters, caps, freeze | code | `post_v6/candidates_f5.py`, `v6s_arms_20261127/candidates_stall.py`, `post_v6/freeze_v6.py` |

## 1. Lexicon
- `BUILD/inputs_mirror/lexicon_v5c.jsonl`: 9,324 entries, 7,899 lemmas; fields lemma, category, zipf, senses, dominant_sense.
- Built by `archive/hard_set_v5_lowfreq_20261111/lexicon_v5.py`: WordNet single-word lower-case lemmas with wordfreq zipf ≥ 3.0;
  coarse senses = synsets grouped by lexicographer file (noun / verb) or adjective cluster; at most 4 senses; the first group
  is dominant; test-set lemmas excluded (`V5_CHAIN_MAP.md` S1).
- No target-language words, so one lexicon serves zh, de and ja (`BUILD/DEJA_PLAN.md`). Both sources read it; a mined
  token counts only for the entry of its spaCy part of speech (D12).
- **No sense-pair check.** D2 (2026-11-17) and D10 (2026-11-18) dropped the Qwen call "do the two senses need different
  Chinese words"; the only guard left is B2's blind sense letter (BOTH fails). D9 keeps uncommon pairs (two non-dominant
  senses). 23,822 unordered sense-pair groups (`hard_set_v6_design_20261117/REVIEW_20261118.md` C).
- Not used in v6: the WordNet + Wiktionary ("two-source") lexicon of 2026-11-05 (`archive/lexicon_two_source_20261105/PLAN.md`).
  In v5 it fed only part v5w: 3,732 requests → 349 final rows (`V5_CHAIN_MAP.md` §0).

## 2. Source S: synthesized sentences
- **Plan.** `plan_v6.py lexicon_v5c 5/pair seed 181` → `requests_v6.jsonl`: 119,110 requests (common 77,950 / uncommon
  41,160), 160 shards of about 745 (RB 2026-11-18 03:30). A request = (entry, intended sense, competing sense), a cue
  bucket, a situation, a sentence form and topics.
- **Writer** (`write_v6.sbatch`, one GPU per shard). Qwen3.6, thinking on, writes the first half up to the cue
  (`gen_screen_v5.py prefix1`) → code check (`check_screen_v5.py`) → one ending per sense, `.i` and `.r` (D5) → code check →
  judge (`judge_pairs.py full`) → one ending retry if the check fails or p_full < .8 (D6) → judge. A first half that fails the
  code check gets one more try (D13). `judge_curve_backfill.py` stores the per-word curve of every decided row (D16).
- Half 1 (shards 0-79) ran on Haoling's account, half 2 (80-159) on Wilson's (D18; 391.8 GPU-h,
  `de_usil_plan_20261210/notes_zh_recipe.md` §3). Rows per half 1 / half 2: first halves 59,590 / 59,520 → pass the code
  check 53,857 / 53,661 → endings judged 105,680 / 105,267 → retries judged 58,161 / 58,209 (RB 2026-11-20 14:10).
- **Gate items** (`v6_step.py items … settle`, rule in §4): part a 29,003 (half 1, 0.50 per request; RB 2026-11-19 14:57)
  + part b 30,358 (half 2; RB 2026-11-20 14:16) = 59,361.
- **TTS** (after the review, §6): MOSS-TTS, 4 GigaSpeech podcast / YouTube voices per situation (`V5_CHAIN_MAP.md` S13).

## 3. Source M: real speech mined from GigaSpeech
- Corpus: GigaSpeech XL `train_xl_case_sent.tsv`, 7,364,062 sentences, 37,969 recordings, 9,696.6 h (REPORT below).
- `pos_tag_v6.py` (spaCy 3.8, en_core_web_sm) + `mine_v6.py` (D7, D12; output `out_v6b`). The clip runs from the start of the
  word's sentence through the cue's sentence and always one more sentence (D7); at most 30 s; a clip where the word repeats
  is dropped. Same Qwen3.6 judge and settle rule as S (§4). The v5 records serve as a cache.
- 22,983,445 word uses found; 6,215,762 judged (27.0 %, limited by per-word caps, not a random sample); 145,851 pass
  (2.35 %). Main stops: decided at the word 3,659,763; not decided in the window 1,828,071 (RB 2026-11-20 03:37;
  `archive/gigaspeech_distance_split_20261201/REPORT.md` §2).
- One row per audio sentence: 142,087 (near 86 %). Candidates, ≤ 90 per lemma and ≤ 4 per cue: 103,209 (near 88,376 /
  middle 10,663 / far 4,170). For C only middle + far went on (`speech_mf`, 14,833 rows); no record shows the near ones
  were translated then (RB 2026-12-01 14:59). Near speech streams (w4, w5) and far speech tiers 1-2 came later, for the
  data-composition arms, not C (notes_zh_recipe §1b).
- Audio: clip cut from GigaSpeech (−0.1 / +0.3 s, 16 kHz; `tts_v6.sbatch cut`), then MFA; no TTS (notes_zh_recipe §1b).
- Caveat: many speech labels are weak. Of 50 far speech rows of C that detection did not list, both annotators called 12
  genuine (24 %), against 14 of 20 listed controls (`same_rows_C_20261129/far_audit_20261129/REPORT.md`).

## 4. Cue and gap rules
- **Judge.** Qwen3.6, thinking off, temperature 0. It reads the English cut after each word and gives P(intended sense)
  from the answer-letter probabilities, over two option orders (`V5_CHAIN_MAP.md` S8).
- **Cue = the settle word** (D15, 2026-11-18): the first word after the ambiguous word from which P(intended) stays ≥ .8 to
  the end of that word's sentence. The word with the biggest jump and the writer's named cue are kept as fields only.
- **Pass:** p_full ≥ .8, and P at the ambiguous word and P just before the settle word are each ≥ .3 bit below p_full
  (D15 replaces D3's "biggest jump + half the rise"). Same rule for S and M.
- **Gap** = cue chunk − word chunk, from MFA END times, in 960 ms chunks (`merge_v5.py`). Kept: 1-6. Buckets: near 1-2,
  middle 3-4, far 5-6. Gap 0 and gap > 6 are dropped.
- A different cue rule (the cue is where P(intended) stays ≥ .7 instead of .8, and ≥ .5 bit instead of .3; RUN_BOARD
  2026-11-29 18:35, `archive/v6s_armD_20261129/make_armD_inputs.py`) was built as arm D and not chosen ([[2026-11-hard-set-v6-pipeline]]).

## 5. Translation ×3
Qwen3.8-27B-FP8, thinking on, 3 samples per row, temperature .6 / top-p .95 / top-k 20, max_tokens 12,000, the v4
translation prompt; the translation is the text after `</think>` (`V5_CHAIN_MAP.md` S10). `BUILD/tail_submit.sh` runs it per
part (24 tasks of `downstream_pilot/translate_v5.sbatch`); speech parts go through `speech_tranche.py`. The Qwen3.8 FP8
server dies on H100 nodes, so they are excluded (RB 2026-11-20 08:37).

## 6. Must-guess check
SimAlign with LaBSE embeddings aligns English words to jieba words. The span is the last Chinese word aligned to the
ambiguous word; stage-7 delays give when word-align would write it. A translation passes when that is before the cue
chunk; a row passes when at least 1 of its 3 translations does, and those go first into B2 (`V5_CHAIN_MAP.md` S11,
`must_guess_v5.py`). It drops rows a system could simply wait out. The main loss is cues 1-2 words after the word
(part a: 3,280 rows at 1 word, 2,445 at 2; RB 2026-11-19 14:57).

## 7. Claude review (B2), the minor-error fix and try 4
- **Reviewer** (D17): Claude Opus 5.5 through `claude -p` on the Mac, 120 rows per call, 8 calls at a time, no `--effort`
  flag (the Mac settings say high). Prompt `BUILD/reviews/b2_prompt.txt`: WMT26 GEMBA-ESA error spans (major / minor), a
  0-100 score, then a blind sense letter ([[llm-as-a-judge]]).
- **Pass** (`review_v6.py check-b2`): no major error line, score ≥ 85, the planned sense letter, the span in the
  translation. Try t reviews the t-th must-guess translation, so there are at most 3 tries. Haoling's rule: no major error;
  minor errors are fine (D17).
- **Blind spot:** B2 never judges whether the English is sound (`BUILD/fix_pilot_20261124/REPORT.md`).
- **Minor-error fix and try 4 (not in C).** Pilot 2026-11-24 (`BUILD/fix_pilot_20261124/REPORT.md`, 300 rows): Opus 5.5 at
  medium effort fixed rows that failed every try; 151 of 240 then passed a blind re-review (median edit ratio .061). It was
  chosen over Sonnet 5.5 high because it refuses to force a sense onto broken English. First production use: Usil-long,
  2026-12-10 (`ablation_composition_20261206/multisent_20261208/joint_20261210/README.md` step 6; `jt_fix.py`,
  `reviews/run_fix_all.sh`). A row qualifies when its best try failed only on the score (no major error, planned sense, span
  present, minor errors off the span). Opus makes the smallest edit; the fix is kept if it is one line, keeps the span and
  keeps ≥ .85 of the text (difflib). Then must-guess and the same review again = try 4. Result: 18 candidates → 17 fixes →
  16 still must-guess → 15 pass (RB 2026-12-10 15:20, 16:02). zh Usil and German Usil do not use it
  (`de_usil_plan_20261210/PLAN.md` row 4.6).

## 8. Audio, MFA and merge
- S: MOSS-TTS → 16 kHz → MFA (english_us_arpa, with the 2026-10-09 timing fix). M: clip cut → MFA (`V5_CHAIN_MAP.md` S13).
- `merge_v5.py` keeps a row when it has a timing record, audio ≤ 30 s, every word aligned, END-time gap 1-6, and no literal
  duplicate source in the wave (w1 = part a, w2 = part b, w3 + w3b = speech). Losses in part v6a4 (of 3,361): word not
  aligned 251, gap 0 208, gap > 6 137, no MFA timing 12 (RB 2026-11-20 18:17).

## 9. Timing and filters
- **Timing** decides after which 960 ms source chunk each piece of the reference is written. Details: [[timing-pipeline]];
  method: [[consensus-timing]].
- `BUILD/final_stage/` (`final.sh <wave> setup | setup-check | status | report`): detection (Qwen3.8, 3 samples, thinking on,
  the cross-sentence prompt of `code_v31`) → merge of the three lists → consensus-ST timing, arm SX (`code_v31`,
  `--hold-across-sentences`). Settings as in v4: up to 6 natural futures plus up to 2 per reading of each open listed word,
  all from Qwen3.8 (Gemma is started but not called); ratio vote ρ .05 natural / .2 targeted, floor .02 (RB 2026-11-30
  11:49, a correction; `archive/v4_vs_C_20261130/README.md`). Word-align and Hibiki timing use the v5 job files (RB 2026-11-22 11:24).
- Cost: about 7 GPU-h per 1,000 rows each for detection and for timing (`final_stage/README.md`); two accounts (D19-D23).
- **D8 row check:** a trajectory from every timed system, and `"".join(trajectory)` equals the reference (dropped 0 of
  22,734 synthesized rows on consensus-ST; RB 2026-11-22 11:44).
- **C's filters.** D11 planned D8 as the only check after timing. C does not follow it, and DESIGN.md never recorded the
  change (`archive/pipeline_bug_hunt_20261202/FINDINGS.md`, W5). C applies:
  1. the v5 timing rules (`decoder_rules_v5.py`): `reference` (the vote stalls on reference wording) and `late` (a listed
     word settles late or never). They need the word-align file in the right slot (notes_zh_recipe §6, 12-06 line);
  2. end-dump filter D: at least 5 source chunks, and the last consensus-ST piece < 80 % of the text;
  3. rows reserved for hard test v2 (1,857 ids) out (`post_v6/candidates_f5.py`);
  4. the silence cap: no consensus-ST target with 6 or more empty chunks between its first and last write
     (`v6s_arms_20261127/candidates_stall.py`), added after the v6 models stopped writing mid-sentence
     (`archive/speech_synth_split_20261127/TRUNCATION_HARD222.md`). Speech rows enter only the far bucket (D30).

## 10. Caps, freeze and release
- `BUILD/post_v6/freeze_v6.py` (candidates mode): D8 on the given systems → literal duplicate sources across waves dropped →
  caps ≤ 16 rows per lemma and ≤ 3 per (lemma, cue), far first, then middle, then near → a seeded draw (seed 20261122) of N
  rows per bucket; a short bucket is filled evenly from the others. `--draw-first <ids.txt>` (may repeat) draws the rows of
  the listed files first inside a bucket (for C: v6f5's rows, then synthesized rows, then the rest; `train_v6s_chain.sh`).
- **Release layout:** `/data/group_data/li_lab/haolingp/data_synthesis/hard_ambiguity_v6/<name>/` with `data/`
  (`selected.jsonl`, `ids.txt`, `decode.tsv`, `summary.txt`, `trajectories_<system>.jsonl`, `d8_dropped.tsv`), `code/`
  (every script of the run), `README.md` and `SHA256SUMS`. It is written to `.<name>.tmp`, then renamed; never
  overwritten; read-only.
- **C** = `zh_f5sC`: far 3,787 (2,503 synthesized + 1,284 speech) / middle 4,107 / near 4,106; 4,310 lemmas; mean
  consensus-ST last-chunk share .323 (RB 2026-11-27 18:45; `archive/v6s_swap_20261130/README.md`). Training manifests per method
  sit in `gigaspeech/v6/` as `train_s_zh-v6f5s<arm>-<method>.jsonl` (named so for arm D, RB 2026-11-29 19:23).

## Yields, first zh round → C

| Stage | Synthesized (S) | Speech (M) | Source |
|---|---|---|---|
| Requests / word uses judged | 119,110 | 6,215,762 | RB 11-18 03:30; 11-20 03:37 |
| Gate items | 59,361 | 145,851 pass → 103,209 candidates → 14,833 middle + far used | RB 11-19 14:57, 11-20 14:16, 12-01 14:59 |
| Must-guess | 40,525 (a 19,783 = 68.2 %, b 20,742 = 68.3 %) | 13,128 (88.5 %) | RB 11-20 13:37, 21:17; 11-21 04:37 |
| B2 pass, 3 tries | 27,659 (a 13,447 = 68.0 %, b 14,212 = 68.5 %) | 10,627 (80.9 %) | RB 11-20 23:40; 11-21 06:01 |
| Audio + merge (= timed) | 22,734 (w1 11,035, w2 11,699) | 9,076 (w3 + w3b) | RB 11-20 18:17; 11-21 01:37, 06:53 |
| After C's filters 1-3 | 15,399 (rules −6,804, end dump −436, reserve −95) | far rows 2,579 → 1,481 | `archive/v4_vs_C_20261130/README.md` |
| Silence cap | −529 | not recorded separately | same |
| **In C** (after duplicates, caps, D8, draw) | **10,716** | **1,284** (far only) | same |

End to end: 119,110 requests → 22,734 timed synthesized rows (19 %) → 10,716 in C (9 %). Far is the bottleneck: after the
filters C had 2,503 synthesized far rows, short of the 4,000 per bucket of D25; the far bucket was filled with speech.

## Steps added after C (later arms, not in C; details in [[2026-11-hard-set-v6-pipeline]])
- **Qwen3.6 row check** (D32), one call per row, thinking off: natural English? different Chinese? On C's 14,870 synthesized
  candidates it only marks rows: 7,411 pass (49.8 %, `archive/topup_plan_20261130/qwen_check_full/RESULTS.md`). On the v6t top-up
  it filters: 21,493 of 39,212 pass (54.8 %, `archive/hard_set_v6t_post_20261205/README.md`).
- **Far top-up v6t / v6tf**: B2 11,151 of 14,009 (79.6 %), audio 8,752 rows; 1,497 new far rows reached arm S
  ([[2026-12-data-composition-ablation]]).
- **Near-quality read** (`near_quality_20261204/README.md`): 15 Sonnet reading desks flagged 8.9 % of gap-2 and 10.2 % of gap-1
  synthesized near rows, mostly garbled English where the writer forces in the cue word.

## German (and Japanese)
The English half is shared (lexicon, writer, judge, settle cue, TTS, MFA, merge gates). Changed (`BUILD/DEJA_PLAN.md`):
translation and must-guess take the language (`deja/langs_v6.py`; German references whitespace-normalised); B2 uses a German
copy of the prompt; rows with a zh clip reuse it; detection and SX timing need the `code_v31` German patch and
`--target-lang`; D8 compares after whitespace normalisation. German had 37,668 rows after the merge; the zh-only later steps
(far top-up, near speech, Qwen row check, near read) never ran for it (notes_zh_recipe §7). History: [[2026-12-german-v6]].
German and Japanese jobs were held 2026-12-15 and cancelled 2026-12-18 12:16 PST; they restart only with new submissions after
the zh direction is fixed, and only on Haoling's word.

## Known issues (`archive/pipeline_bug_hunt_20261202/FINDINGS.md`, 2026-12-02; none changes the frozen C rows)
W1: the writer check still has the "under 18 words" and "cue ≥ 2 words after" rules dropped on 2026-11-10 (lost yield
only). S2: `mine_v6.py` drops a clip only when the word repeats after it (24 C rows have it earlier). D1: the consensus vote
writes at most 12 reference tokens per chunk (adds latency only; size unmeasured). S1: D8 on all three methods dropped 4
far speech rows that only a baseline could not time.

## Sources
- Design: `hard_set_v6_design_20261117/{DESIGN,V5_CHAIN_MAP,REVIEW_20261118}.md`. Build: `hard_set_v6_build_20261118/`
  (`review_v6.py`, `reviews/b2_prompt.txt`, `final_stage/README.md`, `post_v6/{candidates_f5,freeze_v6}.py`, `DEJA_PLAN.md`).
- Counts and audits: `RUN_BOARD.md`, `archive/v4_vs_C_20261130/README.md`, `archive/gigaspeech_distance_split_20261201/REPORT.md`,
  `archive/pipeline_bug_hunt_20261202/FINDINGS.md`, `de_usil_plan_20261210/notes_zh_recipe.md`, and the files named in each section.
- See also: [[2026-11-hard-set-v6-pipeline]] · [[timing-pipeline]] · [[consensus-timing]] · [[2026-12-german-v6]] ·
  [[2026-12-data-composition-ablation]] · [[2026-12-baselines-on-v6]] · [[synthesis-pipeline]] · [[llm-as-a-judge]]
