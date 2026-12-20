---
title: Ambiguity-aware future sampling, design v3 (vote tests → sense coverage → ambiguity lists → timing step)
type: experiment
tags: [future-sampling, consensus, ambiguity, sampler, vote]
sources:
  - /home/haolingp/slurm_runs/consensus_vote_tests_20261009/run_manifest.txt
  - /home/haolingp/slurm_runs/ta12k_investigation_20261009/agent4/coverage_vote_tests/ (report.md, u2u/, v3/)
  - /home/haolingp/slurm_runs/ta12k_investigation_20261009/agent3/no_gemma/
  - /home/haolingp/slurm_runs/l1_detect_20261009/run_manifest.txt
  - /home/haolingp/slurm_runs/ambiguity_v3_20261010/run_manifest.txt
  - ../../docs/sampler_prompts_20261009.md, ../../docs/sampler_prompts_v3_20261009.md
created: 2026-10-10
updated: 2026-12-20
---

# Ambiguity-aware future sampling, design v3

**Status 2026-12-13: adopted.** R8 timing on the 12.5k rows was trained and evaluated on 2026-10-10 (section 7); the design (time a fixed reference, detection with `settled_chunk`; the R8 reading check itself was replaced by `settled_chunk` on 2026-10-12) became the standard timing step ([[consensus-timing]], [[timing-pipeline]]). The "Open" items below are historical. The v3 *data release* retired on 2026-10-29 ([[2026-10-v3-retired]]) is a different thing.

> **Corrections and outcomes (added 2026-12-20).**
> - **Units.** Every "LAAL" in this page's data-level tables and prose (vote tests, R / L / H arms, "+0.8", "5.5") is in
>   source words, not seconds: RUN_BOARD 3175, correction of 2026-10-11 ("the decoder's `laal_text` ... is in source words, not
>   seconds"). Model-eval latencies (StreamLAAL / LongYAAL, ms, section 7) are real time. The headers and values below are
>   corrected.
> - **R8 was not the final recipe.** On 2026-10-12 Haoling chose `settled_chunk` instead of the per-chunk reading check
>   (arm S1; RUN_BOARD 3264, code_v24 `--close-at-settled`, reading check off), and arm ST was "the best trade-off" against R8
>   (-7.6 points of guessing at +0.16 words; RUN_BOARD 3301). ST is what [[timing-pipeline]] runs today (`--close-at-settled` on).
>   So the R8 reading check of section 5 and the sentence "`settled_chunk` ... is not used" in section 3 were reversed after
>   2026-10-12.
> - **H4 outcome (2026-10-11).** H4 and P0 were trained and lost to R8 on truncation: truncated hard-set outputs (< 0.7 x the
>   reference) R8 3, H4 20, P0 30, Hibiki 90, word-align 4; cause = the end flush, not slow release (RUN_BOARD 3177-3200). This led
>   to the late-settle filter ([[2026-10-31-dev-set-audit]]).
> - **Padding.** "Every short eval utterance gets 2 s of silence" (section 7) was reversed on 2026-10-11 (no test-set change for
>   one method; RUN_BOARD 3177). Today's rule is the final audio for every system (end pad 5 s on sentence sets since
>   2026-11-27, 2 s on talks).
> - **288-item numbers.** The "hard set v2" columns are the 288-item set, shown as history; since 2026-10-15 only the cleaned 222
>   is reported ([[2026-11-test-sets-and-eval-rules]]).

Follow-up of the ta12k consensus model that waited 4–10 s on talks (RUN_BOARD §25). Haoling's order: **features first,
translator second** — the futures must cover the senses of the ambiguous word before the translator can be made to stop
there; and the model must **find** the ambiguous word itself (giving the inventory word is not general). Builds on
[[ambiguity-future-set]], [[oracle-future-vote]], [[consensus-timing]].

## 1. Vote tests V0–V6 (200 ta12k rows, 100 near / 100 far cue)

| arm | change | sense correct | correct + waited | last-step share | LAAL (source words) |
|---|---|---|---|---|---|
| V0 | canonical (oracle votes, no thinking, horizon 2) | .65 | .23 | .27 | 5.1 |
| V1 | ta12k recipe B (oracle + completion thinking) | .78 | .45 | .48 | 7.8 |
| V2 | horizon 1 + punctuation single-token filter, sense-contrast rule 6 | .64 | .23 | .26 | 4.9 |
| V3 | V2 + tolerant vote (prefix + LaBSE ≥ .93) | .64 | .24 | .28 | 5.0 |
| V4 | V3 + thinking | .72 | .42 | .475 | 7.5 |
| V5 | role split: Gemma natural, Qwen3.8 finds open words (two layers) | .59 | .20 | .26 | 4.9 |
| V6 | role split, inventory word given to Qwen3.8 | .60 | .23 | .25 | 4.9 |

Thinking buys sense only by dumping text into the last step. The LaBSE near-synonym match later turned out to merge real
senses (座位 / 席位 committed against the oracle) — dropped.

## 2. Sense coverage of the futures (agent4, hand-labelled, 100 items / 369 window chunks)

Window = chunks where the ambiguous word is heard and the cue is not.

| | V0 | V2 | V5 | V6 | U2u | v3-SN | v3-ST |
|---|---|---|---|---|---|---|---|
| union intended + competing | 64 % | 66 % | 59 % | 95 % | 82 % | 84 % | 84 % |
| Qwen alone: intended + competing | 57 % | 58 % | 48 % | 95 % | 79 % | 82 % | 82 % |
| chunks with both senses | 24 % | 31 % | 24 % | 79 % | 59 % | 72 % | 76 % |
| utterances with no chunk with both | 41 | 36 | 44 | 5 | 20 | 16 | 16 |
| Qwen futures bad | 4 % | 5 % | 23 % | 15 % | 41 % | 22 % | 6.6 % |

v3-SN / v3-ST = design v3 futures without / with thinking in step 2 (2,000-token budget). Thinking makes the
continuations fit the whole prefix (bad 0.6 % at 1–3 words after the listed word vs 17 % without). The 16 % misses are in
step 1 (not listed by any sample: Calvin, Augustus, "Today"; or a sense missing from the readings: floor "right to speak",
Watson "Sherlock"). Normal-speech lists: 1.78 words per utterance (U2u 6.45), 7.5 % clearly open, 16 % borderline.

Even with V6's futures the Qwen3.6 probe commits the sense word before the cue in 61/100 items (184 of 186
opposite-sense futures still gave the committed token p ≥ 0.1) → translator problem, after the features.

## 3. Finding the ambiguous word (no inventory)

| detector | word listed / sample | over 3 samples | other words / test sentence | words / normal utterance |
|---|---|---|---|---|
| V5 layer 1 (per chunk prefix, no thinking) | ≈ 30 % of chunks | | | |
| one prompt, whole sentence, no thinking | 26 % | 53 % | 0.3 | 0.8 |
| one prompt, thinking | 92 / 96 samples past 6,000 tokens | | | |
| two steps (context-free candidates + prefix check), U2 / U2u | 62 % / 86 % | | 2.1 / 4.2 | 3.2 / 6.5 |
| **v3: chunked trajectory, few-shot, no thinking (DN)** | 37 % | 65 % | 0.15 | 0.5 |
| **v3: chunked trajectory, few-shot, thinking 3,000-token budget + forced answer (DT)** | **76 %** | **87 %** | 0.36 | 0.9 |

- Lesson: without thinking the model reads the whole input at once, sees the meaning is clear and returns an empty list;
  unlimited thinking deliberates over every word. A budget (3,000 reasoning tokens) then a forced structured answer keeps
  the "judge at the chunk where heard" reasoning and always answers.
- U2u's lists were noisy (normal-speech precision 7 % yes / 86 % no: near-synonyms, prefix-fixed words) and its
  per-reading prompt continued the listed word instead of the prefix (41 % bad futures; 8 % when the word is last,
  47 % at 4+ words later). v3's sample prompt continues the whole prefix, with a few-shot example of an earlier word.
- Pass rule: union of the 3 detection samples, word open from the chunk where heard to the sentence end → the target
  reaches the sampler in 90 % of window chunks (1.24 open words per chunk; U2u 81 % with 2.66). The model's own
  `settled_chunk` was early in 20 % of entries and is not used. (Reversed 2026-10-12: the timing step closes a listed word
  at its `settled_chunk`, `--close-at-settled`; see the note under the title.)

## 4. Gemma natural futures (agent3 offline counterfactual on V0 / V5 vote logs)

Vote re-run reproduces 6,143/6,145 (V0) and 5,631/5,632 (V5) logged steps. Gemma is the SOLE blocker at 8.8 % / 3.8 % of
failed steps; 79 % / 87 % of those tokens are written at the same position 1–2 chunks later; ≈ 5 useful sense blocks per 200
utterances vs 2 harmful. Without any natural futures the vote cannot run (≤ 3 futures → READ) for 51–59 % of the text.
→ Natural continuations are needed, from Qwen3.8 (1.6 % bad vs Gemma 16–20 %), about 6 per chunk.

## 5. Timing integration (overnight 2026-10-10)

`/home/haolingp/slurm_runs/ambiguity_v3_20261010/`: `ambiguity_list.py` (prompts, budgeted thinking, merge) +
`patch_list.py` (`--future-roles list`) + `build_ambiguity_tsv.py` (the step before timing). Timing arms L1–L6 on 50
coverage items (25 near / 25 far). Same 50 rows of the old arms for reference.

| arm | change | sense correct | correct + waited | sense word before cue | last-step share | LAAL (source words) | char BLEU |
|---|---|---|---|---|---|---|---|
| V0 | canonical | .70 | .26 | .52 | .24 | 5.1 | 58.0 |
| V1 | ta12k recipe (thinking) | .72 | .36 | .42 | .44 | 7.4 | 62.2 |
| L1 | v3 futures (Qwen natural ×6 + targeted), min p 0.1 | .70 | .30 | .48 | .235 | 5.2 | 58.1 |
| L2 | L1, min p 0.3 | .70 | .46 | .32 | .51 | 7.6 | 57.9 |
| L3 | L1, min p 0.5 | .70 | .54 | .22 | .72 | 9.8 | 57.8 |
| L4 | L1 with Gemma natural | .66 | .28 | .46 | .244 | 4.9 | 55.9 |
| L7 | L1 + reading note to the probe + skip ruled-out readings | .70 | .48 | .30 | .447 | 7.2 | 58.3 |
| L8 | L7, min p 0.3 | .66 | .52 | .20 | .658 | 9.3 | 57.6 |
| L6 | L1 with targeted thinking | .68 | .30 | .46 | .249 | 5.2 | 57.4 |
| L10 | L7 + a separate per-chunk check that keeps only readings still possible | .68 | .36 | .38 | .255 | 5.3 | 56.5 |
| R1 | L7 + reference-anchored vote (write the verified reference; abs. min p 0.02) | .92 | .66 | .32 | .573 | 8.1 | (100) |
| R2 | L1 + anchored, no note | .92 | .58 | .42 | .487 | 7.2 | (100) |
| R3 | R1 with anchored min p 0.005 | .92 | .62 | .36 | .461 | 7.1 | (100) |
| R4 | R1 + per-chunk reading check | .92 | .66 | .34 | .486 | 7.3 | (100) |
| L9 | L7 + targeted thinking | .70 | .42 | .36 | .355 | 6.3 | 57.0 |
| L11 | L10 + targeted thinking | .70 | .34 | .42 | .253 | 5.2 | 57.1 |
| R5 | R4 + ratio vote ρ 0.05 | .92 | .44 | .54 | .227 | 4.7 | (100) |
| R6 | R4 + ratio vote ρ 0.2 | .92 | .56 | .42 | .317 | 6.0 | (100) |
| R7 | R2 + ratio vote ρ 0.05 (no note, no check) | .92 | .40 | .60 | .221 | 4.8 | (100) |
| **R8** | **R5 + greedy whole-text reading check + ratio floor 0.02** | **.92** | **.62** | **.36** | **.338** | **5.9** | (100) |
| R9 | R8 with ρ 0.2 | .92 | .64 | .34 | .453 | 7.2 | (100) |
| R10 | R8 + hold the reference span of an open word, close after 2 resolved checks | .92 | .78 | .18 | .512 | 7.9 | (100) |
| R11 | R10 without the probe note | .92 | .76 | .20 | .493 | 7.8 | (100) |
| R12 | R11 with a strict reading check | .92 | .64 | .34 | .420 | 7.0 | (100) |
| R13 | R10 with a strict reading check | .92 | .62 | .36 | .417 | 7.0 | (100) |
| **R14** | **R11 with a thinking reading check (600-token budget, forced answer)** | **.92** | **.80** | **.16** | **.433** | **7.4** | (100) |
| R15 | R11 with a 5-sample majority reading check | .92 | .80 | .16 | .506 | 8.1 | (100) |

Anticipation check (characters written ≥ 2 chunks before word-align's aligned time, same reference): R1–R9 0.0–0.6 %.
Far-cue correct + waited: V0 .08, V1 .20, R5 .12, R6 .32, **R8 .48**, R9 .48. Near-cue: V0 .44, R8 .76 (R5).

- Better futures alone do not change the timing (L1 ≈ V0): the non-thinking probe ignores them.
- A stricter vote threshold waits everywhere (paraphrase / word-order variance between natural futures), not at the
  ambiguous word, and sense stays at .70.
- The reading note (L7) makes the probe follow the targeted futures: the timing step waits at the ambiguous word (far-cue
  waited .40 vs .12) — the first non-thinking targeted wait — but text still piles into the last step and sense stays .70:
  what is finally written is the non-thinking translator's choice. → reference-anchored vote (R arms).
- Why L7 piles text into the last step (agent3, vote re-run reproduces 1,198/1,199 steps): the listed word is never closed
  after its cue; the in-prompt skip rule is ignored (82 % of post-cue open-word chunks still carry a competing-reading
  future), and with the note those futures veto the right word until the final completion (15/50 items vs 1/50 in L1).
  A separate per-chunk "which readings are still possible" call (L10) removes the pile-up (.255) but sometimes closes the
  word before the cue (correct + waited .36).
- Reference-anchored vote (R1–R4): the target is the same verified reference as word-align / Hibiki, so sense correct is
  the reference's (.92) and the three methods differ only in timing; no anticipation (vs word-align timing: 0 % of
  characters written ≥ 2 chunks earlier). But an absolute probability threshold stalls on wording: even without notes
  (R2) .49 of the text lands in the last step, because the reference phrases words differently from the probe's
  preference under every voter, the oracle included. → ratio vote R5–R7: P(token | future) ≥ ρ · P(token | true
  continuation), exact probabilities from one prompt_logprobs request per chunk.
- Ratio vote (R5–R9): normalising by the true continuation removes the wording stall (last-step .227 at ρ 0.05, LAAL 4.7 source words,
  below V0) while reordered, not-yet-heard content is still held back (e.g. 去年 for "last summer": 9 of 10 futures ≈ 0).
  Far-cue waits failed at first because the reading check sampled at temperature 1.0 and closed the word in some chunk
  before the cue (69 open/closed flips in L10); a greedy check on the whole observed text (R8) lifts far-cue correct +
  waited from .12 to .48. Floor 0.02 on the yardstick closes the loophole where the true continuation itself finds a
  reference token unlikely.
- **Chosen for the full 12.5k re-timing (2026-10-10 02:32): R8.** vs V0: correct + waited +.36, sense +.22, last-step
  +.10, LAAL +0.8 source words; vs the ta12k recipe V1 better on every axis. Launched shard by shard as the detection finishes
  (`decode_train_launcher.sbatch`).
- Where R8 still fails (agent3, 19 of 50 not correct + waited; probabilities re-scored, 466/481 chunks reproduced):
  ratio test passed the sense word although competing-reading futures with the note were present (7: the note lowers P
  too little, e.g. 萨凡纳 / 萨凡娜, 伊甸 / 伊登 transliterations, ratios .53–.98); the greedy check closed the word before
  the cue (5; 25 % of pre-cue checks close, 45 % of post-cue checks stay open); sentence-end completion before a cue in
  the next sentence (3); list misses (3: Today, office, floor's "right to speak"); one metric artifact. Remaining last-step
  text: wording stall where the true continuation itself finds the reference token unlikely (.185 of it), hinted futures
  after the cue (.32), ≤ 3 surviving futures (.097). → R10 / R11: hold the reference span of an open word, close only
  after 2 consecutive resolved checks, no closing at sentence ends.
- R10 / R11: holding the span is what makes the timing step wait (near-cue correct + waited .92, far .64; sense word before
  the cue .18) — and the probe note becomes unnecessary (R11 ≈ R10), so the method needs no change to the translator's
  prompt. The cost is the lenient check: 45 % of words stay open after their cue, so the held reference waits for the last
  step (.51). → R12 / R13: a strict check (keep a meaning only while a listener would still seriously consider it).
- Wording alone does not fix the check: the strict prompt moves along the same trade-off (R12 .64 / .42). A thinking check
  does (R14): near-cue correct + waited .96, far .64, sense word before the cue .16, last-step .433 — at the latency of the
  ta12k recipe V1 (7.4 source words, last-step .44) but correct + waited .80 vs .36 and sense .92 vs .72. Cost: 31 min per 50 rows vs
  12 for R8. R8 (lower latency) and R14 (more targeted waiting) are the two candidate recipes; R8 is what the overnight
  full timing runs.

## Code review

Every script went through a separate review agent (7 rounds). Bugs found and fixed: garbled normal-speech prefixes
(naive TSV parse), consecutive OOV words sharing one MFA gap (timing_v3 / decode_v3, 12 rows), candidates dropped when
step 1 returned the dictionary form, model-reported chunk numbers 6 % early (recomputed from the trajectory), lenient
Chinese matching in the analysis, one timeout killing a job.

## 6. Full 12.5k re-timing with R8 (2026-10-10, finished 10:00)

- Detection: 16 shards (Qwen3.8, 3 samples, 3,000-token budget), all 12,500 rows; 98 % of rows have a non-empty list.
  Timing: 64 tasks of 200 rows, `decode_train/shard<k>/R8/per_utt`, collected into
  `/home/haolingp/slurm_runs/ambiguity_v3_20261010/trajectories_consensus_r8.jsonl` (12,500 / 12,500, 0 missing,
  0 step-count mismatches). decoder_settings verified (list / qwen ×6 / note / greedy whole-text check / anchor ratio
  0.05 floor 0.02 / oracle votes / exact / horizon 1).
- Baselines on the same v3 timing (`/home/haolingp/slurm_runs/baselines_v3_20261010/trajectories/`): word-align and
  Hibiki (paper rule), 12,500 each. All three now write the identical reference text (12,500 / 12,500) and differ only
  in timing.
- Target-timing profile (12,500 rows; share of text / of steps):

| | last step | first write | centroid | by 50 % of steps | by 75 % |
|---|---|---|---|---|---|
| word-align v3 | .200 | .013 | .490 | .452 | .663 |
| **consensus R8** | **.383** | **.104** | **.614** | **.294** | **.491** |
| Hibiki v3 | .382 | .372 | .675 | .190 | .442 |
| ta12k consensus (trained 2026-10-08) | .501 | .256 | .676 | .232 | .395 |

- Anticipation vs word-align timing: 0.29 % of 583,591 characters written ≥ 2 chunks earlier.

## 7. Trained on the R8 data: 960 ms evals (2026-10-10 afternoon)

Three models, one per method, all trained on the same 12.5k rows (identical reference text; multiplier 1, w0.2),
`/home/haolingp/slurm_runs/v3_train_20261010/`. XCOMET-XL / latency (YAAL; LongYAAL on ACL) / sense correct:

| | ACL | hard set v2 | hard set v2 + 2 s silence |
|---|---|---|---|
| **consensus (R8)** | **.791** / 3,031 ms | **.788** / 2,166 / **.615** | .792 / 1,473 / .566 |
| word-align | .772 / 1,873 | .736 / 1,594 / .389 | .746 / 727 / .392 |
| Hibiki | .789 / 4,946 | .647 / 4,038 / .538 | .798 / 2,981 / .576 |
| ta12k consensus (reference-free data) | .773 / 4,533 | .778 / 2,180 / .517 | .779 / 1,438 / .500 |

- With the same text, consensus timing matches Hibiki's quality at half its latency and beats word-align on the
  ambiguity (+.17 sense correct) at +0.7 s. XCOMET SD on the padded set: .141 / .148 / .157.
- Hibiki v3 has not finished when a short test file ends (29 hard-set rows without latency, control set .719); with
  2 s of trailing silence it recovers (.798). Haoling 2026-10-10 (reversed 2026-10-11, see the note under the title): every short eval utterance gets 2 s of silence →
  padded control set (`faa_eval_ctrlpad_20261010`).
- Word-align is fastest because it writes each Chinese word as soon as its aligned English word is heard: it never
  waits, so it guesses the ambiguous word before the cue 99 % of the time.

## 8. Slow release after the cue → H4 (2026-10-10 afternoon)

Haoling: "为什么线索出来之后，放行还是太慢？" In H2 (R14 without targeted futures, 3 natural futures), 16 / 50 rows wrote
the sense word only at the last chunk although the cue came earlier. Per-chunk diagnosis (`release_diag.py`):

1. **The check question.** "Which meanings could the speaker still mean, even if less common" keeps a possible but
   unexpected meaning open (host 主人 after "welcomed everyone to the stage"), and near-duplicate readings of one meaning
   (枢机主教 / 红衣主教, 奇怪的 / 古怪, 孩子 / 小孩) can never be separated: 67 of 111 post-cue checks kept ≥ 2 readings.
2. **The ratio floor.** After the release, the vote stalled on reference wording the translator itself would not choose
   (把, 电台, 沿着, 了一): P ≈ 1e-4 under the futures and under the true continuation alike, but the floor raised the
   yardstick to 0.02 (`release_probe.py scores`: 0 / 19 stalled chunks pass with the floor, 14 / 19 without). The floor
   (R8) predates the hold; the hold now guards the sense span.

Offline comparison of check questions (`release_probe.py checks`, 44 rows with the word listed, every chunk, thinking
600; replaying H2's own answers reproduces its release in 44 / 44 rows):

| question, 2 consecutive resolutions | held to the end | released before the cue | cue → release (chunks) | released on another sense |
|---|---|---|---|---|
| lenient ("still possible", H2) | 15 | 6 | 2.8 | 2 |
| strict | 4 | 22 | 2.1 | 5 |
| **decide: which meaning, how sure — "certain"** | **3** | 11 | **1.7** | 3 |
| decide, "certain" or "likely" | 0 | 30 | 0.6 | 8 |

Most new early releases under "decide certain" are earlier real cues (mob "infiltrating the student union", compound
"stable compound", alien "border crossing"); garden-path items (exhibit 证物 → 展品, lemon) fool it.

50-row timing runs (same rows as R8–R15):

| arm | correct + waited | sense word before cue | last-step share | LAAL (source words) | sense word only at the last chunk |
|---|---|---|---|---|---|
| R8 (trained) | .62 | .36 | .338 | 5.9 | — |
| H2 | .78 | .18 | .455 | 7.4 | 16 |
| H3 = H2 without the floor | .74 | .22 | .387 | 6.6 | 12 |
| **H4 = H3 + decide check** | .68 | .30 | **.244** | **5.5** | **2** |

H4 = 3 Qwen3.8 natural futures per chunk; decide check (Qwen3.8, thinking 600, released after 2 consecutive "certain"
on one reading); hold of the open word's reference span; ratio vote ρ 0.05 without floor (`code_v13`; `code_v15` adds a
readable verbose log only). Full 12.5k H4 timing launched 2026-10-10 15:33 (`decode_train_H4/`). Showcase verbose of
4 training rows: `/home/haolingp/slurm_runs/ambiguity_v3_20261010/showcase_20261010/`.

## Open

> **Outcome (added 2026-12-20):** the H4 items below were carried out on 2026-10-11: H4 trained and lost to R8 on truncation;
> see the note under the title. Kept as written for history.

- H4 full timing → target-timing profile → train consensus H4 → 960 evals incl. the padded hard / control sets.
- Reference-free version of H4 (the translator writes; hold on its own pending text): needs the F1 diagnosis first
  (sense .70 even with the resolved note).
- The hold's string search misses when the reference uses other Chinese than the listed readings (萨凡纳 / 萨凡娜, call →
  鸟鸣).
- Step-1 misses (Today, office, "person named X" readings, third senses) and the A2 cases where the translator prefers
  the wrong sense even with the true continuation.

## Updates
- 2026-10-16: baseline diagnosis for EAST / Simul-MuST-C on v3c, plus the punctuation-fix rerun: [[2026-10-east-simulmustc-v3c-diagnosis]].
- 2026-10-16: final v3c retrain tables (XCOMET / BLEU / MetricX / latency, hard-222, control, ablations WA-hold / WT): [[2026-10-v3c-retrain-results]].

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11) uses the new cross-sentence detection prompt (`code_v31`) with thinking on
