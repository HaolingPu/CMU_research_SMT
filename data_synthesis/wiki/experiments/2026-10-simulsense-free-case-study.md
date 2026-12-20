---
title: SimulSense-Free (unitfree5) — why it is the weakest baseline, and the fixes tried
type: experiment
tags: [simulsense, unitfree, baseline, reference-free, case-study, v3c, xcomet, literal-translation]
sources:
  - SimulSense journal manuscript (Tan, Ouchi & Sakti, "Learning When to Speak", IEEE, Revision 2, not public; PDF in docs/archive/) and ICASSP short version arXiv 2509.21932
  - BABEL /home/haolingp/slurm_runs/simulsense_full_20261011/ (simulsense_full.py, ../simulsense_pilot_20261011/simulsense_pilot.py, assemble_uf4.py, v3c_960_compare.py, diagnose_unitfree5_cause.py, case_study_100.py, uf6_without_drift.py, talk_check_uf6.py, run_manifest.txt)
  - CMU_research_SMT/RUN_BOARD.md §26
created: 2026-10-21
updated: 2026-12-20
---

# SimulSense-Free (unitfree5): why it is the weakest baseline

> **Dropped (note 2026-12-20):** unitfree5 / SimulSense-Free was dropped as a baseline on 2026-10-30 (Haoling: its source paper is not publicly released, so the paper cannot cite it; see [[idea-log]], RUN_BOARD line 44). This page is kept as history. It is also a v3c result: the v3 / v3c data was retired 2026-10-29, v4 replaces it ([[2026-10-v3-retired]]).

**Decision (Haoling, 2026-10-21, reversed 2026-10-30):** the paper used **unitfree5** as SimulSense-Free. unitfree6 / unitfree7 did not help.

## What the method is (our adaptation)

SimulSense (Tan et al.) is an *inference* policy: a trained Units Detector decides when an interpreting unit is
complete, and a trained offline ST backbone (Whisper-large-v3 encoder + Qwen3-8B, LoRA) translates the speech received
so far at each write. We use only its *when-to-write* idea to **synthesise training targets**:

1. Unit split, offline: Qwen3.6 (thinking off) splits each sentence into interpreting units with the paper's
   "Ear-Voice Span friendly chunks" prompt (≈ 3.8 words / unit).
2. Write points: the 960 ms chunk where each unit's last word is heard (+ the last chunk).
3. At each write point Qwen3.6 (thinking off, T 0.6 / top-p 0.95 / top-k 20) sees **only the English heard so far**,
   the Chinese already written is prefilled, and it appends (never revises).
4. Guards: notes / ellipsis / copied English / code mixing (resample, then cut), and a mid-sentence 。！？ the English has
   not reached is removed (unitfree5).

Same 12,500 v3c rows as every system; no QE filter (the paper has none). The verbatim prompts and a walk-through
example are on the li-lab Notion "Methods" page, item 5.

## Results at 960 ms (XCOMET-XL, per-sentence mean)

| | ACL | Simul-tst | RealSI | hard-222 |
|---|---|---|---|---|
| ST (ours) | .784 | .849 | .726 | .819 |
| unitref (SimulSense units + reference) | .783 | .847 | .703 | .767 |
| Simul-MuST-C + punct | .727 | .807 | .658 | .716 |
| EAST + punct | .702 | .777 | .622 | .672 |
| **unitfree5 (SimulSense-Free)** | **.650** | **.691** | **.503** | .677 |
| unitfree6 (+ fluency prompt) | .635 | .652 | .504 | .704 |

unitfree5 − EAST+p: ACL −.052, Simul-tst −.087 (Holm .002), hard +.005 (n.s.). Fastest of all (LongYAAL 1.2–1.3 s).

## Why: what was ruled out, what remains

Ruled out (`diagnose_unitfree5_cause.py`, 960 ms test outputs):
- **Punctuation:** 6.75 marks / 100 characters on ACL, the closest to the reference (6.92) of the LLM-written systems.
- **English / loops:** Latin-run sentences equal to unitref and EAST; 0 loops.
- **Omission at test time:** on sentences both complete (≥ 0.8 × reference) unitfree5 is still far behind
  (ACL .661 vs unitref .798).
- **Training-target average quality:** XCOMET-QE of the targets equals EAST's (.706 vs .704), yet the trained model is
  clearly worse.

What remains: **word-for-word Chinese in English syntax** at test time. Sentence-initial "And" → 和 in 19.9 % of Simul-tst
sentences (0 % for every other system); lowest order agreement with the reference (ACL .825 vs EAST .854).

## Case study: 100 random training rows (2026-10-21)

`case_study_100.py` (seed 2026) printed, per 960 ms chunk, the English and what unitfree5 wrote; an annotation agent
tagged all 100 rows, three were re-checked by hand. Tags (a row can have several): wrong sense 42, fragment glue 33,
**omission 28**, literal order 27, calque 20, guess-ahead 9, duplication 4, OK 19.

Fluency / adequacy (1–5): unitfree5 3.37 / **3.47**, EAST+p 3.00 / 4.46, Simul-MuST-C+p 3.57 / 4.70. EAST is as
literal in word order, so **word order alone does not explain the gap; adequacy does (≈ −1 point).**

Three mechanisms, all caused by one early write on a short prefix:
1. **Sentence closed early, then empty writes.** 34 write points in 27 rows answered only 。/，/nothing although new
   English was heard. Row 82: "engineers monitored" → 监控了工程师们的工作。 (an invented object), the next three calls
   answer 。, so "the fuel levels in the external tank" is never translated.
2. **A clause committed too early, then patched.** Row 13: "weeping because she" → 因为在哭, later ，因为她掉了冰淇淋甜筒 →
   她只是因为在哭，因为她掉了….
3. **Each short fragment translated word by word.** Row 95: 这个赛季是 / 塑造成为的 / 最好的一个，新的 / 剧集每 / 周五掉落和 / …
Plus the inherent one: the ambiguous word is translated before its cue (wrong sense in the targets 28 % vs EAST 9 %).

Long, complex talk sentences (ACL, RealSI) trigger these more than the short in-domain hard-set sentences, which is why
the gap is largest there.

## Fixes tried (all keep the principle: heard prefix only, append only, unit-end writes)

| version | change | 1,000-row training-data check | full model |
|---|---|---|---|
| unitfree5 | + remove a mid-sentence 。 the English has not reached | stalled rows 50 → 0 | **used** |
| unitfree6 | + "write fluent Chinese, hold an unfinished tail" prompt lines | XCOMET-QE +.009, 和 rate unchanged | trained: hard +.027, ACL −.015, Simul-tst −.039 (English drift on 3 / 27 talks, LongYAAL 7.5 s) |
| unitfree7 | + resample an empty answer after 3+ new English words | skipped writes 97 → 59, XCOMET-QE −.004 | not trained |

Conclusion: the weakness is the method used as a **data generator**: committing on a short prefix with no revision
gives wrong senses, invented completions and early-closed clauses; EAST / Simul-MuST-C avoid this by translating each
segment while seeing the whole sentence. The only lever left inside the principle is a stronger translator (thinking on
/ Qwen3.8), which would have to be applied to every LLM baseline for fairness.

## What the SimulSense paper says

- **No training-data synthesis and no failure analysis of this kind.** The paper evaluates SimulSense as an inference
  policy with its own trained ST backbone, so the translation at each write comes from a model fine-tuned on full
  sentences, not from a prompted LLM writing supervision targets.
- **Comparisons in the paper:** controlled decision-policy baselines with the same backbone and data — Fixed (write
  every chunk), Wait-k, Local Agreement (commit only the stable prefix of consecutive hypotheses), EASiST (dialogue-style
  SimulST with explicit read/write), and a write-count-matched Random policy — plus the IWSLT 2025 Simultaneous Track
  systems. Metrics: BLEU, XCOMET-XL, StreamLAAL / LongYAAL. SimulSense gives the best quality at low latency (e.g. En→Zh
  44.58 BLEU at 2.32 s StreamLAAL); the Random control shows the gain is not just the number of writes.
- **Stated limitations:** a fixed 30 s window reset that can split speech or drop cross-window context; a non-dialogue
  backbone without KV-cache reuse (latency cost); speech-to-speech left exploratory. Nothing on premature commitment or
  wrong senses before a cue — our case study is new evidence specific to using the policy as a data generator.

## Correction (2026-10-21): which variant is faithful to the paper

Earlier notes (and the chat) called SimulSense "reference-free by nature". That is only true at inference, as for every
ST system. In training the paper is explicit (§I): SimulSense "supports training on ground-truth parallel data", the
LLM segmentation is applied **only to source-side transcripts** to supervise the Units Detector, and the paper criticises
the approach of [12] (EASiST-style), where an LLM segments sentences into interpreting units that "are translated
independently to construct the interleaved translation data": "This deviation from ground-truth data may potentially
lead to sub-optimal translation quality." So:
- **unitref (SimulSense-Ref) = the faithful adaptation**: unit timing from the source-side segmentation, text from the
  ground-truth reference.
- **unitfree5 (SimulSense-Free) ≈ the interleaved-synthetic-data approach the paper argues against**; our weak result
  is consistent with the paper's own claim, not a contradiction of it.
- In the paper's own comparison, EASiST (dialogue-style, interleaved data built from the same training data) is the
  closest baseline to unitfree, and SimulSense beats it.

## Related
- [[2026-10-v3c-retrain-results]], [[2026-10-east-simulmustc-v3c-diagnosis]], [[hibiki-contextual-alignment-walkthrough]],
  [[hibiki-baseline-vs-paper]], [[east]], [[salami]]
