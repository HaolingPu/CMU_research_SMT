---
title: Why consensus does not win on meaning, why it loops, and whether the training setup is wrong (5-agent investigation)
type: experiment
tags: [consensus, investigation, loops, training-setup, ambiguity, meaning, word-align, hibiki]
sources:
  - BABEL /home/haolingp/slurm_runs/investigation_20261005/ (export_bundle.py; bundle/ = setup files, 60 training rows, list-like rows, loop emission events, Simul-tst seg2880 sentence table, hard-set outputs)
  - local scratchpad copies with each agent's scripts and notes (agent_setup, agent_loops, agent_meaning, agent_hardset, agent_data)
  - BABEL slurm_runs/faa_v2_offline_20261005/ (offline ceiling), compare_v5latin_even3src_20261003/talk7_check.py
  - BABEL slurm_runs/faa_tts_control_20261005/ and faa_eval_ctrl_20261005/ (control set, follow-up 2026-10-06), loopguard_eval_20261005/ (loop guard), consensus_steps_control_20261005/ (rows vs steps)
created: 2026-10-05
updated: 2026-12-20
---

# Why consensus does not win on meaning, why it loops, and whether the training setup is wrong

> **Notes (added 2026-12-20; the page is the 2026-10-05 / 10-06 record).**
> - **"Hibiki" = the old Hibiki** (no spike removal, no 2 s lag). It was rebuilt paper-consistent on 2026-10-06 and the rebuild is
>   the baseline in use: [[hibiki-baseline-vs-paper]].
> - **288-item numbers.** Section 5 and the follow-ups use the 288-item hard set (v2, and v2.1 with 105 near-cue items). They
>   are shown as history; since 2026-10-15 only the cleaned 222 is reported ([[2026-11-test-sets-and-eval-rules]]).

Haoling (2026-10-05) asked:
- Is the training wrong, or does the model not learn the pattern?
- Do the loops come from the training data or from the parameters?
- Does the length of training utterances vs talks matter?

Five agents, one per question, read an exported bundle (read-only). The findings below were checked against each other.

## 1. Training setup: no bug found; one real mismatch (context length)

**Checked and fine:**
- The system prompt is identical in training and inference (Standard prompt).
- One audio clip per turn on both sides; the same chat template; empty turns are rendered the same way.
- The loss plugin is correct: response tokens 1, the end token of an empty turn 0.2, everything else 0. The labels audit of 2026-09-25 agrees.
- No rows are dropped by `max_length 2048` + `truncation_strategy delete`: about 426 tokens per row, longest about 770.
- Convergence is normal for consensus 20k: validation loss .688 → .638, train–validation gap about .02, no NaN.

**Mismatch, the same for every method:**
- Training rows are ≤ 28.8 s and ≤ 28 turns, about 420 tokens, and their history always starts empty.
- Inference keeps up to 60 turns (trims to 30): at 1920 ms that is 58–115 s of audio, about 1.3k–4.1k tokens, above anything trained.
- After a trim the history starts mid-sentence, which the model never saw in training.
- This is a plausible contributor to long-form failures (loops, stalls) but not proven: the 12.5k consensus model ran the same agent on the same talk without looping.

**Minor:**
- The first turn carries a larger clip (`--min-start-sec 2`).
- The last chunk is zero-padded.
- The loss logs of the word-align and Hibiki 20k runs are requeue stubs, so their curves could not be compared.

## 2. Repetition loops

**Mechanism:**
- One turn hits the 30-token cap with a repeated unit. The next turns copy their predecessor (seed 0: 140 of 147 writes equal the previous write).
- Trimming cannot clear it once more than 30 turns are loop text, so the loop never ends.
- No repetition penalty is applied: the agent defaults are 1.0 / 0 / 0.

**Triggers on Simul-tst talk 7:**
- Seed 0: one odd token, 「、」 instead of 「的故事」, after "there are a lot of stories about why we did this".
- Seed 1: list-like speech ("if you're rich, if you're poor, if you have … a fancy house, doesn't matter"), rendered as 「无论你…」 openers that are never closed.
- Consensus 12.5k and word-align merge the list and close it (「…都没关系」).

**Training data:**
- Only 7 of 20,000 rows have a source phrase repeated ≥ 3 times, all with multiplier ≥ 5.
- No method's targets loop. Nothing teaches either looping or closing a list.

**Before the loops:**
- Consensus 20k wrote cap-size catch-up turns (26–30 tokens) after several empty turns.
- On the same talk, consensus 12.5k peaks at 17 tokens and word-align at 18.

**Why 20k (low–medium confidence):**
- Same data distribution, but about 1,033 vs about 650 training steps on the same schedule. That may make the model sharper.
- Two loops on one talk does not rule out chance. Word-align 20k also looped once (ACL talk 4, recovered after 40 s).

**Fixes:**
- Decoding, for all methods (high confidence it stops the damage):
  - a loop guard (a cap-length periodic write is cut to one unit and kept out of the history);
  - or `frequency_penalty` / `presence_penalty` ≈ 0.3–0.5. These flags exist in the agent; avoid `repetition_penalty`.
- Data (medium–low confidence):
  - list-like speech with targets that close the list;
  - rows whose history contains a repeated turn;
  - a steps-matched ablation.

## 3. Meaning on Simul-tst (2,853 sentences, chunk 2880 ms)

- Mean XCOMET is consensus .875 / word-align .871 / Hibiki .872.
- The per-sentence differences have the same spread as word-align vs Hibiki: about 60 % of sentences are within ±.05, and about 10 % differ by > .1 in each direction.
- About 40 % of the extreme cases are artefacts: sentence-boundary spill-over from resegmentation, or empty outputs scored about 1.0.
- Consensus-specific losses are few: literal idioms with the wrong sense, and names left in English.
- Consensus-specific wins: in this sample, the stutters and additions came from the other two systems.
- **The BLEU lead is wording.** On the 1,315 sentences whose three XCOMET scores tie within ±.05, BLEU is 49.1 / 44.2 / 43.7. The TED references are literal and follow English order, and consensus copies that style. Exact reference matches are 5.5 % vs 3.5 / 4.1 %.

## 4. Training data (60 random rows, read against the English)

**Meaning is not better:**
- Rows with a meaning error: consensus 14, word-align 9, Hibiki 13.
- Rows with repeated or broken structure: consensus 0, word-align 9, Hibiki 6.
- Consensus trades structural errors for sense errors on literal idioms and speech acts, for example thanks rendered as a request, or "keep the lights on" rendered as 保持灯光亮起.
- Its wording is closest to Hibiki (character-bigram F1 .71 vs .59 with word-align), so it comes from the same translator.

**Waiting:**
- Consensus writes later than word-align: 31 rows later, 4 earlier. Empty turns while new speech arrives: 58 vs 11.
- The waits are mostly Chinese word order (lists and relative clauses before the head noun). There are a few real ambiguities, and some waits with no visible reason.

**Mechanism:**
- Agreement across futures checks that the next words are stable, not that the sense is right.
- When every future shares the literal reading, consensus commits it confidently.
- The quality filter on its own targets cannot catch that.

## 5. Ambiguity hard set (v2), near cue, chunk 2880 ms

- Correct in streaming / offline: consensus 70 / 79, word-align 57 / 80, Hibiki 61 / 83 (n = 107).
- Errors split into: timing (right offline, wrong streaming) 35–37 %, knowledge (wrong even offline) 39–44 %, no sense word or scoring about 20 %.
- Consensus has fewer timing failures because it writes the sense word about one chunk later.
- On 13 items where consensus waited past the cue and both others committed before it: consensus 13 / 13, word-align 7 / 13, Hibiki 8 / 13. Consensus never loses because it waited.
- **But the waiting is not targeted:**
  - its early commits are at chance (45 %);
  - the prior of the correct sense does not change whether it waits (.50 vs .51);
  - 89 % of far-cue sense words are still written before the cue.
- Safe claim: "delays commitment by about one chunk, enough for cues within about 3 s". To show the delay is ambiguity-specific, add a control set: the same sentences with an unambiguous word.
- **Test-set fixes** (done 2026-10-05 as hard set v2.1: 5 items out, answer lists extended with 封条, 列车长, 资金匮乏, 冲去, 行李箱, 灯光; RUN_BOARD 2077):
  - flag P_015, A_008, P_001, far A_002, NS_009, A_004;
  - add renderings missing from the answer lists (封条, 狗舍, 行李箱 as wrong, 灯光 as wrong, 列车长, 资金匮乏, 冲去);
  - relabel prefix_bias for collocation traps;
  - about 10 % of the offline diagnostic outputs are truncated, so the offline ceiling is approximate.

## Synthesis

**There is no training bug.** The models learn what each dataset teaches:
- Consensus data teaches: wait for the Chinese structure, never repeat or patch, keep one sentence per English sentence, use the literal agreed wording.
- That gives BLEU (wording that matches literal references) and a small delay that helps near-cue ambiguity.
- It does not teach "pick the right sense", because agreement is not correctness and the futures rarely differ on sense.
- More rows (20k) add more of the same, plus more steps, which possibly explains the loops.

**Long-form fragility** (loops, stalls) is shared by every method. It comes from inference contexts much longer than training rows, with no repetition guard.

## Follow-up: is consensus's extra delay specific to ambiguous words? (control set, 2026-10-06)

**Control set.**
- The same 100 near-cue sentences with the ambiguous word replaced by an unambiguous word of the intended sense.
- Audio: MOSS-TTS; mean Whisper WER .0097. The 4 flagged items were spelling variants only (bed springs, land mine,
  house plant, 12th).
- Run: BABEL `slurm_runs/faa_tts_control_20261005/` and `faa_eval_ctrl_20261005/`.
- Analysis: `ctrl_delay.py` → `ctrl_delay.txt`.

**Measure.** Delay = first emission of the sense word − onset of the sense word. Items count only when the sense word
is correct in both versions (n 39–65 per cell). Paired by item.

Ambiguous − control, mean ms [95 % CI], at 960 / 1920 / 2880 / 3840:

| model | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| consensus 12.5k | +196 * | +77 | +339 * | +40 |
| consensus 12.5k, 1,033 it | +110 | +88 | +186 | +181 |
| consensus 20k, 650 it | +79 | +13 | +292 * | −167 |
| consensus 20k | +144 | −19 | +380 * | −46 |
| word-align 12.5k | −34 | +46 | +56 | +50 |
| word-align 20k | +103 | +10 | +112 | +115 |
| Hibiki 12.5k | +89 | +160 | +26 | +352 |
| Hibiki 20k | +88 | +1 | −31 | +196 |

\* = CI excludes 0.

**Difference in differences** (consensus − baseline, same items):
- 2880: +110 to +358 ms, all CIs include 0;
- 1920 and 3840: −127 to −718 ms; vs word-align 20k at 3840 the gap is significantly negative.

**Reading.**
- Every consensus model waits ~0.2–0.4 s longer on the ambiguous word at 2880, and word-align does not. But the
  consensus-vs-baseline difference is not consistent across chunk sizes and is not significant.
- Most of consensus's extra delay is general: its control-version delays are also the longest.
- So the near-cue sense lead (largest at 2880, 20k / 1,033 iterations) is consistent with a small ambiguity-specific
  wait at that chunk size, but the evidence is weak (n ≈ 50 per cell). We cannot claim that consensus targets
  ambiguity.

## Follow-up: decoding loop guard, all six models (2026-10-06)

**What it is.** A run-local copy of the inference agent (BABEL `slurm_runs/loopguard_eval_20261005/infinisst_omni.py`,
`--loop-guard 1`). If a 2–20 character unit repeats ≥ 3 times back to back across the last 80 committed characters plus
the new write, the write is cut to one copy, and the removed text is kept out of the history.

**Setup.** Same seed (0) and decoding as the original runs, on all six models (12.5k and 20k × consensus / word-align
/ Hibiki), ACL + Simul-tst. Report: `lg_report.py` → `lg_report_final.txt`.

**Results.**
- **The 20k consensus loop cell is fixed** (Simul-tst 1920, talk 7):

  | | original | guarded |
  |---|---|---|
  | XCOMET | .8616 | .8751 (+.0135 [+.0095, +.0177], p .0001) |
  | MetricX | 1.947 | 1.783 |
  | BLEU | 46.1 ± 4.2 | 52.1 ± 0.4 |
  | LongYAAL | 4,174 ms | 2,052 ms |

- **Everywhere else it changes nothing beyond noise.**
  - Simul-tst |ΔXCOMET| ≤ .005, all cells n.s. except one at +.005.
  - ACL |Δ| ≤ .009, only where the original ran on lilab A6000 and the guarded run on L40S (the 20k models). There
    different GPU numerics change the sampled tokens, so nothing is byte-identical; this is noise, not the guard.
  - Where the GPU type matched and nothing fired (the 12.5k ACL cells), outputs are byte-identical.
- **Triggers:** 0 on ACL; 1–9 per Simul-tst cell. Five cells' counts are lost: the last attempt was a 2 s exit on the
  completeness check, which overwrote the log; 20k word-align 960 had 4 before that.
- **Caveat:** with the ≥ 3× rule the guard also cuts repetitions that may be faithful, e.g. 「不，不，不，」 ("no, no,
  no"), 「谢谢。谢谢」, " blah blah blah".

**Reading.**
- A decoding-side guard removes the one catastrophic loop without touching anything else.
- For the paper, apply it to all methods with a stricter trigger (a long run, e.g. ≥ 30 chars, or a capped write) so
  faithful repetitions survive. This needs the mentor's OK, since the shared inference chain changes.

## Follow-up: training rows vs training steps (2026-10-06)

**Setup.** Four consensus models from the same recipe:
- 12.5k rows × 650 iterations (the even-mix model);
- 20k rows × 650 iterations (`--train_iters 650`);
- 12.5k rows × 1,033 iterations (2 epochs, `--train_iters 1033`);
- 20k rows × 1,033 iterations (the 20k model).

Run dir: BABEL `slurm_runs/consensus_steps_control_20261005/`; report `steps_report_final.txt`. The hard-set numbers
come from `faa_eval_v2sys_20261004` (v2.1 rescore).

**Loops** (census rule):
- Only 20k × 1,033 loops (Simul-tst talk 7 at 1920, both seeds).
- Neither more rows alone (20k × 650) nor more steps alone (12.5k × 1,033) produces a loop.
- So the loop is a property of that one trained model, not a systematic effect of data size or steps (one talk; it
  cannot be attributed further).

**Talk sets, per chunk:**
- More steps at 12.5k: Simul-tst XCOMET +.004 at 960 (p .03), ±.002 elsewhere; ACL ±.005, n.s. BLEU +0.2 to +1.7.
- More rows at the same steps: ±.008, except the loop cell. No size effect.

**Hard set v2.1, near-cue sense at 960 / 1920 / 2880 / 3840:**

| model | sense |
|---|---|
| 12.5k × 650 | .486 / .619 / .600 / .657 |
| 12.5k × 1,033 | .514 / .657 / .676 / .705 |
| 20k × 650 | .467 / .610 / .638 / .629 |
| 20k × 1,033 | .457 / .629 / .686 / .695 |

- More steps raise near-cue sense at 2880 / 3840 for both sizes (+.05 to +.08); more rows do not.
- Near-subset latency is within ~±110 ms at the same chunk size.

**Reading.**
- The near-cue lead seen at "20k" comes from training longer (1,033 vs 650 iterations), not from more data.
- More steps also nudge BLEU up a little.
- Data size (12.5k vs 20k) changes nothing measurable on the talk sets.
