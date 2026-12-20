---
title: Why the even-mix consensus model stalls (and once switched to English) — profiling
type: experiment
tags: [even-mix, consensus, stalls, latency, english-collapse, inference, data, profiling]
sources:
  - /home/haolingp/slurm_runs/consensus_v5_even3src_20260928/profiling/ (REPORT.md, agents/, train/, infer/, testsets/)
  - workflow wf_cb052201-8d8 (5 investigators, 2 skeptics, synthesis), 2026-09-28
created: 2026-09-28
updated: 2026-12-20
---

> Context: [[data-quality-and-domain-transfer]] (board §12). The even 1/3-source consensus model (audiobook + podcast +
> YouTube) was trained 2026-09-28; on ACL at 1920 ms one talk collapsed into English after a 108 s silence. This page is
> the verified profiling report (claims re-checked by two skeptics; refuted ones listed at the end).

# even_mix stalls and English collapse: profiling report

**Scope.** This covers 431 talk-runs:
- ACL 60/60 dev: 4 models × 4 chunk sizes × 5 talks.
- Simul-tst-COMMON: 27 talks × 4 chunk sizes for 3 models. even_mix has seg2880 only so far.

It also covers the 4 training sets (12,400–12,500 rows each), both training logs and the agent code.

**Terms used below:**
- AUD / POD / YOU = audiobook / podcast / YouTube training rows.
- A **stall** is a gap between output writes that is longer than T seconds.
- A **pause** is at least one empty call.
- A **Latin term** is an upcoming word written in Latin letters or digits: an English term, an acronym, a variable name or a number.

## 1. What happened

On ACL, even_mix has 28 stalls over 10 s (7.32 per audio hour). consensus_v5 has 3, wordalign_matched 0 and hibiki_matched 3. Of the 28, 25 are at seg960 (19) and seg1920 (6). At those two chunk sizes that is 25 vs 2 for consensus_v5, about 13 vs 1 per audio hour.

The stalls begin right before a Latin term in the speech: transformer, arXiv, NQ, the variable l. consensus_v5 also pauses at these spots, but it resumes within seconds. even_mix often does not.

In one run (seg1920, talk 2022.acl-long.268) the stall lasted 107.5 s. The model then came back transcribing the English speech. It wrote 0 Chinese characters for the last 163 s of the talk.

**Caveat.** There are only 5 talks and one decode per condition. At the level of talks, the excess is weak (Wilcoxon p=0.125).

## 2. Potential problems, ranked by evidence

### P1. even_mix does not end its pauses (model behaviour at inference). Strong for these decodes.

**What we see**
- Pauses over 5 s that grow past 10 s, even_mix vs consensus_v5:

  | Chunk size | even_mix | consensus_v5 | p |
  |---|---|---|---|
  | seg960 | 19/45 | 2/26 | 0.0025 |
  | seg1920 | 6/26 | 0/23 | 0.024 |
  | seg2880 | 2/49 | 1/44 | 1 |

- Stratified by chunk size, the odds of resuming at 5–10 s of silence are 0.20 (Mantel-Haenszel, p=1.1e-4).
- Per stall, 24/52 even_mix stalls end within 5–10 s of silence, vs 18/20 for consensus_v5 (p=0.001).
- Pauses right before a Latin term that last over 10 s: 17/76 vs 1/48 (p=0.0013).
- The problem is not only at Latin terms. A gap over 10 s comes before 9/4,921 even_mix writes that start with Chinese, vs 1/5,245 for consensus_v5 (p=0.0095).
- Stalls over 60 s: even_mix has 3 (65.3, 96.0 and 107.5 s). The other models have 0.

**Why it matters.** A normal hesitation becomes a 30–108 s silence. The untranslated audio then grows past anything seen in training, where rows are at most 28.8 s. After that, the model either skips speech when it resumes or reads out the backlog (see P5 and P6).

**How sure we are**
- The difference is clear at seg960 and seg1920 in these decodes.
- **Not identified:** is it "wait begets wait" (the model conditioning on its own run of empty turns), or are some positions simply hard? hibiki's resume rate also falls steeply at seg960: it writes on 1/24 calls at 10–20 s of silence and on 2/64 calls beyond 20 s.
- **Open:** why the effect sits at small chunk sizes. One hypothesis: more empty turns pile up per second of silence. At the 0.96 s step, even_mix's training rows have empty runs of up to 20 turns, vs 14 for consensus_v5.

### P2. The trigger is an upcoming Latin term, and the consensus targets teach a pause there (data). The association is strong; the cause is moderate.

**What we see at test time**
- All 6 even_mix ACL stalls over 30 s, and consensus_v5's single one, start mid-phrase right before a Latin term:
  - '两种基于|Transformer'
  - '经过微调的基于|transformer-based'
  - '给定一篇来自|arXiv or PubMed'
  - '添加了更多看起来像|NQ'
  - '取决于层数|l' (twice)
  - consensus_v5: '数据集SM-CUP-|SMCalFlow'
  - The only even_mix-only TED stall (ted_1375, 132.5 s) starts at '我的朋友在|Autodesk'.
- At those spots the other models write the term on time. Their largest gap is 2.9–9.6 s. For example, consensus_v5 writes '两种基于Transformer的模型，'.
- The same audio triggers the stall again at other chunk sizes:
  - talk 590 at about 77 s ('layers l'), at seg2880 and seg3840;
  - talk 268 at 466 s, at seg960 and seg1920.
- Pauses before a Latin or digit term:
  - even_mix 12.3% (76/616), consensus_v5 7.4% (48/647), wordalign and hibiki 1.2–1.3%.
  - At seg960 alone: 26% vs 23% (p=0.59).
  - So both consensus models start pausing at terms. Only even_mix fails to stop (P1).
- ACL has about 4.4 times more Latin-start writes per hour than TED (consensus_v5: 38.7/h vs 8.9/h).

**What we see in training**
- Consensus targets wait before turns that start with a Latin term, in every source:
  - 1.04–1.41 empty turns before them, vs 0.34–0.40 before turns that start with Chinese.
  - wordalign has 0.04 and hibiki 0.10, on the same audiobook audio.
  - Example rows: '美国疾病控制与预防中心（' + 9 empty turns + 'CDC）…'; '使用运行' + 20 empty turns + 'Ubuntu 的虚拟机…'.
- The rate per Latin turn is the same in AUD and POD/YOU rows (waits of 10 s or more: 39/480 vs 5/53, p=0.79). Only the count differs:
  - Latin-start turns are 1.6–1.7% of POD/YOU content turns, vs 0.09–0.13% of AUD turns.
  - About 80 Latin-start turns in even_mix follow 3 or more empty turns, vs about 4 in consensus_v5.
  - 35 follow a wait of 10 s or more, vs 5.

**Why it could cause stalls.** This is inferred. In consensus timing, the sampled futures may disagree on how to write a term (English form, casing, transliteration), so the vote holds it back. A model that learns this pauses at every term, and ACL talks are full of terms.

**How sure we are**
- Stalls starting right before a term: strong. The events are about 15 distinct locations in 4 talks.
- The consensus targets cause the pause at terms: moderate. The baselines, whose targets have no such wait, pause at only 1.2%.
- even_mix's larger count of examples causes its failure to stop: **not shown**. consensus_v5 pauses just as often at seg960 with about 9 times fewer examples.
- Exception: hibiki's first stall over 30 s began after a full stop ('修改。').

### P3. POD/YOU targets have a heavier tail of long waits that last until the utterance ends (data). The facts are strong; the link to the model is untested.

**What we see**
- Rows with any mid-row wait: 21.45% vs 21.42%, the same. The long waits differ (rows, even_mix vs consensus_v5):

  | Mid-row wait | even_mix | consensus_v5 |
  |---|---|---|
  | 5 s or more | 385 | 214 (p=1.5e-12) |
  | 7.68 s or more | 163 | 52 |
  | 10 s or more | 60 | 19 |
  | 15 s or more | 13 | 0 |

- The 4,166 even_mix AUD rows are identical to consensus_v5 rows. So all of the excess comes from POD/YOU.
- After 5 or more empty turns mid-row, the next turn is also empty with probability 0.70 in POD+YOU (252/359), vs 0.54 in consensus_v5 (161/301). The 95% CI of the difference is [0.07, 0.26].
- Mid-row waits of 7.68 s or more that only the row's final turn ends: 67.4% (97/144) vs 42.3% (22/52). The final turn is almost never empty (0–3%).
- 58% (32/55) of POD+YOU mid-row waits of 10 s or more end on a Latin-start turn, vs 26% (5/19).

**Why it could cause stalls.** A model that learns "a long wait lasts until the utterance ends" has no release point in a 12-minute talk. This fits the test-time difference better than the Latin count in P2, because P1 is about stopping a pause, not starting one.

**How sure we are**
- The counts are exact.
- The final-turn share is partly mechanical, because POD/YOU rows are shorter (median 20–21 s vs 25.9 s).
- No experiment links this to the model.
- We do not know whether the waited audio is dropped speech or non-speech. The audio is not available locally.
- If you count waits at the start of a row, 156 vs 33 rows have an empty run of 10 s or more. But 96 of those 156 come before any output, which is a different situation from a mid-talk stall.

### P4. The agent has no way out of a wait, and every model runs on contexts training never covered (inference, shared by all models). Strong, but it does not separate the models.

**What we see**
- In `scripts/infer/infinisst_omni.py` (called `code/infinisst_omni.py` in the profiling folder; line numbers checked against the repo copy 2026-12-20):
  - lines 355–360 append every assistant turn to the history, including empty ones;
  - lines 375–381 return ReadAction on an empty output;
  - SamplingParams (lines 210–218) has no min_tokens, no seed and no logprobs;
  - there is no counter of consecutive empty outputs and no language check.
- Training rows:
  - every row has at most 28.8 s of audio;
  - at most 30 / 15 / 10 / 8 turns at the 0.96 / 1.92 / 2.88 / 3.84 s step;
  - the longest mid-row wait is 20.16 s (even_mix) and 13.44 s (consensus_v5).
- Inference, with `--max-cache-chunks 60 --keep-cache-chunks 30`:
  - after the first trim, each call sees 30–59 earlier turns and 58–230 s of audio;
  - 92–95% of calls have a longer prompt than any training row;
  - 36.5% of seg1920 prompts are over 2,048 tokens (measured maximum 2,674).

**Why it could cause stalls.** After 20 or more empty turns in a 50-turn context, nothing in training constrains the model. A possible mechanism, inferred and not measured (no logprobs were logged): with temperature 0.6 and top-p 0.95, once the sharpened probability of `<|im_end|>` passes 0.95, top-p keeps only `<|im_end|>`. The wait then becomes deterministic.

**How sure we are.** The code and the context shapes are verified. All four models share this, so it is the enabling condition, not the reason even_mix is worse.

### P5. English lock-in after a long stall, which the cache plausibly keeps alive (inference). Only one case.

**What we see**
- There is one episode in 431 talk-runs: even_mix ACL seg1920, talk 268.
- The model resumed at 574.08 s after 55 empty calls. The context held 57 earlier assistant turns, and only 2 of them had Chinese (7 characters: '测试了', '两种基于').
- The first write was 'models based on transformers. We used Beto, a monolingual BERT model…'.
  - It continues the unfinished '两种基于' in English.
  - It transcribes a sentence spoken 102.1 s earlier. The next two writes lag 89–91 s.
  - The first two writes hit the 30-token cap.
- The trim after call 300 (577.92 s) removed the last Chinese turns. Later contexts held 27 empty + 3 English turns, then 5 + 25, then 1 + 29, with 0 Chinese.
- From 574 s to the end: 87 calls, 77 with text, 0 Chinese characters, 2,441 Latin letters out of 2,544 characters.
- The system prompt, which asks for Chinese, stayed in context and did not stop it.
- The English is a transcription. 80.4% of its 8-character n-grams appear in this talk's English transcript, vs 6.0% for a control talk. The training targets contain no English sentences, only names and URLs (7–13 phrase rows in even_mix depending on the definition, 1 in consensus_v5).
- Counter-cases:
  - ted_1375 resumed in Chinese after 132.5 s, with all 33 context turns empty (97.9 s backlog).
  - hibiki ACL seg960 talk 117 resumed in English ('detailedexplanationofeachstep.'). It went silent until the trim removed that turn, then recovered in Chinese. hibiki's stall began after a full stop, so an English resume is not tied to Latin-term stalls.

**Why it could cause the collapse.** Once the context has no Chinese assistant turns, the model's own English turns are its main cue.

**How sure we are.** The description is verified. That the cache sustains the English rests on 1 lock-in and 1 recovery, so it is plausible but untested. That the English comes from the base model's speech-recognition habit is inferred.

### P6. Stalls lose speech, not just time (evaluation). Moderate.

- **Method.** A heuristic matched Chinese trigrams unique to each reference sentence, plus English n-grams. Outside stalls it wrongly marks 10.5% of sentences as lost.
- **Result.** The six even_mix ACL stalls over 30 s cover 45 reference sentences (1,744 Chinese characters). 27 were lost, 14 were caught up in Chinese and 4 came out in English.
- 23 of the 27 lost sentences come from 2 stalls:
  - talk 117 seg960 (96 s): 13 of 13 lost;
  - talk 268 seg1920: 10 lost and 4 in English.
- All three stalls in talk 590 (33–65 s) were caught up. consensus_v5's one stall was fully caught up (6/6). Stall length does not predict the outcome.
- `--max-new-tokens 30` limits catch-up to about 49 Chinese characters per call. 23 of even_mix's 29 near-cap outputs come within 4 calls after a stall.
- The damage to BLEU/COMET was not computed.

### P7. The measurement is thin and confounded (evaluation). Strong.

- There are only 5 ACL talks, and the 4 chunk sizes re-test the same trigger spots.
  - Per-talk difference in stalls over 10 s (even_mix minus consensus_v5): +7, +6, +5, −1, +8. Wilcoxon p=0.125, sign test p=0.375.
  - Talk-runs with a stall over 30 s: 6/20 vs 1/20, Fisher p=0.0915. Against the three other models pooled: 6/20 vs 2/60, p=0.0025.
- There is one random draw per condition.
  - `transformers.set_seed(998244353)` (line 75) runs in the SimulEval driver and never reaches vLLM.
  - `LLM(...)` (lines 201–209) and SamplingParams pass no seed, and the engine runs with seed=0.
  - A plain rerun would likely give the same output (on the same GPU type; after a GPU change or a resumed job the same seed gives a different draw, see [[2026-12-seed-and-decode-noise]]).
- Chunk size is confounded with domain. even_mix on Simul-tst exists only at seg2880, and at seg2880 even_mix shows no excess on ACL either (over 10 s: 2 vs 1; over 30 s: 1 vs 1). So "only on ACL" is untested.
- About 64 tests were run (thresholds × comparators × test sets). The 10 s threshold was chosen after looking at the data.

### P8. Recipe differences besides the data content (training). The facts are strong; the effect is probably small.

- even_mix vs consensus_v5:
  - 644 vs 742 optimizer steps (−13%);
  - 71.66 vs 82.69 h of audio;
  - 4,166 vs 12,500 AUD rows;
  - POD/YOU rows are shorter: 19.1 vs 23.8 s.
- even_mix's loss is lower (mean of the last 10 points 0.6616 vs 0.6701). But the two runs train on different data, so this says nothing about quality.
- The logged loss cannot see waiting. The end tokens of empty turns are about 0.4% of the weighted loss (an estimate).
- **Provenance.** The consensus_v5 log trains on `train_s_zh-consensus-v3json-oracle-probe-35k-20260912.jsonl`. Its size matches the local 12,500-row file, but that it is the same data is unverified. The instance logs also do not record which checkpoint was decoded.

**Low priority.** These are the same for all models, so they cannot explain the gap:
- `empty_turn_end_w0.2` (`weighted_turn_end.py` lines 52–77): the only supervised token of an empty turn is its `<|im_end|>`, at weight 0.2. Unverified: that ms-swift emits a response piece for an empty reply. If it does not, the weight becomes 1.0.
- `convert2swift_consensus.py` line 85 draws the chunk multiplier uniformly from 1–12. So only about 36% of rows (4,278 in consensus_v5, 4,552 in even_mix) use a test chunk size.
- The first inference chunk is 2.88 s at seg960 and 3.84 s at seg1920, because of min-start 2 s.

## 3. Proposed fixes

| # | Lever | Change | Addresses | Changes the shared pipeline? |
|---|---|---|---|---|
| F1 | Data | Drop or replace rows with long mid-row waits | P1, P3 | No |
| F2 | Data | Make consensus targets release Latin terms on time | P2 | No (the method's own data) |
| F3 | Data | Step-matched even_mix control | P8 | No |
| F4 | Data + training config | Long-form training rows | P4 | **Yes** (max_length) |
| F5 | Inference | Stall breaker (min_tokens=1) | P1, P4, P6 | **Yes**, all 4 models, needs approval |
| F6 | Inference | Language guard on the history | P5 | **Yes**, all 4 models, needs approval |
| F7 | Inference | Keep the cache inside the trained range | P4, P5 | **Yes**, all 4 models, needs approval |
| F8 | Inference / eval | Per-request seeds | P7 | Yes (random draw only), needs approval |
| F9 | Evaluation | Stall, omission and English metrics | P6, P7 | Adds reports only |

**F1. Data: cut the long-wait tail.**
> **Outcome (added 2026-12-20): refuted.** The `nolongwait` retrain (the 163 rows dropped) did not remove the stalls: ACL silences > 10 s at 960 / 1920 / 2880 / 3840 ms were 15 / 6 / 6 / 3 vs 19 / 6 / 2 / 1 for the unfiltered even mix, with an English collapse at 960 (RUN_BOARD 2026-09-28 17:15 and 2026-09-29 03:00); [[2026-09-latin-hold-ascii-filter]] lists "dropping >= 7.68 s rows fixes it" as refuted.
- **Change.** In the even_mix build, drop the rows with a mid-row wait of 7.68 s or more: 163 rows, 144 of them POD/YOU. Replace them with spare POD/YOU rows, if the pool has them, so the row and step counts stay the same.
- **Fairness.** Apply the same rule to all four sets. consensus_v5 loses 52 rows. wordalign (longest mid-row wait 11.52 s) and hibiki (14.40 s) lose few; this was not counted. A lighter version uses 10 s: 60 vs 19 rows.
- **Check before training.** Rerun `agents/train_waits/row_stats.py` and `hazard.py`. Target: rows with a wait of 7.68 s or more at 0.45% or less, and continuation after 5 empty turns at 0.55 or less.
- **Expected effect.** even_mix's wait tail matches consensus_v5's. If P3 is the cause, stalls over 10 s at seg960/1920 drop toward consensus_v5's level. This is untested.
- **Cost.** A few minutes to filter. Retraining takes about 35 min at even_mix's logged 3.2 s per iteration (644 iterations), plus export and decoding.
- **Pipeline.** Data only, so allowed.

**F2. Data: make the consensus targets release Latin terms on time.**
> **Outcome (added 2026-12-20): adopted and verified.** Since 2026-09-29 the timing step allows English tokens by default (`BLOCK_LATIN_TOKENS = False`, commit `4de99ed`); the even mix rebuilt that way had no ACL silence > 10 s at any chunk size, and the row swap (latinswap) gave 2 / 0 / 0 / 0: [[2026-09-latin-hold-ascii-filter]] sections 4c'-4e, [[consensus-v5-oracle-recipe]].
- **Change, option 1.** In the consensus vote, compare Latin spans after lowercasing and removing spaces. Count "kept in English" and a known transliteration as agreement.
- **Change, option 2.** Force a commit of the leading candidate after about 3 s without agreement.
- **Cheaper variant** in `convert2swift_consensus.py`: move a Latin-start turn's text back to the chunk where its English word ends. This needs word timestamps, which are not in the local files.
- **Check before training.** The mean number of empty turns before Latin-start turns should be about the same as before Chinese-start turns. Today it is 1.04–1.41 vs 0.34–0.40.
- **Expected effect.** Removes the trigger for both consensus models. Today consensus_v5 pauses before 7.4% of terms and the baselines before 1.2–1.3%. It helps even if the persistence problem remains.
- **Cost.** The highest of the data-side options: rebuild the consensus_v5 and even_mix targets and retrain both.
- **Pipeline.** This is the method's own data generation, so it is allowed. It changes consensus_v5 too, so earlier consensus_v5 results would need re-running.

**F3. Data: control for steps and AUD share.**
- **Change.** Build an even_mix with about 14.2k rows (about 742 steps) or matched audio hours (82.7 h). Otherwise, state the 13% step gap in every comparison.
- **Expected effect.** Separates "POD/YOU content" from "less training".
- **Cost.** One retrain.
- **Pipeline.** Data only.

**F4. Data + training config: long-form training rows.**
- **Change.** Join consecutive segments of the same recording into 60–120 s rows with 30–60 turns. Crop them to start mid-stream, the way the agent's trim does. Include long pauses followed by a Chinese resume.
- **Config.** Needs max_length and packing_length of about 4,096 tokens (about 4,700 for seg3840 windows).
- **Expected effect.** Removes the out-of-range context (P4) for all models.
- **Cost.** High.
- **Pipeline.** Changes the training config for every method, so it needs the mentor's approval. Do this only if E1 shows that context length drives the persistence.

**F5. Inference: stall breaker.** This must apply to all four models and needs approval. Run it as a diagnostic first.
- **Change.** In `policy()` of `infinisst_omni.py`, count consecutive empty outputs after the first write. When untranslated audio reaches about 15 s, call generate for that step with `SamplingParams(min_tokens=1)`. That is 16 calls at seg960, 8 at seg1920, 5 at seg2880 and 4 at seg3840, all below the longest trained mid-row wait of 20.16 s. Verify that min_tokens blocks `<|im_end|>` in this vLLM version.
- **Expected effect.** Caps stalls near 15 s and keeps the backlog inside the trained range. At seg960, talk 268 resumed after a 19.2 s pause with the correct Chinese ('transformer的模型。我们使用了BETO…'). That suggests a forced resume would also come out in Chinese; this is inferred.
- **Risk.** Forced text during real non-speech:
  - TED's first-emission gap is over 10 s in 108 of 108 runs, so start counting only after the first write.
  - ted_1359 has a 72–85 s silence at a video segment in every model.
  - Check TED outputs for hallucinated text.
- **Cost.** A small code change, then re-decode 4 models × 2 test sets × 4 chunk sizes.

**F6. Inference: language guard on the history.** All four models, needs approval.
- **Change** at lines 355–360. If an output has at least 20 Latin letters and more than 50% of its letters are Latin, regenerate it with Latin-word tokens masked (a bad-words list or a logits processor). Alternatively, store an empty turn in the history.
- **Expected effect.** Blocks the lock-in path in P5. It should rarely fire on normal output: on ACL the other models have only 5 (consensus_v5), 2 (wordalign) and 2 (hibiki) English runs of 20+ letters across 20 runs each.
- **Risk.** Long English titles or URLs that should stay English. The evidence is one case.
- **Cost.** Small.

**F7. Inference: keep the cache inside the trained range.** All four models, needs approval, diagnostic.
- **Change.** Set `--max-cache-chunks` / `--keep-cache-chunks` per chunk size to 30/15 (seg960), 15/8 (seg1920), 10/5 (seg2880) and 8/4 (seg3840).
- **Expected effect.** Contexts match training shapes, the backlog is capped at 28.8 s, and English turns leave the context sooner.
- **Limit.** It will not stop stalls from starting. Trims do not start stalls: the empty rate is 0.308 right after a trim vs 0.306 elsewhere.
- **Risk.** Less context may change quality for every model.
- **Cost.** A re-decode.

**F8. Inference / eval: seeds.**
- **Change.** Pass `SamplingParams(seed=s)` per request, or use a different engine seed per job. Run 3–5 seeds per model and chunk size.
- **Pipeline.** Only the random draw changes. It still touches `infinisst_omni.py`, so apply it to all models and get approval.

**F9. Evaluation: add metrics.** Keep BLEU, COMET and latency as they are, and add:
- stalls over 10 s per audio hour, excluding the first-emission gap and windows where all models stall;
- per Latin term, the rate of pauses and of pauses over 10 s;
- reference characters omitted inside stalls;
- the count of English runs of 20+ letters.

Use the talk as the unit, pool over seeds, and fix the metric before looking. On the training side, without changing the trainer: score each checkpoint offline on one fixed validation set shared by all methods. Report separate losses for the `<|im_end|>` of empty turns, the first token of non-empty turns, and the other response tokens.

> **Outcomes of the rest (added 2026-12-20).** F5 / F6 (agent changes) were not made: an agent-side fix for one method was dropped, `concepts/idea-log.md` row 2026-09-06. F7 (cache length) was tested differently in December: Usil with 60/30, 30/15 and 16/8 chunks, Gemma within noise except ACL at 16/8 (-2.3 to -3.5), recommendation keep 60/30 (`cache_ablation_20261214/REPORT_cache.md`, 2026-12-15; see [[2026-12-long-rows]]). F8 / E4 (seeds): [[2026-12-seed-and-decode-noise]]. F4 (long rows): [[2026-12-long-rows]] (H-long, Usil-long, Usil-xl: no gain). E2 was done: the old even mix has Simul-tst gaps > 10 s of 30 / 25 / 26 / 30 vs 26 / 24 / 26 / 26 for v5 ([[2026-09-latin-hold-ascii-filter]] section 4e). No outcome is recorded for E1, E3, E6, E7, F3, F9. The plan below is the 2026-09-28 plan, not current guidance.

**Suggested order**
1. Run E1–E3 and E7 first. They need no retraining and no pipeline change.
2. Retrain with F1, with F3 as the control.
3. Do F2 if E1 or E3 shows that the pause at terms matters.
4. Try F5–F7 only as agreed diagnostics on all four models.

## 4. Cheap experiments before fixing

**E1. Offline replay of the stall contexts** (about 1 GPU-hour including model loads; an estimate).
- **What to run.** Rebuild the exact prompts at the ~15 stall-start locations and at the calls inside even_mix's stalls. `agents/code_mechanism/reconstruct_calls.py` already matches `runaway/10594392_2.out` exactly. For each of the 4 checkpoints, read the distribution of the first generated token (with logprobs, temperature 0.6, top-p 0.95).
- **Variants:**
  - (a) the context as logged;
  - (b) the run of empty turns removed;
  - (c) the cache cut to the trained length;
  - (d) min_tokens=1: what does the model write?
- **Controls.** Non-Latin positions with the same history length.
- **How to read it:**
  - even_mix's probability of `<|im_end|>` far above consensus_v5's in the same contexts confirms model-level persistence (P1).
  - A sharp drop in (b) points to conditioning on its own empty turns, which favours F5/F7.
  - No drop points to hard positions, which favours F2.
  - A sharpened probability of 0.95 or more means top-p makes the wait deterministic.
  - Chinese output in (d) means F5 is safe.

**E2. Finish even_mix on Simul-tst at seg960 and seg1920.** These are already decoding, so there is no extra cost.
- **What to run.** Rerun the scripts in `agents/stall_stats/` on the new runs.
- **How to read it.** An even_mix excess on TED at seg960/1920 means a chunk-size effect, not a domain effect. No excess supports the domain explanation (density of Latin terms).

**E3. Per-term table** (local, Python standard library, minutes).
- **What to run.** For each Latin word in the ACL English references (about 215), find the call where its audio ends. Measure each model's gap there. Report the pause rate and the rate of gaps over 10 s per model and chunk size, with the talk as the unit.
- **How to read it.** This separates P1 from P2. At write level we would expect similar pause rates for the two consensus models (26% vs 23% at seg960), and a much higher rate of pauses over 10 s for even_mix (17/76 vs 1/48).

**E4. Seed replicates** (a few GPU-hours).
- **What to run.** even_mix and consensus_v5 on ACL at seg960 and seg1920, 3–5 seeds each. Each decode covers about 57 min of audio.
- **Metric, fixed in advance.** Stalls over 10 s per audio hour, excluding the first-emission gap, with the talk as the unit.
- **How to read it.** It confirms the problem if even_mix is higher in most seeds and most talks. It refutes it if the 28 vs 3 does not come back.

**E5. Filter and retrain** (the first fix test; about 35 min of training plus decodes).
> **Outcome (added 2026-12-20): done as `nolongwait`, refuted; see the F1 outcome above.**
- **What to run.** Apply the F1 rule and retrain even_mix. Also train the F3 control. Decode ACL seg960 and seg1920 with 3 seeds.
- **Confirms P3 if:** stalls over 10 s per hour at seg960/1920 fall to consensus_v5's level (25 vs 2 stalls now), and persistence at terms drops from 17/76 toward 1/48.
- **If unchanged:** P3 is not the cause. Check the F3 control and F2.
- Do not judge by the count of runs with a stall over 30 s: 6/20 vs 1/20 is only p=0.09.

**E6. VAD/ASR on the waited stretches** of the roughly 160–300 flagged POD/YOU rows. Run this on BABEL, where the audio is.
- **How to read it.** If they are mostly speech, the targets teach the model to ignore speech; drop those rows. If they are mostly music or silence, the tail is harmless; focus on F2 and F5.

**E7. Provenance check** (minutes, on BABEL).
- **What to run.** Confirm that `train_s_zh-consensus-v3json-oracle-probe-35k-20260912.jsonl` is the local consensus_v5 set: compare row counts and a hash of ids and turns. Also record which checkpoint each instance log decoded.

## 5. What was ruled out

**Ruled out**
- **Training instability.** Both runs have 0 NaN and 0 skipped iterations. The median gradient norm is 0.395 vs 0.391. Clipping happens only at iterations 1 and 10.
- **Truncation or packing.** No row exceeds 2,048 tokens (estimated maximum 867–889). `truncation_strategy=delete` removes nothing, and packs are about 98–99% full.
- **System prompt mismatch.** There is one prompt across all 49,900 rows, and it equals `INSTRUCTION['Standard']` in the agent.
- **The cache trim starting stalls.** The empty rate right after a trim is 0.308, vs 0.306 elsewhere (p=0.93). Two stalls start before the first trim (calls 27 and 20). Trims may still matter for the lock-in.
- **Prompts over 2,048 tokens being enough to cause a stall.** 137 of 384 calls in the collapsed talk were over 2,048 tokens and translated normally. The out-of-range context is not excluded as a contributor.
- **Repetition loops.** even_mix has 0. Repeated strings match real terms, at the same rate as in the references. No repetition penalty is needed.
- **English copied from the training targets.** The targets contain no English sentences, and the output is a transcription (80.4% vs 6.0%). Filtering the few rows with long English runs (9–13, depending on the definition) is unlikely to help.
- **Backlog size alone forcing English.** ted_1375 resumed in Chinese after a 97.9 s backlog with 0 Chinese in its context.
- **The loss scale explaining the difference.** Both runs use the same `empty_turn_end_w0.2`.
- **More waiting overall.** Empty turns are 24.24% vs 22.53%, and rows with any mid-row wait 21.45% vs 21.42%. The difference is in the tail.
- **The driver seed 998244353 controlling sampling.** It never reaches vLLM.

**Corrected or dropped after checking**
- **"even_mix pauses before English terms much more than consensus_v5."** At seg960 it is 26% vs 23% (p=0.59). The difference is in how long the pauses last.
- **"The stall is not a response to audio content."** Refuted: the same audio triggers stalls at several chunk sizes.
- **"The excess is ACL-only, so it depends on the domain."** Untested, because chunk size is confounded with domain.
- **"even_mix resumes with the pending term."** True in only 4 of 6 cases. In 2 it skipped ahead to a number ('84.22', '80%').
- **"473 vs 66 wait-before-English examples."** The 473 counts all POD+YOU Latin-start turns. About 80 vs 4 actually follow 3 or more empty turns.
- **"The longest mid-row training wait is 25.92 s."** It is 20.16 s. The 25.92 s figure includes a wait at the start of the row.
- **"156 vs 33 rows with empty runs of 10 s or more" as evidence for mid-talk stalls.** 96 of the 156 are waits at the start of a row. Mid-row it is 60 vs 19.
- **"Stall length predicts lost content."** It does not. Talk 590 caught up after 33–65 s, while a 33.6 s stall in talk 268 lost 3 sentences.
- **"even_mix's lower training loss shows it trained fine."** The runs use different data, so the losses are not comparable.
- **"Retrain and check that 6/20 drops to 1/20."** Underpowered: the baseline contrast itself is only p=0.09.
- **Wordings rated too strong.** Three claims are plausible but untested: "wait begets wait", "the cache causes the lock-in" (1 case) and "the extra POD/YOU examples cause even_mix's failure".

The scripts and outputs were in `/private/tmp/claude-501/-Users-haolingpu-Desktop-research/3cf7a6aa-0652-4f69-ac7c-59c753fab293/scratchpad/profiling/agents/`, in the folders `stall_stats/`, `broken_talk/`, `train_waits/`, `code_mechanism/`, `train_dynamics/`, `skeptic/` and `reviewer/`.

## Follow-up (2026-09-28): are the long training waits real pauses, or the method holding back?

Haoling's question. `profiling/wait_speech.py` (job `10595187`) maps every mid-row wait to the MFA word timings of its
utterance (2,473 / 2,474 TextGrids found). **The long waits are not pauses in the speech: the speaker keeps talking.**

| set (source) | waits ≥ 7.7 s | speech covers (median) | real pause (< 20 % speech) | speech continues (≥ 50 %) | words spoken (median) |
|---|---|---|---|---|---|
| even_mix AUD | 19 | 86 % | 0 % | 100 % | 24 |
| even_mix POD | 63 | 86 % | 2 % | 97 % | 26 |
| even_mix YOU | 78 | 85 % | 14 % | 74 % | 20 |
| consensus_v5 AUD | 49 | 84 % | 0 % | 100 % | 24 |
| hibiki_matched AUD | 62 | 89 % | 0 % | 100 % | 23 |
| wordalign_matched AUD | 3 | 86 % | 0 % | 100 % | 19 |

Waits of 3.8–7.7 s look the same (speech continues in 80–98 %). On the same audiobook utterances, inside consensus_v5's
waits ≥ 7.7 s word-align matched writes text in 49 / 49 and Hibiki matched in 46 / 47. Typical cases: English clauses whose
Chinese needs the end of the clause first (relative clauses, "who are university students and they are the ones who …"
→ "STEM大使团队，他们都是大学生，…"), and names / terms (Nicole Rinehart, a French book title). So the waits come from
the consensus timing step holding back until its sampled futures agree (min_voters_ratio 1.0, conservative sentence-end
boundary), not from the audio; YouTube adds a few genuine pauses (14 %). Examples: `profiling/wait_speech_examples.json`.
Fix implications: filtering rows (F1) removes the extreme cases; the root-cause fix is at the method level (commit
earlier: majority instead of unanimous agreement, or force-commit the leading candidate after a cap on waited speech).

## Follow-up (2026-09-28): the verbose trace — the Latin hold

[[2026-09-latin-hold-ascii-filter]]: the excess long waits in the podcast/YouTube targets are almost all **Latin holds**.
The timing step deletes every probe token with ASCII letters before the vote, so when the next Chinese should be an English term
no voter (oracle included) keeps an eligible token, the vote stops with `intersection=[]`, and the timing step waits until a
chunk-aligned sentence end or the utterance end. Long waits held by Latin: audiobook 7.7 %, even_mix podcast/YouTube 61 %,
oracle re-timing 49 %; the oracle does not change it (paired). Correction to §1 / the board: after removing audio pauses
shared by every model, even_mix **does** stall more on TED too (11 vs 0, 10 / 11 before English terms).
