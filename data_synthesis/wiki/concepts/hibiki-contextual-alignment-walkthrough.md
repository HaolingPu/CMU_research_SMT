---
title: Hibiki contextual alignment — the data-synthesis method, step by step
type: concept
tags: [hibiki, baseline, contextual-alignment, data-synthesis, walkthrough, offline]
sources:
  - Hibiki paper, arXiv 2502.03382 v2 (Labiausse et al., Kyutai, 2025), §3.2 (p. 4), Eq. 5–6, Figure 3
  - data_synthesis/codes/gigaspeech/hibiki/code/contextual_alignment_jieba.py (docstring, Steps 1–6; removed from the repo 2026-12-13 by commit 85a0750b, see `git show 85a0750b^:<path>` and BABEL)
  - BABEL /home/haolingp/slurm_runs/ta12k_train_20261007/collect_trajectories.py (`hibiki_paper()`)
created: 2026-10-15
updated: 2026-12-20
---

# Hibiki contextual alignment — the data-synthesis method, step by step

Written for Haoling (2026-10-15), who wants to imitate Hibiki's data synthesis and asked what the method really does,
what the "2 seconds" is, and how it maps onto a chunked `src_trajectory`. Where our implementation differs from the
paper in detail, see [[hibiki-baseline-vs-paper]] (the row-by-row comparison and the results); this page explains the
method itself.

## 1. What the paper says (verbatim, §3.2, p. 4)

The target text is **already known** (a complete translation Y of the utterance X). The translation model only
**scores** it; it does not generate anything.

- Eq. 5: "log(p_{j,i}) = log (P[T_j | S_1, …, S_i, T_1, …, T_{j−1}])", computed "with an off-the-shelf text translation
  language model MADLAD-3B … by feeding it truncated input up to the i-th word".
- Eq. 6: "a^ctx_j = arg max_{i≤n} [log(p̂_{j,i}) − log(p̂_{j,i−1})]". Figure 3: for the word "into", "once the matching
  source word 'en' appears, we observe a large increase in log-likelihood".
- Why a conservative alignment: "Any alignment strictly less conservative than a^ideal would risk the model
  hallucinating at inference if trained on. Any alignment strictly more conservative would still be causal, but
  introduce more latency."
- Audio-domain step (§3.2.2): "we transcribe both with timestamps with a Whisper model … The pair (X, Y) respects the
  alignment if the timestamp of the j-th word in Y comes after the timestamp of the a_j-th word in X. To reduce the
  impact of errors, we require Y to lag by at least 2 seconds compared to the contextual alignment, and eliminate
  spikes higher than 25% of the average delay over a window of 5 words."
- If Y does not respect the alignment: "silence insertion", or "alignment-aware TTS" (re-synthesis; 6–8 generations
  per input, best by WER then speaker similarity). Both exist only because Hibiki's target is **speech**.

The only reason the paper gives for the 2 s is "to reduce the impact of errors"; it does not say why 2 s. Our reading
(not in the paper): an alignment that is too early makes the trained model write before it has the information and
hallucinate, so a margin is a cheap insurance.

## 2. The method is offline

Both the paper and our code work on the **whole** source and the **whole** target at once. Nothing is streamed and
nothing is generated per chunk. For every target token j and every source truncation i the scorer is run
(teacher-forced, independent calls, batchable), which fills one table; the argmax is then taken per row.

## 3. Worked example (numbers invented for illustration)

Source `I(1) put(2) the(3) book(4) on(5) the(6) table(7)`; target `我 把 书 放在 桌子上`. i = 0 is "no source yet".

Table of log p_{j,i} (closer to 0 = more certain):

| target j | i=0 | 1 I | 2 put | 3 the | 4 book | 5 on | 6 the | 7 table |
|---|---|---|---|---|---|---|---|---|
| 我 | −2.0 | −0.3 | −0.3 | −0.3 | −0.3 | −0.3 | −0.3 | −0.3 |
| 把 | −4.0 | −3.8 | −1.0 | −0.9 | −0.9 | −0.9 | −0.9 | −0.9 |
| 书 | −6.0 | −5.8 | −5.0 | −4.5 | −0.8 | −0.7 | −0.7 | −0.7 |
| 放在 | −6.0 | −6.0 | −4.5 | −4.4 | −4.4 | −1.2 | −1.2 | −1.2 |
| 桌子上 | −7.0 | −7.0 | −6.9 | −6.9 | −6.8 | −6.5 | −6.0 | −0.6 |

Increments `log p_{j,i} − log p_{j,i−1}`; the biggest per row is the alignment a_j:

| target j | largest increase | a_j |
|---|---|---|
| 我 | +1.7 at i=1 | 1 (I) |
| 把 | +2.8 at i=2 | 2 (put) |
| 书 | +3.7 at i=4 | 4 (book) |
| 放在 | +3.2 at i=5 | 5 (on) |
| 桌子上 | +5.4 at i=7 | 7 (table) |

**Why the increase, not the probability itself.** Row 1 stays at −0.3 from i=1 to i=7: every column is equally
certain, so "the most probable column" is a seven-way tie. The increase is non-zero only where the information
arrives (i=1). The paper's criterion is the *jump*, not a threshold on the probability.

Mapping to chunks (src chunks `[I put] [the book] [on the] [table]`) and the lag (+2 chunks, capped at the last chunk):

| target | a_j chunk | +2 |
|---|---|---|
| 我 | 1 | 3 |
| 把 | 1 | 3 |
| 书 | 2 | 4 |
| 放在 | 3 | 5 → capped to 4 |
| 桌子上 | 4 | 6 → capped to 4 |

Result: chunks 1–2 write nothing, chunk 3 writes 我把, chunk 4 writes 书放在桌子上. On a short sentence the +2 pushes almost
everything to the last step; this is part of why Hibiki's targets have a high last-step share (.437 for lag 2 vs .219
word-align and .198 for lag 0 on arm C's rows, RUN_BOARD 5292, 2026-11-29; the v3 R8 rows had .382 vs .200,
[[2026-10-ambiguity-sampler-v3]] section 6).

## 4. How our code maps it onto `src_trajectory` (chunks with several words)

`contextual_alignment_jieba.py` (docstring Steps 1–6) does not cut the source by word:

1. Source prefixes are built from **chunks**: `["Hello", "world"] → ["Hello", "Hello world"]`. The columns k of the score
   table are chunk prefixes, so a chunk with several words is a single column and its words "arrive together".
2. `scores[j,k]` = log P(target token j | prefix k, earlier target tokens) with a decoder LLM (Qwen3.6), teacher-forced.
3. `assigned_chunk[j] = argmax_k (scores[j,k] − scores[j,k−1])`, so the argmax already is a chunk index; no word-to-chunk
   conversion is needed. (`deltas[j,0] = scores[j,0]`, i.e. log p_{j,0} is taken as 0, see [[hibiki-baseline-vs-paper]]
   row 8.)
4. Cumulative max over j (a later word cannot come before an earlier one). This is the docstring order of the original
   script (the old baseline).
5. Target words by jieba (zh); a word covering several tokens takes the **max** chunk of its tokens.
6. `collect_trajectories.py::hibiki_paper()`: spike removal (a word whose time is > 1.25 × the mean of a centred 5-word
   window and later than both following words is pulled back), cumulative max, **+2 chunks (1.92 s)** capped at the last
   chunk, then `build_word_trajectory` puts each word into its chunk.

> **Order of the rebuilt baseline (note 2026-12-20; RUN_BOARD 2324-2331, 2026-10-06).** In the baseline in use the order is:
> word time = max over its tokens of the raw per-token argmax (the records keep the per-token argmax and the word units)
> -> spike removal (a spike is replaced by the window mean) -> cumulative max -> +2 chunks, capped at the row's last chunk.
> The step 4 cumulative max must not run before spike removal: after a cumulative max a spike is held by every later
> word, so "later than both following words" can never hold and nothing would be removed.

## 5. Reference or self-translation, and the 2 s

- **Reference is what the paper does**: Y is a fixed full translation and the model only scores it, so no per-chunk
  translation is needed. Our Hibiki, word-align and the SimulSense `unit_ref` arm all write the same reference text and
  differ only in when each word is released ([[2026-10-ambiguity-sampler-v3]]).
- **The 2 s is a paper rule, not a detail.** It is applied on audio timestamps in the paper and as +2 chunks (1.92 s)
  on the text side in ours. Keep it to imitate the paper; dropping it is a different variant ("no margin") and should
  be named as one. (Done, 2026-11-29: **Hibiki lag 0** = `LAG_CHUNKS` 2 -> 0, run on arm C's and Usil's rows and below
  consensus-ST on all 9 Usil sets; [[2026-12-baselines-on-v6]], [[hibiki-baseline-vs-paper]].)

## Related
- [[hibiki-baseline-vs-paper]], [[latency-quality-tradeoff]], [[synthesis-pipeline]], [[consensus-timing]]

## Sources
- Hibiki paper §3.2 / Eq. 5–6 (arXiv 2502.03382); `contextual_alignment_jieba.py`; `collect_trajectories.py`
