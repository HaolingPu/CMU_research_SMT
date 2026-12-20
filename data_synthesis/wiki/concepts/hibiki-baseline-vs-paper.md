---
title: Our Hibiki baseline vs the Hibiki paper (text side)
type: concept
tags: [hibiki, baseline, contextual-alignment, fairness, qe-filter]
sources:
  - Hibiki paper, arXiv 2502.03382 v2 (Labiausse et al., Kyutai, 2025), §3.2.1–3.2.2, §4.2, Eq. 5–6
  - github.com/kyutai-labs/hibiki (inference code only, no data / alignment code)
  - data_synthesis/codes/gigaspeech/hibiki/code/translate_subsentences.py, contextual_alignment_jieba.py (originals; removed from the repo 2026-12-13 by commit 85a0750b, see `git show 85a0750b^:<path>` and BABEL)
  - BABEL /home/haolingp/slurm_runs/hibiki_paper_20261006/ (paper-consistent rebuild) and hibiki_paper_alleval_20261006/ (final_report.py → final_report.txt, ctrl_delay_hbp.txt, offline/report.txt)
  - BABEL /home/haolingp/slurm_runs/hibiki_qwen36_control_20260920/code/qwen36_patch.diff (only enable_thinking=False, max_num_seqs, return_dict=False, resume); the 0920 / 0924 / 1003 runs use byte-identical code
created: 2026-10-05
updated: 2026-12-20
---

# Our Hibiki baseline vs the Hibiki paper (text side)

> **Status (note 2026-12-20).** The verdict and the table below describe the *original* Hibiki baseline (to 2026-10-05, "old
> Hibiki"). The paper-consistent rebuild of 2026-10-06 (section "Paper-consistent rebuild" below: spike removal + a 2 s lag,
> model-card sampling for the translation) is the baseline in use. Rows 11 and 12 are fixed by it. Current definition,
> **Hibiki lag 2** = per-sentence alignment, spike removal, cumulative max, then +2 chunks (1.92 s), capped at the row's last
> chunk ([[2026-12-baselines-on-v6]]). **Hibiki lag 0** is the same alignments with the 2-chunk margin dropped (`LAG_CHUNKS`
> 2 -> 0, nothing else); it was run on arm C's rows (2026-11-29) and on Usil's rows (2026-12-10;
> `ablation_composition_20261206/report_UsilB/Usillag0_report.md`) and is below consensus-ST on all 9 Usil sets. Since
> 2026-10-10 the Hibiki target text is the shared reference text (Qwen3.6 only scores); the translation rows 1 and 16 describe
> the 2026-09 / 10-05 translation runs. Measured 2026-12-15 on S + H rows
> (`trunc_sentence_check_20261215/sentence_end_finish.txt`): Hibiki lag 2 finishes sentence 1 at its own chunk only 1.5 % (cue
> in a later sentence) / 3.3 % (cue in the word's sentence) of the time, within +2 chunks 95.9 % / 94.4 %; lag 0 98.3 % / 98.8 %.
> Hard-set numbers on this page (288-item v2 / v2.1) are shown as history; since 2026-10-15 only the cleaned 222 is reported
> ([[2026-11-test-sets-and-eval-rules]]).

Haoling (2026-10-05): Hibiki must not be changed. Check whether our implementation follows the paper. Checked by a
read-only agent against the paper and the code. Rows 7, 8 and 10 were re-checked in `contextual_alignment_jieba.py`
(l. 336–371).

Method explained step by step (paper quotes, worked example, chunk mapping): [[hibiki-contextual-alignment-walkthrough]].

**Verdict.** The core rule is the paper's: target unit j is assigned to the source position whose inclusion raises
log P(j | source prefix, earlier target) the most (Eq. 6). The same model translates and scores, and there is no quality
filter. It is not a literal re-implementation:

Table of the original baseline (abridged: rows 3, 4, 13 and 14 of the first checklist are not listed; row numbers are kept).

| # | element | paper | ours | effect on release time |
|---|---|---|---|---|
| 1 | translator / scorer | MADLAD-3B | Qwen3.6-35B-A3B-FP8, greedy, thinking off (deliberate: same translator as consensus) | wording only |
| 2 | translation unit | PySBD sentences, each translated alone | one sentence per call, earlier English sentences as context | scorer never sees that context (row 6) |
| 5 | source unit | words with Whisper timestamps | 960 ms chunks of the transcript | release rounded to chunk end; silent chunks can win by noise |
| 6 | scope | whole utterance (~60 s); not stated explicitly | each sentence alone | a sentence never starts before its source sentence and ends by its last chunk |
| 7 | rule | argmax_i of log p_{j,i} − log p_{j,i−1} | argmax_k of score[j,k] − score[j,k−1] | same |
| 8 | first position | log p_{j,0} not defined | `deltas[j,0] = scores[j,0]` (log p_{j,0} = 0), so chunk 0 rarely wins | later (open choice in the paper) |
| 9 | multi-token words | not specified | per-token argmax, then cumulative max, a jieba word takes the max of its tokens | later: flat follow-on tokens get noisy late picks |
| 10 | monotonicity | implicit (silence insertion shifts later words) | `np.maximum.accumulate` | same in effect |
| 11 | spike removal | spikes > 25 % of the average delay over 5 words removed (§3.2.2) | none (**fixed by the 2026-10-06 rebuild**) | **later: one noisy spike holds the rest of the sentence** |
| 12 | minimum lag | target lags the alignment by ≥ 2 s (§3.2.2) | none (**fixed by the rebuild: +2 chunks**) | **earlier by ~2 s (more aggressive than the paper)**; the rebuild moved the release +1.52 chunks on average vs the old rule (SD 1.10; RUN_BOARD 2367) |
| 15 | quality filter | none; the paper avoids filtering and uses conditional training labels (§1, §3.3) | none (only 109 / 12,500 rows dropped by the aligner's sentence-count check) | same |
| 16 | decoding of the data translation | not stated (§4.2 only names MADLAD-3B, sentence by sentence) | greedy (`temperature=0.0`, `translate_subsentences.py:206`) | — (paper silent) |
| 17 | proper nouns / English terms | not discussed anywhere (fr→en; aligned on whole words) | nothing special | the paper's spike removal (row 11) would catch one late name piece, but it is not described as a names fix |

Decoding elsewhere, for comparison (2026-10-06):
- The paper's 0.8 / 0.1 temperatures are for the trained Hibiki model at inference (§4.5): temperature 0.8, top-k 250
  for audio and 50 for text tokens, CFG γ 3.0; text temperature 0.1 on CVSS. TTS: 6–8 generations, best by WER, then
  speaker similarity (§3.2.2).
- Ours: every trained model is decoded with temperature 0.6, top-p 0.95, top-k 20 at inference.
- Consensus samples its futures at temperature 0.6 / top-p 0.95 / top-k 20 (the vote needs different samples). The
  word-align target (frozen reference `llm_reference_text`) is a whole-document greedy translation
  ([[2026-07-consensus-register-forensics]]), so both baselines' texts were greedy in the original runs. (Note 2026-12-20:
  the 2026-10-06 rebuild translated with model-card sampling instead, see below; since 2026-10-10 all three methods write the
  same reference text, [[2026-10-ambiguity-sampler-v3]] section 6.)
- The Qwen3.6 model card recommends temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 for non-thinking mode.
  Fetched 2026-10-06, it carried no explicit warning against greedy. No Hibiki target loops (2026-10-05 investigation).

**Link to the English-term holds** ([[2026-10-even-mix-method-comparison]], "Why Hibiki looks odd on ACL"): the holds
come from rows 9 + 11. A follow-on piece of a copied name gets a noisy late argmax (a spike), and the cumulative max
carries it to the rest of the sentence. The paper's spike removal would likely drop many of these.
> **Outcome (added 2026-12-20):** tested by the rebuild: ACL silences > 10 s of the rebuilt 12.5k model are 5 / 1 / 1 / 0 (old
> 6 / 2 / 0 / 0; 20k 0 / 0 / 0 / 0, RUN_BOARD 2425), so spike removal did not remove the holds.

**For the paper (2026-10-05 advice; rows 11 and 12 were fixed by the rebuild, so they are no longer differences).**
- Name the baseline "Hibiki-style contextual alignment (text-only, Qwen3.6 translator and scorer)" and list rows 1, 2,
  5, 6, 8, 9, 11 and 12 in an appendix.
- A reviewer would most likely flag 12 (no 2 s lag), 11 (no spike removal), 1 (translator) and 5 / 6 (unit and scope).
- Making it literal would need spike removal + a 2 s shift, then re-scoring (the records keep no scores), retraining
  and re-evaluation. That is Haoling's call. (Done: the 2026-10-06 rebuild below.)
- The shared 12,500 utterances passed the consensus QE (MetricX-24 ≤ 3.0 per sentence) and length filters, an
  utterance-level selection the paper does not have. It is shared by all three methods on purpose; disclose it.

## Paper-consistent rebuild (2026-10-06, RUN_BOARD §20 / §21) — the confirmed baseline

Haoling (2026-10-06): add the two missing pieces (rows 11 and 12) and the model card's sampling; the result
(`hibiki_paper_*`) is the confirmed Hibiki baseline.

The BLEU cells of the three old-vs-new tables below can differ by +0.1 to +0.15 from the same models' ACL cells on
[[2026-10-even-mix-method-comparison]] (e.g. old Hibiki ACL 960: 45.9 here, 45.76 there); XCOMET, LongYAAL and all Simul-tst
cells agree. The page's BLEU comes from `final_report.txt`; which variant differs is not recorded.

- **Translation:** Qwen3.6 with the model card's non-thinking sampling (0.7 / 0.8 / 20, presence penalty 1.5, seed 42).
- **Alignment:** a word's time = the max over its tokens' argmax. Spike removal: a word later than 1.25 × the mean of a
  centred 5-word window AND later than both following words is pulled back. Then cumulative max, then **+2 chunks
  (1.92 s)**, capped at the last chunk.
- **Models:** 12.5k `gigaspeech-zh-hibiki-paper-even3src-…/v0-20261006-171358-reexport-hf`, 20k
  `gigaspeech-zh-hibiki-paper-mix20k-…/v1-20261006-225703-hf`.

### Results per chunk (all from `hibiki_paper_alleval_20261006/final_report.txt`)

ACL 60/60, 12.5k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.797 / 0.162 / 0.20 · 48.0 · 3006 | 0.812 / 0.149 / 0.18 · 51.0 · 3126 | 0.803 / 0.147 / 0.18 · 50.5 · 3313 | 0.804 / 0.148 / 0.18 · 51.2 · 3703 |
| old Hibiki | 0.781 / 0.167 / 0.21 · 45.9 · 2210 | 0.793 / 0.165 / 0.21 · 45.4 · 443 | 0.811 / 0.145 / 0.18 · 50.7 · 2791 | 0.822 / 0.142 / 0.17 · 52.5 · 3267 |
| consensus | 0.789 / 0.160 / 0.20 · 49.1 · 1767 | 0.813 / 0.141 / 0.17 · 53.1 · 2245 | 0.815 / 0.149 / 0.18 · 54.6 · 2793 | 0.811 / 0.145 / 0.18 · 54.0 · 3293 |
| word-align | 0.786 / 0.156 / 0.20 · 45.7 · 1347 | 0.806 / 0.152 / 0.19 · 48.7 · 1954 | 0.815 / 0.139 / 0.17 · 50.0 · 2483 | 0.817 / 0.147 / 0.18 · 51.9 · 2958 |

ACL 60/60, 20k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.793 / 0.159 / 0.20 · 49.2 · 2448 | 0.800 / 0.150 / 0.19 · 49.7 · 2844 | 0.802 / 0.151 / 0.19 · 49.9 · 3109 | 0.799 / 0.156 / 0.20 · 50.1 · 3513 |
| old Hibiki | 0.788 / 0.162 / 0.21 · 47.2 · 1602 | 0.805 / 0.148 / 0.18 · 50.3 · 2250 | 0.813 / 0.147 / 0.18 · 51.5 · 2770 | 0.821 / 0.140 / 0.17 · 52.1 · 3218 |
| consensus | 0.793 / 0.156 / 0.20 · 51.2 · 1799 | 0.809 / 0.144 / 0.18 · 54.7 · 2262 | 0.815 / 0.148 / 0.18 · 55.2 · 2817 | 0.815 / 0.146 / 0.18 · 56.1 · 3256 |
| word-align | 0.790 / 0.161 / 0.20 · 47.1 · 1517 | 0.806 / 0.151 / 0.19 · 49.0 · 2132 | 0.821 / 0.141 / 0.17 · 50.9 · 2574 | 0.818 / 0.147 / 0.18 · 52.2 · 3070 |

Simul-tst common, 12.5k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.866 / 0.144 / 0.17 · 45.3 · 2555 | 0.871 / 0.140 / 0.16 · 46.2 · 2812 | 0.865 / 0.143 / 0.17 · 45.8 · 3087 | 0.866 / 0.144 / 0.17 · 46.0 · 3436 |
| old Hibiki | 0.857 / 0.147 / 0.17 · 44.4 · 1639 | 0.871 / 0.136 / 0.16 · 46.1 · 2073 | 0.877 / 0.134 / 0.15 · 46.6 · 2588 | 0.874 / 0.135 / 0.15 · 46.8 · 2971 |
| consensus | 0.863 / 0.143 / 0.17 · 47.4 · 1456 | 0.873 / 0.135 / 0.15 · 50.8 · 1989 | 0.877 / 0.134 / 0.15 · 51.7 · 2533 | 0.877 / 0.134 / 0.15 · 52.5 · 3009 |
| word-align | 0.842 / 0.152 / 0.18 · 45.3 · 1216 | 0.865 / 0.143 / 0.17 · 46.9 · 1736 | 0.869 / 0.142 / 0.16 · 47.4 · 2252 | 0.871 / 0.138 / 0.16 · 48.0 · 2731 |

Simul-tst common, 20k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.862 / 0.147 / 0.17 · 44.7 · 2227 | 0.870 / 0.140 / 0.16 · 45.7 · 2566 | 0.861 / 0.148 / 0.17 · 44.8 · 2947 | 0.867 / 0.141 / 0.16 · 45.5 · 3374 |
| old Hibiki | 0.854 / 0.147 / 0.17 · 44.3 · 1445 | 0.870 / 0.141 / 0.16 · 46.0 · 1958 | 0.872 / 0.137 / 0.16 · 46.4 · 2482 | 0.874 / 0.137 / 0.16 · 46.7 · 2884 |
| consensus | 0.867 / 0.139 / 0.16 · 49.9 · 1538 | 0.862 / 0.162 / 0.19 · 46.1 · 4174 | 0.875 / 0.136 / 0.15 · 52.6 · 2584 | 0.879 / 0.132 / 0.15 · 53.0 · 3010 |
| word-align | 0.851 / 0.150 / 0.18 · 45.6 · 1292 | 0.868 / 0.139 / 0.16 · 46.7 · 1802 | 0.871 / 0.137 / 0.16 · 47.0 · 2327 | 0.875 / 0.137 / 0.16 · 47.3 · 2785 |

RealSI: see [[2026-09-realsi-eval]] (2026-10-06 section).

- **Latency:** +0.3 to +0.9 s over the old Hibiki at every chunk on ACL and Simul-tst (the 2 s lag); the one exception is
  ACL 12.5k 1920, where the old value (443 ms) is the stall artefact and the gap reads +2.7 s.
- **Raw quality:**
  - At 960 it beats the old Hibiki on ACL 12.5k (+.016 XCOMET, Holm .049) and on Simul-tst (+.009 / +.008, Holm .001).
  - At 2880 / 3840 it is the worst of the four on every set and both sizes (XCOMET −.003 to −.032 vs each, mostly Holm
    < .05), even though it is the slowest.
- **Matched latency** (the other system's curve interpolated at the new Hibiki's LongYAAL; only where the curves
  overlap — at 2880 / 3840 the new Hibiki is usually slower than every point of the others):
  - behind every other system: XCOMET −.001 to −.034, MetricX −.01 to +.43;
  - BLEU −3 to −8 vs consensus on the talks, −2.4 to −3.5 on RealSI, −0.5 to −3.5 vs the other two.
  - The 20k consensus Simul-tst 1920 cell (a loop, 4,174 ms) should not count: without it the new Hibiki's 3840 point
    is outside the consensus curve (the report's −.0069 used it).
- **Hard set v2.1, near cue** (`faa_eval_v2sys_20261004/report_v21.txt`):
  - best sense accuracy of all models: 12.5k .495 / .676 / .724 / .733, 20k .467 / .657 / .724 / .771;
  - but the share written before the cue falls to .81 / .30 / .15 / .08 (12.5k; 20k .89 / .32 / .14 / .13) — it waits
    past the cue.
- **Control set** (`ctrl_delay_hbp.txt`):
  - the wait is not specific to ambiguous words: ambiguous − control delay is +31 to +165 ms, every 95 % CI crosses 0;
  - its absolute delay is 1.5–3.9 s for both kinds of word.
  - So the sense gain comes from waiting on every word, not from finding the ambiguous ones.
- **Endings** (`offline/report.txt`, `tail_check.py`):
  - With the whole sentence in one chunk it writes 35 chars per utterance (others 47–48), XCOMET .68 / .67.
  - The agent never signals the end of the audio, and every test set ends < 0.3 s after the speech (median), so a
    model trained to lag 2 s drops its last ~2 s. That is ~20 % of a hard-set item but < 1 % of a talk.
  - **Padding the hard set with 2 s of silence fixes it** (`faa_eval_v2pad_20261006/pad_compare.txt`).
    - No sentence-final punctuation: 55–61 % → 2–3 % at 960, 28–33 % → 1–4 % at 2880 / 3840. Length .87–.91 → .98–1.00.
    - XCOMET +.10 at 960 and +.055 to +.069 at 2880 / 3840 (Holm .003). The other six models do not change (|Δ| ≤ .011).
    - Padded, it has the best hard-set XCOMET at 2880 / 3840 (12.5k .801 / .813 vs consensus .793 / .797), but at
      YAAL 3.2–3.5 s vs ≤ 2.3 s for every other model. Where the curves overlap (960 / 1920) it is still behind: XCOMET
      −.004 to −.029, BLEU −0.7 to −3.5.
    - Padded YAAL is lower for every model (a longer source changes the computation), so compare latency only within
      the padded run.
    - > **Note (2026-12-20):** the 2 s padding was taken out of the reported numbers on 2026-10-11 (no test-set change for one
      method; RUN_BOARD 3177). Today's rule is the final audio (TED intro cut, end pad 5 s on sentence sets since 2026-11-27, 2 s
      on talks) for every system. Under it the sentence-end measurement above applies (Hibiki lag 2 finishes sentence 1 at its
      own chunk 1.5 % / 3.3 %).
  - The talk-level drop at 2880 / 3840 is not explained by the endings (< 1 % of a talk; open).
- **Stalls and loops:**
  - ACL silences > 10 s: 12.5k 5 / 1 / 1 / 0 (old 6 / 2 / 0 / 0), 20k 0 / 0 / 0 / 0. The old 12.5k ACL 1920 stall is gone.
  - One loop: 12.5k Simul-tst 3840, talk 24 (273 chars).

## Updates
- 2026-10-16: v3c Hibiki: best Simul-tst XCOMET (.853) but 2–4x latency and 74 / 222 hard-set truncations (MetricX 5.9): [[2026-10-v3c-retrain-results]].

- 2026-11-29 / 2026-12-10: **Hibiki lag 0** (the same alignments with `LAG_CHUNKS` 2 -> 0; RUN_BOARD 5292) on arm C's and Usil's rows. Centroid of the target on C's rows: lag 0 .540, consensus C .593, lag 2 .696 ([[timing-pipeline]]). Lag 0 is below consensus-ST on all 9 Usil sets and wins none of them: [[2026-12-baselines-on-v6]].

## See also
- [[2026-12-baselines-on-v6]] — word-align, Hibiki lag 2 / lag 0, EAST, Simul-MuST-C on C's and Usil's rows
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): Hibiki is timed on the v6 rows as a comparison system
