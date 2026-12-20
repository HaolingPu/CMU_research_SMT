---
title: Why consensus has much higher BLEU than Hibiki / word-align at tied XCOMET (2026-09 analysis)
type: experiment
tags: [eval, bleu, xcomet, analysis, consensus, hibiki, word-align, register]
sources:
  - scripts/analysis/case_profiler/  (corpus_scores.py, per_sentence_xcomet.py, per_sentence_xcomet_qe.py, diagnose_gap.py, word_shift.py, ref_style.py, adequacy_probe.py, index.html)
  - /home/haolingp/slurm_runs/wordalign_turnend_20260914/ (run_manifest.txt, corpus_scores.tsv, xcomet_per_sentence/, xcomet_qe_per_sentence/)
  - /data/user_data/haolingp/code/OmniSTEval (data.py, io.py NFKC patch, uncommitted; lab PR #70)
  - https://github.com/pe-trik/OmniSTEval/blob/main/omnisteval/scoring.py#L41-L58
created: 2026-09-23
updated: 2026-12-20
---

# Why consensus has much higher BLEU than Hibiki / word-align at tied XCOMET

> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

The question Haoling kept asking through 2026-09-16…23: consensus v5 beats Hibiki by 3–7 corpus BLEU and word-align
by 6–11, yet XCOMET-XL is within ±0.01. "The wording differs" was not accepted as an answer, so the gap was
decomposed quantitatively. This page is the record of everything tried and what each step ruled in or out.
The direction is the **opposite** of [[2026-07-consensus-register-forensics]] (July: consensus ~7 BLEU *behind*);
the sign flipped when the probe moved to Qwen3.6-35B ([[consensus-method-evolution]]).

## Scoring facts established first

- **All our BLEU is corpus BLEU.** OmniSTEval's `SacreBLEUScorer` uses `BLEU(tokenize).corpus_score(...)`
  (`omnisteval/scoring.py:41-58`); chrF likewise; SimulEval's BLEU is corpus-level too. Proof: stored BLEU equals a
  corpus recomputation and differs from the mean sentence BLEU (v5, Simul-tst 1920: 52.27 stored = 52.27 corpus ≠
  48.16 mean-sentence). Sentence BLEU is noisy (smoothing, per-sentence brevity penalty) and was **removed** from the
  case profiler.
- **Sheet columns:** LongYAAL is latency (ms); LongYAAL-BLEU is OmniSTEval corpus BLEU after resegmentation;
  StreamLAAL-BLEU is SimulEval corpus BLEU over the raw stream per talk.
- **NFKC asymmetry bug (fixed 2026-09-14):** OmniSTEval normalized hypotheses but not references, costing 4–8 BLEU by a
  *different* amount per system. Fix = `unicode_normalize` in `load_reference` / `load_text_segmentation`
  (`data.py`, `io.py` of the editable checkout; patch in lab PR #70 `feat/s2t-text-eval`, which is CONFLICTING with
  main). See [[checkpoint-evaluation]].
- **Uniform re-scoring:** `corpus_scores.py` re-scores every zh export against the canonical reference file with NFKC
  on both sides (46 exports, 291 rows → later 47 / 299). It agrees with the `_nfkc` re-scores to a median of 0.008
  BLEU; 26 old exports had carried pre-fix BLEU 1.7–6.0 too low.
- **XCOMET-XL in our eval is reference-based** (src, mt, ref). Reference-free (QE) mode = src + mt only.
- **Segments:** ACL 60/60 = 468 human reference sentences over 5 talks; Simul-tst-COMMON = 2,853 over 27 talks. The
  model stream is resegmented onto them by SoftSegmenter (`omnisteval/resegment.py`, arXiv 2509.17349), so every
  system is scored on the identical 468 / 2,853 slots.

## Ruled out (Simul-tst 1920 unless noted)

| Hypothesis | Test | Result |
|---|---|---|
| Length | length ratio | consensus 1.05 vs hibiki 1.01 — not the gap |
| Punctuation | NFKC both sides | gap survives the fix |
| Re-segmentation | SimulEval raw-stream BLEU | same ordering |
| Global word order | order-agreement stat | 94.1 vs 93.4 (hibiki) vs 93.1 (word-align) |
| Tail of bad sentences | XCOMET < 0.5 rate | consensus 1.8 % vs hibiki 2.5 % |
| Structurally broken sentences | remove them | gap +0.0047 → +0.0041 XCOMET, BLEU gap unchanged |
| MetricX QE ≤ 3.0 training filter | EAST / Simul-MuST-C use the same filter | they score lower; Hibiki's table has no QE column |
| Reference style favouring consensus | re-score vs offline MuST-C references (whole talk) | lead shrinks 4.9 → 1.1 (hibiki), 8.8 → 2.3 (word-align): partly style, not all |

## Where the BLEU actually comes from: grammar characters

Function-word decomposition (Simul-tst 1920, v5 vs hibiki): **90 % of consensus's extra 4-gram matches contain one of
the 40 most frequent (grammar) characters** (3,098 vs 359). Those characters are 38.4 % of reference characters but
occur in 82.8 % of reference 4-grams, so a small preference for the reference's 的/是/在/所以/和 compounds through
n-gram chaining into a large BLEU gap while carrying almost no meaning. Content-only gap: 2.3 at unigrams, 3.2 at
4-grams. The share is 76–90 % in **all 16 settings** (2 test sets × 4 chunk sizes × 2 baselines).

Per-sentence XCOMET buckets (v5 vs hibiki, Simul-tst 1920): BLEU gap > +30 → XCOMET +0.037; +10…+30 → +0.019;
within ±10 (1,423 sentences) → +0.002; −10…−30 → −0.027; < −30 → −0.045. BLEU wins/losses 1,568 / 854 but XCOMET
wins/ties/losses 872 / 1,152 / 829 (margin 0.02) — a coin flip on meaning.

Reference-free XCOMET at 1920: Simul-tst v5 .8277, hibiki .8299, word-align .8309, SMC .7957, EAST .7830; ACL v5
.7483, hibiki .7577, word-align .7559. Consensus's small reference-based lead (+0.0047) becomes −0.0022 without the
reference: **adequacy is equal**; the reference-based edge is reference matching.

Cross-setting table (corpus BLEU gap / XCOMET gap / grammar share / XCOMET W-T-L), v5 vs hibiki:
Simul-tst 960 +4.0 / +.006 / 85 % / 961-1038-854; 1920 +5.7 / +.005 / 90 % / 871-1153-829; 2880 +6.1 / −.001 / 88 %;
3840 +6.7 / −.000 / 89 %; ACL 960 +3.3 / +.004 / 90 %; 1920 +2.8 / −.009 / 76 %; 2880 +2.9 / −.005 / 77 %;
3840 +2.6 / −.011 / 83 %. Word-align: same pattern with a 6–11 BLEU gap.

Error spans (XCOMET): the top three systems draw ~1.75 spans/sentence covering 32–34 % of characters; Simul-MuST-C
51.5 %, EAST 56.9 %.

## Why consensus picks the reference's grammar words (chain of evidence)

1. Training-data style is inherited: on the 4,624 utterances consensus and hibiki both trained on, the grammar-character
   profile of consensus's targets differs from hibiki's the same way the trained outputs differ (corr 0.64), and that
   difference points toward the test reference (corr 0.78 on Simul-tst; weaker 0.27 / 0.42 on ACL).
2. The **translator model** is different: consensus text comes from `Qwen3.6-35B-A3B-FP8` (probe), Hibiki / word-align /
   EAST / Simul-MuST-C text from `Qwen3-30B-A3B-Instruct-2507-FP8` (and the frozen offline reference too — see
   [[2026-09-training-data-xcomet-scoring]]). The July forensics showed that with the **same** Qwen3-30B translator,
   consensus was ~7 BLEU *behind* (formal register); the switch to Qwen3.6 + the ambiguity future set gained +7.7 / +11.7.
3. But the translator is **not** the explanation: [[2026-09-hibiki-qwen36-translator-control]] rebuilt Hibiki with
   Qwen3.6 and gained only ~1 BLEU; consensus still leads by +3.7…+5.5 (Simul-tst). The EAST teacher-swap gain
   ([[2026-09-east-qwen36-teacher-results]], +1.5…+3.1 BLEU on Simul-tst at 1920-3840 ms, −0.8…+1.0 on ACL; corrected 2026-12-20 from "+1.5…+4.3") did not transfer to Hibiki.
4. The corpus **region** matters for word-align: its published 12.5k came from the whole corpus, consensus's from the
   head; matching the utterances lifts word-align +2.7…+4.0 BLEU on ACL ([[2026-09-wordalign-matched-utterances]]).

## Conclusion as of 2026-09-23 (the paper framing at that date)

> **Superseded in part (note 2026-12-20):** the reference-free GigaSpeech line was paused on 2026-10-16; in-domain the consensus data advantage does survive training ([[data-quality-and-domain-transfer]]), and the paper headline is now the single-sentence hard sets scored by Gemma ([[2026-12-single-sentence-pivot]]).

Consensus matches the reference-based methods on meaning (XCOMET tie, reference-free XCOMET equal or slightly behind),
is genuinely ahead at 960 ms, and its large BLEU lead is style agreement with the reference — mostly grammar-word
choice — not better translation. The honest claim is "same meaning quality without ever seeing the future", not
"higher translation quality". Independent confirmation was sought with [[llm-as-a-judge]]: the judge also tied (ACL 1920, matched trio 79.8 / 80.1 / 81.2; TASER consensus 81.01, word-align matched 81.21, Hibiki matched 81.78; see [[2026-09-talk-error-analysis]]).

## Artefacts

- Case profiler (per-sentence XCOMET, error spans, chrF, LAAL for all systems at all 4 chunk sizes; sentence BLEU removed):
  https://claude.ai/artifact/GtxqBBxxQX2iPiPkiFZcWg (v4), source `scripts/analysis/case_profiler/`.
- Uniform corpus scores: `corpus_scores.tsv` in the wordalign_turnend and hibiki_qwen36_control run dirs.

## Sources
- [[checkpoint-evaluation]], [[comet-vs-bleu-ranking]], [[scoreboard]], [[acl-6060]], [[simul-tst-common]]
- [[2026-07-consensus-register-forensics]], [[2026-07-simul-tst-common-rescore]]
- [[2026-09-wordalign-turnend-retrain]], [[2026-09-hibiki-qwen36-translator-control]],
  [[2026-09-wordalign-matched-utterances]], [[2026-09-training-data-xcomet-scoring]], [[llm-as-a-judge]]
