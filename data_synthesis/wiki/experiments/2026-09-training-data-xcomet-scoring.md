---
title: Scoring the training data itself — reference-free XCOMET and corpus BLEU per manifest
type: experiment
tags: [training-data, xcomet, qe, bleu, consensus, hibiki, word-align, data-quality]
sources:
  - /home/haolingp/slurm_runs/data_quality_20260922/ (prepare_data.py, score_xcomet_qe.py, corpus_scores_data.py, report.txt, run_manifest.txt, xcomet_qe/)
  - ../codes/gigaspeech/future_sampling/build_llm_full_translation_cache.py (the frozen offline reference)
created: 2026-09-23
updated: 2026-12-20
---

# Scoring the training data itself

Haoling's idea (2026-09-22): before blaming the trained models, measure the **data** each arm trained on — XCOMET per
utterance and corpus BLEU — and see whether the "consensus high BLEU, tied XCOMET" pattern
([[2026-09-bleu-xcomet-gap-analysis]]) already exists before training. Only the manifests that actually went into
training are scored (the unfiltered pre-QE consensus timing was dropped on request).

Unit = one utterance: English source (`src_text` of the frozen manifest) vs the concatenated assistant turns of that
utterance's training row. XCOMET-XL is run **reference-free** on purpose: the only GigaSpeech "reference" is the frozen
whole-document translation by `Qwen3-30B-A3B-Instruct-2507-FP8` (`build_llm_full_translation_cache.py`, 24 logged tasks,
Feb–Jun 2026; column `llm_reference_text`, 565,640 rows), the same model family that wrote the Hibiki targets.

## Results (2026-09-22, job 10532663, 25 min on one GPU)

Own manifest, unpaired (BLEU / chrF vs the frozen translation; XCOMET reference-free):

| Data | BLEU | chrF | XCOMET | n |
|---|---|---|---|---|
| Consensus | 48.1 | 42.3 | 0.632 | 12,500 |
| Hibiki | 59.0 | 53.9 | 0.515 | 12,872 |
| Word-align (published) | 78.4 | 74.4 | 0.736 | 12,499 |

Paired (the numbers to trust — the unpaired sets are different corpus slices, see
[[2026-09-wordalign-matched-utterances]]):

| Pair | XCOMET | BLEU vs frozen | n | per-utterance (margin .02) |
|---|---|---|---|---|
| Consensus vs Hibiki | **0.626 vs 0.579** | 47.9 vs 60.1 | 4,624 | consensus 2,650 / tie 772 / hibiki 1,202 |
| Consensus vs word-align | 0.664 vs 0.664 | 50.5 vs 76.8 | 245 | 92 / 68 / 85 |
| Hibiki vs word-align | 0.600 vs 0.631 | 61.6 vs 75.1 | 182 | 50 / 40 / 92 |

## How to read it

- **BLEU-vs-frozen-reference is not a quality signal.** Word-align's targets are (nearly) that translation re-timed
  (9.1 % byte-identical, similarity 0.878), Hibiki's are the same model translating sub-sentence by sub-sentence
  (0.7 % identical, 0.782), consensus's come from a different model (0.717). Hibiki drifts because fragment-wise
  translation splits sentences (4.07 vs 3.53 sentences/utt) and inserts ~50 % more connectives (而且/于是/然后/因此/所以:
  3.44 vs 2.29 per 1,000 chars); consensus's sentence count (3.45) and connective rate (2.59) are *closer* to the
  reference than Hibiki's.
- **On meaning the consensus data beats Hibiki's** (+0.047 paired, 2.2× more wins than losses). The test-time pattern
  is **absent** at the data level: in the data consensus has *lower* BLEU against this reference and *higher* XCOMET.
- Word-align's unpaired 0.736 is mostly an easier corpus slice; paired with consensus it ties (weak, n = 245).
- Absolute XCOMET (0.5–0.7) is below the test-time 0.85 because the item is a whole multi-sentence utterance.
- Synthesis-time scores still do not predict trained quality on the talk test sets (word-align: best-looking data, weakest model) — consistent
  with [[comet-vs-bleu-ranking]]. **Outcome (added 2026-12-20):** in-domain they do: the trained models keep the data ranking (XCOMET QE 0.520 / 0.495 / 0.484), see [[2026-09-gigaspeech-indomain-check]].

**Open confound:** consensus and word-align data are [[metricx]] QE ≤ 3.0 filtered (word-align's converter reads the
`metricx-qe3.0` TSV); Hibiki's converter reads the unfiltered `train_xl_case_robust_asr-filtered.tsv`. Part of the
+0.047 may be the filter. The unfiltered consensus arm (34,999 utterances, `aligned_all.jsonl`) would settle it in ~25 min.

## Extension: the matched arms (job 10543704, 2026-09-23)

| Pair (paired, reference-free XCOMET) | means | n | per-utterance (margin .02) |
|---|---|---|---|
| Consensus vs word-align matched | **0.632 vs 0.583** | 12,500 | 7,125 / 2,225 / 3,150 |
| Consensus vs Hibiki-Qwen3.6 | **0.626 vs 0.602** | 4,494 | 2,098 / 1,095 / 1,301 |
| Hibiki vs Hibiki-Qwen3.6 | 0.515 vs 0.535 | 12,500 | 4,092 / 2,412 / 5,996 |
| Hibiki-Qwen3.6 vs word-align matched | 0.602 vs 0.579 | 4,494 | 2,191 / 877 / 1,426 |

Word-align matched reproduces Hibiki's numbers exactly on shared utterances (60.09 BLEU / 0.5785) because both use
the same sub-sentence Qwen3-30B text and differ only in release timing. Data-level ordering on meaning is
consensus > Hibiki-Qwen3.6 > word-align matched = Hibiki — the same order as trained corpus BLEU, but a ~0.05 data
gap becomes ~0 trained XCOMET. None of the three matched arms is QE-filtered except consensus, so the filter confound
still applies to the consensus comparisons.

## Does data quality carry over to the trained models? (2026-09-24)

Haoling asked to score each method's full 12.5k independently (not only the shared utterances) and compare with the
trained models. Full-set, reference-free training-data XCOMET vs the trained w0.2 model's XCOMET (average of the four
chunk sizes):

| Method | Training data (reference-free) | Trained ACL | Trained Simul-tst |
|---|---|---|---|
| Original word-align | **0.736** | 0.799 | 0.862 |
| Consensus v5 | 0.632 | 0.802 | **0.867** |
| Word-align matched | 0.583 | **0.807** | 0.864 |
| Hibiki-Qwen3.6 | 0.535 | 0.805 | 0.863 |
| Hibiki (Qwen3-30B) | 0.515 | **0.807** | 0.864 |

- A 0.22 spread in data XCOMET becomes < 0.01 in trained XCOMET on ACL / Simul-tst (in-domain it does not, see the note above), with no consistent order. Original word-align's 0.736
  is mostly utterance choice (QE ≤ 3.0, whole-corpus mix): on its 245 utterances shared with consensus both score 0.664,
  and the same method on consensus's utterances without the filter scores 0.583.
- Absolute values are not comparable (reference-free on GigaSpeech utterances vs reference-based on resegmented talk
  sentences); only rankings are.
- ~~Reading: all five start from the same Qwen3-Omni base with a 1-epoch LoRA on 12.5k rows, so translation meaning comes
  mostly from the base model; the data mainly shapes timing and wording (trained BLEU differs by 4–7).~~
  **Superseded 2026-09-26:** the in-domain check shows the data advantage survives training; the flat test-set XCOMET
  is domain transfer ([[data-quality-and-domain-transfer]]).
- The paired significance test on the trained models is in [[2026-09-trained-model-significance]].

## Three methods on identical utterances (2026-09-24, job 10554457)

Hibiki-Qwen3.6 rebuilt on the consensus utterances ([[2026-09-hibiki-qwen36-matched]], 12,400 rows) makes a clean
three-way comparison: same utterances, same audio, three ways of writing the Chinese.

| Method (12,400 shared) | XCOMET ref-free | median | BLEU vs frozen ref | best per utterance (margin 0.02) |
|---|---|---|---|---|
| consensus v5 | **0.633** | 0.612 | 48.1 | **4,411** |
| Hibiki matched (Qwen3.6) | 0.606 | 0.594 | 44.5 | 2,346 |
| word-align matched (Qwen3-30B text) | 0.583 | 0.577 | 59.7 | 2,002 |
| tie | | | | 3,641 |

- Pairwise: consensus vs Hibiki matched 5,879 better / 3,523 worse / 2,998 tie; Hibiki matched vs word-align matched
  5,977 / 3,963 / 2,460. Hibiki matched equals Hibiki-Qwen3.6 exactly on the 4,494 reused records (sanity check).
- **Utterance choice mattered:** Hibiki-Qwen3.6 scores 0.535 on its own rows 0–12,999 but 0.606 on the consensus
  utterances, so part of consensus's earlier data lead was that its QE filter picked easier utterances. On identical
  inputs consensus still leads by 0.027 (and the Qwen3.6 translator puts Hibiki 0.023 above word-align's Qwen3-30B text).
- Whether this 0.027 survives training is the open question: every earlier data gap shrank below 0.01 in the trained
  models ([[2026-09-trained-model-significance]]). **Answered 2026-09-26:** in-domain it survives (+0.025 of +0.027 kept
  relative to the offline translation), [[2026-09-gigaspeech-indomain-check]].

## Training data vs trained model, both metrics, matched trio (2026-09-25)

MetricX-24 QE (hybrid XL v2p6, source + target, no reference — the training data has none) on the same 12,400
utterances (job 10565933, `metricx_training/`), next to the trained models' test-set scores
([[2026-09-trained-model-significance]], MetricX in reference mode):

| | consensus v5 | Hibiki matched | word-align matched |
|---|---|---|---|
| Training data XCOMET (ref-free, ↑) | **0.633** | 0.606 | 0.583 |
| Training data MetricX QE (↓) | **2.891** | 3.174 | 3.404 |
| Trained, ACL XCOMET (↑) | 0.8015 | **0.8072** | 0.8069 |
| Trained, ACL MetricX ref (↓) | 2.541 | 2.455 | **2.423** |
| Trained, Simul-tst XCOMET (↑) | **0.8667** | 0.8645 | 0.8635 |
| Trained, Simul-tst MetricX ref (↓) | 1.934 | 1.944 | **1.912** |

- Both metrics rank the **training data** the same way: consensus > Hibiki matched > word-align matched, by clear
  margins. MetricX QE is biased toward consensus (its pipeline filtered on sentence-level max QE ≤ 3.0), XCOMET is not,
  and they agree.
- The ranking does **not** carry into the trained models: on ACL it reverses (consensus last on both metrics, the
  MetricX gap vs word-align significant), on Simul-tst everything is within 0.03 MetricX / 0.003 XCOMET.
- ~~Reading: better training text does not buy measurably better meaning after a 1-epoch LoRA on 12.5k rows from the
  same base model; the consistent trained difference is BLEU (wording).~~ **Superseded 2026-09-26:** on in-domain
  held-out audiobook speech the trained models keep this ranking (XCOMET 0.520 / 0.495 / 0.484); the ranking is lost
  only on talk-style test sets → (B) in [[data-quality-and-domain-transfer]].

## Sources
- [[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-hibiki-qwen36-translator-control]],
  [[2026-09-wordalign-matched-utterances]], [[2026-07-consensus-register-forensics]], [[metricx]], [[gigaspeech]]
