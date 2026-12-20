---
title: Where the matched models lose points on talks — XCOMET error spans, latency and blind error labels
type: experiment
tags: [xcomet, error-spans, latency, consensus, hibiki, word-align, acl-6060, simul-tst, taser, noise, domain-transfer]
sources:
  - /home/haolingp/slurm_runs/xcomet_error_analysis_20260927/ (run_manifest.txt, xcomet_spans.py/.sbatch, gather.py, training_latency.py, spans/, outputs/, eval_scores.tsv, results/, labels/)
  - /home/haolingp/slurm_runs/significance_20260924/segment_scores/ (per-sentence XCOMET used for the noise check)
  - /home/haolingp/slurm_runs/gigaspeech_indomain_20260926/qe_inputs/ (in-domain outputs for the similarity check)
created: 2026-09-27
updated: 2026-12-20
---

# Where the matched models lose points on talks

> **Note (added 2026-12-20):** per-sentence p-values and per-sentence correlations on talk sets (ACL, Simul-tst, RealSI) are too optimistic: two draws of the same model already differ at p .003 on ACL ([[2026-12-seed-and-decode-noise]]). Read these effects against that noise unit.
> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

**Question (Haoling, 2026-09-27).** The TASER judge (gpt-6-sol high, ACL 60/60 1920 ms) ties the three matched models —
Hibiki matched 81.78, word-align matched 81.21, consensus v5 81.01, no pair significant — like XCOMET, MetricX and the
Gemini judge before it ([[2026-09-trained-model-significance]], [[llm-as-a-judge]]). Consensus's training data is better
and the advantage survives training in-domain ([[data-quality-and-domain-transfer]]). Where exactly are points lost on
talks, is there a pattern, and what could be changed?

**Short answer.** On talks the three models make the same kinds of mistakes. The measurable differences come from
(1) **latency**: consensus's training data waits longer, so its model is slower, and at equal latency it trails on ACL;
(2) **noise**: per-sentence differences between the models are mostly random, and about two thirds of XCOMET's
"major" error spans on ACL are not real errors; (3) **base-model limits shared by all**: English names / terms /
acronyms and technical vocabulary. Consensus's text quality edge is too small next to these to show.

## Setup

- Models (all w0.2, trained on the same 12,400 audiobook utterances): consensus v5, word-align matched, Hibiki matched
  (exports in `systems.tsv`).
- XCOMET-XL error spans (`xcomet_spans.py`, job `10583202`): exactly the eval's inputs (src = test-set English line,
  mt / ref = OmniSTEval resegmented prediction / reference); every file's mean equals the official COMET. ACL 60/60 dev
  468 sentences, Simul-tst-COMMON 2,853, chunk sizes 960 / 1920 / 2880 / 3840 ms.
- Latency: each eval's LongYAAL (CU), interpolated between chunk sizes for equal-latency comparisons.
- Training-data timing (`training_latency.py`, job `10583222`): the three training manifests on their 12,400 shared
  utterances; chunk durations from the wav headers.
- Blind error-type labels: 360 major spans (≥ 2 characters) from ACL "other major" sentences, 120 per model, shuffled,
  model hidden, labeled by 3 Claude agents against the English source (`labels/`).

## 1. Latency: consensus is slower, and slower from its data

| | lag behind the speech (s) | text held to the last chunk | empty (wait) turns |
|---|---|---|---|
| consensus training targets | **3.88** | 23.4 % | 9.1 % |
| Hibiki matched | 3.65 | 22.2 % | 7.0 % |
| word-align matched | 3.33 | 20.0 % | 3.4 % |

Paired per utterance: consensus lags +0.54 s vs word-align (60 % of utterances) and +0.22 s vs Hibiki (54 %). The
trained models keep the order: ACL LongYAAL (CU) at 960 / 1920 / 2880 / 3840 ms —
consensus 1902 / 2258 / 3242 / 3280, Hibiki 1848 / 2275 / 2793 / 3277, word-align 1455 / 2023 / 2514 / 2999.

XCOMET at **equal latency** (interpolated; "—" = outside the model's range):

| LongYAAL | consensus | word-align | Hibiki |
|---|---|---|---|
| ACL 2.0 s | .7929 | **.8097** | .7932 |
| ACL 2.5 s | .8019 | **.8158** | .8112 |
| ACL 3.0 s | .8054 | — | **.8166** |
| Simul-tst 2.0 s | **.8699** | .8661 | .8638 |
| Simul-tst 2.5 s | .8678 | **.8702** | .8699 |

At equal latency consensus is **behind on ACL by 0.01–0.017** and ahead on Simul-tst only at ~2 s. Same-chunk tables
mix this latency difference into "quality" (see also the in-domain latency caveat in [[2026-09-gigaspeech-indomain-check]]).

## 2. Per-sentence differences are mostly noise; difficulty is shared

- Per-sentence XCOMET delta consensus − baseline correlates only **0.04–0.17** between chunk sizes (a sentence where
  consensus loses at 1920 ms is barely more likely to lose at 2880 ms). Word-align − Hibiki: 0.05–0.11, the same.
- The three models' per-sentence scores correlate **0.75–0.83** (ACL) / 0.75–0.77 (Simul-tst): the same sentences are
  hard for everyone.
- Consequence: reading single sentences does not reveal a model-specific pattern; only error types summed over many
  sentences do. Only 23 ACL sentences are worse for consensus at ≥ 3 of 4 chunk sizes (9 better).
- Between-model output similarity (chrF, ACL 1920): consensus~word-align 54.7, consensus~Hibiki 56.8,
  word-align~Hibiki 58.8 — the two baselines are closer to each other than to consensus.

## 3. Where the points go (lost points = Σ(1 − XCOMET), averaged over chunk sizes)

Each sentence in one class, checked in order: empty, shifted (resegmentation artifact), short (< 0.6× reference),
long (> 1.6×), latin (an error span with Latin letters = English name / term / acronym), number, other major, minor only,
clean (`analyze_spans.py`).

| ACL class | consensus share / lost | word-align | Hibiki | cons − wa | cons − hib |
|---|---|---|---|---|---|
| latin | 22.0 % / .0618 | 22.0 % / .0628 | 22.8 % / .0635 | −.0010 | −.0017 |
| other major | 49.7 % / .1187 | 46.0 % / .1069 | 45.2 % / .1055 | **+.0117** | **+.0132** |
| minor only | 16.9 % / .0062 | 18.3 % / .0076 | 19.1 % / .0079 | −.0014 | −.0017 |
| shifted / short / long / number / empty | small, ≤ .004 each | | | ≤ ±.0017 | |
| **total** | .1985 | .1931 | .1928 | **+.0054** | **+.0056** |

- **About a third of ACL's lost points are English names / terms / acronyms**, equal for all three (base-model
  listening and rendering; the 2026-09-21 audit found the misheard acronyms). Sentences whose output keeps every
  English word of the reference score ~0.78 vs ~0.67 when some are dropped (all models alike); consensus keeps
  55.3 %, word-align 54.7 %, Hibiki 58.2 % of reference English words.
- **Consensus's whole ACL gap is in "other major"**, mostly 5–10-character phrase spans (0.53 vs 0.45 / 0.48 per
  sentence; longer spans equal). It has ~7 % more major spans per sentence (1.66 vs 1.54 / 1.57).
- **Simul-tst** (TED): consensus loses 0.0022–0.0032 *fewer* points, spread over classes; the latin class is only
  ~4 % of sentences there (vs 22 % on ACL), and spans per sentence are ~1.1 vs ~1.6 on ACL.

## 4. Blind labels: most XCOMET "major" spans on ACL are not errors

| label (120 spans per model) | consensus | word-align | Hibiki |
|---|---|---|---|
| valid alternative, differs from the reference | 66 | 64 | 68 |
| other (mostly: identical to the reference, flagged anyway) | 9 | 11 | 17 |
| **real errors** | **36** | **35** | **28** |
| of which meaning / term / unnatural / omission / structure / addition / name | 12/9/6/6/5/4/3 | 12/11/8/3/6/1/4 | 9/8/7/6/3/1/1 |

Consensus's real errors are NLP / linguistics terminology (code-switching → 代码切换 instead of 语码转换, borrowings →
借用 / 借款 instead of 借词, affix → 前缀, morphemes → 形态学单元), mishearings ("utterance" → 交替 / 替代), a few meaning
slips (longer → 较短) and transliterated names (KinyaBERT → 基尼亚伯特) — the same kinds as the baselines. With 120 per
model the real-error rates (30 / 29 / 23 %) are within noise.

## How to read it

1. The talk-domain tie is not one hidden consensus weakness. It is latency (consensus waits longer, from its data),
   metric noise, and limits every model shares (English terms, technical vocabulary, mishearing).
2. Same-chunk comparisons favour the slower model; at equal latency consensus trails on ACL. Paper tables need
   quality–latency curves.
3. The in-domain advantage ([[data-quality-and-domain-transfer]]) remains; on talks the text-quality edge is smaller
   than the latency effect and the noise.

## Proposed ablations / fixes (2026-09-27; history, outcomes added 2026-12-20)

1. **Consensus text, word-align timing** — re-time consensus's targets with word-align matched's aligner
   (`build_matched_wordalign.py` / `build_word_alignment.py`, the target text swapped) and train the same way. Isolates
   text quality at equal timing. Cost: ~20 min data, 3 h training, standard eval.
2. **Matched-latency reporting** for every comparison (curves / interpolation).
3. **Keep English names, terms and acronyms** (synthesis prompt instruction; all methods) — the largest ACL error class.
4. **Diverse-source consensus data** — was running. **Outcome (2026-12-20):** the even mix (1/3 audiobook / podcast / YouTube) was trained and evaluated 2026-10-03; 20k rows did not widen the talk-set gap ([[2026-10-even-mix-method-comparison]], [[2026-10-investigation-why-no-meaning-gain]]).
5. **Decode-noise check** — decode ACL twice with one model (temperature 0.6 sampling) to size run-to-run variance. **Outcome (2026-12-20):** done 2026-12-09/10 with three vLLM seeds; noise units (SD of a difference of two decodes) Gemma ACL 1.70 / Simul-tst 0.18 / RealSI 1.17, and no sentence-level tests on talks ([[2026-12-seed-and-decode-noise]]).

No outcome is recorded on this page for items 1-3.

## Sources
- Run dir above; [[2026-09-trained-model-significance]], [[2026-09-gigaspeech-indomain-check]], [[llm-as-a-judge]],
  [[2026-09-bleu-xcomet-gap-analysis]], [[data-quality-and-domain-transfer]]
