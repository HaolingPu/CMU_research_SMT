---
title: Training-data quality survives training in-domain but does not transfer to talks
type: concept
tags: [key-finding, data-quality, domain-transfer, consensus, hibiki, word-align, xcomet, metricx, evaluation]
sources:
  - /home/haolingp/slurm_runs/gigaspeech_indomain_20260926/report.txt
  - /home/haolingp/slurm_runs/data_quality_20260922/report.txt
  - /home/haolingp/slurm_runs/significance_20260924/ (significance*.tsv, audit_args.py, label_audit/)
created: 2026-09-26
updated: 2026-12-20
---

# Training-data quality survives training in-domain, but does not transfer to talks

> **Later (note 2026-12-20):** the diverse-source lever below was built and tested (even mix, 20k rows, 2026-10-03/05) and did not widen the talk-set gap ([[2026-10-even-mix-method-comparison]], [[2026-10-investigation-why-no-meaning-gain]]); the GigaSpeech reference-free line was paused on 2026-10-16 (hard-ambiguity data only, no QE layer).

> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables. Per-sentence p-values on talk sets are too optimistic ([[2026-12-seed-and-decode-noise]]); read talk effects against the noise unit.

**Key finding (2026-09-26, marked important by Haoling).** Consensus's training data is better on meaning than
Hibiki's and word-align's. After training, that advantage is **preserved on in-domain speech** (held-out GigaSpeech
audiobook utterances) and **lost only when moving to talk-style speech** (ACL 60/60 conference talks, Simul-tst TED
talks), where all three models tie on meaning. The tie on the test sets is a **domain-transfer** effect, not training
erasing the data difference.

## The puzzle and the two explanations

1. Training data, identical 12,400 utterances, reference-free XCOMET: consensus 0.633 > Hibiki matched 0.606 >
   word-align matched 0.583; MetricX QE agrees ([[2026-09-training-data-xcomet-scoring]]).
2. Trained models on ACL / Simul-tst: tied on meaning by XCOMET, MetricX and the LLM judge
   ([[2026-09-trained-model-significance]], [[llm-as-a-judge]]); consensus leads only on BLEU.

- **(A) Training erases it** — a 1-epoch LoRA on 12.5k rows of the same base model mostly learns timing and wording,
  so better target text does not become better translations.
- **(B) Training preserves it, but it does not transfer** — the models learn better translations for the speech they
  trained on (audiobook narration), and the gain does not carry to a different kind of speech.

A training audit first ruled out a pipeline bug (identical recipes except the data; each model trains on exactly its
own targets; [[2026-09-trained-model-significance]] "Training audit").

## The deciding test: in-domain held-out evaluation

[[2026-09-gigaspeech-indomain-check]]: the three trained models on 300 GigaSpeech audiobook utterances from 196
recordings no model trained on (duration-matched to training), same streaming inference as the test-set evals, scored
reference-free exactly like the training data, with a difficulty anchor (the offline translation scored on both
populations) because the training utterances were QE-selected.

| | consensus v5 | Hibiki matched | word-align matched |
|---|---|---|---|
| Training data XCOMET QE | 0.633 | 0.606 | 0.583 |
| **In-domain trained model XCOMET QE** | **0.520** | 0.495 | 0.484 |
| In-domain trained model MetricX QE (↓) | **4.251** | 4.388 | 4.429 |
| ACL / Simul-tst XCOMET (avg over chunks) | .802 / .867 | .807 / .865 | .807 / .864 |

- In-domain, consensus beats both at **every** chunk size on XCOMET (Holm p ≤ 0.002) and on MetricX averaged; the
  model ranking equals the data ranking.
- Relative to the offline translation on each population, consensus keeps +0.036 of its +0.050 data lead over
  word-align and +0.025 of its +0.027 lead over Hibiki.
- **→ (B).** Training preserved the advantage; it is lost only on talk-style speech.

## Follow-up: RealSI (spontaneous real-world speech, 2026-09-26)

[[2026-09-realsi-eval]]: on RealSI en2zh (10 real-world clips, 10 domains, disfluent / accented) consensus has no
advantage — XCOMET .725 vs .733 (word-align matched) / .725 (Hibiki matched), MetricX ref worse than word-align
(Holm 0.0009), and no BLEU lead either. Consistent with (B): the in-domain advantage does not transfer to other speech
styles; spontaneous speech removes even the BLEU edge seen on prepared talks.

## Follow-up: what the talk tie is made of (2026-09-27)

[[2026-09-talk-error-analysis]] (after the TASER judge also tied, ACL 1920: Hibiki matched 81.78 / word-align matched
81.21 / consensus 81.01): on talks the three models make the same kinds of mistakes. The differences come from
**latency** (consensus's training targets lag 3.88 s vs 3.33 / 3.65 s, its model runs 235–730 ms slower than word-align on ACL (mean ~420 ms) and 0–450 ms slower than Hibiki matched, and at
equal latency it trails on ACL by 0.01–0.017 XCOMET), **noise** (per-sentence differences barely repeat across chunk
sizes; ~2/3 of XCOMET major spans on ACL are not real errors) and **shared base-model limits** (English names / terms /
acronyms are ~1/3 of ACL's lost points for all three). So the domain reading (B) stands, with a latency term on top.

## Caveats

- **Latency:** consensus runs ~400 ms slower at each chunk size. Latency-matched, it ties Hibiki at 2.0 s and leads
  both by +0.015…+0.025 XCOMET from 2.5 s. A latency-matched significance test is not done.
- MetricX QE is the model that selected consensus's data; XCOMET is independent and agrees.
- Held-out recordings are disjoint from training, but narrators or books may repeat (GigaSpeech has no speaker ids).

## What it means for the paper

- Claim: consensus synthesis produces better training data, and models trained on it translate better **in-domain**.
- Out of domain (talks) the meaning gain does not transfer; the remaining out-of-domain advantage is BLEU (wording
  closer to references), see [[2026-09-bleu-xcomet-gap-analysis]].
- Next levers suggested by (B) on 2026-09-26 (tested later, see the note under the title): more diverse training speech (talk-like data in the synthesis pool), or evaluating on an
  in-domain test set as a primary metric alongside ACL / Simul-tst.

## Sources
- [[2026-09-gigaspeech-indomain-check]], [[2026-09-training-data-xcomet-scoring]], [[2026-09-trained-model-significance]],
  [[2026-09-hibiki-qwen36-matched]], [[2026-09-wordalign-matched-utterances]], [[llm-as-a-judge]]
