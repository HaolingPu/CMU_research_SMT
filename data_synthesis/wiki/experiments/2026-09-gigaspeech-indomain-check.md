---
title: In-domain check — the three matched models on 300 held-out GigaSpeech utterances
type: experiment
tags: [in-domain, gigaspeech, consensus, hibiki, word-align, xcomet, metricx, qe, domain-transfer, latency]
sources:
  - /home/haolingp/slurm_runs/gigaspeech_indomain_20260926/ (build_heldout.py, infer_heldout.sh, collect.py, score_xcomet.py, metricx_io.py, anchor.py, anchor_xcomet.py, anchor.sbatch, score.sbatch, report.py, report.txt, indomain_scores.tsv, indomain_significance.tsv, run_manifest.txt)
  - /data/user_data/haolingp/datasets/gigaspeech_heldout300/ (tst.source, tst.en, tst.target.zh, ids.tsv, wavs/)
created: 2026-09-26
updated: 2026-11-04
---

# In-domain check: does the training-data advantage survive training?

> **Key conclusion (Haoling, 2026-09-26): the answer is (B) — training preserved the advantage, and it is lost only
> when moving to talk-style speech.** (A) "training erases the data difference" is ruled out: in-domain the trained
> models keep the training-data ranking. See [[data-quality-and-domain-transfer]].

**Question (Haoling, 2026-09-25):** consensus's training data is clearly better than Hibiki's and word-align's
([[2026-09-training-data-xcomet-scoring]]: reference-free XCOMET 0.633 / 0.606 / 0.583 on identical utterances), but the
trained models tie on meaning on ACL 60/60 and Simul-tst ([[2026-09-trained-model-significance]]). The training audit
found no bug. Is the advantage erased by training, or does it survive in-domain but not transfer to talks?

**Answer: it survives in-domain.** On held-out GigaSpeech audiobook utterances, consensus's model is significantly
better than both baselines on XCOMET at every chunk size and on MetricX averaged over chunk sizes, keeping most of its
data advantage. The tie on ACL / Simul-tst is a domain-transfer effect, not training washing the difference out.

## Setup

- **Held-out set** (`build_heldout.py`, job 10574651): 300 utterances from frozen-manifest rows 35,000–84,999 (all
  audiobook; the three models trained only on consensus ids, all in rows 1–34,986), minus recording AUD0000000340 (the
  one recording that also appears in rows 0–34,999) → **196 recordings, none seen in training**, 118.9 min.
  Duration-stratified to the training distribution (6 bins in 960 ms chunks, allocation 4/9/14/25/85/163, ≤ 1 utterance
  per recording per bin, seed 42; duration KS p ≈ 1). Each utterance cut to its own 16 kHz mono wav exactly like the
  training converters.
- **Models** (w0.2): consensus v5, word-align matched, Hibiki-Qwen3.6 matched — the three trained on (nearly) identical
  utterances ([[2026-09-hibiki-qwen36-matched]]).
- **Inference** (`infer_heldout.sh`): run-local copy of `infer_slurm_simultst.sh`; decoding identical to the talk evals
  (Standard prompt, temperature 0.6, top-p 0.95, top-k 20, max 30 new tokens, min start 2 s); each utterance is its own
  "talk" (SimulEval resets the agent between instances). 4 chunk sizes.
- **Scoring**: outputs NFKC-normalized exactly as the eval (`normalize_instances.py`); reference-free XCOMET-XL
  (`model.predict` src + mt) and MetricX-24 hybrid XL QE, both identical to the training-data scoring; src = `src_text`.
  Latency: per-utterance YAAL (CU) via OmniSTEval with the offline translation as reference length (the LongYAAL formula
  for a one-segment recording). Paired bootstrap / permutation / Holm as in [[2026-09-trained-model-significance]].
- **Difficulty anchor** (adversarial review): training utterances were QE-selected (≈ 45 % of the timed pool passed
  consensus's filter), held-out ones are not, so absolute in-domain scores are lower for everyone. The same offline
  Qwen3-30B translation was scored on both populations; methods are compared relative to it.

## Results (avg over chunk sizes unless stated)

| | consensus v5 | Hibiki matched | word-align matched |
|---|---|---|---|
| In-domain XCOMET QE (↑) | **0.520** | 0.495 | 0.484 |
| In-domain MetricX QE (↓) | **4.251** | 4.388 | 4.429 |
| Training data XCOMET QE | 0.633 | 0.606 | 0.583 |
| Training data MetricX QE | 2.891 | 3.174 | 3.404 |
| XCOMET vs offline translation: data → model | −0.002 → −0.054 | −0.029 → −0.079 | −0.052 → −0.090 |

Anchor: offline translation XCOMET 0.635 on the training utterances vs 0.574 on the held-out ones (MetricX 2.941 vs 3.605).

Per chunk size (XCOMET / MetricX / YAAL ms):

| chunk | consensus v5 | word-align matched | Hibiki matched |
|---|---|---|---|
| 960 | .490 / 4.48 / 1801 | .443 / 4.91 / 1402 | .456 / 4.88 / 1434 |
| 1920 | .525 / 4.23 / 2369 | .490 / 4.27 / 1981 | .503 / 4.29 / 2011 |
| 2880 | .527 / 4.16 / 2897 | .501 / 4.31 / 2319 | .506 / 4.27 / 2467 |
| 3840 | .539 / 4.13 / 3390 | .501 / 4.23 / 2823 | .516 / 4.12 / 3024 |

- XCOMET: consensus beats word-align by +0.026…+0.047 and Hibiki by +0.022…+0.034 at every chunk size (Holm ≤ 0.002);
  average +0.036 / +0.025 (Holm 0.0003). Hibiki beats word-align by +0.011 (Holm 0.006), mirroring their data order.
- MetricX: consensus better on the average (−0.18 vs word-align, Holm 0.004; −0.14 vs Hibiki, Holm 0.018); the only
  significant single chunk is 960 ms (−0.43 / −0.40).
- Relative to the offline translation, consensus keeps +0.036 of its +0.050 XCOMET data lead over word-align and
  +0.025 of its +0.027 lead over Hibiki.
- 0 empty outputs; 3–4 utterances per run have no YAAL (all output emitted at the end of the audio).

## Latency caveat

Consensus runs about 400 ms slower at every chunk size. Interpolating each model's quality–latency curve:

| matched YAAL | consensus | Hibiki matched | word-align matched |
|---|---|---|---|
| 2.0 s (XCOMET / MetricX) | .502 / 4.39 | .502 / 4.30 | .491 / 4.27 |
| 2.5 s | .525 / 4.21 | .506 / 4.26 | .501 / 4.28 |
| 2.8 s | .527 / 4.18 | .512 / 4.18 | .501 / 4.24 |

At 2.0 s consensus only ties Hibiki (and is worse on MetricX); from 2.5 s it leads both by +0.015…+0.025 XCOMET. Part
of the same-chunk gap is latency; most of it at mid/high latency is not. (No significance test at matched latency.)

## How to read it

1. **Training does not erase the data advantage.** In-domain, the trained models keep the data ranking (consensus >
   Hibiki > word-align) with most of the margin.
2. **It does not transfer to talks.** On ACL 60/60 (conference talks) and Simul-tst (TED) the same models tie on
   meaning ([[2026-09-trained-model-significance]]). The data advantage is in-domain (audiobook narration) quality; the
   talk test sets are out of domain for all three.
3. **Paper framing:** consensus data yields better in-domain translations; its out-of-domain gain shows up as BLEU
   (wording) rather than meaning. A fair headline needs latency-matched curves.
4. Caveats: MetricX QE is the model that selected consensus's training data (XCOMET is independent and agrees);
   SimulEval strips ASCII spaces between Latin words in outputs (all three alike); held-out recordings are disjoint from
   training but narrators/books may overlap (GigaSpeech has no speaker ids).

## Ops notes

- babel-v9-28 fails vLLM tensor-parallel init (NCCL "unhandled system error"); babel-o5-28 and babel-p5-20 hang at vLLM
  startup (shm deadlock). The run-local script first used the old header exclude list; the launchers' INFER_EXCLUDE
  already lists all three. Hung / failed tasks were resubmitted; per-attempt timeout lowered to 2 h (a healthy
  300-utterance pass takes 20–40 min).
- An adversarial review workflow (3 lenses, 2 skeptics per finding) caught the hangs and the QE-selection bias before
  results were read.

## Sources
- Run dir and dataset above; [[2026-09-training-data-xcomet-scoring]], [[2026-09-trained-model-significance]],
  [[2026-09-hibiki-qwen36-matched]], [[llm-as-a-judge]]
