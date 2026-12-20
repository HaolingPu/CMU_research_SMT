---
title: Streaming Inference
type: concept
tags: [inference, streaming, eval]
sources:
  - scripts/infer/infinisst_omni.py
  - scripts/infer/infer_slurm.sh
created: 2026-06-01
updated: 2026-12-20
---

# Streaming Inference

## Current flow (2026-12-20)
The text below is the 2026-06 description. What differs now (each fact checked on 2026-12-20):
- **960 ms only.** Current systems are evaluated at one chunk size, 960 ms, not the four-size sweep
  ([[2026-11-test-sets-and-eval-rules]], "All evals use 960 ms chunks").
- **Cache 60 / 30 for talks.** The shared talk evals run `--max-cache-chunks 60 --keep-cache-chunks 30`
  (`cache_ablation_20261214/README.md`: "Usil's talks are decoded with ..."; its log check shows
  "before trim: 121 / after trim: 61"). The 120 / 60 below are only the code defaults
  (`scripts/infer/infinisst_omni.py:184-185`). The 2026-12-14 cache-length ablation tried 30 / 15 and
  16 / 8 without touching the shared setting.
- **Final audio only.** Sentence sets (hard, control, GigaSpeech v3) get 5 s of end silence (since 2026-11-27),
  talks get 2 s; TED intro music is cut; same audio for every system.
- **`max-new-tokens`:** zh runs use 30 per chunk (cap wall discussed in
  [[2026-09-train-test-horizon-gap]]); ja / de values below are from the 2026-06 launchers.
- Scoring and test sets: [[checkpoint-evaluation]] ("Current flow").

Real-time speech-to-text translation of trained checkpoints, via a `simuleval`
`SpeechToTextAgent` ([[simuleval]]) backed by [[vllm]]. The agent ([[infinisst-omni]],
`scripts/infer/infinisst_omni.py`) buffers audio in **960ms / 15360-sample** chunks and keeps a
multi-turn message history (code defaults `max_cache_chunks` 120 / `keep_cache_chunks` 60; the shared
talk evals use 60 / 30, see above) for context.

In 2026-06 to 2026-09 the launchers `scripts/infer/infer_slurm{,_ja,_de}.sh` swept 4 segment sizes
(960/1920/2880/3840 ms); those launchers are no longer in this checkout.

## Per-language settings (do not unify)
`max-new-tokens` differs by language: **ja=30, de=60** per chunk. Prompt type is **Standard vs
EAST** — see [[east-prompt-handling]].

## Related
- [[checkpoint-evaluation]], [[latency-quality-tradeoff]], [[infinisst-omni]], [[simuleval]], [[vllm]], [[babel-cluster]].

## Sources
- code: `scripts/infer/infinisst_omni.py`, `scripts/infer/infer_slurm*.sh`
