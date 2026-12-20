---
title: EAST
type: concept
tags: [synthesis, segmentation, latency]
sources:
  - ../codes/gigaspeech/llm_output_gigaspeech_trajectory.py
  - ../codes/gigaspeech/east/pipeline.sh
created: 2026-06-01
updated: 2026-12-20
---

# EAST

> **Current use (note 2026-12-20):** EAST is still a baseline, but not as described below (the 2026-06 GigaSpeech recipe with Qwen3-30B). In the December work it is written by Qwen3.6-35B-A3B-FP8 with the paper prompts, a punctuation fix and no quality filter, on the same v6 rows as the other methods; training arm `eastpunct` (`scripts/train/README.md`). Recipe and results: [[2026-12-baselines-on-v6]]. EAST-low-only with Qwen3.6 was cancelled before training: [[2026-09-east-lowonly-qwen36]].
> **Code note:** `east/pipeline.sh` and `llm_output_gigaspeech_trajectory.py` are no longer on `main`; recover them with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/<path>` (README "Old code").

Baseline simultaneous-translation synthesis method (no future sampling). An instruct LLM
segments the full source into three latency levels — **low / medium / high** — each with a
pre-segmented target, via `../codes/gigaspeech/llm_output_gigaspeech_trajectory.py` (Qwen3-30B
instruct over [[vllm]], chat-mode with a few-shot example, JSON guided decoding). Runs through
the shared [[synthesis-pipeline]]. A `refined_east` variant uses an improved prompt + trajectory
filtering.

The zh latency-stratified training split is ~12.5K (4166 / 4166 / 4168 over low/med/high).

## Inference-time gotcha
zh EAST-style trained checkpoints (e.g. EAST-latency2mult) are **trained on the Standard prompt**
and must be inferred with `--prompt-type Standard`, not the EAST default. See
[[east-prompt-handling]].

## Related
- [[salami]] (alternative segmentation format), [[synthesis-pipeline]],
  [[future-sampling]] (the online successor), [[la-n-vs-wait-k]], [[2026-09-east-lowonly-qwen36]].

## Sources
- code: `../codes/gigaspeech/llm_output_gigaspeech_trajectory.py`, `east/pipeline.sh`

## Updates
- 2026-10-16: on the v3c set EAST (low latency, Qwen3.6, paper prompt) scores last by XCOMET; causes are monotone targets by design, a weaker generator than the paper's GPT-4, and partly missing punctuation. The paper uses only length filtering, no QE. See [[2026-10-east-simulmustc-v3c-diagnosis]].
