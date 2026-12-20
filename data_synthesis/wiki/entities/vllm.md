---
title: vLLM
type: entity
tags: [tool, inference, serving]
sources:
  - ../codes/gigaspeech/future_sampling/llm_future_sampling_final.py
created: 2026-06-01
updated: 2026-12-20
---

# vLLM

Inference engine used throughout, two ways: a **local** `LLM()` object with `SamplingParams` for
base-model future sampling, and **`vllm serve`** (OpenAI-compatible endpoint) for the instruct
translate/judge model. In [[future-sampling]] the base runs locally while the instruct model is
served on a separate GPU.

On the training/eval side it backs [[streaming-inference]] (v0.11.0 as of 2026-06, `tensor_parallel_size=2`,
prefix caching, `enforce_eager=True` to dodge a TP>1 shm_broadcast deadlock). *(Note 2026-12-20: later evals run vLLM 0.19.1,
e.g. the 2026-10-30 `pad_audio_check` rerun ("vLLM 0.19.1 engine config", `archive/HANDOFF_2026-10-28_retrain_eval.md`) and the
2026-12-09 talk seed check, where `LLM()` defaults to seed 0: [[2026-12-seed-and-decode-noise]].)*

## Related
- [[future-sampling]], [[consensus-timing]], [[streaming-inference]], [[infinisst-omni]].

## Sources
- code: `../codes/gigaspeech/future_sampling/llm_future_sampling_final.py`; `scripts/infer/infinisst_omni.py`

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): Qwen3.6-35B-A3B-FP8 served per shard for the writer and the letter-probability judge
