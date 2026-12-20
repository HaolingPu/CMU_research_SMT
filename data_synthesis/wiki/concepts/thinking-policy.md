---
title: Thinking Policy
type: concept
tags: [synthesis, policy, reasoning]
sources:
  - ../codes/gigaspeech/future_sampling/llm_future_sampling_thinking_policy.py
  - ../codes/gigaspeech/future_sampling/THINKING_POLICY_PIPELINE_SIMPLE_EXPLAINER.md
created: 2026-06-01
updated: 2026-12-20
---

# Thinking Policy

> **Status (note 2026-12-20):** an early (2026-06) variant. No trained result of this policy is recorded anywhere in the wiki and no later page uses it; the current timing step is [[timing-pipeline]]. (A different, later test of a thinking *sampler* gave no gain: [[2026-07-present-propose-gate]], failed-alternatives ledger.)
> **Code note:** the `thinking_policy*`, `gemini/` and `deepseek/` scripts are no longer on `main`; recover them with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/future_sampling/<path>` (README "Old code").

A [[future-sampling]] variant where a **reasoning model** makes the per-chunk READ/WRITE decision
by explicitly reasoning through future uncertainty, instead of code-based consensus. The thinking
chains are saved in the output for interpretability.

Main framework: `../codes/gigaspeech/future_sampling/llm_future_sampling_thinking_policy.py`
(supports OpenAI and Gemini APIs). Backend variants:
- Gemini: `gemini/llm_future_sampling_thinking_policy_gemini_json_flash*.py` (Flash, Pro fallback,
  future-distribution modeling).
- OpenAI o1: `llm_future_sampling_thinking_policy_openai.py`.
- DeepSeek R1: `deepseek/llm_future_sampling_thinking_policy_deepseek_reasoner.py` and a local
  R1-distill-Qwen32B variant.

Output: `../outputs/gigaspeech/train_xl_future_sampling_thinking*`.

## Related
- [[future-sampling]], [[consensus-timing]], [[synthesis-pipeline]].

## Sources
- code: `../codes/gigaspeech/future_sampling/` (thinking_policy*, gemini/, deepseek/)
