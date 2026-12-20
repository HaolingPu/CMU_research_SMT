---
title: Qwen3-Omni-30B-A3B
type: entity
tags: [model, base]
sources:
  - scripts/train/train_EAST_s.sh
created: 2026-06-01
updated: 2026-12-20
---

# Qwen3-Omni-30B-A3B

The multimodal base model fine-tuned for all simultaneous-translation checkpoints. Path:
`ckpts/pretrained/llm/Qwen3-Omni-30B-A3B-Instruct-mcore/`. Takes audio chunks (960ms) + text,
trained via [[megatron-swift]] with LoRA to produce the [[infinisst-omni]] checkpoint family.

Separate from the LLMs used inside synthesis (Qwen3-4B/30B base, Gemma, Gemini, DeepSeek for
[[future-sampling]] / [[thinking-policy]]) — those are inference-only, not fine-tuned here. *(Note 2026-12-20: the 2026-11 hard-set
pipeline uses Qwen3.6-35B-A3B as writer and judge, Qwen3.8 for translation and detection, Claude Opus 5.5 / Sonnet 5.5 for the
reference review and the row screens, and Gemma 4 as the test judge; see [[2026-11-hard-set-v5]], [[2026-11-hard-set-v6-pipeline]].)*

## Related
- [[megatron-swift]], [[infinisst-omni]].

## Sources
- model: `ckpts/pretrained/llm/Qwen3-Omni-30B-A3B-Instruct-mcore/`
