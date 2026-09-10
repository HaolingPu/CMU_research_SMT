---
title: How the consensus method changed twice, and what each change bought
type: comparison
tags: [consensus, ref-free, future-sampling, ambiguity, results, method-history]
sources:
  - ../experiments/2026-06-consensus-axis5-vs-futures200.md
  - ../experiments/2026-09-ambiguity-fsetv2-40k.md
  - ../experiments/2026-09-source-only-boundary-50cases.md
  - ../experiments/2026-09-suffix-icl-v3-50cases.md
  - scripts/submit_v3json_35k.sh
created: 2026-09-10
updated: 2026-09-10
---

# How the consensus method changed twice, and what each change bought

Two method revisions separated the June `top5-axis5` checkpoint from the September
`v3json-boundary` 35k run. Both trained on **12,500 rows**, so training size is not a confound
between them. All numbers below are [[acl-6060]] dev, longform, en→zh.

## Change 1 — `top5-axis5` → `Consensus-40` ([[2026-09-ambiguity-fsetv2-40k]])

Six things moved at once:

| item | before | after |
|---|---|---|
| how futures are produced | 5 hand-written narrative axes x ~4 = 20 directed | generic [[ambiguity-future-set]] prompt: **10 plausible + 10 contrastive** per model, planned jointly |
| samplers | 1 | **2** (`gemma-4-E2B-it` + `Qwen3.8-27B-FP8`) |
| probe / translator | Qwen3-30B-A3B-Instruct-2507 | **Qwen3.6-35B-A3B-FP8** |
| candidate filter | none | `repeats_observed_prefix` reject, per-model/mode dedupe (opening word <=1, Jaccard >=0.65), prefix normalization |
| top-k / horizon | 5 | 6, min horizon 2, future window = 1 sentence unit |
| commit gate | strict intersection | unchanged (`min_voters_ratio=1.0`) |

**Result: BLEU up 6-8, COMET down ~0.02.**

| metric | seg960 | seg1920 | seg2880 | seg3840 |
|---|---|---|---|---|
| BLEU `top5-axis5` | 34.91 | 39.61 | 40.12 | 40.14 |
| BLEU `Consensus-40` | 40.78 | 47.41 | 48.48 | 48.42 |
| COMET `top5-axis5` | .7867 | .8083 | .8117 | **.8174** |
| COMET `Consensus-40` | .7671 | .7906 | .8027 | .7987 |

**Reading.** The lever is the **contrastive** half of the future set. Twenty same-direction futures
agree easily; requiring a token to survive both a plausible continuation and a deliberately opposed
one is a much harder gate, so what does get committed is genuinely unambiguous. BLEU up with COMET
down is the signature of more literal, surface-faithful output — the stricter gate discourages
paraphrase. **No ablation isolates which of the six changes did it**; the source page records the
confounds as unresolved.

## Change 2 — `Consensus-40` → `v3json-boundary` 35k

Only two families of decoder flags (`scripts/submit_v3json_35k.sh`, `EXTRA_DECODER_ARGS`):

```
A. sentence boundaries
   --targeted-sampler-context source-only
   --future-source-window-mode sentence-anchor
   --sentence-end-completion
   --sentence-end-boundary-mode conservative
   --sentence-end-punctuation match-source
B. prompt + output format
   --targeted-prompt-version future_set_v3_suffix_icl   (5 ambiguity ICL examples + JSON schema)
```

Synthesis-level, same 50 cases ([[2026-09-source-only-boundary-50cases]],
[[2026-09-suffix-icl-v3-50cases]]) — char-BLEU and word LAAL, **not** downstream:

| arm | mean char-BLEU | mean word LAAL |
|---|---|---|
| baseline (v2, no boundary) | 45.02 | 7.33 |
| sentence boundary only (v2 prompt) | **46.95** | 6.23 |
| v3 text format | 44.88 | 5.62 |
| **v3 + JSON schema** (shipped) | 45.73 | **5.38** |

**Downstream: COMET comes back, at all four latencies.**

| metric | seg960 | seg1920 | seg2880 | seg3840 |
|---|---|---|---|---|
| BLEU `Consensus-40` | 40.78 | 47.41 | 48.48 | 48.42 |
| BLEU 35k | **45.03** | 46.75 | 48.95 | 48.40 |
| COMET `Consensus-40` | .7671 | .7906 | .8027 | .7987 |
| COMET 35k | **.7930** | **.8005** | **.8055** | **.8091** |

**Reading.** The boundary flags fix a structural defect, not a tuning knob. Diagnostic case
`AUD0000000003_1015`: the old sampler window reset mid-sentence, so the model invented a phrase the
source never contained; anchoring the window to the sentence and completing at its end makes it
close cleanly — **24.15 -> 66.02 char-BLEU on that case alone**. An invented continuation is a
*semantic* error, which BLEU barely punishes and COMET punishes hard, so removing it is exactly
where COMET was hiding. LAAL also falls 7.33 -> 5.38: the gain is not bought with extra waiting.

## Three caveats that belong next to these numbers

1. **The 35k arm also carries the [[megatron-swift]] turn-end loss fix**, so its column mixes two
   variables. Side evidence separates them: the same fix applied to the `Consensus-40` corpus alone
   (matched-12,500 + `empty_turn_end_w0.5`) *wrecks* ACL — seg960 40.78 -> 28.81 BLEU with 40 % of
   the output missing — while the 35k corpus is unaffected. The inference is that the decode change
   carries the gain and additionally makes the corpus robust to the loss fix. That is an inference,
   not a verified result.
2. **COMET has not fully returned to `top5-axis5`.** At seg1920/2880/3840 the June checkpoint is
   still ahead by .008-.008. Since [[comet-vs-bleu-ranking]] says rank by COMET, the honest framing
   is: two revisions bought **+8 BLEU** and still owe **.008 COMET** against the old COMET leader.
3. **The shipped v3-JSON arm is 1.2 char-BLEU *below* the boundary-only arm** (45.73 vs 46.95). It
   was chosen for committing earliest (LAAL 5.38 vs 6.23) — a deliberate quality-for-latency trade,
   not a pure improvement.

## Related
- [[scoreboard]], [[chunk-bleu-streamlaal-scoreboard]], [[comet-vs-bleu-ranking]],
  [[consensus-decoding]], [[ambiguity-future-set]], [[megatron-swift]], [[acl-6060]],
  [[simul-tst-common]]
