---
title: Simul-tst-COMMON (monotonic SMT eval set)
type: entity
tags: [dataset, eval, monotonic, references]
sources:
  - ../codes/../simul_tst_common/
  - https://github.com/naist-nlp/Simul-tst-COMMON
created: 2026-07-11
updated: 2026-12-20
---

# Simul-tst-COMMON (monotonic SMT eval set)

NAIST test set (COLI paper *"Rethinking Evaluation in Simultaneous Speech Translation"*,
Makinae et al.) built on MuST-C tst-COMMON audio with **interpreter-style monotonic
references** (Salami-technique GPT-4o translation, then professional-interpreter QC).
Purpose here: re-score existing zh checkpoints to test whether the consensus-vs-hibiki
BLEU gap on [[acl-6060]] is a **reference-style artifact** (offline references reward
reordering that ref-based methods like hibiki can mimic but future-blind
[[consensus-timing]] cannot; see [[comet-vs-bleu-ranking]]).

## Our rebuild (2026-07-11)

The repo ships a recipe (whisper `medium.en` → `split.py` → hash-keyed src patch →
pinned `gpt-4o-2024-05-13` batch → hash-keyed tgt patch), not the data (MuST-C license).
Build lives in `data_synthesis/simul_tst_common/`; installed as
`datasets/simul_tst_common/{tst.en, tst.zh, tst.source, tst.yaml, tst.unpatched.zh}`
(2,853 sentences, 27 TED talks).

- **Source side reproduces well**: 103/107 src edits hash-matched; the 4 orphans were
  hand-reconciled against the official transcript (whisper stutter duplicates + one
  truncated line).
- **Target side has drifted**: final build applied **703/1,894 tgt edits (37%)**
  (pilot estimate was ~27%); ≈66% expected if byte-identical. Two years of OpenAI
  backend changes altered outputs despite pinned snapshot + seed 0 + top_p 0.
  ⇒ ~63% of the interpreter QC corrections orphan (raw GPT output kept on those lines,
  preserved separately as `tst.unpatched.zh`).
- **Consequence**: our copy is **diagnostic-grade** (genuinely monotonic references),
  but NOT comparable to the paper's published numbers. For paper-grade numbers, email
  the authors for the final file (draft: `data_synthesis/simul_tst_common/email_naist_draft.md`).
- Timing YAML built with [[mfa]] (english_us_arpa) replacing Gentle; difflib-aligned
  token↔word mapping (`parse_mfa.py`), 0 unmatched sentences.
- Tier-1 OpenAI orgs: Batch API caps at 90k **enqueued** tokens (prompt + max_tokens
  per request!) — chunked submission with adaptive max_tokens (`submit_chunked.py`);
  lowering max_tokens is safe under top_p=0 greedy (truncation-only). Full rebuild
  cost ≈ $2–3 (Batch, ~146 in / ~89 out tokens per sentence).

## Results (2026-07-11) — gap is real

Re-scoring done same day: [[2026-07-simul-tst-common-rescore]]. The consensus-vs-hibiki
BLEU gap **persisted at 6.5–8.3** at matched latency (COMET tied, consensus a hair ahead
at high seg) → reference-style-bias hypothesis rejected; treat the deficit as real.
The EAST-even canary did **not** crater on BLEU (still leader) while posting the worst
COMET — BLEU here still anti-correlates with adequacy. Next levers: paraphrased-oracle
diagnostic, Qwen-122B futures (note 2026-12-20: Qwen-122B was dropped 2026-07-19, see [[qwen35-122b-sampler]]).

## Results (2026-09-05) — ambiguity run
[[2026-09-ambiguity-fsetv2-40k]]: BLEU 42.8/45.0/45.9 at seg1920/2880/3840 (hibiki 40.4/40.8/41.1,
top5-axis5 32.1/34.1/34.2), COMET .840/.857/.860 (vs .861/.866/.869 and .859/.867/.872). Seg960 is
degenerate (len ratio 1.89, LongYAAL 15.5 s) — TED non-speech over-generation, exclude it.

## Results (2026-09-14 → 23) — turn-end-fixed arms, uniform corpus scoring
2,853 resegmented sentences over 27 talks. With every arm at `empty_turn_end_w0.2`: consensus v5 49.7 / 52.3 / 53.3 /
53.7 BLEU at 960 / 1920 / 2880 / 3840, hibiki 45.7 / 46.6 / 47.2 / 47.0, hibiki-Qwen3.6 46.0 / 47.4 / 48.1 / 48.2,
word-align 40.1 / 42.7 / 42.7 / 43.5, with XCOMET within ±0.01 among the top three. See
[[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-hibiki-qwen36-translator-control]], [[2026-09-wordalign-turnend-retrain]].

## Related
- [[acl-6060]], [[comet-vs-bleu-ranking]], [[consensus-timing]], [[scoreboard]],
  [[salami]], [[mfa]], [[checkpoint-evaluation]].

## Sources
- build: `data_synthesis/simul_tst_common/` (scripts + logs); repo clone in `repo/`
- upstream: https://github.com/naist-nlp/Simul-tst-COMMON

## Updates
- 2026-10-16: BLEU here barely penalises monotone (English-order) Chinese; EAST / SALAMI v3c reach 45.1 BLEU at XCOMET .78 / .79. See [[2026-10-east-simulmustc-v3c-diagnosis]].
- 2026-10-27: the German "tst-COMMON" of the v4 German runs is NOT this set: it uses the official MuST-C v2 en-de offline references (Hugging Face ftshijt/must_c_v2_mt). The NAIST repo also ships en-de QC edits (388, vs 1,894 for zh); no German monotonic build exists yet.
- 2026-12-20 (note): the 2026-09-05 "exclude seg960" advice above is superseded. Since 2026-11-17 every eval uses the final audio (TED intro music cut, 2 s end silence), and talks are scored at 960 ms (Gemma first, LongYAAL). MuST-C itself has no usable rights (Siqi, 2026-12-01), so the `mustc` eval is skipped, but Haoling kept this set / the tst-COMMON eval on 2026-12-06. See [[2026-11-test-sets-and-eval-rules]].
