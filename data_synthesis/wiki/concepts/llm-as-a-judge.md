---
title: LLM-as-a-judge (WMT25 setup) for the consensus-vs-Hibiki adequacy tie
type: concept
tags: [eval, llm-judge, gemini, wmt25, adequacy]
sources:
  - scripts/analysis/llm_judge/ (judge.py, README.md, data/, scores/) (archived: tag archive/mac-feature-home-checkout-20261212; removed from main 2026-12-12)
  - Lavie et al. 2025, "Findings of the WMT25 Shared Task on Automated Translation Evaluation Systems", ACL Anthology 2025.wmt-1.24 (section 4.1.3, Appendix A, Table 4, section 4.4.2)
created: 2026-09-23
updated: 2026-12-20
---

# LLM-as-a-judge (WMT25 setup)

> **Superseded as the main judge (note 2026-12-20):** the judge that leads every results table since 2026-12-08 is Gemma 4 31B-IT, the WMT26 GEMBA-ESA prompt, reference-based, no reasoning (0-100; first run 2026-10-27). It is described in [[2026-10-retrain-results-notes]] (section "Gemma 4 judge on the hard sets") and its use in tables in [[2026-11-test-sets-and-eval-rules]]. The Gemini 2.5 Pro run below was a one-off ACL 1920 ms check in September 2026 and is kept as history.

**Why.** The claim "consensus matches the best baseline on meaning" rests on XCOMET alone
([[2026-09-bleu-xcomet-gap-analysis]]). An independent judge that never sees the reference and was not used to filter
any training data (the [[metricx]] QE filter is a hill-climbing risk the WMT25 paper warns about, section 4.4.2)
closes that hole cheaply.

**What the paper says.** 13 off-the-shelf LLMs, "standard APIs", one templated prompt, no fine-tuning / few-shot,
one segment per call, reference-free, system score = mean segment score. Large LLMs are strong at the **system** level
(Gemini 2.5 Pro 0.869, GPT-4.1 0.870) and weaker than reference-based metrics at the **segment** level (0.593 / 0.514);
small open models collapse (Qwen2.5-7B 0.343, Llama-3.1-8B 0.254). GEMBA-v2 (rank 3, 0.832) runs on GPT-4.1-mini.
Gemini 2.5 Pro thinks by default even under the plain prompt.

**The prompt (Appendix A, CC BY 4.0), used verbatim with English / Chinese:** score the translation 0–100 with anchors
0 = broken, 33 = flawed with significant issues, 66 = good with only minor issues, 100 = perfect in meaning and grammar;
answer with only a whole number; then the source segment and the translation.

## Our harness (`scripts/analysis/llm_judge/judge.py`, runs on the Mac)

- Unit = the 468 ACL 60/60 reference sentences ([[acl-6060]]); each system's text is its SoftSegmenter slice from
  `segmentation_output/instances.resegmented.jsonl` (NFKC), exactly what XCOMET / BLEU scored. Data staged for
  `consensus_v5_w02`, `hibiki_qwen36_w02`, `east_even_w02` at all four chunk sizes (`data/`).
- Model `gemini-2.5-pro` through **OpenRouter** (the key Haoling had; Google-direct backend also implemented;
  auto-detected from the `sk-or-` prefix). Key lives in the git-ignored repo `.env` (`GEMINI_API_KEY=`), never in chat.
- Paper-faithful defaults: no temperature, no thinking cap. `max_tokens` 4,096 (OpenRouter rejects the 65,536 default
  on low-limit keys). Each response logged with prompt / answer / thinking tokens and the USD OpenRouter billed.
- Strict parsing: a score is accepted only from a completed (`finish_reason=stop`) response that is a bare number;
  truncated or empty provider responses are recorded as unparsed and re-run with `--retry-failed`.
- `--report a b`: means, per-segment wins/ties/losses, permutation p-value on the shared segments.

## Status and cost (updated 2026-09-24)

- Pilot: 100 consensus sentences, **$1.53 billed**, ~1,500 thinking tokens/call → $15.4 per 1,000 calls. Full runs
  came out higher: ~2,100 thinking tokens and ~50 s per call → **$21.3 per 1,000 calls** (one sentence ≈ $0.021).
- **Consensus v5 w0.2, ACL 1920 ms (done):** 449 / 468 scored, **mean 79.8, median 96**; 60 % of sentences ≥ 90,
  19 % < 50; 19 empty provider errors never retried. Score-0 cases include sentences whose resegmented hypothesis is
  empty.
- **Hibiki-Qwen3.6 (unmatched, stopped at 362 / 468 on Haoling's call, 2026-09-24)**: replaced by the Hibiki rebuilt on
  the consensus utterances ([[2026-09-hibiki-qwen36-matched]]; its result is the "Hibiki matched" bullet below). Partial paired result on 244 sentences:
  consensus − Hibiki-Qwen3.6 = **+0.81, permutation p 0.64** (98 better / 77 tie / 69 worse) → no difference.
  Report `scores/report_consensus_vs_hibiki_qwen36.acl_6060.seg1920.txt`.
- **Word-align matched (done 2026-09-24):** 465 / 468 scored, mean 80.1, median 98, $9.90. Paired on 446 sentences:
  consensus − word-align matched = **−0.77, p 0.55** (147 better / 146 tie / 153 worse) → no difference.
  Report `scores/report_consensus_vs_wordalign_matched.acl_6060.seg1920.txt`.
- **Hibiki matched (done 2026-09-25):** 468 / 468 scored, mean 81.2, median 98, $10.10. Paired: consensus − Hibiki
  matched −2.08 (p 0.095; 131 better / 145 tie / 173 worse); word-align matched − Hibiki matched −1.21 (p 0.29).
  **Matched trio at ACL 1920: 79.8 / 80.1 / 81.2 (consensus / word-align / Hibiki), no pair significant** (Holm ≥ 0.28).
  The run died twice on network errors (read timeout, connection reset); `post_with_retries` now retries any OSError.
- Budget: the OpenRouter key has its own total-spend limit, separate from the account balance (a 403 "Key limit
  exceeded (total limit)" stopped the first Hibiki run at $15); raised by Haoling to $20, then $35. Check it free with
  `GET https://openrouter.ai/api/v1/key` (`limit`, `limit_remaining`, `usage`).
- Scope beyond ACL 1920 was never extended (the other 3 chunk sizes ≈ $30 per system at defaults); the Gemma 4 judge took over from 2026-10-27 (banner above).
- Recommended design beyond the paper's (not run): a pairwise A/B/tie prompt, both orders, a validation pair with a known
  gap, a second judge family on a subset.
- Rejected: routing through a subscription coding agent (Codex) — not reproducible, harness contaminates the prompt,
  outside the plan's terms.

## Sources
- [[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-hibiki-qwen36-translator-control]], [[checkpoint-evaluation]],
  [[comet-vs-bleu-ranking]], [[acl-6060]]

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): B2 review = Claude with the WMT26 GEMBA-ESA prompt + blind sense letter
