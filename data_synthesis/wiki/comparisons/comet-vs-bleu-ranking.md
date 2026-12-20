---
title: COMET vs BLEU for Ranking
type: comparison
tags: [eval, metric]
sources:
  - ../codes/metricx/
  - scripts/infer/eval_all_ckpts.sh
created: 2026-06-01
updated: 2026-12-20
---

# COMET vs BLEU for Ranking

> **Ranking rule superseded (2026-12-08):** the Gemma 4 judge (WMT26 GEMBA-ESA, no reasoning) leads every table, XCOMET second; compare at each latency, never averaged over chunk sizes; report mean / SD / CV. See [[2026-11-test-sets-and-eval-rules]]. The BLEU-versus-COMET history below stays; "rank by COMET" below is the 2026-06 to 2026-11 rule, and "COMET" there means XCOMET-XL.

When ranking synthesis configs / checkpoints, prefer **COMET** over BLEU/chrF.

- Synthesis-time BLEU does not predict trained-model eval BLEU.
- On ACL 6060 dev ([[acl-6060]]), BLEU/chrF is biased toward set-intersection's conservative
  surface forms, so it unfairly favors ref-based methods over [[consensus-timing]] (ref-free).
- Rule of thumb: rank by COMET; ignore BLEU gaps of ≤2–3 points when COMET is tied.

In practice COMET (`Unbabel/XCOMET-XL`) is computed in [[checkpoint-evaluation]] alongside BLEU,
chrF, and [[metricx]] QE; the frontier is read off the [[latency-quality-tradeoff]] plots.

Live illustration: in the [[scoreboard]], zh `EAST-even` leads BLEU (~47) but trails COMET (~0.79)
while ref-free `consensus-top5-axis5` leads ref-free COMET (~0.817) at lower BLEU.

The BLEU gap is not a tuning artifact you can edit away: [[2026-06-consensus-post-edit-bleu]]
shows three LLM post-edit attempts (re-translation, free polish, strict minimal edit) all fail to
lift consensus BLEU (the trained soft-vote loosening lost too). June view, superseded by the 2026-09
update below: it was read as structural (consensus never sees the future), so COMET is the metric that credits it.

## 2026-09 update: the sign of the BLEU bias has flipped, the rule stands

Since the probe moved to Qwen3.6-35B (v4/v5, [[consensus-method-evolution]]), consensus **leads** corpus BLEU
by 3–7 over hibiki and 6–11 over word-align at every latency on both sets while XCOMET stays within ±0.01.
[[2026-09-bleu-xcomet-gap-analysis]] decomposes it: 76–90 % of the extra 4-gram matches involve the 40 most
frequent grammar characters (的/是/在/所以/和), reference-free XCOMET puts consensus equal or slightly behind, and
per-sentence XCOMET wins/losses are balanced. The translator ([[2026-09-hibiki-qwen36-translator-control]]) and the
corpus slice ([[2026-09-wordalign-matched-utterances]]) each explain only 1–4 of those BLEU points. So the
"BLEU ≠ quality" rule holds in both directions: do not sell the BLEU lead as better translation. Also note that all
our BLEU is **corpus** BLEU (OmniSTEval `corpus_score`), and the pre-2026-09-14 numbers carried an NFKC asymmetry
([[checkpoint-evaluation]]). An independent judge was then run (done 2026-10: the Gemma 4 GEMBA-ESA judge, [[2026-10-retrain-results-notes]]; the Gemini / WMT25 harness is on [[llm-as-a-judge]]) and it now leads the tables.

**Caveat (2026-07-11): vs hibiki specifically, COMET is tied, not won.** At matched latency the
Hibiki checkpoint scores COMET 0.780/0.812/0.814/0.820 (seg960–3840) vs consensus
top5-axis5's 0.787/0.808/0.812/0.817 — a wash — while hibiki wins BLEU by 6–8. So "trades BLEU
for COMET" holds against EAST-even but **not** against hibiki; there consensus currently has no
measurable win. Whether the BLEU deficit is real quality or reference-style bias is exactly what
[[simul-tst-common]] (monotonic references) was built to decide.

**Answered (2026-07-11): the deficit is real.** On monotonic references the hibiki-vs-consensus
BLEU gap persisted unchanged (6.5–8.3 at matched latency) with COMET again tied — see
[[2026-07-simul-tst-common-rescore]]. Notably EAST-even kept its BLEU lead there too while
scoring the worst COMET, so the rank-by-COMET rule survives on a second, independent test set.

**Update (2026-09-05).** [[2026-09-ambiguity-fsetv2-40k]] is the first ref-free consensus run to
*lead* BLEU (47.8 @ACL-3840, above hibiki and EAST-even) while trailing the flagship on COMET by
~0.02. The rule still applies — it is not promoted — but the earlier statement that the consensus
BLEU deficit is structural and un-recoverable no longer holds; it was a property of the candidate
distribution, as [[2026-07-consensus-register-forensics]] argued.

## Related
- [[scoreboard]], [[la-n-vs-wait-k]], [[consensus-timing]], [[metricx]], [[checkpoint-evaluation]],
  [[2026-06-consensus-post-edit-bleu]], [[2026-06-consensus-axis5-vs-futures200]].

## Sources
- code: `../codes/metricx/`, `scripts/infer/eval_all_ckpts.sh`

## Updates
- 2026-10-16: monotone EAST / SALAMI outputs tie the best Simul-tst BLEU (45.1) but have the lowest XCOMET (.78 / .79), because phrase n-grams survive English word order. See [[2026-10-east-simulmustc-v3c-diagnosis]].
