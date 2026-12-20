---
title: Consensus vs Hibiki vs word-align on the same even-mix utterances, and the fixed-multiplier-1 ablation
type: experiment
tags: [consensus, hibiki, word-align, even-mix, multiplier, significance, xcomet, metricx, acl-6060, simul-tst]
sources:
  - /home/haolingp/slurm_runs/compare_v5latin_even3src_20261003/ (systems.tsv, score.sbatch, score_segments.py, metricx_segments.py, summarize.py, summary.tsv, run_manifest.txt)
  - /home/haolingp/slurm_runs/wordalign_v5latin_even3src_20261003/ (build_matched_wordalign.py, build_template_manifest.py, run_manifest.txt)
  - /home/haolingp/slurm_runs/hibiki_qwen36_v5latin_even3src_20261003/ (prepare_inputs.py, env.sh, build_template_manifest.py, run_manifest.txt)
  - /home/haolingp/slurm_runs/consensus_v5latin_even3src_mult1_20261003/ (convert_mult1.py, scores/summary_mult1.tsv, run_manifest.txt)
  - scripts/plots/out/final_comparison_even3_20261003/final_comparison.png (plot_final_comparison.py --set even3)
created: 2026-10-03
updated: 2026-12-20
---

# Consensus vs Hibiki vs word-align on the same even-mix utterances

> **Notes (added 2026-12-20; the page below is the 2026-10-03 to 10-05 record).**
> - **"Hibiki" = the old Hibiki** (no spike removal, no 2 s lag). On 2026-10-06 it was rebuilt paper-consistent and that
>   rebuild is the baseline in use; its numbers, and why it is slower and worse at 2880 / 3840, are in
>   [[hibiki-baseline-vs-paper]].
> - **Multiplier.** "Keep random 1–12" was superseded on 2026-10-09: multiplier fixed at 1 for training, inference and
>   evaluation at 960 ms only (Haoling after asking Siqi; RUN_BOARD 3021). Later trainings use multiplier 1 ([[2026-10-ambiguity-sampler-v3]] section 7, [[2026-12-baselines-on-v6]]).
> - **Near-cue sense** (section "Future-aware test set v2") is the v2 version (107 near-cue items). The v2.1 rescore of
>   2026-10-05/06 (5 items out, answer lists extended; RUN_BOARD 2077) gives near cue (n = 105) consensus 20k .617 vs word-align
>   20k .540 / Hibiki 20k .545 (+.076 / +.071, Holm-7 p .042 / .025). Its meaning was qualified afterwards by
>   [[2026-10-investigation-why-no-meaning-gain]]: the 20k near-cue lead comes from training longer (1,033 vs 650 iterations),
>   not from more data (12.5k x 1,033 near cue +.048 over 12.5k x 650), and the control set shows the extra delay is general, not
>   ambiguity-specific. Read "waits and gets the sense right" below with that.
> - **288-item numbers** (the v2 / v2.1 hard set) are shown as history; since 2026-10-15 only the cleaned 222 is reported
>   ([[2026-11-test-sets-and-eval-rules]]).

Haoling (2026-10-03): rebuild word-align and Hibiki on the 12,500 utterances of the newest consensus model (v5 oracle +
English terms allowed, 1/3 audiobook / podcast / YouTube; [[2026-09-latin-hold-ascii-filter]] §4d–4e) "目的就是为了 share
utt，这样有对比性", and train one more consensus model with the chunk multiplier fixed at 1 instead of a draw from 1–12.

## Setup

- **Same inputs for all three methods.** Both baseline manifests are built on the consensus even-mix rows
  (`build_template_manifest.py`): same utterance, row order, chunk multiplier and audio clips; only the assistant turns
  change (the baseline's per-960 ms trajectory joined in groups of `multiplier` steps). The earlier matched runs
  ([[2026-09-wordalign-matched-utterances]], [[2026-09-hibiki-qwen36-matched]]) drew their own multipliers.
- **Word-align**: repo stage 7 (SimAlign / LaBSE) unchanged, targets = sentence-aligned offline translation; 12,500 / 12,500
  aligned, 0 clip-count mismatches.
- **Hibiki-Qwen3.6**: same recipe and code as the matched run; 3,475 alignment records reused (control + matched runs),
  9,025 new. 109 utterances fail the aligner's check `len(source sentence groups) != len(src_text_full)` (a fixed property
  of those rows), so Hibiki trains on **12,391** rows (0.9 % fewer).
- Same training recipe (Qwen3-Omni-30B LoRA, `empty_turn_end_w0.2`, 4 L40S; trainings ran on 4 CPUs because the GPU nodes
  had no free CPUs: 3.5 s / it vs 3.2 s / it), same inference (960 / 1920 / 2880 / 3840 ms), same eval; per-sentence
  XCOMET-XL and MetricX-24 hybrid XL (reference mode), corpus BLEU (NFKC both sides) with a bootstrap SD.

## Results (per-sentence mean / SD / CV; BLEU ± bootstrap SD; LongYAAL CU ms)

XCOMET mean / SD / CV — MetricX mean / SD / CV (lower is better) — BLEU ± SD — LongYAAL:

| test, chunk | consensus | Hibiki-Qwen3.6 | word-align |
|---|---|---|---|
| ACL 960 | .7893 / .160 / .203 — 2.70 / 2.19 / .81 — 49.10 ± 0.87 — 1767 | .7809 / .167 / .214 — 2.79 / 2.31 / .83 — 45.76 ± 0.84 — 2210 | .7865 / .156 / .198 — 2.72 / 2.11 / .78 — 45.71 ± 0.76 — 1347 |
| ACL 1920 | .8129 / .141 / .174 — 2.32 / 1.74 / .75 — 53.10 ± 0.89 — 2245 | .7927 / .165 / .208 — 2.73 / 2.49 / .91 — 45.30 ± 1.11 — 443* | .8059 / .152 / .189 — 2.43 / 1.90 / .79 — 48.60 ± 0.75 — 1954 |
| ACL 2880 | .8153 / .149 / .183 — 2.36 / 1.85 / .78 — 54.45 ± 0.85 (bootstrap mean; scores.tsv 54.57) — 2793 | .8113 / .145 / .179 — 2.25 / 1.73 / .77 — 50.56 ± 0.77 — 2791 | .8147 / .139 / .171 — 2.29 / 1.70 / .74 — 49.90 ± 0.80 — 2483 |
| ACL 3840 | .8114 / .145 / .179 — 2.40 / 1.82 / .76 — 53.99 ± 0.82 (bootstrap mean; scores.tsv 54.02) — 3293 | .8223 / .143 / .173 — 2.22 / 1.75 / .79 — 52.37 ± 0.78 — 3267 | .8173 / .147 / .179 — 2.26 / 1.78 / .79 — 51.81 ± 0.80 — 2958 |
| TST 960 | .8625 / .143 / .166 — 1.96 / 1.78 / .91 — 47.38 ± 0.36 — 1456 | .8567 / .148 / .172 — 2.02 / 1.88 / .93 — 44.41 ± 0.36 — 1639 | .8420 / .152 / .181 — 2.14 / 1.88 / .88 — 45.29 ± 0.36 — 1216 |
| TST 1920 | .8733 / .135 / .155 — 1.83 / 1.64 / .90 — 50.82 ± 0.35 — 1989 | .8707 / .136 / .156 — 1.81 / 1.68 / .93 — 46.09 ± 0.37 — 2073 | .8646 / .143 / .165 — 1.84 / 1.69 / .92 — 46.90 ± 0.34 — 1736 |
| TST 2880 | .8775 / .134 / .153 — 1.77 / 1.59 / .90 — 51.70 ± 0.35 — 2533 | .8774 / .134 / .153 — 1.75 / 1.59 / .91 — 46.61 ± 0.37 — 2588 | .8686 / .142 / .164 — 1.85 / 1.71 / .92 — 47.35 ± 0.35 — 2252 |
| TST 3840 | .8775 / .134 / .153 — 1.77 / 1.60 / .90 — 52.49 ± 0.35 — 3009 | .8741 / .135 / .154 — 1.80 / 1.65 / .92 — 46.76 ± 0.35 — 2971 | .8708 / .139 / .159 — 1.82 / 1.71 / .94 — 48.01 ± 0.36 — 2731 |

\* Hibiki ACL 1920: talk 0 stops translating at 466 s of 737 s (271 s untranslated); untranslated words carry no lag, so
the 443 ms is not a real latency. Gaps > 10 s between emissions, ACL: consensus 0 / 0 / 0 / 0, word-align 0 / 0 / 0 / 0,
Hibiki 6 / 2 / 0 / 0; Simul-tst: 26 / 22 / 24 / 28, 24 / 22 / 24 / 27, 35 / 31 / 26 / 27 (Simul-tst gaps follow the talks'
own pauses).

## Paired tests (10,000 bootstrap / sign-flip over sentences; Holm over the 4 chunks + 4-chunk average)

- **Consensus − word-align.** ACL: XCOMET avg +.0012 (p .66), MetricX avg +.02 (p .58) → tie. **Simul-tst: XCOMET avg
  +.0112 [+.0091, +.0133], every chunk significant (960 +.0205); MetricX avg −.081 (p .0001).** Word-align is 240–420 ms
  faster at the same chunk size, but on Simul-tst consensus at 1,989 ms (.8733) still beats word-align at 2,731 ms (.8708).
- **Consensus − Hibiki.** Simul-tst: XCOMET avg **+.0030 [+.0010, +.0049] (p .003, Holm .014)**, mainly 960 (+.0058);
  MetricX avg −.009 (p .54), so only XCOMET sees it. ACL: XCOMET avg +.0055 (p .046, not after Holm) — consensus wins
  1920 (+.020, Hibiki's stall), Hibiki wins 3840 (XCOMET −.011, p .015; MetricX +.185, Holm p .03). Consensus is 55–183
  ms faster than Hibiki on Simul-tst at 960–2880.
- **BLEU**: consensus highest everywhere (Simul-tst +2.1–4.5 over word-align, +3.0–5.7 over Hibiki).

**Conclusion.** With inputs made identical, the consensus model beats word-align on Simul-tst (XCOMET, MetricX, BLEU) and
ties it on ACL, and has a small XCOMET-only edge over Hibiki on Simul-tst plus a large BLEU lead. This is stronger than the
audiobook-only matched comparison ([[2026-09-trained-model-significance]]: no robust quality difference, only BLEU).
The consensus and Hibiki numbers are one training seed each.

## Fixed multiplier 1 vs random 1–12 (all three methods, same rows)

Same rows, order and targets; every turn one 960 ms clip (consensus mult1 924 iterations vs 650; word-align 927, Hibiki 918).
Simul-tst 4-chunk means, mult1 vs random — XCOMET / MetricX (lower better) / BLEU: consensus .8717 / 1.858 / 50.40 vs .8727 /
1.834 / 50.60; word-align .8600 / 1.994 / 44.31 vs .8615 / 1.915 / 46.89; Hibiki .8657 / 1.987 / 43.69 vs .8697 / 1.843 / 45.97.
Paired avg (mult1 − random): XCOMET −.0010 (p .23) / −.0015 (p .20) / −.0041 (p .0002); MetricX +.025 (p .06) / +.079 / +.144
(both p .0001). **The same crossover for every method**: at 960 ms (the only turn length mult1 trains on) it ties or wins
(XCOMET +.0028 / +.0105 / +.0025), at 2880 / 3840 ms it loses (−.0037 / −.0016, −.0074 / −.0104, −.0122 / −.0077; most
significant), with lower BLEU (Simul-tst word-align −4.1 / −5.0) and more latency; Hibiki mult1 stalls badly at large chunks
(Simul-tst gaps > 10 s 29 / 44 / 92 / 128 vs 35 / 31 / 26 / 27, LongYAAL 4754 vs 2971 ms at 3840; ACL 19 / 28 gaps at
2880 / 3840). The inference agent feeds each step's whole increment as one turn, so mult1 meets 2.9–3.8 s turns only at
test time; random multipliers train on all turn lengths. Future-aware test set: no sense-accuracy difference for any method.
**Keep random 1–12.** (Superseded 2026-10-09: multiplier 1, 960 ms evaluation only; RUN_BOARD 3021.) (Hibiki mult1 Simul-tst seg2880 ran on A6000; the other chunks on L40S.)

## Why Hibiki looks odd on ACL (stall at English model names) — no filter; the alignment rule

ACL talk 0 (2022.acl-long.268, 737 s): at 1920 the Hibiki model emits normally for 8 minutes, then nothing from 466 s to
the end, stopping mid-sentence where the speaker starts listing English model names (BETO, multilingual BERT, HuggingFace,
CRF, BiLSTM-CRF, flair); at 960 the same spot gives a 56 s gap and it recovers; 2880 / 3840 are normal; the inference logs
have no error. Of the 9 ACL gaps > 10 s, 6 sit right next to a term (BERT, RGF, Kinyabert, findmanager, F1 86). The
untranslated tail explains the 443 ms ACL 1920 LongYAAL (missing words carry no lag).

**Pipeline audit (code = hibiki_qwen36_matched_20260924/code, sha256-identical in this run): no English / Latin filter.**
Step 1 `translate_subsentences.py`: Qwen3.6-35B-A3B-FP8, greedy, thinking off, one source sentence at a time with the
earlier sentences as context, prompt "Translate the English source into Chinese. Output only the Chinese translation,
nothing else."; no post-processing. Step 2 `contextual_alignment_jieba.py`, per source sentence: score[j, k] = log P(target
token j | same prompt with source prefix k, target tokens < j); chunk_j = argmax_k (score[j, k] − score[j, k−1]); cumulative
max; a jieba word takes the max chunk of its tokens. Only drops: rows whose sentence grouping does not match (109) and empty
target sentences. Step 3 `build_template_manifest.py`: drops rows without a record (the same 109); no QE or length filter.

**Mechanism (token-level debug re-run, `debug_hibiki_align.py`, same model and settings).** (a) A copied English name is
several BPE pieces (Katz|nel|son); once the first piece is in the target prefix the later pieces are certain at every
source prefix, so their gain is ±0.02 everywhere and argmax picks noise — 'nel' lands on step 10 although "Ira Katznelson"
is heard at step 3, and the cumulative max holds the rest of the sentence for 5 steps (4.8 s). (b) A transliterated name
(玛丽昂·古德曼 for Marion Goodman, heard at step 14) never gets a clear jump (log P −2.5 → −1.9); its largest small gain is
at step 20, so it and everything after wait 6 steps (5.8 s).

**Dose-response (`english_hold_rate.py`; waits ≥ 5.8 s while the source is speaking that end in a turn with an English word).**

| training set | English terms / 1,000 rows | holds ending in English / 1,000 rows | / 1,000 English terms | model ACL gaps > 10 s |
|---|---|---|---|---|
| consensus even mix, Latin tokens banned (old) | 147 | 28.4 | 193 | 19 / 6 / 2 / 1 |
| Hibiki even mix (new) | 248 | 7.3 | 29 | 6 / 2 / 0 / 0 |
| consensus even mix, English allowed (new) | 185 | 2.6 | 14 | 0 / 0 / 0 / 0 |
| consensus v5 audiobook, Latin tokens banned | 12 | 1.5 | 123 | 2 / 0 / 1 / 0 |
| Hibiki audiobook (matched, old) | 23 | 0.7 | 31 | 3 / 0 / 0 / 0 |
| word-align even mix (new) | 237 | 0.7 | 3 | 0 / 0 / 0 / 0 |
| word-align audiobook (matched, old) | 68 | 0.1 | 1 | 0 / 0 / 0 / 0 |

Hibiki holds about 3 % of English terms in both its old and new data (the method, not this run); word-align 0.3 %, consensus
with English allowed 1.4 %, consensus with the Latin ban 19 %. The even mix has 10x more English terms than audiobooks, so
the new Hibiki data has 10x more such holds and its model stalls on term-dense ACL talks. (Corrects the first reading that
Hibiki releases English terms late: the copied term's own lag is not larger than word-align's — the hold comes from the
argmax picking a late step for one piece of a name and the cumulative max carrying it to the rest of the sentence.)

## Second sampled run (vLLM seed 1) — run-to-run noise and 2-run means

Inference samples (temperature 0.6, top-p 0.95, top-k 20) with vLLM's default engine seed 0, so a plain rerun redraws the
same numbers; all three models were rerun with seed 1 (run-local agent copy with `--vllm-seed`, symlinked exports
`<EXP>-seed1/`, `slurm_runs/rerun_seed1_acl_20261003/`). **Noise:** ACL changes up to ±.015 XCOMET / ±1.9 BLEU per chunk
(consensus 1920 .8129 → .7978); Simul-tst only ±.003–.006 / ±0.6. **Hibiki's ACL 1920 total stall did not recur** (seed 1:
49.90 / .8078 / 2336 ms, no untranslated tail), but its 960 gaps did (6 and 6) — the hold at terms is systematic, the total
failure was bad luck; its Simul-tst seed-1 1920 run waited much longer (LongYAAL 3124 vs 2073 ms). **2-run means, paired:**
ACL consensus − word-align +.0012 (p .56), − Hibiki +.0017 (p .42): tie. Simul-tst consensus − word-align **+.0101 [+.0083,
+.0118]**, − Hibiki **+.0039 [+.0023, +.0055]** (960 / 1920 significant). The single-run conclusions hold.

## In-domain test on the three GigaSpeech sources (2026-10-04)

Setup: 300 held-out utterances per source. Audiobook is the set from [[data-quality-and-domain-transfer]]. Podcast and
YouTube are new sets whose recordings appear in no consensus timing input or reserve. Scoring is reference-free (XCOMET-XL
QE, MetricX-24 QE) plus YAAL. Run dir: BABEL `slurm_runs/gigaspeech_indomain3src_20261004/` (`report.txt`). Figure:
`scripts/plots/out/indomain3src_20261004/indomain3src.png` (`plot_indomain3src.py`).

**Average over the four chunk sizes** (mean / SD / CV over utterances):

| | consensus | Hibiki | word-align |
|---|---|---|---|
| audiobook XCOMET | **.5256** / .155 / .29 | .5011 / .157 / .31 | .4736 / .162 / .34 |
| podcast XCOMET | .6457 / .173 / .27 | .6450 / .172 / .27 | .6276 / .177 / .28 |
| YouTube XCOMET | .6453 / .179 / .28 | .6422 / .180 / .28 | .6218 / .184 / .30 |
| all 900 XCOMET | **.6055** / .178 / .29 | .5961 / .182 / .31 | .5743 / .188 / .33 |
| all 900 MetricX | 3.658 / 1.727 / .47 | 3.689 / 1.761 / .48 | 3.868 / 1.829 / .47 |
| YAAL 960 / 3840, audiobook (ms) | 1789 / 3431 | 1473 / 3086 | 1364 / 2781 |

Paired tests (Holm over the 3 pairs):
- **Consensus − word-align**: better on every source on the average. XCOMET +.052 / +.018 / +.024 (audiobook /
  podcast / YouTube), all 900 +.031 [+.026, +.037]; MetricX −.21 (all 900).
- **Consensus − Hibiki**:
  - audiobook: clearly better, XCOMET +.0245 [+.017, +.032], MetricX −.20, significant at every chunk size;
  - podcast / YouTube: a tie on average, XCOMET +.0008 / +.0030 and MetricX +.08 / +.03, all n.s.;
  - all 900: XCOMET +.0094 (p < .001), MetricX −.03 n.s.

At matched latency (baseline curve interpolated at consensus's YAAL):
- Audiobook: consensus stays ahead of Hibiki (XCOMET +.011 to +.025) and of word-align (+.04).
- Podcast / YouTube:
  - consensus vs word-align: +.005 to +.017;
  - consensus vs Hibiki: level at 960 / 1920, behind at 2880 (XCOMET −.012 / −.011; MetricX +.12 / +.15).
- Consensus at 3840 on podcast / YouTube gets no better than at 2880 (MetricX even rises), while Hibiki keeps
  improving.

**Effect of the even mix on audiobook**, on the same 300 utterances, against the earlier audiobook-only models:
- consensus: XCOMET +.005 (p .09), MetricX −.11 (p .007), so no loss from mixing sources;
- word-align: XCOMET −.011 (p .001);
- Hibiki: XCOMET +.006 (p .06).

**Reading.** In-domain, consensus data beats word-align data on all three sources. Its edge over Hibiki holds on audiobook
but not on podcast / YouTube, where Hibiki matches it on average and leads at equal latency at the larger chunks.

## 20k training rows for all three methods (2026-10-05)

**Setup.**
- Data: 20,000 rows = the 12,500 even-mix rows (byte-identical) + 7,500 more survivors of the same two timing runs.
  Audiobook 6,146 (all survivors) / podcast 6,927 / YouTube 6,927.
- Word-align and Hibiki aligned only the new ids. Their manifests copy the consensus rows (same multipliers and clips).
  Hibiki keeps 19,824 rows; 176 fail its aligner's sentence-count check.
- Same training (w0.2, 1 epoch: ~1,030 iterations instead of ~650) and the same evals.
- Run dirs: BABEL `slurm_runs/{consensus,wordalign,hibiki_qwen36}_v5latin_mix20k_20261004/`.
- Paired tests and loop census: `compare_v5latin_even3src_20261003/final_20k_analysis.py` → `final_20k_analysis.txt`.
- Figures: `scripts/plots/out/final_comparison_mix20k_20261005/` (`final_comparison.png`, `future_aware_v2.png`).

**Standard test sets, 20k trio** (Holm over the 3 method pairs; diff = consensus − baseline):

| | vs word-align | vs Hibiki |
|---|---|---|
| Simul-tst XCOMET, 4-chunk avg | +.0045 [+.002, +.007] * | +.0034 [+.001, +.006] * |
| Simul-tst MetricX, 4-chunk avg | −.049 * | −.049 * |
| Simul-tst BLEU at 960 / 2880 / 3840 | +4.3 / +5.6 / +5.7 * | +5.6 / +6.2 / +6.3 * |
| ACL XCOMET, 4-chunk avg | −.0004 (n.s.) | +.0013 (n.s.) |
| ACL BLEU at 960 / 1920 / 2880 / 3840 | +4.1 / +5.7 / +4.3 / +3.9 * | +4.0 / +4.3 / +3.7 / +3.9 * |

The 4-chunk averages in this table are not a fair comparison: the systems run at different latencies. Use the
per-latency and matched-latency tables under "Two sampled runs" below.

- Simul-tst 1920 is broken for consensus by one **repetition loop**: talk 7 repeats 「为什么我们这样做、」 to its end, 10,068
  chars instead of ~1,750. That cell has LongYAAL 4,174 ms, BLEU 46.1 ± 4.1, and XCOMET −.007 / −.008 vs the baselines.
- At the other chunk sizes consensus leads on Simul-tst XCOMET by +.003 to +.016.
- Loop census (one 2–20 char unit repeated ≥ 6 times back to back, ≥ 60 chars), 6 systems × 2 test sets × 4 chunk
  sizes: only this one plus a short one (word-align 12.5k, Simul-tst 2880, talk 9). Loops are rare, not systematic.
- Hibiki 20k has no ACL stall (the 12.5k model stalled at 1920).

**Two sampled runs (vLLM seed 0 + seed 1), 2026-10-05.**
- Seed-1 run: BABEL `slurm_runs/rerun_seed1_mix20k_20261005/`.
- Analysis: `compare_v5latin_even3src_20261003/seed2run_20k_analysis.py` → `seed2run_20k_analysis.txt` and
  `summary_2run_20k.tsv`.
- Figure: `scripts/plots/out/final_comparison_mix20k_2run_20261005/final_comparison.png` (`--set mix20k_2run`).
- All numbers below are on the per-sentence mean of the two runs.

Loops (same census rule):
- **Consensus Simul-tst 1920, talk 7, loops in both runs.**
  - Seed 0: unit 「为什么我们这样做、」.
  - Seed 1: unit 「，无论你是否有」, on list-like speech.
- Word-align seed 1 loops briefly on ACL 1920, talk 4: 196 chars, a garbled "Indiana Jones".
- Nothing else in 2 runs × 3 models × 2 test sets × 4 chunk sizes.
- The seed-1 loop costs less than the seed-0 one:

  | consensus, Simul-tst 1920 | LongYAAL | XCOMET |
  |---|---|---|
  | seed 0 | 4,174 ms | .8616 |
  | seed 1 | 2,229 ms | .8724 |

Run-to-run noise (seed 1 − seed 0, per cell):
- ACL: XCOMET up to ±.009, BLEU up to ±1.6.
- Simul-tst: ±.003 / ±0.5, except the loop cell.

**How to compare (Haoling, 2026-10-05).**
- Compare at each latency point, never on an average over chunk sizes.
- At the same chunk size the systems run at different latencies. Consensus is +150–300 ms slower here, so a per-chunk
  or averaged lead can be extra waiting.
- The fair comparison is at matched latency.
- A gap of ~.005 XCOMET is no practical difference, even when it is significant over 2,853 sentences. It is about the
  size of the run-to-run noise.

**At matched latency** (each baseline's 2-run curve interpolated at consensus's 2-run LongYAAL; loop cells left out;
diff = consensus − baseline):

| test set, consensus chunk (its LongYAAL) | XCOMET vs word-align / Hibiki | MetricX vs word-align / Hibiki | BLEU vs word-align / Hibiki |
|---|---|---|---|
| Simul-tst 960 (1,553 ms) | +.006 / +.007 | −.070 / −.082 | +3.6 / +5.1 |
| Simul-tst 1920 | loop cell, left out | | |
| Simul-tst 2880 (2,578 ms) | +.004 / +.003 | −.018 / −.044 | +5.3 / +6.2 |
| Simul-tst 3840 (3,024 ms) | slower than every baseline point, no match | | |
| ACL 960 (1,810 ms) | −.003 / +.005 | +.008 / −.030 | +3.4 / +3.8 |
| ACL 1920 (2,268 ms) | −.001 / +.005 | −.045 / −.111 | +4.4 / +4.4 |
| ACL 2880 (2,822 ms) | −.008 / −.004 | +.121 / +.092 | +3.8 / +3.7 |
| ACL 3840 (3,264 ms) | slower than every baseline point, no match | | |

**Per chunk size** (paired over sentences, Holm over the 3 pairs; latency not matched, consensus slower):
- Simul-tst XCOMET at 960 / 1920 / 2880 / 3840: +.014 * / −.001 / +.006 * / +.005 * vs word-align, and
  +.010 * / −.003 / +.004 * / +.004 * vs Hibiki.
- ACL XCOMET: +.007 / +.005 / −.009 * / −.007 vs word-align, and +.010 * / +.006 / −.003 / −.008 * vs Hibiki.
- BLEU: +3.8 to +6.3 * everywhere except the Simul-tst 1920 loop cell.
- (4-chunk averages, for the record only: Simul-tst XCOMET +.0061 / +.0037, ACL −.0010 / +.0012.)

**Reading.**
- **No practical meaning difference on the talk sets.** At matched latency every XCOMET gap is within ±.008 (Simul-tst
  +.003 to +.007, ACL −.008 to +.005), about the size of seed-to-seed noise.
- The larger per-chunk leads at Simul-tst 960 come with consensus writing ~300 ms later.
- The only consistent separation is BLEU, +3.4 to +6.2 at matched latency. That is literal wording that matches the
  references ([[2026-10-investigation-why-no-meaning-gain]]).
- The talk-7 loop recurs with a new seed, so it is a weakness of this model on one talk at 1920, not bad luck. Averaging
  seeds does not hide it. The loop-guard run (§19 of the run board) tests a decoding fix for all methods.

**12.5k → 20k, per method** (same test sentences, paired):
- Consensus: ACL XCOMET +.0009 (n.s.), BLEU +0.7 to +2.0. Simul-tst XCOMET −.0019 (only the loop cell drops), BLEU
  +0.5 to +2.5 at the other chunk sizes.
- Word-align: Simul-tst XCOMET +.0049 *, MetricX −.029 *; ACL flat.
- Hibiki: ACL MetricX −.089 *; Simul-tst XCOMET −.0023 *, MetricX +.042 * (worse).
- More data does **not** widen consensus's lead on the standard sets:
  - Simul-tst XCOMET lead over word-align: +.0112 (12.5k) → +.0045 (20k), because word-align gained;
  - lead over Hibiki: +.0030 → +.0034 (XCOMET), and MetricX n.s. → −.049 * (Hibiki lost).

**Future-aware test set v2** (Haoling's 288 items: 181 far-cue + 107 near-cue; `slurm_runs/faa_eval_v2sys_20261004/`).
First sense word correct:
- **Near cue, average over chunk sizes:** consensus 20k .589 vs word-align 20k .523 / Hibiki 20k .519.
  - Diffs: +.065 [+.014, +.119], p .017; +.070 [+.023, +.117], p .006.
  - Holm over all 7 listed pairs: .10 / .043 *. Holm over the 3 pairs within the 20k trio: .033 * / .018 *.
- **Near cue, per chunk size (1920 / 2880 / 3840):** consensus 20k .607 / .654 / .664 vs word-align .523 / .533 / .570
  and Hibiki .570 / .570 / .551. At 960 nobody can wait (.43 / .47 / .38).
- **Consensus waits for the near cue.** Share of sense words written before the cue, at 2880 / 3840: consensus .33 / .52
  vs word-align .54 / .68 and Hibiki .50 / .68.
- **At equal overall latency (YAAL ≈ 2,650 ms):** consensus 2880 gets .654 vs Hibiki 3840 .551 and word-align 3840 .570
  (YAAL 2,562).
- **12.5k trio, near cue:** consensus .561 vs word-align .537 / Hibiki .542 (n.s.). Consensus 20k − 12.5k: +.028 (n.s.).
- **Far cue:** every system .33–.41, sense word written before the cue in 84–100 %. No method can wait ~6 s.
- **Three metrics on the v2 set** (`faa_eval_v2sys_20261004/faa_v2_subsets.py` → `faa_v2_subsets.tsv`; figure
  `future_aware_v2.png`, rows all / near / far, columns BLEU / XCOMET-XL / sense accuracy). Averages over the 4 chunk
  sizes, consensus / word-align / Hibiki at 20k:
  - all 288: BLEU 40.5 / 40.9 / 38.9; XCOMET .776 / .757 / .761 (SD ≈ .15, CV ≈ .19); sense .446 / .422 / .418;
  - near-cue: BLEU 40.0 / 40.4 / 38.8; XCOMET .829 / .810 / .817; sense .589 / .523 / .519;
  - far-cue: BLEU 40.7 / 41.0 / 38.7; XCOMET .745 / .726 / .729; sense .362 / .362 / .359.

  BLEU does not favour consensus here: the reference is an independent LLM translation, not a talk-style human
  reference. The XCOMET lead mostly follows consensus's higher latency (+300–400 ms per chunk); at matched latency the
  XCOMET curves overlap, while the near-cue sense lead remains.
- **Why the hard-set scores are low (diagnosis, 2026-10-05).**
  - XCOMET splits by sense outcome (`faa_v2_by_outcome.py`, pooled over chunk sizes): sense correct .85–.86, wrong
    .69–.71, no sense word .69–.70. BLEU moves only ~3 points, because the sense word is 1–2 characters. The low averages
    come from the 41–44 % wrong senses, not from the rest of the sentence.
  - **Offline ceiling** (BABEL `slurm_runs/faa_v2_offline_20261005/`, a diagnostic only): the same 20k models hear the
    whole utterance first (one 30.7 s chunk, max-new-tokens 256). Consensus / word-align / Hibiki:

    | items | sense correct, offline | XCOMET, offline | sense correct, streaming avg |
    |---|---|---|---|
    | all 288 | .649 / .622 / .635 | .819 / .812 / .820 | .446 / .422 / .418 |
    | near cue | .738 / .748 / .776 | .861 / .857 / .862 | .589 / .523 / .519 |
    | far cue | .597 / .547 / .552 | .794 / .786 / .795 | .362 / .362 / .359 |

  - Even with the whole sentence, about a third of the senses are wrong. The ceiling is the translator's knowledge,
    which all three methods share; their targets come from the same LLM family.
  - Streaming keeps this share of the offline sense accuracy on near-cue items: consensus 80 %, word-align 70 %,
    Hibiki 67 %. On far-cue items: 61 / 66 / 65 %.
  - So the method (when to write) can only win the streaming-vs-offline gap. On talks that gap is small for meaning.
    On the hard set consensus closes more of it only when the cue is near.

**Reading.**
- Scale alone does not separate the methods on talk-style test sets: BLEU stays +4–6 for consensus, XCOMET stays close.
- The near-cue items are the first test where consensus is measurably better on meaning. It waits for a cue 1–3 s away
  and gets the sense right more often, also at equal latency. The effect is clearest at 20k. (Later qualification,
  2026-10-06: it comes from the 1,033 training iterations of the 20k model, not from the extra data, and the extra delay is
  not ambiguity-specific; [[2026-10-investigation-why-no-meaning-gain]].)
- Caveats: n = 107, one sampled run.

