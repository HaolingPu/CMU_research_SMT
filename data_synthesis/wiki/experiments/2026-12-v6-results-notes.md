---
title: v6 results, full notes (Chinese)
type: experiment
tags: [results, v6, gemma, latency, test-sets]
sources:
  - https://claude.ai/artifact/KoL6Fpxq7BZn6acSwj57JN
  - ../../results_page_20261208/build_view_simple.py
  - ../../results_page_20261210/build_view_Usil.py
  - ../../ablation_composition_20261206/report_UsilB/UsilB_report.md
  - ../../results_page_20261210/build_view_Usillag0.py
  - ../../results_page_20261210/build_view_Usillong.py
  - ../../results_page_20261210/build_view_UsilES.py
  - ../../ablation_composition_20261206/report_UsilES/UsilES_report.md
  - ../../results_page_20261210/build_view_Usilxl.py
  - ../../results_page_20261215/build_view_de.py
created: 2026-12-08
updated: 2026-12-20
---

# v6 results, full notes (Chinese)

The results page was rebuilt on 2026-12-08 as `results_v6.html` in the artifact above (the "Results" tab) (Haoling: the page had too
much text to read). It now shows only the v6 Chinese models, one chart per test set and one table. The long
notes that were on the page live here. The old page, with v4, v5, the other v6 versions (A, B, D, 14k, early),
S's baselines, S + silence, German and Japanese, stays unchanged at `results.html` (tab "Older results").

## Models on the page

All at 960 ms, one training run per model, Chinese (en→zh).

| Name | Method | Training rows |
|---|---|---|
| v6 C | consensus (ST) | 12,000 rows: 10,716 synthesized + 1,284 real-speech rows (judge p_full ≥ .8 and ≥ .3 bit); chosen 2026-11-30, see [[2026-11-hard-set-v6-pipeline]] |
| v6 S | consensus (ST) | all synthesized: 12,000 synthesized rows, 4,000 per clue distance (near / middle / far) |
| v6 H | consensus (ST) | half real speech: per clue distance 2,000 real GigaSpeech rows + 2,000 of S's synthesized rows |
| v6 Usil | consensus (ST) | Usil = S's 12,000 rows + H's 6,000 real GigaSpeech rows (18,000), each with 2 silent chunks after the speech (in 30 % of the rows the last speech chunk's text moves into the first silent chunk); added 2026-12-10, see `ablation_composition_20261206/report_Usil/` |
| v6 Usil-long | consensus (ST) | Usil with 1,712 of its 6,000 real GigaSpeech rows swapped for a longer row of the same clip (about 4 sentences, translated together and reviewed); not run on hard test v2; added 2026-12-11, see `ablation_composition_20261206/report_Usillong/` |
| v6 Usil-xl | consensus (ST) | Usil with 2,468 of its 6,000 real GigaSpeech rows swapped for a longer row (30-58 s, translated together and reviewed); not run on hard test v2; added 2026-12-15, unticked by default (its labels overlap on Control / ACL), see `ablation_composition_20261206/report_Usilxl/` and [[2026-12-long-rows]] |
| word-align | word alignment timing | v6 C rows |
| Hibiki | Hibiki-style timing, lag 2 (waits 2 more chunks) | v6 C rows |
| Hibiki lag 0 | the same timing without the 2 extra chunks | v6 C rows |
| Simul-MuST-C | LLM-written chunk targets | v6 C rows (targets for 11,868 rows) |
| EAST | LLM-written chunk targets | v6 C rows (targets for 11,998 rows) |
| word-align (Usil) | word alignment timing | Usil's 18,000 rows; added 2026-12-10 |
| Hibiki (Usil) | Hibiki-style timing, lag 2 | Usil's rows: 17,945 (55 rows had no Hibiki trajectory); added 2026-12-10 |
| Hibiki lag 0 (Usil) | the same timing without the 2 extra chunks | the same 17,945 rows; added 2026-12-10, see `report_UsilB/Usillag0_report.md` |
| EAST (Usil) | LLM-written chunk targets (EAST recipe) | Usil's rows: 17,996 (4 rows got no target); not run on hard test v2; added 2026-12-12 |
| Simul-MuST-C (Usil) | LLM-written chunk targets (Simul-MuST-C recipe) | Usil's rows: 17,557 (443 rows got no target, 410 of them speech rows); not run on hard test v2; added 2026-12-12 |

Every method on C's rows uses the same recipe; only the targets differ. The same holds for the baselines on Usil's rows
(reports: `ablation_composition_20261206/report_UsilB/UsilB_report.md`, `Usillag0_report.md` there, and
`ablation_composition_20261206/report_UsilES/UsilES_report.md`), which also use Usil's 2 silent chunks. Every Usil model except Usil-xl is
ticked when the page opens. Since 2026-12-12 the page has no hard test v2 (see "Test sets on the page").

## Test sets on the page

> **Test rules (note 2026-12-20):** Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items,
> control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20
> the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard
> items removed by id; item files unchanged). The results page and this page show all items of each set (older numbers).

Since 2026-12-12 the page shows 7 sets: the two hard test v2 rows below were removed (new systems run the clean 222 +
GigaSpeech v3 only, Haoling 2026-12-10). Their scores stay in the reports (e.g. `report_UsilB/UsilB_report.md`) and on the
older page `results.html`.

| Page name | Speech | Items | What it is |
|---|---|---|---|
| Hard set | synthesized (TTS) | 222 | the cleaned hard ambiguity set, see [[2026-10-v3c-retrain-results]] |
| Hard test v2, synthesized | synthesized (TTS) | 1,104 | new ambiguous-word sentences |
| Control set | synthesized (TTS) | 100 | control nouns, not ambiguous |
| Hard test v2, GigaSpeech | real | 598 | GigaSpeech clips with an ambiguous word |
| GigaSpeech v3, near + middle clue | real | 402 | GigaSpeech clips built 12-01 to 12-04; clue less than 4 s after the word |
| GigaSpeech v3, far clue | real | 166 | clue 4.0–6.2 s after the word; topped up by mining on 12-02 to 12-04 |
| ACL 60/60 | real | talks | conference talks |
| Simul-tst COMMON | real | talks | TED talks (intro music cut); audio = MuST-C v2.0 en-zh tst-COMMON (27 talks), references = our rebuild of NAIST Simul-tst-COMMON |
| RealSI | real | talks | spontaneous real-world speech, 10 domains |

MuST-C is not used (no rights, Siqi 2026-12-01).

## How the numbers are made

- Final audio only. Sentence sets end with 5 s of silence; their latency is YAAL on the speech only (the
  pad is not counted). The talks use 2 s of silence and LongYAAL (computation-unaware).
- Gemma = WMT26 GEMBA-ESA judge, read first (see [[2026-10-retrain-results-notes]]); then check the latency.
  Talk XCOMET is XCOMET-XL. MetricX: lower is better; the page flips its axis so up is better. MetricX is
  missing for the hard set and the talks in this view.
- No YAAL = items whose first character comes only after the speech; they are left out of speech-only YAAL
  (Hibiki has the most). Hibiki (Usil): 25 of 222 on the hard set, 16 of 100 on control, 47 of 1,104 and 6 of 598 on the
  hard test v2 halves, 3 of 402 and 1 of 166 on GigaSpeech v3; v6 Usil 0-1 per set; word-align (Usil) 0-1 per set; EAST (Usil) 1 on each GigaSpeech v3 set; Simul-MuST-C (Usil) none.
- Truncated = output shorter than 0.7 × the reference.
- Empty outputs and Gemma:
  - Hard test v2, synthesized: v6 C Hibiki 1, v6 S Hibiki 1 empty output, judged as empty text.
  - Hard test v2, GigaSpeech: v6 C Hibiki 1, v6 S consensus 2, v6 H consensus 1 empty output, judged as empty text.
  - GigaSpeech v3 near + middle: v6 C Hibiki 1, v6 S consensus 1 empty output, scored 0.
  - GigaSpeech v3 far: v6 C EAST 1 empty output, scored 0.
  - Simul-tst COMMON, v6 C Hibiki: Gemma on 2,852 of 2,853 sentences (repetition loops left out).
  - RealSI, v6 C Simul-MuST-C: Gemma on 345 of 346 sentences (repetition loops left out).
  - (v4 Hibiki, on the old page only: 8 / 3 / 3 / 2 empty outputs on hard test v2 synthesized / GigaSpeech /
    GigaSpeech v3 near + middle / far.)
  - v6 Usil, word-align (Usil), Hibiki (Usil), EAST (Usil), Simul-MuST-C (Usil): no empty output on any sentence set, no
    repetition loop left out on any talk. Hibiki lag 0 (Usil): 3 empty GigaSpeech v3 outputs, scored 0.

## Findings (as written on the page before 2026-12-08)

> **Historical (note 2026-12-20):** these findings are from 2026-12-08, when C was the working set. Since 2026-12-09 Usil has been the base arm, and the main system is Usil, tentatively (Haoling 2026-12-14); NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows. The "Why C" bullet below is superseded.

- **v6 C vs baselines.** Trained on the same rows, C's consensus is clearly better than word-align,
  Simul-MuST-C and EAST on all 8 test sets (Gemma, by sentence; ACL is not clear by talk), but it is slower
  than Simul-MuST-C and EAST on all 8 sets and than word-align on the sentence sets and ACL. Hibiki lag 2 is
  clearly better on 4 sets, where it writes 1.2–1.9 s later. Against Hibiki lag 0, C has 2 wins at the same
  latency and lag 0 has none, too few for an overall claim. Read EAST's latency with care: in at least 7.2 %
  of EAST's training rows (6.1 % on D's rows, 6.7 % on the 14,000 rows) the whole translation is in the last
  chunk; its average last-chunk share is still lower than C's (.223 vs .324).
- **v6 S vs v6 H.** By Gemma, H (half real speech) is higher than S (all synthesized) on all 6 real-speech
  test sets (the three GigaSpeech sets and the three talks; +1.84 to +5.52) and lower on the two
  synthesized-speech ambiguity sets (hard set −2.51, hard test v2 synthesized −1.23). On control the gaps are
  small and mixed (Gemma +0.44, XCOMET +.0054, MetricX +.03). By speech-only YAAL, H writes earlier on the
  hard set, hard test v2 synthesized, hard test v2 GigaSpeech and control (by 72–184 ms) and about the same
  on GigaSpeech v3 near + middle and far (within 50 ms), but its last character comes later on all 6
  sentence sets (end offset +72 to +270 ms). On the talks the latency gap is mixed (−18 to +169 ms,
  LongYAAL). One training run each and no paired Gemma test yet.
- **Why C.** We keep C, but it is not the best on every number. The 14,000-row set has the higher dev
  XCOMET but writes later, v4 is ahead on the dev set and gets more senses right, and C was picked over A
  and B from test results.

## Build

`python3 results_page_20261208/build_view_simple.py <live results.html> <out dir>` reads the "Pick models"
view (`zhpick`) of the live page, keeps the 8 C / S / H models above (the Usil models came later, see below) and writes `results_v6.html`. Template: `results_page_20261208/simple_template.html`. The numbers are
copied, not recomputed; all 72 cells were checked against the live view on 2026-12-08.

2026-12-10: `python3 -I results_page_20261210/build_view_Usil.py <live results_v6.html> <out dir>` adds the three Usil
models to the live `results_v6.html` (new colours --m-u, --m-uwa, --m-uhb; new group "Baselines, trained on Usil's rows"). It
reads the source files (report_UsilB, report_Usil, and the hard test v2 halves from an unchanged `split_report_pad5s.py` rerun,
BABEL job 11463221) and checks that the page minus the new parts equals the live page.

Later additions, each a copy of the script before it with the same checks (page minus the new parts = live page; the page's
"v6 Usil" row = what the new report's files give):
- 2026-12-10: `build_view_Usillag0.py` adds Hibiki lag 0 (Usil) (colour --m-uhb0).
- 2026-12-11: `build_view_Usillong.py` adds v6 Usil-long (colour --m-ul).
- 2026-12-12: `build_view_UsilES.py` adds EAST (Usil) and Simul-MuST-C (Usil) (colours --m-uea, --m-usm), from
  `report_UsilES`; published as version 1797096480-ddde (results_v6.html sha256 77c0ebbba8c3286b).
- 2026-12-12: `build_view_drop_hardv2.py` removes the two hard test v2 sets and the "not run on hard test v2" notes (Haoling:
  "把那个删了得了"; new systems no longer run hard test v2 since 2026-12-10). Nothing else changes (checked). Published as
  version 1797096836-2f53 (results_v6.html sha256 6c18db71cf5db20c).
- 2026-12-15: `build_view_Usilxl.py` adds v6 Usil-xl (unticked by default); `results_page_20261215/build_view_de.py` adds the German page
  `results_v6_de.html` (German Usil, German v4, the four v4 baselines, word-align (Usil); Hibiki (Usil) was never trained: German jobs
  cancelled 2026-12-18) and language links on both pages (live version 1797355826-4331; RUN_BOARD line 6498).

## See also
- How each arm on this page was built and compared: [[2026-12-data-composition-ablation]], [[2026-12-long-rows]],
  [[2026-12-baselines-on-v6]]; how big a gap must be to count: [[2026-12-seed-and-decode-noise]]; test-set rules:
  [[2026-11-test-sets-and-eval-rules]].

## Sources
- [[2026-11-hard-set-v6-pipeline]]
- [[2026-10-retrain-results-notes]]
