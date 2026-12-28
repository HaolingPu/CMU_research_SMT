# plot_for_paper: quality against delay (English to Chinese)

Asked by Haoling, 2026-12-25: figures for the paper with the delay on the x axis, the quality on the y axis and one point per model. First try with R11; The runs at four chunk lengths need only new lines in the data file (their points are joined to one line per model); a new model also needs one line each in `MODELS` and `LEGEND_GROUPS` of plot.py, which stops if one is missing. `collect.py` names its source tables, the models in them and the 0.96 s chunk length, so new tables need a change there.

```bash
python3 collect.py     # finished tables of this repo -> data/scores_zh.tsv
uv run plot.py         # data/scores_zh.tsv -> figures/*.pdf (LaTeX), *.png (to look at)
```

| figure | panels | for |
|---|---:|---|
| `main_term_accuracy_and_talks` | 5 | main text: term accuracy on the two hard sets, Gemma on the three talks |
| `only_waiting_longer` | 2 | main text or appendix: hard data against the natural model made to wait 0 / 0.96 / 1.92 s longer |
| `all_sets_gemma`, `all_sets_metricx`, `all_sets_xcomet`, `all_sets_bleu` | 5 each | appendix: one metric per figure, all five test sets |

- Width 6.3 in = `\textwidth` of `acl.sty`: `\includegraphics[width=\textwidth]{...}` in a `figure*`. Fonts are embedded as TrueType.
- Color = group of models, marker = model, filled = trained on hard data. Up and to the left is better in every panel (the MetricX axis is turned over).
- Bars: 95 % intervals over items (hard sets) or sentences (talks), 1.96 SD / sqrt(n). XCOMET on the talks and BLEU have none in the source tables. The intervals of two models on the same items overlap more than their difference is uncertain; paired differences are in `../train_scans_20261224/judges_final/two_tables_print.md`.
- Delay: YAAL on the speech only (hard sets), LongYAAL (talks), as in the paper's setup section. Outputs that write nothing before the speech ends have no YAAL and are left out of the mean: R11 52 of 1,256 (real) and 26 of 476 (synthesized), Hibiki lag 2 31 and 9; both are a little slower than drawn.
- **Draft, old start; not for the paper.** Our models could not write in the first 2.88 s, ran at 0.96 s chunks and were trained once. Since 2026-12-25 17:25 PST every evaluation lets them write from the first chunk on (Haoling), so scores and delays change (term accuracy, real speech: R11 70.5 to 71.4, Hibiki 63.4 to 57.1, word alignment 44.3 to 38.1; `../start_now_20261225/score/table_print.md`). The final figures are drawn from `four_scores.tsv` only; do not add its rows to `data/scores_zh.tsv`.
- `only_waiting_longer` uses the natural model trained on 12,000 rows, the other figures the one on 10,000 rows (52.5 and 52.5 on real speech, 24.2 and 26.7 on synthesized).
- Next: the seven x4 models at four chunk lengths. `../multi_latency_20261225/eval/score/table_four.py` writes `four_scores.tsv` with the columns of `data/scores_zh.tsv`; its model names (`r12x4_consensus`, `nat10x4_consensus`, `_wordalign`, `_hibiki`, `_hibikilag0`, `_east`, `_mustc`) and its extra test set `hard_real_guess` have to be named in plot.py.
