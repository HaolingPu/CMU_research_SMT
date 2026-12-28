# paper_main_*: the Chinese results of the paper draft (first training run, final test sets)

Written 2026-12-27 for `~/Desktop/research/paper_draft` (sections/results.tex, sections/analysis.tex). The older files of this
folder (`collect.py`, `plot.py`, `data/scores_zh.tsv`, `figures/*` without the `paper_main_` prefix) are drafts with the old
start of the evaluation and are not used by the paper.

Run in this order, from this folder (a folder without a file named `re.py`):

| step | command | reads | writes |
|---|---|---|---|
| 1 | `python3 paper_main_scores.py` | `../multi_latency_20261225/eval/{new_hard_set_scores.tsv, score/four_scores.tsv, late_outputs.tsv, outside_systems.tsv}` (read only), `data/paper_main_second_delay.tsv` | `data/paper_main_scores.tsv` |
| 2 | `bash paper_main_paired.sh` (about 2 minutes, needs `uv`) | `data/paper_main_scores.tsv`, the model outputs under `../multi_latency_20261225/eval/` through `paired_two.py` | `data/paper_main_paired/*.txt` |
| 3 | `python3 paper_main_table.py` | `data/paper_main_scores.tsv` | `paper_draft/tables/main_zh.tex` (hard sets, main text), `tables/main_zh_talks.tex` (talks, appendix) |
| 4 | `python3 paper_main_data_effect_table.py` | `data/paper_main_paired/*.txt` | `paper_draft/tables/ablation.tex` |
| 5 | `python3 paper_main_figures.py` (matplotlib; `~/miniconda3/bin/python` has it) | `data/paper_main_scores.tsv` | `paper_draft/figures/quality_latency_{hard,natural,ours}.pdf`, `figures/paper_main_quality_latency_*.png` |

- Models: hard rows = `r13ndx4_<method>`, natural speech = `nat10ndx4_consensus` (ours) and `nat10x4_<method>`; public systems
  `babelfish_simulst`, `hy_simulmt`.
- Delay on the three hard sets: YAAL on the speech only, and an output that starts after the speech has ended counts with the whole
  speech length. `data/paper_main_second_delay.tsv` holds this delay unrounded; it is the scores file that
  `../multi_latency_20261225/eval/late_outputs.py` wrote as its second argument on 2026-12-27. `paper_main_scores.py` checks it against
  the two decimals of `late_outputs.tsv`. If a model is evaluated again, run `late_outputs.py` again and replace the file.
- Every number in the two tables comes from these scripts. The numbers in the running text of results.tex and analysis.tex were
  copied by hand from `data/paper_main_paired/*.txt` and `data/paper_main_scores.tsv`; after a new run, check them again.
- Not from these files (taken from the wiki page `2026-12-36-models-four-latencies.md`): the first-count gains of analysis
  paragraph 1 (+7.0 / +7.6 / +5.8), the timing with labels instead of a detector, the thanks-only turns and the silent talks.
