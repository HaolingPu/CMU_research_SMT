# pipeline_figures: the two pipeline figures of the paper

Asked by Haoling, 2026-12-27: paper-ready figures of the data pipeline and of the Future Consensus timing.

The pictures are TikZ and live in the paper repo, so Overleaf compiles them with the paper's fonts:

| figure | picture | wrapper with the caption | width |
|---|---|---|---|
| Future Consensus timing (`fig:overview`) | `~/Desktop/research/paper_draft/figures/overview_tikz.tex` | `figures/overview.tex` (`figure*`) | 455 pt = `\textwidth` |
| Building the hard rows (`fig:data`) | `~/Desktop/research/paper_draft/figures/data_pipeline_tikz.tex` | `figures/data_pipeline.tex` (`figure`) | 219 pt = `\columnwidth` |

This folder only builds them stand-alone, to look at them or to put them on slides:

```bash
bash build.sh     # -> overview.pdf / .png, data_pipeline.pdf / .png (300 dpi)
```

- `*_standalone.tex` repeat the macros the pictures need (`\method`, `\zh`, the counts of `main.tex`). When a count or the method name changes in `main.tex`, change it here too.
- What the pictures show is the pipeline of 2026-12-27: timing without detection (the row brings its word, two meanings and cue), 6 natural futures and 2 per meaning, ratio vote, set `v6f5sR13Cpnd` (10,000 rows). Sources: `data_synthesis/wiki/concepts/timing-pipeline.md`, `data_synthesis/wiki/CURRENT_STATE.md` section 3.
- The example sentence of the first figure is constructed, not timing output.
