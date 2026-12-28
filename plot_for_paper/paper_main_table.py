"""The paper's main Chinese tables, written as LaTeX: one line per model, its four chunk lengths (0.96 / 1.92 / 2.88 / 3.84 s) side by side; the six timing methods trained on the hard rows, the six trained on natural speech, the two public systems.
tab:main-zh        the real-speech and the synthesized hard set: Gemma, term accuracy, delay
tab:main-zh-talks  the three talk sets: Gemma, delay
Reads data/paper_main_scores.tsv (paper_main_scores.py) and writes tables/main_zh.tex (the two hard sets, main text) and tables/main_zh_talks.tex (the talks, appendix) of the paper draft. No number is typed here: a missing model, test set or chunk length stops the script.
usage: python3 paper_main_scores.py && python3 paper_main_table.py"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_TABLES = HERE.parents[1] / "paper_draft/tables"
CHUNKS = ("0.96", "1.92", "2.88", "3.84")
METHODS = {"consensus": r"\method", "wordalign": "Word-align", "hibikilag0": "Hibiki lag 0", "hibiki": "Hibiki lag 2", "east": "EAST", "mustc": "Simul-MuST-C"}
BLOCKS = {"Trained on the hard rows": {f"r13ndx4_{method}": name for method, name in METHODS.items()},
          "Trained on natural speech": {("nat10ndx4_" if method == "consensus" else "nat10x4_") + method: name for method, name in METHODS.items()}}
PUBLIC = {"babelfish_simulst": "Babelfish-SimulST", "hy_simulmt": "Hy-SimulMT"}
COLUMN_HEADS = {"gemma": r"Gemma $\uparrow$", "term_accuracy": r"Term accuracy (\%) $\uparrow$", "delay": r"Delay (s) $\downarrow$"}

scores = {}   # (test set, model, metric) -> chunk -> (value, half width of the 95 % interval, delay in s)
for row in csv.DictReader(open(HERE / "data/paper_main_scores.tsv", encoding="utf-8"), delimiter="\t"):
    if row["metric"] in ("gemma", "term_accuracy"):
        scores.setdefault((row["test_set"], row["model"], row["metric"]), {})[row["chunk_s"]] = (float(row["value"]), float(row["half_width"]), float(row["delay_s"]))
    else:
        continue   # the other metrics are in the appendix tables

half_widths = {}   # (test set, metric) -> "lowest--highest" half width over the 12 trained models and four chunk lengths
for test_set in ("hard_real", "hard_synthesized"):
    for metric in ("gemma", "term_accuracy"):
        found = [scores[test_set, model, metric][chunk][1] for models in BLOCKS.values() for model in models for chunk in CHUNKS]
        half_widths[test_set, metric] = f"{min(found):.1f}--{max(found):.1f}"

TABLES = (
    ("main_zh.tex", "tab:main-zh", (("hard_real", r"Real-speech hard set (\nRealHard{} items)"), ("hard_synthesized", r"Synthesized hard set (\nSynHard{} items)")), ("gemma", "term_accuracy", "delay"),
     r"English$\rightarrow$Chinese, the two hard test sets: Gemma score, term accuracy and delay of every model at its four chunk lengths (0.96 to 3.84\,s). "
     r"Delay is YAAL on the speech only; an output that starts after the speech has ended counts with the whole length of the speech. "
     r"A longer chunk also raises the delay, so models are compared at equal delay (Figure~\ref{fig:quality-latency}), not line by line. "
     f"The 95\\% intervals over the test items have half widths of {half_widths['hard_real', 'gemma']} (Gemma) and {half_widths['hard_real', 'term_accuracy']} (term accuracy) on the real-speech set "
     f"and of {half_widths['hard_synthesized', 'gemma']} and {half_widths['hard_synthesized', 'term_accuracy']} on the synthesized set; every model is trained once, and the intervals do not cover the training seed. "
     r"The public systems have one setting each. The may-guess set, the talks (Table~\ref{tab:main-zh-talks}) and the other metrics are in Appendix~\ref{app:full-metrics}."),
    ("main_zh_talks.tex", "tab:main-zh-talks", (("acl", "ACL 60/60"), ("ted", "Simul-tst COMMON"), ("realsi", "RealSI")), ("gemma", "delay"),
     r"English$\rightarrow$Chinese, the three talk sets: Gemma score and delay (LongYAAL) of every model at its four chunk lengths. "
     r"Delays far above the chunk length come from single talks; in those we read, the model falls silent for long stretches or repeats one phrase (\S\ref{sec:analysis}). "
     r"The talks may be part of the training data of the public systems; we did not check. "
     r"\todo{Simul-tst COMMON is made from MuST-C and may leave the paper; drop its columns then.}"),
)

for file_name, label, test_sets, columns, caption in TABLES:
    lines = ["% Written by CMU_research_SMT/plot_for_paper/paper_main_table.py from data/paper_main_scores.tsv. Do not edit by hand: change the script and run it again.",
             "% Models: hard rows = r13ndx4_<method> (final hard set v6f5sR13Cpnd), natural speech = nat10ndx4_consensus and nat10x4_<method>; first training run (seed 42) of each."]
    groups = len(test_sets) * len(columns)
    numeric_columns = 4 * groups
    lines += [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{1.8pt}", r"\begin{tabular}{@{}l" + r"@{\hspace{5.5pt}}rrrr" * groups + r"@{}}", r"\toprule"]
    lines.append(" & " + " & ".join(f"\\multicolumn{{{4 * len(columns)}}}{{c}}{{{set_name}}}" for _, set_name in test_sets) + r" \\")
    lines.append("".join(f"\\cmidrule(l{{4pt}}r{{1pt}}){{{2 + 4 * len(columns) * index}-{1 + 4 * len(columns) * (index + 1)}}}" for index in range(len(test_sets))))
    lines.append(" & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{COLUMN_HEADS[column]}}}" for _ in test_sets for column in columns) + r" \\")
    lines.append("".join(f"\\cmidrule(l{{4pt}}r{{1pt}}){{{2 + 4 * index}-{5 + 4 * index}}}" for index in range(groups)))
    lines.append("Chunk (s)" + (" & " + " & ".join(CHUNKS)) * groups + r" \\")
    for block_name, models in BLOCKS.items():
        lines += [r"\midrule", f"\\multicolumn{{{1 + numeric_columns}}}{{@{{}}l}}{{\\emph{{{block_name}}}}} \\\\"]
        for model, shown_name in models.items():
            cells = []
            for test_set, _ in test_sets:
                for column in columns:
                    for chunk in CHUNKS:
                        assert (test_set, model, "gemma") in scores and chunk in scores[test_set, model, "gemma"], f"STOP: no score for {model} on {test_set} at {chunk} s"
                        if column == "delay":
                            cells.append(f"{scores[test_set, model, 'gemma'][chunk][2]:.2f}")
                        else:
                            assert chunk in scores[test_set, model, column], f"STOP: no {column} for {model} on {test_set} at {chunk} s"
                            assert scores[test_set, model, column][chunk][2] == scores[test_set, model, "gemma"][chunk][2], f"STOP: two delays for {model} on {test_set} at {chunk} s"
                            cells.append(f"{scores[test_set, model, column][chunk][0]:.1f}")
            assert len(cells) == numeric_columns, f"STOP: {len(cells)} cells for {model}"
            lines.append(f"{shown_name} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", f"\\multicolumn{{{1 + numeric_columns}}}{{@{{}}l}}{{\\emph{{Public systems, run as shipped (one setting each)}}}} \\\\"]
    for system, shown_name in PUBLIC.items():
        cells = []
        for test_set, _ in test_sets:
            for column in columns:
                (value, _, delay), = scores[test_set, system, "gemma" if column == "delay" else column].values()   # exactly one setting
                cells.append(f"\\multicolumn{{4}}{{c}}{{{delay:.2f}}}" if column == "delay" else f"\\multicolumn{{4}}{{c}}{{{value:.1f}}}")
        assert len(cells) == groups, f"STOP: {len(cells)} cells for {system}"
        lines.append(f"{shown_name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table*}", ""]
    (PAPER_TABLES / file_name).write_text("\n".join(lines), encoding="utf-8")
    print(f"{PAPER_TABLES / file_name}: {sum(len(models) for models in BLOCKS.values())} trained models and {len(PUBLIC)} public systems")
