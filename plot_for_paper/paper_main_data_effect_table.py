"""What the hard rows add for each timing method, as a LaTeX table: term accuracy of the model trained on the hard rows minus the same method trained on natural speech, at equal delay, item by item (mean and 95 % half width over the items).
Reads data/paper_main_paired/r13ndx4_<method>__minus__<natural model>.txt (paper_main_paired.sh, which runs ../multi_latency_20261225/eval/paired_two.py) and writes tables/ablation.tex of the paper draft.
A cell is empty when the natural model has no delay as long as that point of the hard-rows model. No number is typed here.
usage: python3 paper_main_scores.py && bash paper_main_paired.sh && python3 paper_main_data_effect_table.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER_TABLE = HERE.parents[1] / "paper_draft/tables/ablation.tex"
METHODS = {"consensus": r"\method", "wordalign": "Word-align", "hibikilag0": "Hibiki lag 0", "hibiki": "Hibiki lag 2", "east": "EAST", "mustc": "Simul-MuST-C"}
TEST_SETS = {"hard_real": r"Real-speech hard set (\nRealHard{} items)", "hard_synthesized": r"Synthesized hard set (\nSynHard{} items)"}
SHOWN_CHUNKS = ("0.96", "1.92", "2.88")   # at 3.84 s no natural model is as slow as its hard-rows version: checked below

lines = ["% Written by CMU_research_SMT/plot_for_paper/paper_main_data_effect_table.py from data/paper_main_paired/*.txt. Do not edit by hand: change the script and run it again.",
         "% Models: r13ndx4_<method> minus nat10ndx4_consensus / nat10x4_<method>; term accuracy by the two blind Sonnet readers; same delay = the natural model on the line between its two neighbouring chunk lengths.",
         r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Chunk of the hard-rows model (s)} \\", r"\cmidrule(l){2-4}", " & " + " & ".join(SHOWN_CHUNKS) + r" \\"]
for test_set, set_name in TEST_SETS.items():
    lines += [r"\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{set_name}}}}} \\\\"]
    for method, shown_name in METHODS.items():
        natural_model = ("nat10ndx4_" if method == "consensus" else "nat10x4_") + method
        report = (HERE / f"data/paper_main_paired/r13ndx4_{method}__minus__{natural_model}.txt").read_text(encoding="utf-8").split("\n")
        heading = next(index for index, line in enumerate(report) if line.startswith(f"## {test_set}:"))
        term_line = next(index for index in range(heading, len(report)) if report[index].startswith("term, Sonnet"))
        assert "same delay" in report[term_line + 1], f"STOP: no same-delay line for {method} on {test_set}"
        four = [cell.strip() for cell in report[term_line + 1].split("same delay")[1].split("|")]
        assert len(four) == 4 and four[3] == "no such delay", f"STOP: {method} on {test_set}: {four}"
        cells = []
        for cell in four[:3]:
            if cell == "no such delay":
                cells.append("--")
            else:
                mean, half_width = cell.rstrip("*").split("±")
                outside = cell.endswith("*")   # paired_two.py: the mean is beyond the 95 % half width, before rounding
                cells.append((f"$\\mathbf{{{mean.strip()}}}$" if outside else f"${mean.strip()}$") + f"{{\\scriptsize\\,$\\pm$\\,{half_width.strip()}}}")
        lines.append(f"{shown_name} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{What the hard rows add for each timing method: term accuracy of the model trained on the hard rows minus the same method trained on natural speech, at equal delay (points, mean and 95\% half width over the items; bold = outside the error). "
          r"A dash means that the natural model has no point as slow; this holds for every method at 3.84\,s chunks and for Hibiki lag 2 throughout. One training run per model.}",
          r"\label{tab:hard-vs-natural}", r"\end{table}", ""]
PAPER_TABLE.write_text("\n".join(lines), encoding="utf-8")
print(f"{PAPER_TABLE}: {len(METHODS)} methods on {len(TEST_SETS)} test sets")
