"""Quality against delay for the paper's Chinese results: one line per model through its four chunk lengths (0.96 / 1.92 / 2.88 / 3.84 s), the two public systems as single dark points. Up and to the left is better.
quality_latency_hard     the six timing methods trained on the hard rows
quality_latency_natural  the six timing methods trained on natural speech; every panel has the axes of quality_latency_hard
quality_latency_ours     our method trained on the hard rows and on natural speech: term accuracy on the three hard sets with the 95 % interval over the items, Gemma on the three talk sets
Rows of the first two pictures: Gemma on the three hard sets, term accuracy on the same sets, Gemma on the three talk sets.
Reads data/paper_main_scores.tsv (paper_main_scores.py). Writes <name>.pdf into the paper's figures/ folder (6.3 in = \\textwidth of acl.sty, TrueType fonts) and figures/paper_main_<name>.png here, to look at.
usage: python3 paper_main_scores.py && python3 paper_main_figures.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_FIGURES = HERE.parents[1] / "paper_draft/figures"
INK = "#191919"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman"], "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})   # 42 = TrueType, no Type 3 fonts in the PDF
STYLES = {"consensus": ("Ours", "#c2410c", "o", 2.0, 5.0), "wordalign": ("Word-align", "#15803d", "^", 1.0, 4.4), "hibikilag0": ("Hibiki lag 0", "#38a3d1", "D", 1.0, 3.6),
          "hibiki": ("Hibiki lag 2", "#1d4ed8", "s", 1.0, 3.9), "east": ("EAST", "#b8860b", "v", 1.0, 4.4), "mustc": ("Simul-MuST-C", "#a855f7", "P", 1.0, 4.6)}   # name, color, marker, line width, marker size
HARD = {f"r13ndx4_{method}": style for method, style in STYLES.items()}
NATURAL = {("nat10ndx4_" if method == "consensus" else "nat10x4_") + method: style for method, style in STYLES.items()}
OURS_TWO = {"r13ndx4_consensus": ("Ours, trained on the hard rows", "#c2410c", "o", 2.0, 5.0), "nat10ndx4_consensus": ("Ours, trained on natural speech", "#6b7280", "^", 1.4, 5.0)}
GEMMA_ON_HARD_SETS = ("gemma", "Gemma", ("hard_real", "hard_synthesized", "hard_real_guess"))
TERM_ACCURACY = ("term_accuracy", "Term accuracy (%)", ("hard_real", "hard_synthesized", "hard_real_guess"))
GEMMA_ON_TALKS = ("gemma", "Gemma", ("acl", "ted", "realsi"))
FIGURES = {"quality_latency_hard": (HARD, (GEMMA_ON_HARD_SETS, TERM_ACCURACY, GEMMA_ON_TALKS), 4.9), "quality_latency_natural": (NATURAL, (GEMMA_ON_HARD_SETS, TERM_ACCURACY, GEMMA_ON_TALKS), 4.9),
           "quality_latency_ours": (OURS_TWO, (TERM_ACCURACY, GEMMA_ON_TALKS), 3.5)}   # models, rows of panels, height in inches
PUBLIC = {"babelfish_simulst": ("Babelfish-SimulST (public)", "*", 8.5), "hy_simulmt": ("Hy-SimulMT (public)", "X", 5.6)}   # name, marker, size; both in dark ink
SET_NAMES = {"hard_real": "Real-speech hard set", "hard_synthesized": "Synthesized hard set", "hard_real_guess": "May-guess set", "acl": "ACL 60/60", "ted": "Simul-tst COMMON", "realsi": "RealSI"}
SHOWN_DELAY = 6   # s; a point beyond it is not drawn and is printed, for the caption

points = {}   # (test set, metric, model) -> chunk -> (delay, value, half width of the 95 % interval)
for row in csv.DictReader(open(HERE / "data/paper_main_scores.tsv", encoding="utf-8"), delimiter="\t"):
    if row["metric"] in ("gemma", "term_accuracy"):
        points.setdefault((row["test_set"], row["metric"], row["model"]), {})[row["chunk_s"]] = (float(row["delay_s"]), float(row["value"]), float(row["half_width"]))
    else:
        continue   # the other metrics are in the appendix tables

for file_name, (models, rows, height) in FIGURES.items():
    with_intervals = file_name == "quality_latency_ours"
    canvas, grid = plt.subplots(len(rows), 3, figsize=(6.3, height), layout="constrained")
    for row_index, (metric, metric_name, test_sets) in enumerate(rows):
        for axes, test_set in zip(grid[row_index], test_sets):
            on_hard_set = test_set.startswith("hard")
            same_axes = models if with_intervals else HARD | NATURAL
            inside = [point for model in same_axes for point in points[test_set, metric, model].values() if point[0] <= SHOWN_DELAY]
            for model, (name, color, marker, line_width, marker_size) in models.items():
                four = [point for _, point in sorted(points[test_set, metric, model].items())]
                assert len(four) == 4, f"STOP: {len(four)} chunk lengths for {model} {test_set} {metric}"
                shown = [point if point[0] <= SHOWN_DELAY else (float("nan"),) * 3 for point in four]   # nan breaks the line there
                axes.plot([point[0] for point in shown], [point[1] for point in shown], marker=marker, color=color, linewidth=line_width, markersize=marker_size, markeredgecolor="white", markeredgewidth=0.5,
                          zorder=3 + line_width, label=name)   # the thicker line (ours, trained on the hard rows) lies on top
                if with_intervals and on_hard_set:
                    axes.errorbar([point[0] for point in shown], [point[1] for point in shown], yerr=[point[2] for point in shown], fmt="none", ecolor=color, elinewidth=0.8, alpha=0.6, zorder=2)
                    inside += [(delay, value + sign * half_width, 0.0) for delay, value, half_width in shown for sign in (-1, 1)]
                else:
                    pass   # six lines with intervals cannot be read; the sentences of one talk are not independent
                for chunk, (delay, value, _) in sorted(points[test_set, metric, model].items()):
                    if delay > SHOWN_DELAY:
                        print(f"{file_name}: not drawn, {SET_NAMES[test_set]}, {name}, chunk {chunk} s: delay {delay:.2f} s, {metric_name} {value:.1f}")
                    else:
                        continue   # drawn
            for system, (name, marker, marker_size) in PUBLIC.items():
                (delay, value, half_width), = points[test_set, metric, system].values()
                axes.plot([delay], [value], marker=marker, color=INK, linestyle="none", markersize=marker_size, markeredgecolor="white", markeredgewidth=0.5, zorder=6, label=name)
                inside.append((delay, value, half_width))
                if with_intervals and on_hard_set:
                    axes.errorbar([delay], [value], yerr=[half_width], fmt="none", ecolor=INK, elinewidth=0.8, alpha=0.45, zorder=2)
                    inside += [(delay, value + sign * half_width, 0.0) for sign in (-1, 1)]
                else:
                    pass   # as for the lines
            lowest, highest = min(point[1] for point in inside), max(point[1] for point in inside)
            axes.set_xlim(1, max(point[0] for point in inside) + 0.2)
            axes.set_ylim(lowest - 0.07 * (highest - lowest), highest + 0.07 * (highest - lowest))
            axes.grid(color="#e5e5e5", linewidth=0.5)
            axes.spines[["top", "right"]].set_visible(False)
            axes.tick_params(length=2, width=0.5, labelsize=7.5, pad=2)
            if row_index > 0 and rows[row_index - 1][2] == test_sets:
                pass   # the row above has the same test sets and their names
            else:
                axes.set_title(SET_NAMES[test_set], fontsize=8.5, pad=4)
            if row_index + 1 < len(rows) and rows[row_index + 1][2] == test_sets:
                axes.tick_params(labelbottom=False)   # the row below has the same test sets, the same delays and the axis labels
            else:
                axes.set_xlabel("Delay (s)", labelpad=2)
        grid[row_index][0].set_ylabel(metric_name, labelpad=3)
    handles, names = grid[0][0].get_legend_handles_labels()
    canvas.legend(handles, names, loc="outside upper center", ncol=2 if with_intervals else 4, frameon=False, fontsize=8, columnspacing=1.4, handlelength=2.2, handletextpad=0.5)
    canvas.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.02, wspace=0.02)
    canvas.savefig(PAPER_FIGURES / f"{file_name}.pdf")
    canvas.savefig(HERE / f"figures/paper_main_{file_name}.png", dpi=200)
    plt.close(canvas)
    print(file_name, "written")
