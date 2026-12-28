# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.*"]
# ///
"""Quality against delay for the paper: one point per model, up and to the left is better. Reads data/scores_zh.tsv (collect.py), writes figures/*.pdf (for LaTeX) and *.png (to look at).

A model with several settings in the data (chunk length, extra wait) becomes one line through its points. usage: uv run plot.py"""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
TEXT_WIDTH_IN = 6.30   # \textwidth of acl.sty
INK, SECOND_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OURS, BASELINE, PUBLISHED = "#257de0", "#f47230", "#00b894"   # one color per group of models, one marker per model


@dataclass(frozen=True)
class Model:
    label: str
    color: str
    marker: str
    size: float
    filled: bool   # trained on the hard data


@dataclass(frozen=True)
class Point:
    delay_s: float
    value: float
    half_width: float   # of the 95 % interval, 0 = unknown


@dataclass(frozen=True)
class Figure:
    models: tuple[str, ...]
    panels: tuple[tuple[str, str] | None, ...]   # (test set, metric) in rows of three, None = the legend


MODELS = {   # drawn from the last to the first: the filled star lies under the open markers and hides none
    "ours_natural": Model("Ours, natural data", OURS, "o", 4.6, False),
    "ours_natural_waits": Model("Ours, natural data, made to wait", OURS, "o", 3.6, False),
    "hibiki_lag2": Model("Hibiki, lag 2", BASELINE, "s", 4.2, False),
    "hibiki_lag0": Model("Hibiki, lag 0", BASELINE, "D", 3.7, False),
    "word_alignment": Model("Word alignment", BASELINE, "^", 4.6, False),
    "simul_must_c": Model("Simul-MuST-C", BASELINE, "v", 4.6, False),
    "east": Model("EAST", BASELINE, "p", 5, False),
    "babelfish": Model("Babelfish-SimulST", PUBLISHED, "x", 4.8, False),
    "hy_simulmt": Model("Hy-SimulMT", PUBLISHED, "+", 6.2, False),
    "ours_hard": Model("Ours, hard data", OURS, "*", 10.5, True),
}
LEGEND_GROUPS = {
    "Ours": ("ours_hard", "ours_natural", "ours_natural_waits"), "Other timing methods, natural data": ("hibiki_lag2", "hibiki_lag0", "word_alignment", "simul_must_c", "east"),
    "Published models": ("babelfish", "hy_simulmt"),
}
SETS = {"hard_real": "Hard, real speech", "hard_synthesized": "Hard, synthesized", "acl": "ACL 60/60", "ted": "Simul-tst-COMMON", "realsi": "RealSI"}
TALKS = ("acl", "ted", "realsi")
METRICS = {"term_accuracy": "Term accuracy (%)", "gemma": "Gemma judge (0–100)", "metricx": "MetricX-24 (axis reversed)", "xcomet": "XCOMET-XL", "bleu": "BLEU"}
LOWER_IS_BETTER = ("metricx",)   # the axis is turned over, so that up is better in every panel
ALL_MODELS = tuple(name for name in MODELS if name != "ours_natural_waits")
FIGURES = {
    "main_term_accuracy_and_talks": Figure(ALL_MODELS, (("hard_real", "term_accuracy"), ("hard_synthesized", "term_accuracy"), None, ("acl", "gemma"), ("ted", "gemma"), ("realsi", "gemma"))),
    "only_waiting_longer": Figure(("ours_hard", "ours_natural_waits", "hibiki_lag2"), (("hard_real", "term_accuracy"), ("hard_synthesized", "term_accuracy"), None)),
    **{f"all_sets_{metric}": Figure(ALL_MODELS, (("hard_real", metric), ("hard_synthesized", metric), None, *((talk, metric) for talk in TALKS))) for metric in ("gemma", "metricx", "xcomet", "bleu")},
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": INK, "axes.labelcolor": SECOND_INK,
    "xtick.color": SECOND_INK, "ytick.color": SECOND_INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,   # TrueType, no Type 3 fonts
})


def read_points() -> dict[tuple[str, str, str], list[Point]]:
    """(test set, metric, model) -> its points, the fastest setting first"""
    points = defaultdict(list)
    for row in sorted(csv.DictReader(open(HERE / "data/scores_zh.tsv", encoding="utf-8"), delimiter="\t"), key=lambda row: (float(row["chunk_s"]), float(row["extra_wait_s"]))):
        points[row["test_set"], row["metric"], row["model"]].append(Point(float(row["delay_s"]), float(row["value"]), float(row["half_width"] or 0)))
    unknown = {name for _, _, name in points} - set(MODELS)
    assert not unknown, f"add a line to MODELS and LEGEND_GROUPS for {unknown}"
    return points


def marker_style(model: Model) -> dict[str, str | float]:
    if model.filled:
        face, edge, edge_width = model.color, "white", 0.6
    else:
        face, edge, edge_width = "none", model.color, 1.0
    return {"color": model.color, "marker": model.marker, "markersize": model.size, "markerfacecolor": face, "markeredgecolor": edge, "markeredgewidth": edge_width}


def draw_panel(axes: plt.Axes, test_set: str, metric: str, models: tuple[str, ...], points: dict[tuple[str, str, str], list[Point]]) -> None:
    for name in reversed([name for name in MODELS if name in models]):
        line = points[test_set, metric, name]
        assert line, f"no {metric} of {name} on {test_set}"
        delays, values = [point.delay_s for point in line], [point.value for point in line]
        axes.errorbar(delays, values, yerr=[point.half_width for point in line], fmt="none", ecolor=MODELS[name].color, elinewidth=0.6, alpha=0.35)
        axes.plot(delays, values, linewidth=1.1, **marker_style(MODELS[name]))
    if metric in LOWER_IS_BETTER:
        axes.yaxis.set_inverted(True)
    else:
        pass   # up is better already
    if test_set in TALKS:
        axes.set_xlabel("LongYAAL (s)", labelpad=2)
    else:
        axes.set_xlabel("YAAL (s)", labelpad=2)
    same_axis = [point.delay_s for (other_set, _, name), line in points.items() if (other_set in TALKS) == (test_set in TALKS) and name in models for point in line]
    axes.set_xlim(min(same_axis) - 0.3, max(same_axis) + 0.3)   # one range for the talks, one for the hard sets
    axes.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    axes.margins(y=0.08)
    axes.set_title(SETS[test_set], pad=4)
    axes.set_ylabel(METRICS[metric], labelpad=2)


def draw_legend(axes: plt.Axes, models: tuple[str, ...]) -> None:
    axes.axis("off")
    height, step = 1.0, 0.072
    for heading, names in LEGEND_GROUPS.items():
        shown = [name for name in names if name in models]
        if not shown:
            continue
        else:
            axes.text(-0.12, height, heading, transform=axes.transAxes, va="center", fontsize=8, color=SECOND_INK)
        for name in shown:
            height -= step
            axes.add_line(Line2D([-0.07], [height], transform=axes.transAxes, clip_on=False, linestyle="none", **marker_style(MODELS[name])))
            axes.text(-0.005, height, MODELS[name].label, transform=axes.transAxes, va="center", fontsize=8)
        height -= 1.35 * step


def main() -> None:
    points = read_points()
    for file_name, figure in FIGURES.items():
        rows = len(figure.panels) // 3
        canvas, grid = plt.subplots(rows, 3, figsize=(TEXT_WIDTH_IN, 2.3 * rows), layout="constrained")
        for axes, panel in zip(grid.flat, figure.panels, strict=True):
            if panel is None:
                draw_legend(axes, figure.models)
            else:
                draw_panel(axes, *panel, figure.models, points)
        for ending in ("pdf", "png"):
            canvas.savefig(HERE / f"figures/{file_name}.{ending}", dpi=300)
        plt.close(canvas)
        print(f"figures/{file_name}.pdf: {len(figure.panels) - 1} panels, {len(figure.models)} models")


if __name__ == "__main__":
    main()
