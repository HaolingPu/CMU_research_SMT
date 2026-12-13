#!/usr/bin/env python3
"""Future-aware ambiguity test set (181 utterances, Haoling's own test set): sense outcome and quality vs latency.

Reads faa_scores.tsv written by BABEL slurm_runs/faa_eval_20261003/report.py. Copy it first:
    scp babel:/home/haolingp/slurm_runs/faa_eval_20261003/faa_scores.tsv out/future_aware_20261003/

Panels: (a) first sense word correct vs YAAL, (b) XCOMET-XL vs YAAL, (c) share of sense words written before the
disambiguating cue was heard (guessing) vs YAAL, (d) correct / wrong / no sense word, averaged over the four chunk sizes,
with a 95 % binomial interval on the correct share (n = 181 per chunk). Points = chunk 960 / 1920 / 2880 / 3840 ms.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "future_aware_20261003"
N_ITEMS = 181
SEGS = ("960", "1920", "2880", "3840")
# (label, system in faa_scores.tsv, color, line style, marker, alpha); random multiplier 1-12 models only (Haoling
# 2026-10-04: the multiplier-1 lines made the figure too busy).
SYSTEMS = [
    ("Consensus (v5 + English terms), even mix", "v5latin_even3src", "#d62728", "-", "o", 1.0),
    ("Hibiki (Qwen3.6), same utterances", "hibiki_even3src", "#1f77b4", "-", "s", 1.0),
    ("Word-align, same utterances", "wordalign_even3src", "#8c564b", "-", "D", 1.0),
    ("Consensus v5, audiobook only (old)", "consensus_v5", "#d62728", "--", "o", 0.4),
    ("Hibiki, audiobook only (old)", "hibiki_matched", "#1f77b4", "--", "s", 0.4),
    ("Word-align, audiobook only (old)", "wordalign_matched", "#8c564b", "--", "D", 0.4),
]
PANELS = (("sense_correct", "First sense word correct (share)"), ("xcomet_mean", "XCOMET-XL"),
          ("before_cue", "Sense word written before the cue (share)"))

rows = list(csv.DictReader((OUT / "faa_scores.tsv").open(encoding="utf-8"), delimiter="\t"))
table = {(r["system"], r["seg"]): r for r in rows}

figure, axes = plt.subplots(2, 2, figsize=(13, 9.5))
for axis, (column, title) in zip((axes[0][0], axes[0][1], axes[1][0]), PANELS):
    for label, system, color, style, marker, alpha in SYSTEMS:
        points = [table[(system, seg)] for seg in SEGS]
        axis.plot([float(p["YAAL_CU"]) for p in points], [float(p[column]) for p in points], color=color, linestyle=style,
                  marker=marker, linewidth=1.8, markersize=6, alpha=alpha, label=label)
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("YAAL (CU) [ms]")
    axis.grid(alpha=0.3)

axis = axes[1][1]
names, correct, wrong, none, half_widths = [], [], [], [], []
for label, system, color, style, marker, alpha in SYSTEMS:
    points = [table[(system, seg)] for seg in SEGS]
    share = {kind: sum(float(p[f"sense_{kind}"]) for p in points) / len(points) for kind in ("correct", "wrong", "none")}
    names.append(label)
    correct.append(share["correct"])
    wrong.append(share["wrong"])
    none.append(share["none"])
    # Binomial 95 % interval of a share over the 181 items (the four chunk sizes reuse the same items).
    half_widths.append(1.96 * (share["correct"] * (1 - share["correct"]) / N_ITEMS) ** 0.5)
positions = range(len(names))
axis.barh(positions, correct, color="#2ca02c", label="correct sense", xerr=half_widths, capsize=3)
axis.barh(positions, wrong, left=correct, color="#d62728", alpha=0.75, label="wrong sense")
axis.barh(positions, none, left=[c + w for c, w in zip(correct, wrong)], color="#bbbbbb", label="no sense word")
for position, value in zip(positions, correct):
    axis.text(0.01, position, f"{value:.3f}", va="center", fontsize=8, color="white")
axis.set_yticks(list(positions))
axis.set_yticklabels(names, fontsize=8)
axis.invert_yaxis()
axis.set_xlim(0, 1)
axis.set_xlabel("share of 181 items (mean of 4 chunks); bar = 95 % CI")
axis.set_title("Sense outcome per system", fontsize=10)
axis.legend(fontsize=8, loc="lower right")

handles, labels = axes[0][0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))
figure.suptitle("Future-aware ambiguity test set (181 utterances, MOSS-TTS audio): points = chunk 960 / 1920 / 2880 / 3840 ms",
                fontsize=11)
figure.tight_layout(rect=(0, 0.08, 1, 0.97))
for suffix in (".png", ".pdf"):
    figure.savefig(OUT / f"future_aware{suffix}", dpi=160, bbox_inches="tight")
print(f"wrote {OUT / 'future_aware.png'}")
