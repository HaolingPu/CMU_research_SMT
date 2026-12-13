#!/usr/bin/env python3
"""In-domain check on three GigaSpeech sources (2026-10-04): reference-free quality vs YAAL for the three even-mix models.

Reads indomain3src_scores.tsv written by BABEL slurm_runs/gigaspeech_indomain3src_20261004/report.py. Copy it first:
    scp babel:/home/haolingp/slurm_runs/gigaspeech_indomain3src_20261004/indomain3src_scores.tsv out/indomain3src_20261004/

Grid: rows = XCOMET-XL QE (higher better) / MetricX-24 QE (lower better), columns = audiobook / podcast / YouTube, 300
held-out utterances each. Points = chunk 960 / 1920 / 2880 / 3840 ms. The offline Qwen3-30B whole-utterance translation
of the same utterances is a dashed reference line.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "indomain3src_20261004"
SEGS = ("960", "1920", "2880", "3840")
SOURCES = {"AUD": "audiobook", "POD": "podcast", "YOU": "YouTube"}
METRICS = {"xcomet_qe": "XCOMET-XL QE (higher better)", "metricx_qe": "MetricX-24 QE (lower better)"}
# Offline Qwen3-30B translation of the same utterances, from report.txt.
OFFLINE = {"xcomet_qe": {"AUD": 0.5739, "POD": 0.7265, "YOU": 0.7111}, "metricx_qe": {"AUD": 3.605, "POD": 2.730, "YOU": 2.875}}
SYSTEMS = [
    ("Consensus (v5 + English terms)", "consensus", "#d62728", "o"),
    ("Hibiki (Qwen3.6)", "hibiki", "#1f77b4", "s"),
    ("Word-align", "wordalign", "#8c564b", "D"),
]

rows = list(csv.DictReader((OUT / "indomain3src_scores.tsv").open(encoding="utf-8"), delimiter="\t"))
table = {(r["model"], r["source"], r["seg"]): r for r in rows}

figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for row, (metric, metric_label) in enumerate(METRICS.items()):
    for column, (source, source_label) in enumerate(SOURCES.items()):
        axis = axes[row][column]
        for label, model, color, marker in SYSTEMS:
            points = [table[(model, source, seg)] for seg in SEGS]
            axis.plot([float(p["yaal_cu"]) for p in points], [float(p[metric]) for p in points], color=color,
                      marker=marker, linewidth=1.8, markersize=6, label=label)
        axis.axhline(OFFLINE[metric][source], color="#555555", linestyle="--", linewidth=1, label="offline Qwen3-30B translation")
        axis.set_title(f"{source_label}: {metric_label}", fontsize=10)
        axis.set_xlabel("YAAL (CU) [ms]")
        axis.grid(alpha=0.3)
handles, labels = axes[0][0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
figure.suptitle("In-domain held-out GigaSpeech (300 utterances per source, recordings unseen in training); "
                "models trained on the same 12,500 even-mix utterances; points = chunk 960 / 1920 / 2880 / 3840 ms", fontsize=10)
figure.tight_layout(rect=(0, 0.05, 1, 0.96))
for suffix in (".png", ".pdf"):
    figure.savefig(OUT / f"indomain3src{suffix}", dpi=160, bbox_inches="tight")
print(f"wrote {OUT / 'indomain3src.png'}")
