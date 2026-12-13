#!/usr/bin/env python3
"""RealSI en->zh (346 sentences, spontaneous speech from public videos in 10 domains): XCOMET-XL, MetricX-24 (reference
mode) and BLEU vs LongYAAL (CU) at chunk 960 / 1920 / 2880 / 3840 ms, all systems at turn-end weight 0.2.

Scores copied from BABEL /home/haolingp/slurm_runs/realsi_eval_20260926/ (2026-09-26): BLEU / XCOMET / LongYAAL from each
eval's segmentation_output/scores.tsv, MetricX from significance_report.txt (per-sentence mean). Same colors and markers
as plot_final_comparison.py. Writes out/realsi_20260930/realsi.{png,pdf} and realsi_scores.tsv.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHUNKS = (960, 1920, 2880, 3840)
# label, color, marker, then per chunk: (LongYAAL ms, BLEU, XCOMET, MetricX)
SYSTEMS = [
    ("Consensus v5 (ours)", "#d62728", "o",
     [(1692.8, 28.26, 0.7152, 3.7875), (2235.7, 28.20, 0.7283, 3.6748), (2746.3, 28.93, 0.7255, 3.6350),
      (3175.6, 28.77, 0.7301, 3.6117)]),
    ("Word-align, consensus utterances", "#8c564b", "D",
     [(1411.1, 26.63, 0.7050, 3.8359), (1985.4, 28.70, 0.7396, 3.4065), (2390.8, 29.47, 0.7450, 3.2202),
      (2940.6, 29.18, 0.7413, 3.2628)]),
    ("Hibiki (Qwen3.6), consensus utterances", "#1f77b4", "s",
     [(1862.5, 26.62, 0.7044, 3.8965), (2298.3, 27.07, 0.7331, 3.5283), (2699.4, 27.79, 0.7263, 3.4789),
      (3211.8, 27.33, 0.7344, 3.6001)]),
]
PANELS = [(2, "XCOMET-XL (higher is better)"), (3, "MetricX-24, reference mode (lower is better)"),
          (1, "BLEU (zh)")]


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "out" / "realsi_20260930"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, (column, title) in zip(axes, PANELS):
        for label, color, marker, points in SYSTEMS:
            axis.plot([p[0] for p in points], [p[column] for p in points], color=color, marker=marker, linewidth=1.8,
                      markersize=6, label=label)
            for chunk, point in zip(CHUNKS, points):
                axis.annotate(str(chunk), (point[0], point[column]), textcoords="offset points", xytext=(4, 4),
                              fontsize=7, color=color)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("LongYAAL (CU) [ms]")
        axis.grid(alpha=0.3)
    axes[1].invert_yaxis()  # lower MetricX is better: keep "better" at the top in every panel
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    figure.suptitle("RealSI en→zh (346 sentences, spontaneous speech), turn-end weight 0.2; "
                    "labels = chunk size in ms (MetricX axis inverted: up is better)", fontsize=11)
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    for suffix in (".png", ".pdf"):
        figure.savefig(out_dir / f"realsi{suffix}", dpi=160, bbox_inches="tight")
    with open(out_dir / "realsi_scores.tsv", "w", encoding="utf-8") as handle:
        handle.write("system\tchunk_ms\tLongYAAL_CU\tBLEU\tXCOMET\tMetricX_ref\n")
        for label, _, _, points in SYSTEMS:
            for chunk, (latency, bleu, xcomet, metricx) in zip(CHUNKS, points):
                handle.write(f"{label}\t{chunk}\t{latency}\t{bleu}\t{xcomet}\t{metricx}\n")
    print(f"wrote {out_dir / 'realsi.png'}")


if __name__ == "__main__":
    main()
