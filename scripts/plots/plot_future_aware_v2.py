#!/usr/bin/env python3
"""Future-aware ambiguity test set v2 (Haoling's 288 items: 181 far-cue + 107 near-cue, 2026-10-04): three metrics vs
latency for the three methods at 12.5k and 20k training rows.

Reads out/final_comparison_mix20k_20261005/faa_v2_subsets.tsv, written by BABEL
slurm_runs/faa_eval_v2sys_20261004/faa_v2_subsets.py. Copy it first:
    scp babel:/home/haolingp/slurm_runs/faa_eval_v2sys_20261004/faa_v2_subsets.tsv out/final_comparison_mix20k_20261005/

Grid: rows = all 288 sentences / the 107 near-cue sentences / the 181 far-cue sentences; columns = BLEU, XCOMET-XL, sense
accuracy. x = mean YAAL (CU) of that row's sentences. Points = chunk 960 / 1920 / 2880 / 3840 ms.
--trio 12.5k | 20k (2026-10-06, Haoling): one training size, the three methods, columns BLEU, XCOMET-XL and the hard-set v2.1
sense accuracy (5 unfair items removed; faa_v21_scores.tsv from faa_eval_v2sys_20261004/rescore_v21.py, copy it too)
-> future_aware_v2_trio<size>.png.
--sizes (2026-10-06, Haoling): both training sizes on one figure, 12.5k solid and 20k dashed, same three columns
-> future_aware_v2_12k_vs_20k.png.
--sizes-hibiki-paper (2026-10-07, Haoling): --sizes with Hibiki made consistent with the paper instead of the old Hibiki
-> future_aware_v2_12k_vs_20k_hbp.png (tables copied again: they now have the hibiki_paper_* rows).
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "final_comparison_mix20k_20261005"
SEGS = ("960", "1920", "2880", "3840")
SYSTEMS = [
    ("Consensus, 20k", "consensus_mix20k", "#d62728", "-", "o"),
    ("Hibiki (Qwen3.6), 20k", "hibiki_mix20k", "#1f77b4", "-", "s"),
    ("Word-align, 20k", "wordalign_mix20k", "#8c564b", "-", "D"),
    ("Consensus, 12.5k", "v5latin_even3src", "#d62728", "--", "o"),
    ("Hibiki (Qwen3.6), 12.5k", "hibiki_even3src", "#1f77b4", "--", "s"),
    ("Word-align, 12.5k", "wordalign_even3src", "#8c564b", "--", "D"),
]
ROWS = (("all", "All 288 sentences"), ("near", "107 near-cue sentences (cue 1-3 s after the ambiguous word)"),
        ("far", "181 far-cue sentences (cue ~6 s after the ambiguous word)"))
COLUMNS = (("BLEU", "BLEU (word overlap with the reference, 0-100)"),
           ("XCOMET_mean", "XCOMET-XL (neural quality score, 0-1)"),
           ("sense_correct", "Sense accuracy (share with the right word sense)"))
TRIOS = {
    "12.5k": [("Consensus", "v5latin_even3src", "#d62728", "-", "o"),
              ("Hibiki (Qwen3.6)", "hibiki_even3src", "#1f77b4", "-", "s"),
              ("Word-align", "wordalign_even3src", "#8c564b", "-", "D")],
    "20k": [("Consensus", "consensus_mix20k", "#d62728", "-", "o"),
            ("Hibiki (Qwen3.6)", "hibiki_mix20k", "#1f77b4", "-", "s"),
            ("Word-align", "wordalign_mix20k", "#8c564b", "-", "D")],
}
TRIO_COLUMNS = COLUMNS[:2] + (("sense_v21", "Sense accuracy (right word sense; v2.1, 5 unfair items removed)"),)
SIZES = ([(f"{label}, 12.5k", system, color, "-", marker) for label, system, color, _, marker in TRIOS["12.5k"]]
         + [(f"{label}, 20k", system, color, "--", marker) for label, system, color, _, marker in TRIOS["20k"]])
# The same figure with Hibiki made consistent with the paper (hibiki_paper_even3src / hibiki_paper_mix20k, 2026-10-06).
SIZES_HIBIKI_PAPER = [(label.replace("Hibiki (Qwen3.6)", "Hibiki (paper rule)"), system.replace("hibiki_", "hibiki_paper_"),
                       color, style, marker) for label, system, color, style, marker in SIZES]

parser = argparse.ArgumentParser()
parser.add_argument("--trio", choices=sorted(TRIOS))
parser.add_argument("--sizes", action="store_true")
parser.add_argument("--sizes-hibiki-paper", action="store_true")
args = parser.parse_args()
if args.trio:
    systems, columns, name = TRIOS[args.trio], TRIO_COLUMNS, f"future_aware_v2_trio{args.trio}"
elif args.sizes:
    systems, columns, name = SIZES, TRIO_COLUMNS, "future_aware_v2_12k_vs_20k"
elif args.sizes_hibiki_paper:
    systems, columns, name = SIZES_HIBIKI_PAPER, TRIO_COLUMNS, "future_aware_v2_12k_vs_20k_hbp"
else:
    systems, columns, name = SYSTEMS, COLUMNS, "future_aware_v2"
rows = list(csv.DictReader((OUT / "faa_v2_subsets.tsv").open(encoding="utf-8"), delimiter="\t"))
sense_v21 = {(r["system"], r["seg"], r["subset"]): r["sense_correct"]
             for r in csv.DictReader((OUT / "faa_v21_scores.tsv").open(encoding="utf-8"), delimiter="\t")}
for row in rows:
    row["sense_v21"] = sense_v21.get((row["system"], row["seg"], row["subset"]), "nan")
table = {(r["system"], r["seg"], r["subset"]): r for r in rows}

figure, axes = plt.subplots(3, len(columns), figsize=(6 * len(columns) - 1, 14))
for row_index, (subset, subset_label) in enumerate(ROWS):
    for column_index, (metric, metric_label) in enumerate(columns):
        axis = axes[row_index][column_index]
        for label, system, color, style, marker in systems:
            points = [table[(system, seg, subset)] for seg in SEGS]
            axis.plot([float(p["YAAL_CU"]) for p in points], [float(p[metric]) for p in points], color=color,
                      linestyle=style, marker=marker, linewidth=1.8, markersize=6, label=label)
        axis.set_title(f"{subset_label}\n{metric_label}", fontsize=9.5)
        axis.set_ylabel(metric_label.split(" (")[0] + " (higher is better)", fontsize=9)
        axis.set_xlabel("Latency: mean YAAL (ms, lower is faster)", fontsize=9)
        axis.grid(alpha=0.3)
handles, labels = axes[0][0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=len(systems), fontsize=10, bbox_to_anchor=(0.5, -0.005))
if args.trio:
    title = (f"Ambiguity hard set v2 (288 sentences, MOSS-TTS audio): three methods trained on the same {args.trio} utterances"
             "\nBLEU, XCOMET-XL and sense accuracy vs latency; points = chunk 960 / 1920 / 2880 / 3840 ms")
elif args.sizes:
    title = ("Ambiguity hard set v2 (288 sentences, MOSS-TTS audio): 12.5k (solid) vs 20k (dashed) training rows, three methods"
             "\nBLEU, XCOMET-XL and sense accuracy vs latency; points = chunk 960 / 1920 / 2880 / 3840 ms")
elif args.sizes_hibiki_paper:
    title = ("Ambiguity hard set v2 (288 sentences, MOSS-TTS audio): 12.5k (solid) vs 20k (dashed) training rows, three methods,"
             " Hibiki with the paper rule\nBLEU, XCOMET-XL and sense accuracy vs latency; points = chunk 960 / 1920 / 2880 /"
             " 3840 ms")
else:
    title = ("Ambiguity test set v2 (288 sentences, MOSS-TTS audio): three metrics vs latency. "
             "Solid = 20k training rows, dashed = 12.5k; points = chunk 960 / 1920 / 2880 / 3840 ms")
figure.suptitle(title, fontsize=12)
figure.tight_layout(rect=(0, 0.03, 1, 0.96))
for suffix in (".png", ".pdf"):
    figure.savefig(OUT / f"{name}{suffix}", dpi=150, bbox_inches="tight")
print(f"wrote {OUT / (name + '.png')}")
