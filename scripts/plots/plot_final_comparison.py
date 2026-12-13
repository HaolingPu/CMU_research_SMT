#!/usr/bin/env python3
"""Final w0.2 comparison: corpus BLEU and XCOMET-XL vs LongYAAL on ACL 60/60 and Simul-tst COMMON.

Reads the uniform score table written by corpus_scores.py (every export re-scored against the canonical reference with
NFKC on both sides; XCOMET and LongYAAL carried from the eval's own scores.tsv), so every point uses identical scoring.
Copy it from BABEL first:
    scp babel:/home/haolingp/slurm_runs/wordalign_matched_20260922/corpus_scores.tsv out/final_comparison_20260923/

Outputs final_comparison.{png,pdf}: a 2x2 grid (rows = BLEU / XCOMET, columns = ACL / Simul-tst).
--set matched (2026-09-25) draws the five-method figure: consensus, Hibiki and word-align both on the consensus
utterances, and EAST-even / Simul-MuST-C (still their own Qwen3-30B-teacher samples until the regenerated ones finish).
--set mix20k_2run (2026-10-05) draws the 20k trio as 2-run means (seed 0 + seed 1) from summary_2run_20k.tsv.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEGS = ("960", "1920", "2880", "3840")
TEST_SETS = {"acl_6060": "ACL 60/60 dev (5 talks, 468 sentences)",
             "simul_tst_common": "Simul-tst COMMON (27 talks, 2,853 sentences)"}
METRICS = {"corpus_BLEU": "Corpus BLEU (zh, NFKC)", "XCOMET": "XCOMET-XL"}

# (label, export, color, line style, marker). All at empty_turn_end_w0.2.
SYSTEMS = [
    ("Consensus v5 (ours)", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf", "#d62728", "-", "o"),
    ("Hibiki", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf", "#1f77b4", "-", "s"),
    ("Hibiki, Qwen3.6 translator", "gigaspeech-zh-hibiki-qwen36-n12500-seed42-s-bsz4-empty_turn_end_w0.2/v3-20260922-184244-hf", "#1f77b4", "--", "s"),
    ("Word-align, consensus utterances", "gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2/v2-20260923-220256-hf", "#8c564b", "-", "D"),
    ("Word-align, published sample", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf", "#8c564b", ":", "D"),
    ("Simul-MuST-C v2", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf", "#2ca02c", "-", "^"),
    ("EAST-even", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf", "#ff7f0e", "-", "v"),
]

# Five methods, Hibiki and word-align on the consensus utterances (2026-09-25).
SYSTEMS_MATCHED = [
    ("Consensus v5 (ours)", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf", "#d62728", "-", "o"),
    ("Hibiki (Qwen3.6), consensus utterances", "gigaspeech-zh-hibiki-qwen36-matched-s-bsz4-empty_turn_end_w0.2/v2-20260925-205723-hf", "#1f77b4", "-", "s"),
    ("Word-align, consensus utterances", "gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2/v2-20260923-220256-hf", "#8c564b", "-", "D"),
    ("Simul-MuST-C v2 (own sample)", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf", "#2ca02c", "--", "^"),
    ("EAST-even (own sample)", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf", "#ff7f0e", "--", "v"),
]
# The matched figure plus the even 1/3-source consensus models (2026-09-30): the even mix (audiobook + podcast + YouTube)
# and latinswap (the even mix with its 713 Latin-hold rows replaced by clean spares).
SYSTEMS_EVEN = SYSTEMS_MATCHED + [
    ("Consensus even mix (1/3 each source)", "gigaspeech-zh-consensus-v5-even3src-s-bsz4-empty_turn_end_w0.2/v0-20260928-225527-hf", "#e377c2", "-", "P"),
    ("Consensus even mix, Latin-hold rows swapped out", "gigaspeech-zh-consensus-v5-even3src-latinswap-s-bsz4-empty_turn_end_w0.2/v2-20260930-011017-hf", "#9467bd", "-", "X"),
    # Re-decoded with English terms allowed (decoder default since 2026-09-29), all three styles (2026-10-03).
    ("Consensus even mix, English terms allowed", "gigaspeech-zh-consensus-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-082902-hf", "#17becf", "-", "*"),
]
# The three methods on exactly the same 12,500 even-mix utterances, with the same audio clips and chunk multipliers
# (2026-10-03), plus the fixed-multiplier-1 ablation of each method (dotted).
SYSTEMS_EVEN3 = [
    ("Consensus (v5 + English terms), even mix", "gigaspeech-zh-consensus-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-082902-hf", "#d62728", "-", "o"),
    ("Hibiki (Qwen3.6), same utterances", "gigaspeech-zh-hibiki-qwen36-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v0-20261003-154511-hf", "#1f77b4", "-", "s"),
    ("Word-align, same utterances", "gigaspeech-zh-wordalign-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-143707-hf", "#8c564b", "-", "D"),
    ("Consensus, multiplier fixed at 1", "gigaspeech-zh-consensus-v5latin-even3src-mult1-s-bsz4-empty_turn_end_w0.2/v0-20261003-130018-hf", "#d62728", ":", "o"),
    ("Hibiki, multiplier fixed at 1", "gigaspeech-zh-hibiki-qwen36-v5latin-even3src-mult1-s-bsz4-empty_turn_end_w0.2/v2-20261004-012213-hf", "#1f77b4", ":", "s"),
    ("Word-align, multiplier fixed at 1", "gigaspeech-zh-wordalign-v5latin-even3src-mult1-s-bsz4-empty_turn_end_w0.2/v0-20261003-230140-hf", "#8c564b", ":", "D"),
]
# The same three methods trained on 20,000 rows (the 12,500 even-mix rows + 7,500 more, same recipe; 2026-10-05), solid,
# against the 12,500-row models, dashed.
SYSTEMS_MIX20K = [
    ("Consensus, 20k", "gigaspeech-zh-consensus-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v0-20261005-081510-hf", "#d62728", "-", "o"),
    ("Hibiki (Qwen3.6), 20k", "gigaspeech-zh-hibiki-qwen36-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v0-20261005-135421-hf", "#1f77b4", "-", "s"),
    ("Word-align, 20k", "gigaspeech-zh-wordalign-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v1-20261005-090426-hf", "#8c564b", "-", "D"),
    ("Consensus, 12.5k", "gigaspeech-zh-consensus-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-082902-hf", "#d62728", "--", "o"),
    ("Hibiki (Qwen3.6), 12.5k", "gigaspeech-zh-hibiki-qwen36-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v0-20261003-154511-hf", "#1f77b4", "--", "s"),
    ("Word-align, 12.5k", "gigaspeech-zh-wordalign-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-143707-hf", "#8c564b", "--", "D"),
]
# Points whose LongYAAL is not a real latency, labelled on the figure: Hibiki even3src ACL 1920 stops translating talk 0 at
# 466 s of 737 s, and the untranslated words carry no lag (2026-10-03); consensus mix20k Simul-tst 1920 repeats one phrase
# for the rest of talk 7 (10,068 characters instead of ~1,750; 2026-10-05).
NOTES = {
    ("gigaspeech-zh-hibiki-qwen36-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v0-20261003-154511-hf", "acl_6060", "1920"):
        "1920 ms: talk 0 untranslated\nafter 466 of 737 s",
    ("gigaspeech-zh-consensus-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v0-20261005-081510-hf", "simul_tst_common", "1920"):
        "1920 ms: talk 7 stuck in a\nrepetition loop",
    # 2-run means: consensus loops on Simul-tst talk 7 at 1920 in both runs, word-align briefly on ACL talk 4 in run 2.
    ("consensus_mix20k", "simul_tst_common", "1920"): "1920 ms: talk 7 loops\nin both runs",
    ("wordalign_mix20k", "acl_6060", "1920"): "1920 ms: short loop in\nrun 2 (talk 4)",
}
# The 20k trio as means of two sampled runs (vLLM seed 0 + seed 1; 2026-10-05). Reads summary_2run_20k.tsv written by
# BABEL compare_v5latin_even3src_20261003/seed2run_20k_analysis.py, keyed by method name instead of export:
#     scp babel:/home/haolingp/slurm_runs/compare_v5latin_even3src_20261003/summary_2run_20k.tsv out/final_comparison_mix20k_2run_20261005/
SYSTEMS_MIX20K_2RUN = [
    ("Consensus, 20k (2-run mean)", "consensus_mix20k", "#d62728", "-", "o"),
    ("Hibiki (Qwen3.6), 20k (2-run mean)", "hibiki_mix20k", "#1f77b4", "-", "s"),
    ("Word-align, 20k (2-run mean)", "wordalign_mix20k", "#8c564b", "-", "D"),
]
# The 12.5k / 20k trio with Hibiki made consistent with the paper (spike removal + 2 s lag, sampled Qwen3.6 translation;
# 2026-10-06) instead of the old Hibiki, whose 12.5k ACL 1920 point stalls. Seed 0 for every model.
SYSTEMS_SIZES_HIBIKI_PAPER = [
    ("Consensus, 20k", "gigaspeech-zh-consensus-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v0-20261005-081510-hf", "#d62728", "--", "o"),
    ("Hibiki (paper rule), 20k", "gigaspeech-zh-hibiki-paper-mix20k-s-bsz4-empty_turn_end_w0.2/v1-20261006-225703-hf", "#1f77b4", "--", "s"),
    ("Word-align, 20k", "gigaspeech-zh-wordalign-v5latin-mix20k-s-bsz4-empty_turn_end_w0.2/v1-20261005-090426-hf", "#8c564b", "--", "D"),
    ("Consensus, 12.5k", "gigaspeech-zh-consensus-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-082902-hf", "#d62728", "-", "o"),
    ("Hibiki (paper rule), 12.5k", "gigaspeech-zh-hibiki-paper-even3src-s-bsz4-empty_turn_end_w0.2/v0-20261006-171358-reexport-hf", "#1f77b4", "-", "s"),
    ("Word-align, 12.5k", "gigaspeech-zh-wordalign-v5latin-even3src-s-bsz4-empty_turn_end_w0.2/v2-20261003-143707-hf", "#8c564b", "-", "D"),
]
SETS = {"20260923": ("final_comparison_20260923", SYSTEMS), "matched": ("final_comparison_matched_20260925", SYSTEMS_MATCHED),
        "even": ("final_comparison_even_20260930", SYSTEMS_EVEN), "even3": ("final_comparison_even3_20261003", SYSTEMS_EVEN3),
        "mix20k": ("final_comparison_mix20k_20261005", SYSTEMS_MIX20K),
        "mix20k_2run": ("final_comparison_mix20k_2run_20261005", SYSTEMS_MIX20K_2RUN),
        # Only the three methods of SYSTEMS_EVEN3 (no multiplier-1 ablation), for Haoling's weekly summary (2026-10-05);
        # run with --scores out/final_comparison_even3_20261003/corpus_scores.tsv
        "even3_trio": ("final_comparison_even3_trio_20261003", SYSTEMS_EVEN3[:3]),
        # 12.5k solid vs 20k dashed (Haoling 2026-10-06); seed 0 for both; run with
        # --scores out/final_comparison_mix20k_20261005/corpus_scores.tsv
        "sizes": ("final_comparison_12k_vs_20k_20261006",
                  [(label, export, color, "--" if "20k" in label else "-", marker)
                   for label, export, color, _, marker in SYSTEMS_MIX20K]),
        # Same figure with the paper-rule Hibiki (Haoling 2026-10-07). corpus_scores.tsv there = BABEL
        # compare_v5latin_even3src_20261003/summary.tsv joined with its systems.tsv (system -> export; BLEU, XCOMET_mean,
        # MetricX_mean, LongYAAL_CU); its 72 rows shared with the mix20k table are identical.
        "sizes_hibiki_paper": ("final_comparison_12k_vs_20k_hbp_20261007", SYSTEMS_SIZES_HIBIKI_PAPER),
        # chunk multiplier random 1-12 (solid) vs fixed at 1 (dashed), 12.5k even-mix rows (Haoling 2026-10-06); run with
        # --scores out/final_comparison_even3_20261003/corpus_scores.tsv
        "mult": ("final_comparison_mult1_20261006",
                 [(label.replace(", same utterances", "").replace(" (v5 + English terms), even mix", "")
                   + (" (multiplier random 1-12)" if style == "-" else ""), export, color,
                   "-" if style == "-" else "--", marker)
                  for label, export, color, style, marker in SYSTEMS_EVEN3])}
# Score files other than corpus_scores.tsv: file name and its columns renamed to the ones the plot reads.
SCORE_FILES = {"mix20k_2run": ("summary_2run_20k.tsv", {"method": "export", "BLEU_2run": "corpus_BLEU",
                                                        "XCOMET_2run": "XCOMET", "LongYAAL_2run": "LongYAAL_CU"})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=sorted(SETS), default="20260923")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out_name, systems = SETS[args.set]
    out_default = Path(__file__).resolve().parent / "out" / out_name
    score_file, rename = SCORE_FILES.get(args.set, ("corpus_scores.tsv", {}))
    args.scores = args.scores or out_default / score_file
    args.out_dir = args.out_dir or out_default

    rows = [{rename.get(column, column): value for column, value in row.items()}
            for row in csv.DictReader(args.scores.open(encoding="utf-8"), delimiter="\t")]
    table = {(r["export"], r["test_set"], r["chunk_ms"]): r for r in rows}

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for column, (test_set, test_label) in enumerate(TEST_SETS.items()):
        for row, (metric, metric_label) in enumerate(METRICS.items()):
            axis = axes[row][column]
            for label, export, color, style, marker in systems:
                points = [table.get((export, test_set, seg)) for seg in SEGS]
                if any(p is None for p in points):
                    print(f"skip {label} on {test_set}: missing chunk sizes")
                    continue
                latency = [float(p["LongYAAL_CU"]) for p in points]
                quality = [float(p[metric]) for p in points]
                axis.plot(latency, quality, color=color, linestyle=style, marker=marker, linewidth=1.8, markersize=6,
                          label=label)
                notes = [(x, y, NOTES[(export, test_set, seg)]) for seg, x, y in zip(SEGS, latency, quality)
                         if (export, test_set, seg) in NOTES]
                for x, y, text in notes:
                    axis.annotate(text, (x, y), xytext=(10, -4), textcoords="offset points", fontsize=7, color=color)
            axis.set_title(f"{test_label}: {metric_label}", fontsize=10)
            axis.set_xlabel("LongYAAL (CU) [ms]")
            axis.set_ylabel(metric_label)
            axis.grid(alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    figure.suptitle("en→zh, all systems at turn-end weight 0.2; points = chunk 960 / 1920 / 2880 / 3840 ms", fontsize=11)
    figure.tight_layout(rect=(0, 0.06, 1, 0.97))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(args.out_dir / f"final_comparison{suffix}", dpi=160, bbox_inches="tight")
    print(f"wrote {args.out_dir / 'final_comparison.png'}")


if __name__ == "__main__":
    main()
