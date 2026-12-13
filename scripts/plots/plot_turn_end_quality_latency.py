#!/usr/bin/env python3
"""Quality-vs-latency curves for the turn-end loss-weight runs (en-zh; ACL 60/60 dev and Simul-tst COMMON).

Reads each export's longform scores under CKPT_ROOT, so run it on a BABEL compute node
(/data is not visible from the login nodes). BLEU and latency come from
segmentation_output_nfkc/scores.tsv (re-scored on 2026-09-14 with OmniSTEval normalizing the
reference with the same NFKC as the hypothesis); XCOMET, which the fix does not touch, comes from the
original segmentation_output/scores.tsv. Exports evaluated after the fix landed (the word-align retrain) have no
re-score: their segmentation_output/scores.tsv already holds the fixed BLEU, so all three values come from there.
An export whose four segs are not all scored on a test set
is skipped with a message, so the script can be re-run as evaluations land.

Outputs (PNG + PDF) under --out-dir:
    overview_<test_set>_<metric>   every system on one axis; w0.2 solid, w0.5 dashed
    ablation_<system>_<metric>     one system, no-fix / w0.5 / w0.2; ACL and Simul-tst side by side
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be chosen before pyplot is imported)

CKPT_ROOT = Path("/data/user_data/haolingp/ckpts/infinisst-omni")
SEGS = (960, 1920, 2880, 3840)
TEST_SETS = {"acl_6060": "ACL 60/60 dev (5 talks)", "simul_tst_common": "Simul-tst COMMON (27 talks)"}
LATENCY = "LongYAAL (CU)"
METRICS = {"bleu": ("BLEU", "BLEU (char-level zh)"), "xcomet": ("COMET", "XCOMET-XL")}  # key in scores.tsv, axis label
VARIANT_STYLE = {"no-fix": (":", "^"), "w0.5": ("--", "s"), "w0.2": ("-", "o")}  # line style, marker
SYSTEM_COLOR = {
    "Hibiki": "#1f77b4",
    "EAST-even": "#ff7f0e",
    "Simul-MuST-C-v2": "#2ca02c",
    "Word-align": "#8c564b",
    "Consensus ambiguity-v2": "#7f7f7f",
    "Consensus v3json-boundary": "#9467bd",
    "Consensus oracle-probe": "#d62728",
}
# ambiguity-v2 loops on ACL (38 s LongYAAL at w0.2 seg1920), which would squash every other overview curve.
OVERVIEW_SYSTEMS = [system for system in SYSTEM_COLOR if system != "Consensus ambiguity-v2"]
OVERVIEW_VARIANTS = ("w0.2", "w0.5")


@dataclass(frozen=True)
class Export:
    system: str
    variant: str
    hf_export: str  # <EXP>/<HF export> under CKPT_ROOT
    evaluated_after_nfkc_fix: bool = False  # segmentation_output/ already holds NFKC-symmetric BLEU; no _nfkc re-score exists


EXPORTS = [
    Export("Hibiki", "no-fix", "gigaspeech-zh-hibiki-s-bsz4/v0-20260601-121643-hf"),
    Export("Hibiki", "w0.5", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.5/v0-20260910-030435-hf"),
    Export("Hibiki", "w0.2", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf"),
    Export("EAST-even", "no-fix", "gigaspeech-zh-EAST-even-s-bsz4/v0-20260601-001001-hf"),
    Export("EAST-even", "w0.5", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.5/v0-20260910-063020-hf"),
    Export("EAST-even", "w0.2", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf"),
    Export("Simul-MuST-C-v2", "no-fix", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4/v1-20260601-005257-hf"),
    Export("Simul-MuST-C-v2", "w0.5", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.5/v0-20260910-070836-hf"),
    Export("Simul-MuST-C-v2", "w0.2", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf"),
    Export("Word-align", "w0.5", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.5/v1-20260915-235838-hf", evaluated_after_nfkc_fix=True),
    Export("Word-align", "w0.2", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf", evaluated_after_nfkc_fix=True),
    Export("Consensus ambiguity-v2", "no-fix", "gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4/v2-20260906-174211-hf"),
    Export("Consensus ambiguity-v2", "w0.5", "gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4-empty_turn_end_w0.5/v0-20260910-053754-hf"),
    Export("Consensus ambiguity-v2", "w0.2", "gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4-empty_turn_end_w0.2/v0-20260910-224357-hf"),
    Export("Consensus v3json-boundary", "w0.5", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.5/v0-20260910-042255-hf"),
    Export("Consensus v3json-boundary", "w0.2", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2/v0-20260913-234138-hf"),
    Export("Consensus oracle-probe", "w0.5", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.5/v0-20260913-224726-hf"),
    Export("Consensus oracle-probe", "w0.2", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf"),
]

Curve = dict[str, list[float]]  # LATENCY / "BLEU" / "COMET" -> one value per seg, in SEGS order


def read_curves() -> dict[tuple[str, str, str], Curve]:
    """(system, variant, test_set) -> curve, for every export whose four segs are scored on that test set."""
    curves: dict[tuple[str, str, str], Curve] = {}
    for export in EXPORTS:
        if export.evaluated_after_nfkc_fix:
            fixed_output = "segmentation_output"
        else:
            fixed_output = "segmentation_output_nfkc"
        for test_set in TEST_SETS:
            seg_dirs = [CKPT_ROOT / export.hf_export / "evaluation" / test_set / "en-zh" / f"seg{seg}" for seg in SEGS]
            unscored = [
                seg_dir for seg_dir in seg_dirs
                if not (seg_dir / fixed_output / "scores.tsv").exists()
                or not (seg_dir / "segmentation_output" / "scores.tsv").exists()
            ]
            if unscored:
                print(f"skip {export.system} / {export.variant} on {test_set}: {len(unscored)} of {len(SEGS)} segs not scored")
            else:
                curve: Curve = {LATENCY: [], "BLEU": [], "COMET": []}
                for seg_dir in seg_dirs:
                    fixed_scores = dict(line.rstrip("\n").split("\t") for line in (seg_dir / fixed_output / "scores.tsv").open()
                                        if not line.startswith("metric\t"))
                    original_scores = dict(line.rstrip("\n").split("\t") for line in (seg_dir / "segmentation_output" / "scores.tsv").open()
                                           if not line.startswith("metric\t"))
                    curve[LATENCY].append(float(fixed_scores[LATENCY]))
                    curve["BLEU"].append(float(fixed_scores["BLEU"]))
                    curve["COMET"].append(float(original_scores["COMET"]))
                curves[(export.system, export.variant, test_set)] = curve
    return curves


def plot_overview(curves: dict[tuple[str, str, str], Curve], out_dir: Path) -> None:
    for test_set, test_set_label in TEST_SETS.items():
        for metric_key, (score_name, metric_label) in METRICS.items():
            present = [
                (system, variant, curves[(system, variant, test_set)])
                for system in OVERVIEW_SYSTEMS
                for variant in OVERVIEW_VARIANTS
                if (system, variant, test_set) in curves
            ]
            figure, axis = plt.subplots(figsize=(8.5, 5.5))
            for system, variant, curve in present:
                line_style, marker = VARIANT_STYLE[variant]
                axis.plot(curve[LATENCY], curve[score_name], color=SYSTEM_COLOR[system], linestyle=line_style,
                          marker=marker, linewidth=1.8, markersize=6, label=f"{system} / {variant}")
            axis.set_title(f"{test_set_label}, en→zh: {metric_label} vs latency")
            axis.set_xlabel(f"{LATENCY} [ms]")
            axis.set_ylabel(metric_label)
            axis.grid(alpha=0.3)
            # Ten curves cover every corner, so the legend goes below the axes instead of on top of a curve.
            axis.legend(fontsize=8, ncol=2, title="solid = w0.2, dashed = w0.5", loc="upper center", bbox_to_anchor=(0.5, -0.12))
            figure.tight_layout()
            for suffix in (".png", ".pdf"):
                figure.savefig(out_dir / f"overview_{test_set}_{metric_key}{suffix}", dpi=150, bbox_inches="tight")
            plt.close(figure)
            print(f"wrote overview_{test_set}_{metric_key}.png ({len(present)} curves)")


def plot_ablations(curves: dict[tuple[str, str, str], Curve], out_dir: Path) -> None:
    for system in SYSTEM_COLOR:
        for metric_key, (score_name, metric_label) in METRICS.items():
            figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
            for axis, (test_set, test_set_label) in zip(axes, TEST_SETS.items()):
                present = [
                    (variant, curves[(system, variant, test_set)])
                    for variant in VARIANT_STYLE
                    if (system, variant, test_set) in curves
                ]
                for variant, curve in present:
                    line_style, marker = VARIANT_STYLE[variant]
                    axis.plot(curve[LATENCY], curve[score_name], color=SYSTEM_COLOR[system], linestyle=line_style,
                              marker=marker, linewidth=1.8, markersize=6, label=variant)
                    for latency, quality, seg in zip(curve[LATENCY], curve[score_name], SEGS):
                        axis.annotate(str(seg), (latency, quality), textcoords="offset points", xytext=(4, 4), fontsize=7)
                axis.set_title(test_set_label)
                axis.set_xlabel(f"{LATENCY} [ms]")
                axis.set_ylabel(metric_label)
                axis.grid(alpha=0.3)
                axis.legend(fontsize=9, title="turn-end loss weight")
            figure.suptitle(f"{system}: {metric_label} vs latency by turn-end loss weight (point labels = seg ms)")
            figure.tight_layout()
            stem = f"ablation_{system.lower().replace(' ', '_')}_{metric_key}"
            for suffix in (".png", ".pdf"):
                figure.savefig(out_dir / f"{stem}{suffix}", dpi=150)
            plt.close(figure)
            print(f"wrote {stem}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "out" / "turn_end_quality_latency_nfkc")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves = read_curves()
    plot_overview(curves, args.out_dir)
    plot_ablations(curves, args.out_dir)


if __name__ == "__main__":
    main()
