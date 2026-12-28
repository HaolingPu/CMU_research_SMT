"""The scores behind the paper's main Chinese results: the 12 models of the first training (six timing methods on the final hard set, six on natural speech) and the two public systems, at the chunk lengths 0.96 / 1.92 / 2.88 / 3.84 s.
Reads ../multi_latency_20261225/eval/new_hard_set_scores.tsv, score/four_scores.tsv, late_outputs.tsv and outside_systems.tsv (all read only) and writes data/paper_main_scores.tsv with the columns of four_scores.tsv.
Delay: on the three hard sets YAAL on the speech only, where an output that starts after the speech has ended counts with the whole speech length; on the talks LongYAAL.
The hard-set delay is taken unrounded from data/paper_main_second_delay.tsv, the scores file that ../multi_latency_20261225/eval/late_outputs.py wrote as its second argument for these 12 models (2026-12-27);
late_outputs.tsv has the same delay with two decimals and is the check here. The unrounded one keeps the same-delay differences of paired_two.py equal to those in the wiki.
paper_main_figures.py, paper_main_table.py and paper_main_paired.sh read the file written here.
usage: python3 paper_main_scores.py"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "multi_latency_20261225/eval"
METHODS = ("consensus", "wordalign", "hibikilag0", "hibiki", "east", "mustc")
HARD_MODELS = tuple(f"r13ndx4_{method}" for method in METHODS)
NATURAL_BASELINES = tuple(f"nat10x4_{method}" for method in METHODS if method != "consensus")
MODELS_OF_FILE = {"new_hard_set_scores.tsv": HARD_MODELS + ("nat10ndx4_consensus",), "score/four_scores.tsv": NATURAL_BASELINES + ("nat10ndx4_consensus",)}
HARD_SETS = ("hard_real", "hard_synthesized", "hard_real_guess")
TALKS = ("acl", "ted", "realsi")
CHUNKS = ("0.96", "1.92", "2.88", "3.84")

rounded_delay = {(row["test_set"], row["model"], row["chunk_s"]): float(row["delay_with_late_draws_s"]) for row in csv.DictReader(open(EVAL / "late_outputs.tsv", encoding="utf-8"), delimiter="\t")}
second_delay = {(row["test_set"], row["model"], row["chunk_s"]): row["delay_s"] for row in csv.DictReader(open(HERE / "data/paper_main_second_delay.tsv", encoding="utf-8"), delimiter="\t") if row["test_set"] in HARD_SETS}
rows = {}   # (test set, model, chunk, metric) -> row
for file_name, models in MODELS_OF_FILE.items():
    for row in csv.DictReader(open(EVAL / file_name, encoding="utf-8"), delimiter="\t"):
        if row["model"] in models:
            if row["test_set"] in HARD_SETS:
                place = (row["test_set"], row["model"], row["chunk_s"])
                assert abs(float(second_delay[place]) - rounded_delay[place]) < 0.006, f"STOP: {place}: {second_delay[place]} is not the {rounded_delay[place]} of late_outputs.tsv"
                row["delay_s"] = second_delay[place]
            else:
                assert row["test_set"] in TALKS, row
            key = (row["test_set"], row["model"], row["chunk_s"], row["metric"])
            if key in rows:
                assert rows[key] == row, f"STOP: the two score files differ for {key}"
            else:
                rows[key] = row
        else:
            continue   # older models (old hard set, old timing)
trained_models = HARD_MODELS + ("nat10ndx4_consensus",) + NATURAL_BASELINES
for model in trained_models:
    for chunk in CHUNKS:
        for test_set in HARD_SETS + TALKS:
            assert (test_set, model, chunk, "gemma") in rows, f"STOP: no Gemma for {model} {test_set} {chunk}"
        for test_set in HARD_SETS:
            assert (test_set, model, chunk, "term_accuracy") in rows, f"STOP: no term accuracy for {model} {test_set} {chunk}"

public_rows = list(csv.DictReader(open(EVAL / "outside_systems.tsv", encoding="utf-8"), delimiter="\t"))
assert len(public_rows) == 2 * (len(HARD_SETS) * 2 + len(TALKS)), f"STOP: {len(public_rows)} lines for the public systems"

columns = ("test_set", "model", "chunk_s", "extra_wait_s", "delay_s", "metric", "value", "half_width")
with open(HERE / "data/paper_main_scores.tsv", "w", encoding="utf-8", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(row for _, row in sorted(rows.items()))
    writer.writerows(public_rows)
print(f"data/paper_main_scores.tsv: {len(rows)} lines of {len(trained_models)} trained models, {len(public_rows)} of the public systems")
