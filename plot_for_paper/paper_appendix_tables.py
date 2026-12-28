"""The full result tables of the paper's appendix (English to Chinese, first training, seed 42): the 12 models (six timing methods on the final hard set, six on natural speech) and the two public systems, per test set at the chunk lengths 0.96 / 1.92 / 2.88 / 3.84 s, with every metric the score files hold.
Reads (all read only): ../multi_latency_20261225/eval/new_hard_set_scores.tsv and score/four_scores.tsv (two files must agree where both hold a line), late_outputs.tsv (hard sets: share of outputs that start after the speech, and the delay when such an output counts with the whole speech length), outside_systems.tsv (public systems: term accuracy, Gemma and delay only), and for the split by cue distance the outputs and the two blind readers' answers under score/ (the first reading of an output counts, in the order of score/table_four.py; the overall number must equal the one in the score files).
Writes ../../paper_draft/tables/full_hard_real.tex, full_hard_synth.tex, full_hard_guess.tex, full_talks.tex, full_distance.tex. A cell that is not in the files stops the script; "--" is printed only where the files hold nothing for a public system.
usage: python3 paper_appendix_tables.py"""
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL = REPO / "multi_latency_20261225/eval"
TABLES = HERE.parents[1] / "paper_draft/tables"
sys.path.insert(0, str(EVAL / "score"))
from outputs_four import ITEMS, load  # noqa: E402  the final items and a model's draws

CHUNKS = ("0.96", "1.92", "2.88", "3.84")
METHODS = {"consensus": r"\method", "wordalign": "Word-align", "hibikilag0": "Hibiki lag 0", "hibiki": "Hibiki lag 2", "east": "EAST", "mustc": "Simul-MuST-C"}
TRAININGS = {r"Trained on the hard set (\nTrainRows{} rows)": {f"r13ndx4_{method}": name for method, name in METHODS.items()},
             "Trained on natural speech": {("nat10ndx4_" if method == "consensus" else "nat10x4_") + method: name for method, name in METHODS.items()}}
PUBLIC = {"babelfish_simulst": "Babelfish-SimulST", "hy_simulmt": "Hy-SimulMT"}
DECIMALS = {"gemma": 1, "term_accuracy": 1, "term_accuracy_qwen": 1, "xcomet": 3, "metricx": 2, "comet22": 3, "bleu": 1}
HEADS = {"gemma": r"Gemma$\uparrow$", "term_accuracy_qwen": r"Term\,Q$\uparrow$", "xcomet": r"XCOMET$\uparrow$", "metricx": r"MetricX$\downarrow$",
         "comet22": r"COMET-22$\uparrow$", "bleu": r"BLEU$\uparrow$"}
GENERATED = "% Written by CMU_research_SMT/plot_for_paper/paper_appendix_tables.py from multi_latency_20261225/eval/{new_hard_set_scores.tsv, score/four_scores.tsv, late_outputs.tsv, outside_systems.tsv}. Do not edit by hand.\n"


def shown(value: float, metric: str) -> str:
    text = f"{value:.{DECIMALS[metric]}f}"
    if metric in ("xcomet", "comet22"):
        return text.removeprefix("0")
    else:
        return text


models = [model for names in TRAININGS.values() for model in names]
scores, delays = {}, {}   # (test set, model, chunk, metric) -> value; (test set, model, chunk) -> delay in s, as written in the files
for path in (EVAL / "new_hard_set_scores.tsv", EVAL / "score/four_scores.tsv"):
    for row in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        if row["model"] in models:
            run = (row["test_set"], row["model"], row["chunk_s"])
            if run + (row["metric"],) in scores:
                assert scores[run + (row["metric"],)] == float(row["value"]), f"STOP: the two score files differ at {run} {row['metric']}"
            else:
                scores[run + (row["metric"],)] = float(row["value"])
            if run in delays:
                assert delays[run] == row["delay_s"], f"STOP: the two score files differ in the delay at {run}"
            else:
                delays[run] = row["delay_s"]
        else:
            continue   # older models
late_rows = list(csv.DictReader(open(EVAL / "late_outputs.tsv", encoding="utf-8"), delimiter="\t"))
late = {(row["test_set"], row["model"], row["chunk_s"]): row for row in late_rows}
public_rows = list(csv.DictReader(open(EVAL / "outside_systems.tsv", encoding="utf-8"), delimiter="\t"))
public = {(row["test_set"], row["model"], row["metric"]): row for row in public_rows}
assert len(late) == len(late_rows) and len(public) == len(public_rows), "STOP: a test set / model / chunk stands twice in late_outputs.tsv or outside_systems.tsv"

# ---- the three hard sets: one table each
HARD_SETS = {
    "hard_real": ("full_hard_real", "tab:full-hard-real", ("gemma", "term_accuracy", "term_accuracy_qwen", "xcomet", "metricx", "comet22", "bleu"),
                  r"Term\,S$\uparrow$", r"Real-speech hard set (\nRealHard{} items), 8 sampled outputs per item. Term\,S: term accuracy by the two blind Claude Sonnet readers (an output is right only if both say so); Term\,Q: by Qwen3.8-27B."),
    "hard_synthesized": ("full_hard_synth", "tab:full-hard-synth", ("gemma", "term_accuracy", "term_accuracy_qwen", "xcomet", "metricx", "comet22", "bleu"),
                         r"Term\,S$\uparrow$", r"Synthesized hard set (\nSynHard{} items), 4 sampled outputs per item. Term\,S: term accuracy by the two blind Claude Sonnet readers (an output is right only if both say so); Term\,Q: by Qwen3.8-27B."),
    "hard_real_guess": ("full_hard_guess", "tab:full-hard-guess", ("gemma", "term_accuracy", "xcomet", "metricx", "comet22", "bleu"),
                        r"Term\,W$\uparrow$", r"Real-speech items that a guess may get right (\nMayGuess{} items), 8 sampled outputs per item (Gemma, XCOMET, MetricX and COMET-22 judge one output per item). Term\,W: term accuracy by word lists, not comparable with the readers' term accuracy on the other two hard sets."),
}
for test_set, (file_name, label, metrics, term_head, set_note) in HARD_SETS.items():
    lines, found = [], 0
    for training, names in TRAININGS.items():
        lines.append(rf"\multicolumn{{{len(metrics) + 5}}}{{@{{}}l}}{{\textit{{{training}}}}} \\")
        for model, name in names.items():
            for chunk in CHUNKS:
                run = (test_set, model, chunk)
                assert late[run]["delay_s"] == delays[run], f"STOP: late_outputs.tsv was made for another run of {run}"
                cells = [delays[run], late[run]["delay_with_late_draws_s"], late[run]["left_out_percent"]] + [shown(scores[run + (metric,)], metric) for metric in metrics]
                found += len(cells)
                lines.append(" & ".join([name if chunk == CHUNKS[0] else "", chunk] + cells) + r" \\")
            lines.append(r"\addlinespace[2pt]")
    lines.append(rf"\multicolumn{{{len(metrics) + 5}}}{{@{{}}l}}{{\textit{{Public systems, as released (one greedy output per item)}}}} \\")
    for system, name in PUBLIC.items():
        by_metric = {metric: public[test_set, system, metric] for metric in ("gemma", "term_accuracy")}
        cells = ["--", by_metric["gemma"]["delay_s"], "--"] + [shown(float(by_metric[metric]["value"]), metric) if metric in by_metric else "--" for metric in metrics]
        found += sum(cell != "--" for cell in cells)
        lines.append(" & ".join([name, by_metric["gemma"]["chunk_s"]] + cells) + r" \\")
    assert found == 12 * 4 * (3 + len(metrics)) + 2 * 3, f"STOP: {test_set}: {found} cells were found"
    head = " & ".join(["System", "Chunk", "Delay", "Delay$^{+}$", r"Late\,\%"] + [term_head if metric == "term_accuracy" else HEADS[metric] for metric in metrics])
    caption = (rf"\caption{{En$\rightarrow$Zh, one training per model, every metric. {set_note} Chunk: chunk length in s (public systems: their step). "
               r"Delay: YAAL on the speech only, in s, over the outputs that start before the speech ends; Late\,\%: share of outputs that start later or are empty; Delay$^{+}$: the same delay when such an output counts with the whole speech length. "
               r"MetricX: lower is better. BLEU is not comparable between our models and the public systems (see text). ``--'': not in our score files.}")
    (TABLES / f"{file_name}.tex").write_text(GENERATED + "\\begin{table*}[p]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}ll" + "r" * (len(metrics) + 3) + "@{}}\n\\toprule\n"
                                             + head + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}%\n}\n" + caption + f"\n\\label{{{label}}}\n\\end{{table*}}\n", encoding="utf-8")
    print(f"{file_name}.tex: {found} cells")

# ---- the three talk sets: one table
TALKS = {"acl": "ACL 60/60", "ted": "Simul-tst COMMON", "realsi": "RealSI"}
TALK_METRICS = ("gemma", "xcomet", "metricx", "bleu")
lines, found = [], 0
for training, names in TRAININGS.items():
    lines.append(rf"\multicolumn{{{2 + 5 * len(TALKS)}}}{{@{{}}l}}{{\textit{{{training}}}}} \\")
    for model, name in names.items():
        for chunk in CHUNKS:
            cells = [cell for test_set in TALKS for cell in [delays[test_set, model, chunk]] + [shown(scores[test_set, model, chunk, metric], metric) for metric in TALK_METRICS]]
            found += len(cells)
            lines.append(" & ".join([name if chunk == CHUNKS[0] else "", chunk] + cells) + r" \\")
        lines.append(r"\addlinespace[2pt]")
lines.append(rf"\multicolumn{{{2 + 5 * len(TALKS)}}}{{@{{}}l}}{{\textit{{Public systems, as released}}}} \\")
for system, name in PUBLIC.items():
    cells = [cell for test_set in TALKS for cell in [public[test_set, system, "gemma"]["delay_s"], shown(float(public[test_set, system, "gemma"]["value"]), "gemma"), "--", "--", "--"]]
    found += sum(cell != "--" for cell in cells)
    lines.append(" & ".join([name, public["acl", system, "gemma"]["chunk_s"]] + cells) + r" \\")
assert found == 12 * 4 * 5 * len(TALKS) + 2 * 2 * len(TALKS), f"STOP: talks: {found} cells were found"
groups = " & ".join(["", ""] + [rf"\multicolumn{{5}}{{c}}{{{title}}}" for title in TALKS.values()])
rules = "".join(rf"\cmidrule(lr){{{3 + 5 * index}-{7 + 5 * index}}}" for index in range(len(TALKS)))
head = " & ".join(["System", "Chunk"] + ["Delay", "Gemma", "XCOM.", "MetX", "BLEU"] * len(TALKS))
caption = (r"\caption{En$\rightarrow$Zh on the three talk sets, one training per model, every metric of our score files. Chunk: chunk length in s (public systems: their step). Delay: LongYAAL in s. "
           r"XCOM.: XCOMET-XL; MetX: MetricX. Higher is better for Gemma, XCOMET and BLEU, lower for MetricX and the delay. ``--'': not in our score files.}")
(TABLES / "full_talks.tex").write_text(GENERATED + "\\begin{table*}[p]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}ll" + "r" * (5 * len(TALKS)) + "@{}}\n\\toprule\n"
                                       + groups + " \\\\\n" + rules + "\n" + head + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}%\n}\n" + caption + "\n\\label{tab:full-talks}\n\\end{table*}\n", encoding="utf-8")
print(f"full_talks.tex: {found} cells")

# ---- term accuracy by the distance between the word and its cue (the two sets read by the blind readers)
right = {}   # (item, output text) -> both blind readers call it RIGHT
test_plan = REPO / "testset_plan_20261222"
rounds = [(path, (REPO / "train_scans_20261224/score" if path.stem == "fixed_key_r11" else test_plan / "final_test_sets/score") / f"read_{path.stem.removeprefix('fixed_key_')}")
          for folder in ("score/fixed_keys", "judges_final/keys") for path in sorted((REPO / "train_scans_20261224" / folder).glob("fixed_key_*.json"))]
rounds += [(REPO / f"train_scans_20261224/score/fixed_keys/{key}.json", test_plan / f"real_215/{folder}") for key, folder in (("real215_key", "read"), ("real215_key2", "read2"))]
rounds += [(path, EVAL / "score" / f"read_{path.stem.removeprefix('fixed_key_')}") for path in sorted((EVAL / "score/keys").glob("fixed_key_*.json"))]
for key_path, folder in rounds:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    readers = []
    for reader in ("reader1", "reader2"):
        answers = [line.split("\t") for path in sorted((folder / reader / "answers").glob("*.tsv")) for line in open(path, encoding="utf-8") if line.strip()]
        readers.append({number: answer.strip() for number, answer in answers})
    if all(len(answers) == len(key) for answers in readers):
        for number, (item, text) in key.items():
            right.setdefault((item, text), readers[0][number] == readers[1][number] == "RIGHT")
    else:
        continue   # a round that is not complete is left out, as in score/table_four.py
DISTANCES = ("near", "middle", "far")
READ_SETS = {"real157": "hard_real", "synth119": "hard_synthesized"}
sizes = {set_name: [sum(row["distance"] == distance for row in ITEMS[set_name].values()) for distance in DISTANCES] for set_name in READ_SETS}
lines, found = [], 0
for training, names in TRAININGS.items():
    lines.append(rf"\multicolumn{{{2 + 4 * len(READ_SETS)}}}{{@{{}}l}}{{\textit{{{training}}}}} \\")
    for model, name in names.items():
        for multiplier, chunk in enumerate(CHUNKS, 1):
            cells = []
            for set_name, test_set in READ_SETS.items():
                per_item = {item: 100 * statistics.fmean(bool(row["text"]) and right[item, row["text"]] for row in rows) for item, rows in load(model, set_name, multiplier).items()}
                overall = statistics.fmean(per_item.values())
                assert abs(overall - scores[test_set, model, chunk, "term_accuracy"]) < 0.001, f"STOP: {model} {set_name} {chunk}: {overall:.4f} here, {scores[test_set, model, chunk, 'term_accuracy']} in the score file"
                cells.append(shown(overall, "term_accuracy"))
                cells += [shown(statistics.fmean(value for item, value in per_item.items() if ITEMS[set_name][item]["distance"] == distance), "term_accuracy") for distance in DISTANCES]
            found += len(cells)
            lines.append(" & ".join([name if chunk == CHUNKS[0] else "", chunk] + cells) + r" \\")
        lines.append(r"\addlinespace[2pt]")
assert found == 12 * 4 * 4 * len(READ_SETS), f"STOP: distance split: {found} cells were found"
groups = " & ".join(["", ""] + [rf"\multicolumn{{4}}{{c}}{{{title}}}" for title in (r"Real speech (\nRealHard{})", r"Synthesized (\nSynHard{})")])
head = " & ".join(["System", "Chunk"] + [cell for set_name in READ_SETS for cell in ["All"] + [f"{distance.capitalize()} ({size})" for distance, size in zip(DISTANCES, sizes[set_name])]])
caption = (r"\caption{Term accuracy (two blind Claude Sonnet readers) by the distance between the ambiguous word and its cue: near = 2 chunks of 0.96\,s, middle = 3--4, far = 5--7; number of items in brackets. "
           r"En$\rightarrow$Zh, one training per model; Chunk: chunk length in s. The groups are small, so single cells move by several points between draws.}")
(TABLES / "full_distance.tex").write_text(GENERATED.replace("late_outputs.tsv, outside_systems.tsv", "score/outputs, score/read_*, score/keys") + "\\begin{table*}[p]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{5pt}\n\\begin{tabular}{@{}ll" + "r" * (4 * len(READ_SETS)) + "@{}}\n\\toprule\n"
                                          + groups + " \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n" + head + " \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n" + caption + "\n\\label{tab:full-distance}\n\\end{table*}\n", encoding="utf-8")
print(f"full_distance.tex: {found} cells; items per distance {sizes}")
