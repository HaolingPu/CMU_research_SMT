"""Scores and delays of every English-Chinese model, one line per (test set, model, setting, metric) -> data/scores_zh.tsv, the only file plot.py reads.

Sources, the finished tables of this repo:
- hard test sets: train_scans_20261224/judges_final/two_tables_print.md (means, SD over items, YAAL on the speech only)
- talks: tenk_20261223/talk_judges/full_table.md (means, SD over sentences, LongYAAL)
- the natural model (12,000 rows) made to wait 0 / 0.96 / 1.92 s longer, hard sets only: the readings behind train_scans_20261224/equal_speed/equal_speed_print.md
half_width = half of a 95 % interval, 1.96 SD / sqrt(items or sentences); empty where the table has no SD.
setting = chunk_s + extra_wait_s: a model run at several settings gets one line for each, and plot.py joins its points. usage: python3 collect.py"""
import contextlib
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARD_TABLES = HERE.parent / "train_scans_20261224/judges_final/two_tables_print.md"
TALK_TABLES = HERE.parent / "tenk_20261223/talk_judges/full_table.md"
SCORE = HERE.parent / "train_scans_20261224/score"   # table.py: the two readers' verdicts of every output
PLAN = HERE.parent / "testset_plan_20261222/final_test_sets"
CHUNK_S = 0.96   # every model of these tables was run with 0.96 s chunks
HARD_SETS = {"Table 1": ("hard_real", 157), "Table 2": ("hard_synthesized", 119)}   # heading: (test set, items)
TALKS = {"ACL": 468, "TED": 2853, "RealSI": 346}   # sentences (table_talks_print.md)
HARD_MODELS = {
    "**R11 (hard data, last night)**": "ours_hard", "natural, consensus": "ours_natural", "natural, Hibiki lag 2": "hibiki_lag2", "natural, Hibiki lag 0": "hibiki_lag0", "natural, word alignment": "word_alignment",
    "natural, Simul-MuST-C": "simul_must_c", "natural, EAST": "east", "Babelfish-SimulST (published)": "babelfish", "Hy-SimulMT (published)": "hy_simulmt",
}
TALK_MODELS = {
    "R11, hard set 10,000": "ours_hard", "consensus, natural 10,000": "ours_natural", "Hibiki lag 2, natural 10,000": "hibiki_lag2", "Hibiki lag 0, natural 10,000": "hibiki_lag0", "word alignment, natural 10,000": "word_alignment",
    "Simul-MuST-C, natural 10,000": "simul_must_c", "EAST, natural 10,000": "east", "Babelfish-SimulST (public model)": "babelfish", "Hy-SimulMT (public model)": "hy_simulmt",
}
WAITING = {"natcp": 0.0, "hold1": 0.96, "hold2": 1.92}   # run: extra wait in seconds
HARD_METRICS = {"term accuracy, Sonnet": "term_accuracy", "term accuracy, Qwen": "term_accuracy_qwen", "Gemma": "gemma", "MetricX (lower is better)": "metricx", "XCOMET": "xcomet", "COMET-22": "comet22", "BLEU": "bleu", "chrF": "chrf"}
TALK_METRICS = {"Gemma (SD, CV)": "gemma", "MetricX (SD, CV)": "metricx", "XCOMET": "xcomet", "BLEU": "bleu"}


def read_tables(path: Path) -> list[tuple[str, dict[str, dict[str, str]]]]:
    """every markdown table of a file as (the last heading or text line above it, {first cell of a row: {column: cell}})"""
    tables, above, columns = [], "", []
    for line in open(path, encoding="utf-8"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|"):
            above, columns = (line.strip() or above), []
        elif not columns:
            columns = cells
            tables.append((above, {}))
        elif set(line.strip()) <= set("|-:"):
            continue
        else:
            tables[-1][1][cells[0]] = dict(zip(columns, cells, strict=True))
    return tables


rows = []
hard_tables = read_tables(HARD_TABLES)
for number, (above, means) in enumerate(hard_tables):
    heading = above.removeprefix("## ").split(".")[0]
    if heading not in HARD_SETS:
        continue
    else:
        test_set, items = HARD_SETS[heading]
    spread_above, spread = hard_tables[number + 2]   # means, differences to R11, spread
    assert spread_above.startswith("Spread over items") and set(means) == set(spread) == set(HARD_MODELS), above
    for name, model in HARD_MODELS.items():
        for column, metric in HARD_METRICS.items():
            if column in spread[name]:
                half_width = f"{1.96 * float(spread[name][column].split('/')[0]) / math.sqrt(items):.4f}"
            else:
                half_width = ""   # BLEU and chrF are scores of the whole set
            rows.append((test_set, model, CHUNK_S, 0.0, means[name]["delay YAAL, s"], metric, means[name][column], half_width))
for above, table in read_tables(TALK_TABLES):
    talk = above.removeprefix("## ")
    assert set(table) == set(TALK_MODELS), above
    for name, model in TALK_MODELS.items():
        for column, metric in TALK_METRICS.items():
            value, *spread_cells = table[name][column].replace("(", "").replace(",", "").replace(")", "").split()
            if spread_cells:
                half_width = f"{1.96 * float(spread_cells[0]) / math.sqrt(TALKS[talk]):.4f}"
            else:
                half_width = ""   # the table has only the mean
            rows.append((talk.lower(), model, CHUNK_S, 0.0, table[name]["LongYAAL s"], metric, value, half_width))
sys.path.insert(0, str(SCORE))
sys.argv = ["table.py", str(SCORE / "fixed_keys"), *(str(path) for run in WAITING for path in sorted((PLAN / "score/outputs").glob(f"{run}.*.jsonl")))]
with contextlib.redirect_stdout(io.StringIO()):
    from table import right, texts
yaal = json.loads((HARD_TABLES.parent / "bleu_delay.json").read_text(encoding="utf-8"))
for set_name, file_name, test_set in (("set1", "set1_real157", "hard_real"), ("set2", "set2_synth119", "hard_synthesized")):
    items = [json.loads(line)["id"] for line in open(PLAN / f"known_20261225/{file_name}.jsonl", encoding="utf-8")]
    for run, extra_wait_s in WAITING.items():
        accuracy = [100 * statistics.fmean(bool(text) and right[item, text] for text in texts[set_name][run][item]) for item in items]
        half_width = f"{1.96 * statistics.stdev(accuracy) / math.sqrt(len(items)):.4f}"
        rows.append((test_set, "ours_natural_waits", CHUNK_S, extra_wait_s, f"{statistics.fmean(yaal[set_name][run]['yaal_s'].values()):.2f}", "term_accuracy", f"{statistics.fmean(accuracy):.1f}", half_width))
expected = len(HARD_MODELS) * (len(HARD_SETS) * len(HARD_METRICS) + len(TALKS) * len(TALK_METRICS)) + len(HARD_SETS) * len(WAITING)
assert len(rows) == len({row[:4] + row[5:6] for row in rows}) == expected, len(rows)
with open(HERE / "data/scores_zh.tsv", "w", encoding="utf-8", newline="") as sink:
    writer = csv.writer(sink, delimiter="\t", lineterminator="\n")
    writer.writerow(("test_set", "model", "chunk_s", "extra_wait_s", "delay_s", "metric", "value", "half_width"))
    writer.writerows(rows)
print(f"data/scores_zh.tsv: {len(rows)} lines, {len({row[1] for row in rows})} models")
