"""V5 TTS items after B2 (2026-11-09; Haoling "尽量开始 TTS"): the rows of items_b2.jsonl that pass B2 (b2_results.jsonl of
review_v5.py check-b2), in rid order, with TTS ids SYN<block * 1,000,000 + n>_0 (as select_judged_v5.py; the plan rid stays as
orig_rid) and the passing B2 record: b2_try, reference (the translation that passed), b2_answer (major / minor / score /
sense / span), and the must-guess record of that translation (span, t_write).
usage: tts_items_v5.py <block> <items_b2.jsonl> <b2_results.jsonl> <translate_mg dir> <out items.jsonl>
"""
import json
import sys
from pathlib import Path

block, items_path, results_path, translate_dir, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
passed = {row["id"]: row for row in map(json.loads, open(results_path, encoding="utf-8")) if row["b2_pass"]}
reordered = {row["rid"]: row for path in sorted(translate_dir.glob("translations.*.jsonl"))
             for row in map(json.loads, open(path, encoding="utf-8"))}
items = sorted((item for item in map(json.loads, open(items_path, encoding="utf-8")) if item["rid"] in passed),
               key=lambda item: item["rid"])
with open(out_path, "w", encoding="utf-8") as sink:
    for number, item in enumerate(items):
        result = passed[item["rid"]]
        position = result["try"] - 1
        assert reordered[item["rid"]]["translations"][position] == result["translation"], item["rid"]
        sink.write(json.dumps({**item, "rid": f"SYN{block * 1_000_000 + number:010d}_0", "orig_rid": item["rid"],
                               "b2_try": result["try"], "reference": result["translation"], "b2_answer": result["answer"],
                               "must_guess_record": reordered[item["rid"]]["must_guess"][position]},
                              ensure_ascii=False) + "\n")
print(f"{len(items)} B2-passing rows -> {out_path} (ids SYN{block * 1_000_000:010d}_0 ...)")
