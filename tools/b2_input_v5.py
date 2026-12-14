"""V5 B2 input after must guess (2026-11-09; Haoling: translate -> must guess -> B2, B2 = the WMT26 GEMBA-ESA prompt of
review_prompts.md, pass = no major error, score > 90, planned sense). The B2 tries of review_v5.py (pilot, unchanged) review
translation number <try> of a row; here a row's translations are reordered so the ones that passed must guess come
first (original order kept among them), and every other translation gets finish_reason "no must guess", which make-b2
skips like a cut translation. So try 1 reviews the first must-guess translation, try 2 the second, try 3 the third, and
a translation word-align would not have to guess is never reviewed.
  <items_all.jsonl> <must_guess dir> <translate dir> <out items.jsonl> <out translate dir>
Writes the items with at least one must-guess translation, and <out translate dir>/translations.0.jsonl with the
reordered translations plus "samples" (the original sample number of each position) and the must-guess records.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

items_path, must_guess_dir, translate_dir, out_items_path, out_translate_dir = sys.argv[1:]
must_guess = defaultdict(dict)
for path in sorted(Path(must_guess_dir).glob("must_guess.*.jsonl")):
    for record in map(json.loads, open(path, encoding="utf-8")):
        must_guess[record["rid"]][record["sample"]] = record
translations = {}
for path in sorted(Path(translate_dir).glob("translations.*.jsonl")):
    for record in map(json.loads, open(path, encoding="utf-8")):
        translations[record["rid"]] = record

Path(out_translate_dir).mkdir(parents=True, exist_ok=False)
passing_counts = Counter()
with open(out_items_path, "w", encoding="utf-8") as item_sink, \
        open(Path(out_translate_dir) / "translations.0.jsonl", "w", encoding="utf-8") as translate_sink:
    for item in map(json.loads, open(items_path, encoding="utf-8")):
        record = translations[item["rid"]]
        assert sorted(must_guess[item["rid"]]) == list(range(len(record["translations"]))), item["rid"]
        passing = [sample for sample in range(len(record["translations"])) if must_guess[item["rid"]][sample]["must_guess"]]
        failing = [sample for sample in range(len(record["translations"])) if not must_guess[item["rid"]][sample]["must_guess"]]
        passing_counts[len(passing)] += 1
        if passing:
            item_sink.write(json.dumps(item, ensure_ascii=False) + "\n")
            order = passing + failing
            translate_sink.write(json.dumps({
                "rid": item["rid"], "language": record["language"], "samples": order,
                "translations": [record["translations"][sample] for sample in order],
                "finish_reasons": [record["finish_reasons"][sample] for sample in passing] + ["no must guess"] * len(failing),
                "must_guess": [must_guess[item["rid"]][sample] for sample in order]}, ensure_ascii=False) + "\n")
        else:
            continue
print(f"{sum(passing_counts.values())} items; must-guess translations per item {dict(sorted(passing_counts.items()))}; "
      f"{sum(count for number, count in passing_counts.items() if number > 0)} items -> {out_items_path}")
