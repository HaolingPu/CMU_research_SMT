# Hard-ambiguity training set: per-item reference audit prompt

Purpose: check every one of the 12,500 v3c training items (English source + Chinese reference + the
planned ambiguity) one by one before more decoding / training. Written 2026-10-15.

Recommended run: one model call per item (or 10 items per call), JSON out, driven by a script — not one
long agent session reading files. First pass Sonnet 5.5 (`claude-sonnet-5-5`), extended thinking / effort
high. Second pass Opus 5.5 (`claude-opus-5-5`) on every item the first pass did not mark `ok`, plus a
random 200 `ok` items to estimate how much the first pass misses.

Input per item (built from `train/items/p*.jsonl`, `inventory_v2.jsonl` and `v3c_list_settled.tsv`):

```json
{
  "id": "SYN0000000000_0",
  "source": "The hanging of the heavy curtain was scheduled for tomorrow, ...",
  "chunks": ["The hanging of the", "heavy curtain was", "..."],
  "reference": "悬挂厚重窗帘的工作定于明天进行，...",
  "ambiguous_word": "hanging", "word_index": 1,
  "cue": "curtain", "cue_index": 5, "cue_chunk": 2,
  "intended_sense": {"gloss": "act of suspending", "zh": ["悬挂", "..."]},
  "competing_sense": {"gloss": "execution by hanging", "zh": ["绞刑", "..."]}
}
```

---

## Prompt

You are auditing items of an English→Chinese simultaneous-translation training set built around lexical
ambiguity. Each item is one English sentence (or two), a Chinese reference translation, and one planned
ambiguous word. The source is split into the chunks a listener hears in order (`chunks`, 960 ms each); word
indices are 0-based over the whitespace-split source.

The design of every item: when the listener reaches `ambiguous_word`, both `intended_sense` and
`competing_sense` are still plausible; the `cue` word, heard later, makes `intended_sense` the only sensible
reading. The reference must translate the whole source faithfully with the intended sense.

Check the item carefully, one point at a time. Do not assume the item is correct because it was generated
on purpose; look for concrete defects.

1. **Source.** Is the English grammatical, natural for its style, and free of truncation, repetition or
   garbage? Does `ambiguous_word` appear at `word_index` and `cue` at `cue_index`?
2. **Ambiguity before the cue.** Reading only the words before the cue, is the competing sense really
   still plausible? Mark `not_ambiguous` if the earlier words already settle the sense (then the item tests
   nothing).
3. **Cue.** After the cue, is the intended sense clearly the right one? Mark `cue_not_decisive` if the
   competing sense is still reasonable, or if the sense is only settled later than the cue (give the word
   index where it is actually settled).
4. **Reference: the ambiguous word.** Does the reference render `ambiguous_word` with the intended sense?
   A good synonym that is not in the `zh` list is fine; say which Chinese span renders the word.
5. **Reference: everything else.** Faithful and complete: no omitted or added content, numbers and names
   correct, nothing mistranslated, tense / negation / modality kept. Natural, fluent Chinese with Chinese
   punctuation. Flag only real errors, not style preferences.
6. **Order.** The reference may reorder freely, but flag content that the reference moves far before the
   point where it is said in English (more than about one clause earlier) — this makes simultaneous
   targets unreliable.

Output exactly one JSON object, no other text:

```json
{
  "id": "...",
  "verdict": "ok | fix_reference | drop",
  "source_ok": true,
  "ambiguous_before_cue": true,
  "cue_decisive": true,
  "settled_word_index": 5,
  "word_rendering": "悬挂",
  "word_sense_correct": true,
  "reference_errors": [
    {"type": "omission | addition | mistranslation | wrong_sense | number_name | fluency | far_reorder",
     "span": "the Chinese (or English) text concerned",
     "explanation": "one short sentence"}
  ],
  "fixed_reference": "full corrected Chinese reference, only when verdict is fix_reference, else null",
  "confidence": "high | medium | low"
}
```

Verdict rules:
- `ok`: points 1–6 all pass (minor style issues allowed).
- `fix_reference`: the source and ambiguity design are fine but the reference has a real error; give a
  minimal correction that keeps the rest of the reference unchanged.
- `drop`: the source is broken, the word is not ambiguous before the cue, the cue does not decide the
  sense, or `ambiguous_word` / `cue` are not where the item says.

When unsure, say so with `confidence: "low"` rather than guessing `ok`.
