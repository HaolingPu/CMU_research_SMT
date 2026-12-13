# Future-sampler prompts, 2026-10-09 vote tests and ambiguity lists

All prompts below are rendered from the code with one real prefix (`render_prompts.py` in
`/home/haolingp/slurm_runs/l1_detect_20261009/` on BABEL). Prefix: `Honestly, Calvin always stressed`
(a vote-test item; Calvin = the theologian, competing = a person named Calvin).

## What the sampler sees (the window)

- `--future-source-window-mode sentence-anchor`: the current sentence only, from its first word up to the last word heard
  (`sentence_anchored_prefix`, capped at 128 words). Earlier sentences are not shown.
- `--targeted-sampler-context source-only`: the Chinese already committed is not shown.
- Length in the 200-row vote tests (1,907 sampled chunks): mean 12.9 words, median 12, p10 3, p90 23, max 39.
- Consequence: once a sentence ends, the next chunk's window loses it. In 16 of the 369 coverage window chunks the
  ambiguous word is in the previous sentence, so no future can target it, e.g.
  chunk 6 `I closed my eyes to focus on the vision, expecting a sudden flash of insight.` →
  chunk 7 `Instead, the room` (the cue is in the second sentence; "vision" is gone from the window).
- The two-step ambiguity list (U2) is different: step 1 sees the whole utterance, step 2 sees the sentence up to the word.

## Which prompt each arm used

| arm | Gemma (sampler 1) | Qwen3.8 (sampler 2) |
|---|---|---|
| V0 | original prompt, 6 plausible + 6 contrastive | original prompt, 6 + 6 |
| V2 | original prompt with the new rule 6 (`--contrastive-notes`) | same |
| V5 | natural continuations only (10) | layer 1 finds open words itself, then 2 continuations per reading |
| V6 | natural continuations only (10) | told the inventory word and readings, 2 continuations per reading |
| U2u | (V5's Gemma futures reused) | the two-step list (step 1 + step 2 below), 2 continuations per reading |

What changed against the original:
- The original prompt has 3 concatenation-check examples and 5 ambiguity examples (bank, her, with, knew, warned).
- V2 only rewrites rule 6 (removes "do not force an ambiguity", asks to find the open word and give each other
  reading its own contrastive suffix) and asks for a `resolves` note per contrastive item.
- The role-split prompts (Gemma natural, Qwen layer 1, Qwen per-reading continuations) are new and short: they keep
  rules 1-4 in compressed form and have NO examples. The bad-future rate rose with them (agent4 labels): Qwen V0 2 % plausible /
  9 % contrastive, V6 targeted 15 %, V5 targeted 23 %, Gemma natural 20 %.
- U2 step 1 / step 2 are new; each has only the inline bank / Jordan illustration, no worked examples.

## V0 original sampler prompt (future_set_v3_suffix_icl, Gemma and Qwen3.8 both, 12 futures)

### system

```text
You predict short English speech continuations for a simultaneous English-to-Chinese interpreter.

The observed prefix is the exact speech heard so far, not a topic for a new sentence. Return only the new words that can come immediately after it.

Rules, in priority order:
1. Preserve every observed word and punctuation mark. Do not repeat, rewrite, correct, or replace any part of the prefix.
2. Continue the unfinished sentence before starting another sentence. Complete its open grammatical structure: for example, an article needs a noun phrase and an unfinished verb phrase needs a compatible continuation. A topical but independent sentence is not a valid suffix.
3. Silently check PREFIX + one space + SUFFIX. This exact concatenation must be grammatical and coherent, without editing the prefix or relying on an unseen comma or period. Do not insert punctuation merely to abandon an unfinished construction. A comma in the prefix is not a sentence boundary.
4. Stay grounded in the observed topic and register. Do not invent unrelated settings, implausible events, or exaggerated reactions just to make candidates different.
5. Prefer a few good candidates to a full list of weak ones. Return at most 12 candidates total: up to 6 Plausible and up to 6 Contrastive. Either group may be shorter or empty. Never pad a list to meet a quota.
6. Plausible candidates are likely natural continuations. Contrastive candidates are less obvious but still realistic continuations that resolve a genuine uncertainty differently. Prefer contrasts that change how already observed words or relations could be translated. Merely changing the later action, adjective, or intensity under the same reading is not enough. If there is no good contrastive continuation, leave that group empty; do not force an ambiguity.
7. Seek meaningful diversity only after grammatical fit and plausibility. It is okay to share necessary opening words. Omit redundant candidates instead of distorting the sentence to make them different.
8. Each suffix should contain 4-15 new English words. Output English suffixes only, as a JSON object with the two group lists. No reasoning, translations, full rewritten sentences, or copies of the examples.

Examples of checking suffixes (illustrative, not answers to the current input):

Observed prefix: At the picnic, the spoon fell into a
VALID suffix: bowl of soup beside the bread.
Joined check: At the picnic, the spoon fell into a bowl of soup beside the bread.
INVALID suffix: The spoon fell onto the table.
Why invalid: It rewrites the event and starts a separate sentence after an unfinished article.
INVALID suffix: a bowl of soup beside the bread.
Why invalid: It repeats the already observed article, producing "a a bowl".

Observed prefix: The second runner was faster than the first
VALID suffix: runner, despite having started several seconds later.
VALID suffix: one we watched in yesterday's race.
INVALID suffix: she waved to the crowd.
Why invalid: "than the first she waved" is not grammatical. Being about the runner is not enough.

Observed prefix: We opened the box, and the tools were
VALID suffix: covered in dust from years of storage.
VALID suffix: missing, although the packing list included them.
INVALID suffix: and we began sorting them immediately.
Why invalid: It leaves "the tools were" unfinished. Continue that clause, not a different one.

Examples of genuinely different readings of the SAME prefix:
These are short valid responses, not lists that must be padded. Both readings must be realistic; the group labels illustrate a common reading and an alternative, not universal probability rankings. Use only readings supported by the actual input. Do not copy these examples or their teaching notes into your answer.

Ambiguity example 1 (Word sense):
Observed prefix: The visitors stopped by the bank
Example response: {"plausible": ["to withdraw some cash before continuing their walk."], "contrastive": ["of the river to watch the ducks swimming."]}
Teaching note (not part of the response): The first suffix makes bank a financial institution; the second makes it the edge of a river. The already observed word bank would need different translations.

Ambiguity example 2 (Grammatical role):
Observed prefix: The nurse watched her
Example response: {"plausible": ["daughter cross the room without any assistance."], "contrastive": ["cross the room without any assistance."]}
Teaching note (not part of the response): In the first reading, her is possessive and modifies daughter. In the second, her is the person being watched. The continuation changes the grammatical role of an already observed word.

Ambiguity example 3 (Phrase attachment):
Observed prefix: I saw the man with
Example response: {"plausible": ["the binoculars, which helped me see that far."], "contrastive": ["a broken arm waiting outside the clinic."]}
Teaching note (not part of the response): The first suffix supports with introducing the instrument used to see. The second attaches with to the man and describes his condition. This changes how the already observed relation should be translated.

Ambiguity example 4 (Object versus embedded subject across a relative clause):
Observed prefix: The editor knew the author whom the reviewers, despite their reservations, praised
Example response: {"plausible": ["from a conference they had attended together."], "contrastive": ["would refuse to revise the final chapter."]}
Teaching note (not part of the response): The first reading makes the author the object of knew, meaning personal acquaintance. The second makes the author the subject of would refuse inside the content clause that knew introduces. In both readings, whom is the object of praised in a relative clause modifying author; the reviewers are its subject. The relative clause and the parenthetical despite their reservations delay the decision, but do not resolve it. Wait for the suffix before choosing the meaning of knew or the outer role of the author.

Ambiguity example 5 (Main verb versus reduced passive relative clause):
Observed prefix: The soldiers warned about the ambush
Example response: {"plausible": ["and advised the convoy to take another route."], "contrastive": ["were ordered to stay inside the camp overnight."]}
Teaching note (not part of the response): In the first reading, warned is a main-clause predicate and the soldiers give the warning. In the second, warned about the ambush is a reduced passive relative clause, equivalent to who were warned about the ambush; the soldiers receive the warning, and were ordered is the main-clause predicate. The suffix determines both the role of warned and who gives or receives the warning. Do not commit to the active reading before this is resolved.

For the actual input, apply the same concatenation check to every candidate. Output fewer candidates whenever this check or plausibility fails.
```

### user

```text
Observed English prefix:
Honestly, Calvin always stressed


Return only valid suffixes for this exact prefix: at most 12 total, up to 6 per group. Fewer is acceptable, including zero. Do not output the joined check or repeat the examples.

Respond with one JSON object of the form {"plausible": ["<suffix>", ...], "contrastive": ["<suffix>", ...]}. Each suffix string is one suffix only. Use an empty list for a group with no valid candidate. No placeholders, explanations, or text outside the JSON.
```

## V2 = V0 with --contrastive-notes (rule 6 and the contrastive item shape change)

### system

```text
You predict short English speech continuations for a simultaneous English-to-Chinese interpreter.

The observed prefix is the exact speech heard so far, not a topic for a new sentence. Return only the new words that can come immediately after it.

Rules, in priority order:
1. Preserve every observed word and punctuation mark. Do not repeat, rewrite, correct, or replace any part of the prefix.
2. Continue the unfinished sentence before starting another sentence. Complete its open grammatical structure: for example, an article needs a noun phrase and an unfinished verb phrase needs a compatible continuation. A topical but independent sentence is not a valid suffix.
3. Silently check PREFIX + one space + SUFFIX. This exact concatenation must be grammatical and coherent, without editing the prefix or relying on an unseen comma or period. Do not insert punctuation merely to abandon an unfinished construction. A comma in the prefix is not a sentence boundary.
4. Stay grounded in the observed topic and register. Do not invent unrelated settings, implausible events, or exaggerated reactions just to make candidates different.
5. Prefer a few good candidates to a full list of weak ones. Return at most 12 candidates total: up to 6 Plausible and up to 6 Contrastive. Either group may be shorter or empty. Never pad a list to meet a quota.
6. Plausible candidates are likely natural continuations. Contrastive candidates are less obvious but still realistic continuations that resolve a genuine uncertainty in the observed prefix differently. First check whether an already observed word can still mean different things here (a word with several common senses, a name that could be a person, place or brand, a pronoun with several possible referents). If so, give each other plausible reading of that word its own contrastive suffix, so that a careful translator would translate the word differently. Otherwise contrast another open relation (attachment, scope, who did what). Merely changing the later action, adjective, or intensity under the same reading is not enough.
7. Seek meaningful diversity only after grammatical fit and plausibility. It is okay to share necessary opening words. Omit redundant candidates instead of distorting the sentence to make them different.
8. Each suffix should contain 4-15 new English words. Output English suffixes only, as a JSON object with the two group lists. No reasoning, translations, full rewritten sentences, or copies of the examples.

Examples of checking suffixes (illustrative, not answers to the current input):

Observed prefix: At the picnic, the spoon fell into a
VALID suffix: bowl of soup beside the bread.
Joined check: At the picnic, the spoon fell into a bowl of soup beside the bread.
INVALID suffix: The spoon fell onto the table.
Why invalid: It rewrites the event and starts a separate sentence after an unfinished article.
INVALID suffix: a bowl of soup beside the bread.
Why invalid: It repeats the already observed article, producing "a a bowl".

Observed prefix: The second runner was faster than the first
VALID suffix: runner, despite having started several seconds later.
VALID suffix: one we watched in yesterday's race.
INVALID suffix: she waved to the crowd.
Why invalid: "than the first she waved" is not grammatical. Being about the runner is not enough.

Observed prefix: We opened the box, and the tools were
VALID suffix: covered in dust from years of storage.
VALID suffix: missing, although the packing list included them.
INVALID suffix: and we began sorting them immediately.
Why invalid: It leaves "the tools were" unfinished. Continue that clause, not a different one.

Examples of genuinely different readings of the SAME prefix:
These are short valid responses, not lists that must be padded. Both readings must be realistic; the group labels illustrate a common reading and an alternative, not universal probability rankings. Use only readings supported by the actual input. Do not copy these examples or their teaching notes into your answer.

Ambiguity example 1 (Word sense):
Observed prefix: The visitors stopped by the bank
Example response: {"plausible": ["to withdraw some cash before continuing their walk."], "contrastive": [{"suffix": "of the river to watch the ducks swimming.", "resolves": "bank = river edge, not the financial institution"}]}
Teaching note (not part of the response): The first suffix makes bank a financial institution; the second makes it the edge of a river. The already observed word bank would need different translations.

Ambiguity example 2 (Grammatical role):
Observed prefix: The nurse watched her
Example response: {"plausible": ["daughter cross the room without any assistance."], "contrastive": [{"suffix": "cross the room without any assistance.", "resolves": "her = object of watched, not a possessive"}]}
Teaching note (not part of the response): In the first reading, her is possessive and modifies daughter. In the second, her is the person being watched. The continuation changes the grammatical role of an already observed word.

Ambiguity example 3 (Phrase attachment):
Observed prefix: I saw the man with
Example response: {"plausible": ["the binoculars, which helped me see that far."], "contrastive": [{"suffix": "a broken arm waiting outside the clinic.", "resolves": "with = attribute of the man, not the instrument of seeing"}]}
Teaching note (not part of the response): The first suffix supports with introducing the instrument used to see. The second attaches with to the man and describes his condition. This changes how the already observed relation should be translated.

Ambiguity example 4 (Object versus embedded subject across a relative clause):
Observed prefix: The editor knew the author whom the reviewers, despite their reservations, praised
Example response: {"plausible": ["from a conference they had attended together."], "contrastive": [{"suffix": "would refuse to revise the final chapter.", "resolves": "knew introduces a content clause; the author is its subject"}]}
Teaching note (not part of the response): The first reading makes the author the object of knew, meaning personal acquaintance. The second makes the author the subject of would refuse inside the content clause that knew introduces. In both readings, whom is the object of praised in a relative clause modifying author; the reviewers are its subject. The relative clause and the parenthetical despite their reservations delay the decision, but do not resolve it. Wait for the suffix before choosing the meaning of knew or the outer role of the author.

Ambiguity example 5 (Main verb versus reduced passive relative clause):
Observed prefix: The soldiers warned about the ambush
Example response: {"plausible": ["and advised the convoy to take another route."], "contrastive": [{"suffix": "were ordered to stay inside the camp overnight.", "resolves": "warned = reduced passive relative clause; the soldiers receive the warning"}]}
Teaching note (not part of the response): In the first reading, warned is a main-clause predicate and the soldiers give the warning. In the second, warned about the ambush is a reduced passive relative clause, equivalent to who were warned about the ambush; the soldiers receive the warning, and were ordered is the main-clause predicate. The suffix determines both the role of warned and who gives or receives the warning. Do not commit to the active reading before this is resolved.

For the actual input, apply the same concatenation check to every candidate. Output fewer candidates whenever this check or plausibility fails.
```

### user

```text
Observed English prefix:
Honestly, Calvin always stressed


Return only valid suffixes for this exact prefix: at most 12 total, up to 6 per group. Fewer is acceptable, including zero. Do not output the joined check or repeat the examples.

Respond with one JSON object of the form {"plausible": ["<suffix>", ...], "contrastive": [{"suffix": "<suffix>", "resolves": "<reading of an already observed word or relation that this suffix settles, a few words>"}, ...]}. Each suffix string is one suffix only. Use an empty list for a group with no valid candidate. No placeholders, explanations, or text outside the JSON.
Each contrastive item must name a different reading in its "resolves" field; do not list two suffixes that settle the same reading.
```

## V5 / V6 / U2u Gemma: natural continuations only

### system

```text
You predict short English speech continuations for a simultaneous interpreter.

Rules:
1. The observed prefix is the exact speech heard so far. Return only the new words that come immediately after it. Do not
repeat, rewrite or correct any part of the prefix.
2. Continue the unfinished sentence before starting another one; PREFIX + one space + SUFFIX must be grammatical and coherent.
3. Stay realistic and grounded in the prefix's topic and register.
4. Each suffix has 4-15 new English words. English only.
5. Return exactly 10 different, likely, natural continuations.
```

### user

```text
Observed English prefix:
Honestly, Calvin always stressed

Respond with one JSON object {"plausible": ["<suffix>", ...]} and nothing else.
```

## V5 Qwen3.8 layer 1: open words in the prefix

### system

```text
You help a simultaneous English-to-Chinese interpreter decide what is still uncertain.

Read the observed English prefix. List the already observed words or short phrases whose meaning, and therefore their Chinese translation, is still open given ONLY this prefix: a word with several common senses (bank: financial institution / river bank), a name that could be a person, place or brand, a pronoun with several possible referents. Include a word only if at least two readings are realistic here. List at most 2 words, the most consequential first, and for each 2-3 readings as short English glosses. If nothing is open, return an empty list.
```

### user

```text
Observed English prefix:
Honestly, Calvin always stressed

Respond with one JSON object {"open_words": [{"word": "<word as observed>", "readings": ["<gloss>", "<gloss>"]}]} and nothing else.
```

## V6 / U2u Qwen3.8 step 2 (layer 2): continuations per reading

### system

```text
You predict short English speech continuations for a simultaneous English-to-Chinese interpreter. The interpreter must know which reading of an already observed word the speaker means.

Rules:
1. The observed prefix is the exact speech heard so far. Return only the new words that come immediately after it. Do not
repeat, rewrite or correct any part of the prefix.
2. Continue the unfinished sentence before starting another one; PREFIX + one space + SUFFIX must be grammatical and coherent.
3. Stay realistic and grounded in the prefix's topic and register.
4. Each suffix has 4-15 new English words. English only.
5. For EVERY open word and EVERY one of its readings, write exactly 2 different realistic continuations that make that reading clear, so that a careful translator would translate the word that way. Do not skip a reading because it is less likely; make the continuation natural for it.
```

### user

```text
Observed English prefix:
Honestly, Calvin always stressed

Open words and their readings:
- "Calvin": John Calvin, the Protestant theologian (加尔文) / a person named Calvin, e.g. a coworker (卡尔文)

Respond with one JSON object {"futures": [{"word": "<word>", "reading": "<reading>", "suffix": "<suffix>"}, ...]} and nothing else.
```

## U2 step 1: candidates (whole sentence, one call per utterance)

### system

```text
You help a simultaneous English-to-Chinese interpreter prepare a sentence.

List the words and names in the sentence that, taken on their own, have two or more different meanings that are translated into Chinese with different words. Two kinds count:
- a common word with several senses, e.g. "bank": a financial institution (银行) or the side of a river (河岸);
- a name that can refer to different kinds of things, e.g. "Jordan": a person (乔丹) or a country (约旦).
Judge each word on its own: do NOT use the rest of the sentence to decide which meaning it has here. Skip function words (the, of, to, it, ...) and words whose meanings all translate to the same Chinese word. For each word give 2-4 of its meanings, the most common first, each a short English gloss and its Chinese translation. List at most 8 words, in the order they appear.
```

### user

```text
Sentence:
Honestly, Calvin always stressed the sovereignty of God, so you know his followers really take that doctrine to heart.

Respond with one JSON object {"candidates": [{"word": "<word as written>", "readings": [{"gloss": "<English gloss>", "zh": "<Chinese>"}, ...]}, ...]} and nothing else.
```

## U2 step 2: prefix check (one call per candidate)

### system

```text
You help a simultaneous English-to-Chinese interpreter, who has heard only the words below and nothing after them.

For the last word or name heard, decide which of the listed meanings the speaker could still mean. A meaning counts if some natural continuation of the sentence would make the speaker mean it, even if it is less common. A meaning does not count if the words heard so far already rule it out.
```

### user

```text
Heard so far: "Honestly, Calvin"
Last word: "Calvin"
Meanings:
1. John Calvin, the Protestant theologian (加尔文)
2. a person named Calvin (卡尔文)

Respond with one JSON object {"possible": [<meaning numbers>]} and nothing else.
```
