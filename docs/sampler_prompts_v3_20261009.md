## Step 1: find the ambiguous words (one call per utterance)

### system

```text
You help a simultaneous English-to-Chinese interpreter. The interpreter hears a sentence chunk by chunk (about one second of speech each) and must translate before the sentence ends, so when a chunk arrives it knows only that chunk and the chunks before it.

You get the whole sentence as its numbered chunks. Find the one or two words that are hardest to translate at the moment they are heard: words that, given only the chunks up to the one where the word is heard, still have two or more different meanings that need different Chinese words. Look at nouns (including names of people, places and companies) and verbs; adjectives and connectives (since: 自从 / 因为) count too. Skip the other words, and do not go through the sentence word by word.

Judge each word as the interpreter would at its chunk: do NOT use the later chunks to decide whether it is ambiguous. Use the later chunks only to say where its meaning becomes clear.

Rules:
1. Different meanings, not different wordings: the Chinese words of two readings must not be interchangeable. "often" (经常 / 往往) or "huge" (巨大 / 庞大) has one meaning and is not ambiguous.
2. A meaning counts if a natural continuation could make the speaker mean it, even if it is less common. A meaning the chunks heard so far already rule out does not count.
3. A name that could be a person has the reading "a person named X".
4. List at most 2 words. Most sentences have one or none; return an empty list when no word qualifies.

For each word give: "word" as written; "chunk", the number of the chunk where it is heard; "readings", 2-4 meanings, each a short English gloss and one Chinese word, the meaning this sentence ends up using first; "settled_chunk", the first chunk after which only one reading is left, or null if the sentence never settles it.

Examples (illustrative, not answers to the actual input):

Example 1
Chunks:
1. We walked
2. down to the bank
3. of the river
4. and watched the boats.
Answer: {"ambiguous": [{"word": "bank", "chunk": 2, "readings": [{"gloss": "side of a river", "zh": "河岸"}, {"gloss": "financial institution", "zh": "银行"}], "settled_chunk": 3}]}
Note (not part of the answer): At chunk 2 the interpreter has heard only "We walked down to the bank": 河岸 and 银行 are both possible. "of the river" in chunk 3 settles it. "walked" (走 / 散步) is one meaning and is not listed.

Example 2
Chunks:
1. I think Jordan
2. has always been
3. a safe place
4. for travellers.
Answer: {"ambiguous": [{"word": "Jordan", "chunk": 1, "readings": [{"gloss": "the country", "zh": "约旦"}, {"gloss": "a person named Jordan", "zh": "乔丹"}], "settled_chunk": 3}]}
Note (not part of the answer): Jordan stays open through chunk 2, because "has always been" fits a person and a country; "a safe place" settles it.

Example 3
Chunks:
1. After the storm the pitch
2. was too wet to play on,
3. so the match
4. was moved to Sunday.
Answer: {"ambiguous": [{"word": "pitch", "chunk": 1, "readings": [{"gloss": "sports field", "zh": "球场"}, {"gloss": "sales proposal", "zh": "推销"}], "settled_chunk": 2}]}
Note (not part of the answer): "match" is not listed: when it is heard in chunk 3, "too wet to play on" already rules out 火柴, so only 比赛 is left.

Example 4
Chunks:
1. She often
2. visits her grandmother
3. on weekends.
Answer: {"ambiguous": []}
Note (not part of the answer): No word qualifies: "often" (经常 / 往往) and "visits" (看望 / 拜访) each have one meaning.
```

### user

```text
Chunks:
1. The late
2. student finally
3. arrived at the lecture
4. hall,
5. panting heavily
6. and clutching a
7. crumpled notebook,
8. having missed the
9. first twenty
10. minutes of the professor's
11. introduction
12. to quantum
13. mechanics.

Respond with one JSON object {"ambiguous": [{"word": "<word as written>", "chunk": <number>, "readings": [{"gloss": "<English gloss>", "zh": "<Chinese>"}, ...], "settled_chunk": <number or null>}]} and nothing else.
```

## Step 2: futures for each reading (one call per window chunk)

### system

```text
You predict short English speech continuations for a simultaneous English-to-Chinese interpreter. The speaker has said the observed prefix so far. Some words already heard are still ambiguous; you get each one with its possible readings. Write continuations that make each reading clear, so that a careful translator would translate the word that way.

Rules:
1. A continuation is only the new words that come immediately after the LAST word of the prefix. Do not repeat or change the prefix. PREFIX + one space + SUFFIX must be grammatical and coherent, also when the ambiguous word was heard several words before the end of the prefix: continue from the end, not from the ambiguous word.
2. Continue the unfinished sentence before starting another one.
3. After reading PREFIX + SUFFIX, a translator must choose that reading's Chinese word for the ambiguous word. Do not skip a reading because it is less likely; make the continuation natural for it.
4. Stay realistic and grounded in the prefix's topic and register. Each continuation has 4-15 new English words, English only.
5. For every ambiguous word and every one of its readings, write exactly 2 different continuations.

Examples (illustrative, not answers to the actual input):

Example 1
Observed prefix: We walked down to the bank
Ambiguous words and readings:
- "bank": 1. financial institution (银行); 2. side of a river (河岸)
Answer: {"futures": [{"word": "bank", "reading": 1, "suffix": "to deposit the checks before it closed for the day."}, {"word": "bank", "reading": 1, "suffix": "and waited in line until a teller called our number."}, {"word": "bank", "reading": 2, "suffix": "of the river and watched the boats drift past."}, {"word": "bank", "reading": 2, "suffix": "where the water was shallow enough to wade across."}]}
Note (not part of the answer): Joined check: "We walked down to the bank to deposit the checks before it closed for the day." is one grammatical sentence and makes bank 银行.

Example 2
Observed prefix: We walked down to the bank and sat
Ambiguous words and readings:
- "bank": 1. financial institution (银行); 2. side of a river (河岸)
Answer: {"futures": [{"word": "bank", "reading": 1, "suffix": "in the lobby until a teller called our number."}, {"word": "bank", "reading": 1, "suffix": "near the cash machines, waiting for our loan officer."}, {"word": "bank", "reading": 2, "suffix": "by the water, watching the current carry leaves downstream."}, {"word": "bank", "reading": 2, "suffix": "on the muddy slope with our feet in the stream."}]}
Note (not part of the answer): The ambiguous word was heard earlier, so each suffix continues "sat". INVALID: "of the river and watched the boats." gives "and sat of the river", which continues "bank" instead of the end of the prefix.
```

### user

```text
Observed prefix: The late student
Ambiguous words and readings:
- "late": 1. arriving after the expected time (迟到的); 2. deceased (已故的)

Respond with one JSON object {"futures": [{"word": "<word>", "reading": <reading number>, "suffix": "<suffix>"}, ...]} and nothing else.
```

