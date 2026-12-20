---
title: Complete suffix-ICL v3 prompt and LLM call (text-format preview, superseded)
type: experiment
tags: [prompt, suffix-icl, preview, superseded]
sources:
  - ../codes/gigaspeech/future_sampling/ambiguity_sampler_prompt.py
  - ../codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py
created: 2026-09-07
updated: 2026-12-20
---

# Complete Suffix ICL Prompt and LLM Call

> **Superseded (note 2026-12-20):** this is the text-format prompt of 2026-09-07 (numbered lists under `Plausible` / `Contrastive` headings). The same evening it was replaced by a JSON-schema request (`{"plausible": [...], "contrastive": [...]}` via vLLM `structured_outputs`; code `ambiguity_sampler_prompt.py:210`, `:243`), which is what the v4 35k run used; see [[2026-09-suffix-icl-v3-50cases]]. The system-message rules and the five ambiguity examples are still the content of the prompt; only the output-format instructions in the user message differ. `_sample_coordinated_future_set` is now at `consensus_decoding_token_id_level_instruct.py:1107` (the line number below is the 2026-09-07 one). The v3 results exist (50/50 pilot cases, 2026-09-07; v4 35k run); the "no results yet" sentence at the end is the state at writing.

This is a local preview of the revised `future_set_v3_suffix_icl`, not a model
response or an HTTP capture. No GPU job had been submitted for this revision when this was written.

Rendered directly from `ambiguity_sampler_prompt.py` using case 1015, chunk 8:
- Observed source prefix: `This giant was even more furious than the first`.
- Maximum candidates per model: 20, up to 10 per group.
- Target language label: Chinese; committed target context: empty (source-only).
- All examples below are illustrative, not this case's reference or future text.

The following two messages are complete, before the model-specific chat template.

## System Message

```text
You predict short English speech continuations for a simultaneous English-to-Chinese interpreter.

The observed prefix is the exact speech heard so far, not a topic for a new sentence. Return only the new words that can come immediately after it.

Rules, in priority order:
1. Preserve every observed word and punctuation mark. Do not repeat, rewrite, correct, or replace any part of the prefix.
2. Continue the unfinished sentence before starting another sentence. Complete its open grammatical structure: for example, an article needs a noun phrase and an unfinished verb phrase needs a compatible continuation. A topical but independent sentence is not a valid suffix.
3. Silently check PREFIX + one space + SUFFIX. This exact concatenation must be grammatical and coherent, without editing the prefix or relying on an unseen comma or period. Do not insert punctuation merely to abandon an unfinished construction. A comma in the prefix is not a sentence boundary.
4. Stay grounded in the observed topic and register. Do not invent unrelated settings, implausible events, or exaggerated reactions just to make candidates different.
5. Prefer a few good candidates to a full list of weak ones. Return at most 20 candidates total: up to 10 Plausible and up to 10 Contrastive. Either group may be shorter or empty. Never pad a list to meet a quota.
6. Plausible candidates are likely natural continuations. Contrastive candidates are less obvious but still realistic continuations that resolve a genuine uncertainty differently. Prefer contrasts that change how already observed words or relations could be translated. Merely changing the later action, adjective, or intensity under the same reading is not enough. If there is no good contrastive continuation, leave that group empty; do not force an ambiguity.
7. Seek meaningful diversity only after grammatical fit and plausibility. It is okay to share necessary opening words. Omit redundant candidates instead of distorting the sentence to make them different.
8. Each suffix should contain 4-15 new English words. Output English suffixes only, with the two group headings and numbered items. No reasoning, translations, full rewritten sentences, or copies of the examples.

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
Example response:
Plausible
1. to withdraw some cash before continuing their walk.
Contrastive
1. of the river to watch the ducks swimming.
Teaching note (not part of the response): The first suffix makes bank a financial institution; the second makes it the edge of a river. The already observed word bank would need different translations.

Ambiguity example 2 (Grammatical role):
Observed prefix: The nurse watched her
Example response:
Plausible
1. daughter cross the room without any assistance.
Contrastive
1. cross the room without any assistance.
Teaching note (not part of the response): In the first reading, her is possessive and modifies daughter. In the second, her is the person being watched. The continuation changes the grammatical role of an already observed word.

Ambiguity example 3 (Phrase attachment):
Observed prefix: I saw the man with
Example response:
Plausible
1. the binoculars, which helped me see that far.
Contrastive
1. a broken arm waiting outside the clinic.
Teaching note (not part of the response): The first suffix supports with introducing the instrument used to see. The second attaches with to the man and describes his condition. This changes how the already observed relation should be translated.

Ambiguity example 4 (Object versus embedded subject across a relative clause):
Observed prefix: The editor knew the author whom the reviewers, despite their reservations, praised
Example response:
Plausible
1. from a conference they had attended together.
Contrastive
1. would refuse to revise the final chapter.
Teaching note (not part of the response): The first reading makes the author the object of knew, meaning personal acquaintance. The second makes the author the subject of would refuse inside the content clause that knew introduces. In both readings, whom is the object of praised in a relative clause modifying author; the reviewers are its subject. The relative clause and the parenthetical despite their reservations delay the decision, but do not resolve it. Wait for the suffix before choosing the meaning of knew or the outer role of the author.

Ambiguity example 5 (Main verb versus reduced passive relative clause):
Observed prefix: The soldiers warned about the ambush
Example response:
Plausible
1. and advised the convoy to take another route.
Contrastive
1. were ordered to stay inside the camp overnight.
Teaching note (not part of the response): In the first reading, warned is a main-clause predicate and the soldiers give the warning. In the second, warned about the ambush is a reduced passive relative clause, equivalent to who were warned about the ambush; the soldiers receive the warning, and were ordered is the main-clause predicate. The suffix determines both the role of warned and who gives or receives the warning. Do not commit to the active reading before this is resolved.

For the actual input, apply the same concatenation check to every candidate. Output fewer candidates whenever this check or plausibility fails.
```

## User Message

```text
Observed English prefix:
This giant was even more furious than the first


Return only valid suffixes for this exact prefix: at most 20 total, up to 10 per group. Fewer is acceptable, including zero. Do not output the joined check or repeat the examples.

Use both headings exactly as shown below. Under each heading, number only the candidates you actually provide, starting at 1. For an empty group write None on its own line. Do not include placeholders or explanations.

Plausible
<numbered suffixes, or None>
Contrastive
<numbered suffixes, or None>
```

## Actual Request Construction

Source: `consensus_decoding_token_id_level_instruct.py`,
`_sample_coordinated_future_set`, starting at line 912.
The following is the actual request-building code, not a new implementation.
Its arguments are supplied by the timing configuration.

```python
sampler_committed = "" if sampler_context == "source-only" else committed_text
messages = build_coordinated_future_messages(
    observed_source=observed_source,
    target_lang=target_lang,
    committed_text=sampler_committed,
    num_candidates=num_futures,
    prompt_version=prompt_version,
)

# One response contains the whole list, allowing the instruction-tuned model
# to compare candidates and avoid duplicating its own likely completion.
prompt = sampler_tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=False,
    enable_thinking=False,
)

base = normalize_api_base(api_base)
payload: Dict[str, Any] = {
    "model": api_model,
    "prompt": prompt,
    "max_tokens": max(max_tokens, 32 * num_futures),
    "temperature": sample_temperature,
    "top_p": top_p,
    "n": 1,
    "presence_penalty": 0.15,
    "stop": ["<|im_end|>", "<end_of_turn>", "<|endoftext|>", "<|eot_id|>"],
}
if sampler_seed is not None:
    import zlib
    payload["seed"] = (int(sampler_seed) + zlib.crc32(f"{observed_source}|{sampler_committed}|{api_model}".encode("utf-8"))) % (2**31)
try:
    data = _http_json(f"{base}/completions", payload=payload, timeout=api_timeout)
except Exception:
    if fail_on_api_error:
        raise
    return [], [], []
```

Each configured sampler uses its own tokenizer/chat template. Both receive the
same system/user message contents for the same source-only prefix and prompt
version, but the serialized template and model-dependent seed can differ.
`normalize_api_base` supplies the `/v1` base; the HTTP helper sends a JSON POST to
`/v1/completions`, not `/chat/completions`. The rendered chat-template string is
sent in the `prompt` field.

With the current sampler defaults and a 20-candidate budget, each model gets one
request with `n=1`, `max_tokens=640`, `temperature=1.0`, `top_p=0.98`, and
`presence_penalty=0.15`. When enabled, the seed is derived from the configured seed,
source prefix, permitted target context, and served model name. This is one
numbered-list response per model, not 20 independent requests.

The response text is parsed by group heading and passed through the existing
filters. Retained suffixes are joined to the translator's full observed English;
the translator also receives the committed Chinese and pending consensus tokens.
That is a separate model/probe call, not part of the future sampler prompt.

Activation: add `--targeted-prompt-version future_set_v3_suffix_icl` to a fresh
copy of the source-only pilot configuration. Keep `--targeted-sampler-context source-only` and the existing sentence-anchor/boundary settings. Historical v2
remains the default; neither the completed pilot nor the live website contains
new v3-generated results yet.
