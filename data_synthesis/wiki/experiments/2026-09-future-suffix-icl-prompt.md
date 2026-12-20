---
title: Future suffix-ICL prompt v3 (design note, text format, superseded by JSON schema)
type: experiment
tags: [synthesis, prompt, suffix-icl, future-set, superseded]
sources:
  - ../codes/gigaspeech/future_sampling/ambiguity_sampler_prompt.py
created: 2026-09-07
updated: 2026-12-20
---

# Future Suffix ICL Prompt (design note, 2026-09-07; text format, superseded)

> **Outcome (added 2026-12-20):** the title originally read "Opt-In, Not Yet GPU-Tested". It was GPU-tested the same day (50/50 cases, jobs 10345647 / 10345648, 2026-09-07 15:42 UTC). That evening the response format changed from the `Plausible` / `Contrastive` headings described below to a JSON object parsed with `json.loads` and requested through vLLM `structured_outputs`; the JSON version shipped as the v4 35k run. See [[2026-09-suffix-icl-v3-50cases]] (pilots and shipping), [[ambiguity-future-set]] (current description) and the rendered text-format prompt [[2026-09-future-suffix-icl-prompt-preview]]. The "47 unit tests" below is the 2026-09-07 count (later 37-49 on the pilot page).

## Status and Scope

Implemented locally on 2026-09-07 after inspection of case
`AUD0000000003_1015` in the completed 50-case source-only boundary pilot.
As of this note's writing no new generation job had been submitted and no model had been removed.
The frozen pilot runtime, previous outputs, translator prompt, filtering,
consensus thresholds, and 12,500-row training recipe are unchanged.

The new prompt is `future_set_v3_suffix_icl`. The historical default remains
`future_set_v2_two_groups` so an existing command does not silently change method.

## Prompt Changes

- Treat the observed prefix as immutable speech to continue, not a topic.
- Finish an open grammatical structure before starting a new sentence.
- Check the literal concatenation of prefix, a space, and suffix; do not depend
  on an invisible comma or period to make it work.
- Request at most 20 candidates per model, up to 10 per group. Either group
  may be shorter or explicitly empty. Never pad a list with weak candidates.
- Put grammatical fit and plausibility ahead of semantic diversity.
- Include generic valid/invalid examples for an unfinished article, a comparison,
  and an unfinished verb phrase. Do not include case 1015's reference translation
  or its real future words in the examples.
- Include five same-prefix ambiguity demonstrations with actual two-group
  responses: bank as financial institution versus river edge; her as possessive
  versus object; with as an instrument versus a modifier of a person. Explain
  the change in reading, not just a change of later action or descriptive detail.
- The two added structural examples cover knew taking an author as its object
  versus a content clause with the author as its subject, with an intervening
  relative clause and parenthetical; and warned as an active main verb versus
  a reduced passive relative clause. The editor example uses formal whom as
  the object of praised in both readings, independently of the outer ambiguity.

The complete rendered system/user messages and request-building code are in
[[2026-09-future-suffix-icl-prompt-preview]]. This is a local
preview, not a saved response or HTTP capture from a GPU run.

The parser uses the `Plausible` and `Contrastive` headings rather than assuming
that the first ten returned items are plausible. Short valid responses do not
create fictitious `missing_or_invalid` candidates. An explicit empty group is
written as `None`; malformed or truncated group structure raises an error rather
than silently being treated as intentional abstention. This is structural
validation, not a grammatical quality guarantee.

Existing cleanup and diversity filters are deliberately unchanged, including
their known inability to reject every malformed prefix/suffix join. Prompt v3
does not claim to fix that validator gap. Fewer than four retained candidates
across the samplers still trigger READ under the existing timing rule.

## Activation for a Future Pilot

Append this option to a copy of the source-only boundary pilot configuration:

```sh
--targeted-prompt-version future_set_v3_suffix_icl
```

Keep `--targeted-sampler-context source-only`, sentence anchoring, conservative
sentence-end completion, matching terminal punctuation, seed, endpoints, and
all other settings identical between prompt arms. The version is recorded in
verbose output, per-chunk sampling audit, timing settings, and selected-candidate
metadata. Both configured sampler models receive the selected version.

Use a new output root and separately frozen runtime; never point this treatment
at the completed 50-case output directories or reuse their completion markers.

## Verification and Next Comparison

Local verification: all 47 future-sampling unit tests pass, including legacy
defaults, variable group sizes, explicit empty groups, correct group routing,
malformed-response rejection, source-only context, dual-model version forwarding,
and unchanged READ behavior when too few candidates remain. The ambiguity
demonstrations are checked for length and group parsing, and a mocked dual-model
call checks both templates, messages, endpoint paths, and request parameters.
These tests use mocked model responses and do not demonstrate improved
generation quality.

First compare v2 versus v3 with both models retained on the same small case set.
Measure per-model usable suffix counts, bad joins that survive filtering, format
errors, READ/WRITE behavior, and paired text quality/latency. Inspect unselected
raw outputs as well as retained futures. A Qwen-only arm is a separate model
ablation, with candidate budgets and actual retained voter counts reported.
Do not attribute any improvement specifically to examples alone: v3 also changes
count requirements and diversity instructions.
