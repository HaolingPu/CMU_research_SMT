---
title: MFA (Montreal Forced Aligner)
type: entity
tags: [tool, alignment, audio]
sources:
  - ../codes/gigaspeech/find_bad_json_gigaspeech.py
  - ../outputs/mfa_corpus/
created: 2026-06-01
updated: 2026-12-20
---

# MFA (Montreal Forced Aligner)

Forced aligner for matching audio to text, used in the [[synthesis-pipeline]] quality filter
(`find_bad_json_gigaspeech.py` checks LLM output aligns to the audio grid via TextGrids). For the
older synthesis methods it was largely replaced by `src_trajectory` taken directly from the
[[gigaspeech]] manifest, but it is still used by [[salami]]'s `--allow-one-word` check. Outputs under
`../outputs/mfa_corpus/`, `../outputs/mfa_textgrids/`.

**Current use (note 2026-12-20).** MFA is on the main path of the hard-ambiguity data and test sets: it gives word end times
for the TTS audio and the mined GigaSpeech clips, from which the chunk gap (near / middle / far, from END times) and the cue
chunk are computed ([[2026-11-hard-set-v5]], [[2026-11-hard-set-v6-pipeline]]); the GigaSpeech hard v3 test set requires MFA
and corpus word times to give the same distance group, and the gap-2 test rule (cue after 2.88 s) reads MFA end times
([[2026-11-test-sets-and-eval-rules]]); the Simul-tst timing YAML was built with it ([[simul-tst-common]]).

Distinct from [[segale-alignment]] (token-to-segment) — MFA is audio-to-text.

## Related
- [[synthesis-pipeline]], [[salami]], [[gigaspeech]].

## Sources
- code: `../codes/gigaspeech/find_bad_json_gigaspeech.py`; outputs `../outputs/mfa_*`

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): word end times for TTS audio and mined clips (chunk gap from END times)
