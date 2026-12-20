---
title: Where the consensus data waits, and how many of those waits are about word sense
type: experiment
tags: [consensus, waiting, ambiguity, future-aware, training-data, word-align]
sources:
  - /home/haolingp/slurm_runs/wait_mining_20261004/ (mine_waits.py, wait_position.py, summary.txt, spans.tsv, examples.md, run_manifest.txt)
  - raw/experiments/2026-10-04-wait-mining/ (local copies of examples.md and summary.txt)
  - timing outputs (read-only): /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/consensus_decoding_prod/consensus-v5oracle-latin-aud-35k-20260929{,-segale} and consensus-v5oracle-latin-podyou-26k-20260929{,-segale}
created: 2026-10-04
updated: 2026-12-20
---

# Where the consensus data waits, and how many of those waits are about word sense

Haoling (2026-10-04) asked whether the trained consensus model fails to wait at ambiguous words because the training
data has too few such waits, and proposed to give that data more weight ("加大这个数据的比重"). Before any training, this
page counts the waits in the consensus training data and looks at what they are about.

## Data and definitions

- **Rows**: all 21,615 survivors of the two v5 oracle + English-terms timing runs ([[consensus-v5-oracle-recipe]]),
  i.e. every row that can enter a consensus training mix: audiobook 6,146 (35k run), podcast 7,563 and YouTube 7,906
  (26k run). 12,500 of them form the current even mix ([[2026-10-even-mix-method-comparison]]).
- **Per 960 ms chunk** the timing JSON gives the action and, in `sampling_audit`, the reason. A **disagreement READ** is
  a chunk where the futures voted and nothing was committed. Silent chunks (no new words, so no vote) do not count.
- **Cause of a disagreement READ**, from the verbose log (all 21,615 logs parsed; the actions match the JSON for every
  row):
  - the futures split on the first token;
  - they agreed on one token, then split (the minimum-horizon filter, `--min-consensus-horizon 2`, drops the single
    token);
  - fewer than four futures survived.
- **Wait span** = a maximal run of chunks with nothing written. Its length = the number of disagreement READs in it.
  A **long wait** has length ≥ 3, i.e. at least 2.9 s of new speech with nothing written.
- **Consensus-only wait** (even-mix rows only) = a long wait during which word-align (repo stage 7, same sentence, same
  chunks; `wordalign_v5latin_even3src_20261003/wordalign_align.tsv`) wrote something in at least 2 of the span's chunks.

## Counts

| | audiobook | podcast | YouTube |
|---|---|---|---|
| chunks that WRITE | 0.47 | 0.45 | 0.44 |
| chunks that are disagreement READs | 0.47 | 0.49 | 0.46 |
| chunks that are silent READs | 0.05 | 0.05 | 0.09 |
| rows with ≥ 1 long wait | 0.71 | 0.69 | 0.63 |

- **Cause of a disagreement READ**: split at the first token 0.67–0.71; split after one agreed token 0.27–0.31; too few
  futures ≈ 0.02.
- **Long waits**: 22,915 in 14,529 of the 21,615 rows. Length mean 3.70 chunks, SD 1.20, CV 0.32, median 3. So they
  are common but short.
- **Where long waits start**: at the start of the utterance 0.25, at the start of a new sentence (the text written
  before ends with 。！？) 0.22, inside a sentence 0.53. Audiobook has fewer sentence-start waits (0.15) than YouTube
  (0.27).
- **How they end**: a vote 16,291; the source sentence ending (the translator completes it) 4,366; the last chunk
  2,257.
- **Against word-align** (even-mix rows, 13,347 long waits):
  - word-align also wrote nothing: 974 (7 %);
  - it wrote in 1 chunk: 2,735 (20 %);
  - it wrote in ≥ 2 chunks: 9,638 (72 %). These are the consensus-only waits, in 6,923 rows: audiobook 3,522,
    podcast 3,199, YouTube 2,917.
- Consensus-only waits are therefore the normal case, not a rare one. Word-align's schedule is built from the finished
  translation, so it never has to wait for an uncertain sentence structure. This is also where most of consensus's extra
  latency comes from.

## What the waits are about (hand labels, 40 random consensus-only waits)

`examples.md` holds 40 random consensus-only waits (seed 42). For each disagreement READ it lists the competing
candidate tokens and the token the true continuation prefers. Labels assigned by reading each one:

| label | n | examples |
|---|---|---|
| Chinese word order / sentence frame: Chinese needs a later element first | 23 | "What are the different parts of an application …" → 应用程序中哪些不同部分; "We can face the future without fear if we know …" → 如果我们…; "Courts that are willing …" → 愿意受理…的法院 |
| **word sense of a word already heard**, settled by the next words | **7** | "rather tawdry" (相当 vs 而不是/反而); "Division and isolationism" (分裂 vs 部门/划分); "Sight gives us" (视觉 vs 远眺/全景); "Five was the ordinary dinner hour" (五点 vs 五个); "recognizing the organizers" (表彰/认可 vs 缅怀/纪念/确认); "And at that, of course" (此时 vs 对此/因此); "a soft rushing sort of noise … crackling" (呼啸 vs 潺潺/水流) |
| synonyms, no real ambiguity | 5 | 还有一个 / 也有; 此外 / 并且 / 而且 |
| guessing what comes next | 3 | "I repeat …" (which verb follows) |
| syntactic ambiguity | 2 | "Had hitherto failed …" (如果 vs 此前); "to have the iconic work … is really pretty special" (为了 vs 拥有…是) |

- Sense waits are 7 / 40 = 0.175 (Wilson 95 % CI about 0.09–0.32). If that share holds for all long waits, the data
  has roughly 4,000 sense waits (range about 2,000–7,000). They are real, but diluted among word-order waits.
- In several sense cases word-align writes the right sense at once ("Division" → 分裂, "Sight" → 视觉) because its
  target is the finished translation. The word-align data therefore never shows a wait for sense, while the consensus
  data does.
- The sense waits seen here last 4–6 chunks (4–6 s). Part of that is word order after the sense is settled. On
  Haoling's future-aware ambiguity test set (181 items, BABEL `slurm_runs/faa_eval_20261003/`), the end of the
  disambiguating cue comes a median 5.8 s after the ambiguous word (quartiles 4.9 / 7.1 s; MFA times). Every trained
  model writes the sense word 1.6–3.3 s after the ambiguous word, before the cue.

## Implication for upweighting

Upweighting "rows with long waits" would mostly add word-order waits, i.e. more latency everywhere, and few sense
waits. A sense-targeted recipe first needs the sense waits labelled. Proposed (not started, 2026-10-04):

> **Outcome (added 2026-12-20):** this plan was never run. The run board ends at "Waiting on Haoling: LLM-judge labels of all
> long waits" (RUN_BOARD 1866, 2026-10-04) and has no later entry for it. On 2026-10-09 the work moved to the ambiguity-aware
> sampler, where detection lists the ambiguous word itself and the timing step holds it until its `settled_chunk`
> ([[2026-10-ambiguity-sampler-v3]], [[timing-pipeline]]). No decision "dropped" is recorded either; treat the steps below as
> not pursued.

1. **Label every long wait** with an LLM judge on BABEL. Inputs per wait: the source heard so far, the text committed so
   far, the competing candidates, the text finally written. Question: is the disagreement about the meaning of a word or
   phrase already heard? Hand-check about 50 labels for precision.
2. **Build the mix**, keeping 12,500 rows and 1/3 per source. Options:
   - (A) swap rows without a sense wait for survivors that have one (9,115 survivors are outside the mix);
   - (B) repeat rows with a sense wait 2–3 times;
   - (C) both.
3. **Train consensus only** with the same settings, then evaluate on the future-aware test (main), ACL, Simul-tst and
   the three-source in-domain set.
4. **If it helps**, rebuild word-align and Hibiki on the same utterances before any paper comparison
   ([[2026-10-even-mix-method-comparison]] setup).
