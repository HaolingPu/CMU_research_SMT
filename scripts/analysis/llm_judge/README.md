# LLM-as-a-judge (WMT25 setup)

Scores each system's ACL 60/60 output with Gemini 2.5 Pro using the WMT25 metrics shared task's LLM-judge setup
(Lavie et al., 2025, section 4.1.3 and Appendix A): one segment per call, reference-free, the shared task's 0-100
prompt verbatim, API defaults. The system score is the mean over the 468 reference sentences.

Runs on the Mac; no GPU, no BABEL queue. Data in `data/` was copied from BABEL on 2026-09-23:

| File | What |
|---|---|
| `acl_6060.en.txt` | the 468 English reference sentences (the segmentation every metric uses) |
| `<system>.acl_6060.seg1920.jsonl` | that system's SoftSegmenter-resegmented Chinese, one row per reference sentence |

Systems staged: `consensus_v5_w02`, `hibiki_qwen36_w02`, `east_even_w02` (all chunk 1920 ms, w0.2 checkpoints).

## Key

Put the key where the script reads it, never in the chat or the repo:

```bash
mkdir -p ~/.keys && chmod 700 ~/.keys
printf '%s' 'YOUR_KEY' > ~/.keys/gemini && chmod 600 ~/.keys/gemini
```

or `export GEMINI_API_KEY=...` in the shell that runs the script.

## Run

```bash
python3 judge.py --system consensus_v5_w02 --rows 100      # pilot: first 100 segments, prints cost
python3 judge.py --system consensus_v5_w02                 # the rest (resumes, skips scored rows)
python3 judge.py --system hibiki_qwen36_w02
python3 judge.py --report consensus_v5_w02 hibiki_qwen36_w02   # means, wins/ties/losses, permutation p
```

Every response is appended to `scores/<system>.acl_6060.seg1920.gemini-2.5-pro.jsonl` with its token usage, so
cost is read from the log, not estimated. `--thinking-budget 128` caps Gemini's thinking (the paper used defaults;
use the cap only if the pilot shows thinking dominating cost). `--price-in/--price-out` override the USD-per-million
assumptions (1.25 / 10.0).
