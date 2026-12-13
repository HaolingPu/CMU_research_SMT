# Future Consensus Trajectory Viewer

This tool packages completed per-utterance consensus outputs into a mentor-facing,
read-only review site. It shows the source ASR chunks, committed translation deltas,
READ/WRITE actions, selected Gemma/Qwen futures, final prediction, reference, metrics,
and the extracted GigaSpeech audio segment.

The main view is a six-column step table: chunk number/action, new source chunk,
sampler `future_source_prefix`, translator observed source, new Chinese delta,
and Chinese committed after the step. New text is highlighted green; a sampler
window reset is marked amber. The header displays the original `src_text_full`
units, including their boundaries. Empty deltas are explicitly shown as no change.

Expand **LLM inputs and futures** below any row to inspect the recorded sampler
prefix, full observed source, Chinese committed **before** the step, and the
translator source formed with each retained future. Joined inputs are reconstructed
only when the recorded join mode is `space`, not presented as recorded HTTP payloads.
Other or unrecorded modes show the source and future separately without guessing
inserted punctuation.
Consensus probes also append the pending tokens accepted so far within the step
to the assistant prefix; those tokens remain visible in the consensus trace.
The final chunk uses the observed source and committed Chinese without sampling
futures. Missing sampler inputs are labeled unavailable rather than replaced by
the translator context. The observed-source history toggle shows an extra copy
of cumulative source alongside each incoming chunk.

## Actual sampler inputs and skipped steps

The table distinguishes a **prepared** `future_source_prefix` from an actual
sampling dispatch. In legacy logs the prefix is printed even when unused.
`[Step 1-2] future_sampling total=0` still means the sampling branch ran; a READ
or prefix line alone is not evidence of a call. `[SentenceEnd]`, `[Final]`, and
`[NoNewSource]` identify skipped sampling and its reason. Missing evidence stays
unknown, including the last row: row position does not prove a model call.

New decoder logging writes `[FutureSampling]` JSON before each chunk's model
work, flushes once per chunk, and saves the same events in `sampling_audit`.
`input_source_prefix` is the exact argument passed to the sampler, preserving
whitespace; it is null for skipped steps. `invoked` means dispatch, not successful
HTTP completion. The event also records the window mode and the Chinese context
actually included (empty for source-only). Raw/selected candidates and filter
summaries are unchanged.

The details panel shows the exact string with whitespace escapes, translator
context, and raw versus adjusted boundary deltas from `boundary_audit`. This
keeps punctuation corrections and immutable-prefix conflicts visible.

**The completed 50-case pilot used its immutable runtime without the new
structured log event.** Its existing prefix and branch logs are supported. Do not
rerun the decoder just to get the new log format.

## Build the 50-case comparison after completion

First require the pilot's report/guard to validate all 100 outputs. Then build
one bundle per arm, preserving the same TSV order. Do not mix the two arms in a
flat directory, since both contain the same utterance IDs.

```bash
python3 data_synthesis/tools/trajectory_viewer/build_review_bundle.py \
  --decode-root <pilot_output_root> --pilot-arm baseline \
  --input-tsv <pilot_run>/selection/input_50.tsv \
  --output-dir <new_review_root>/baseline --limit 50 --require-complete \
  --run-name '50-case baseline'
python3 data_synthesis/tools/trajectory_viewer/build_review_bundle.py \
  --decode-root <pilot_output_root> --pilot-arm source_only_boundary \
  --input-tsv <pilot_run>/selection/input_50.tsv \
  --output-dir <new_review_root>/source_only_boundary --limit 50 --require-complete \
  --run-name '50-case source-only sentence boundary'
```

Serve the new review root and link `/baseline/#case=<id>` and
`/source_only_boundary/#case=<id>`. Keep previous viewer bundles and results.
Copy this tool's `comparison.html` to the review root as `index.html`, along with
the validated `pilot_summary.json` and `case_comparison.csv`. The comparison page
requires exactly 50 unique matched IDs, lists every pair, and can sort regressions
first without removing cases. It does not substitute synthesis metrics for speech
evaluation. The 2026-09-07 completed bundle is available locally at
`http://127.0.0.1:8768/` while its server runs; this is not a public cloud URL.
`--require-complete` rejects missing expected rows, incomplete trajectories and
missing per-chunk log sections rather than silently substituting later cases.
The metrics are synthesis char-BLEU and word-based text LAAL, not speech LongYAAL.

Verification: run `python3 -m unittest discover -s data_synthesis/tools/trajectory_viewer
-p test_review_bundle.py -v` (one line). With Playwright available, run
`node data_synthesis/tools/trajectory_viewer/test_viewer_browser.cjs <local_bundle_url>`
for desktop/mobile and input-state checks; its fixture is browser-local only.

Since 2026-09-06 it also exposes the **next-token consensus trace** parsed from each
verbose log. Every step row has a "next-token consensus" panel with: raw-sampling keep
counts per model/mode, the accepted token sequence, and one expandable block per
consensus step showing either the accepted token (with how many futures ranked it
first, mean and min probability) or the stop reason with the candidate union; expanding
a block lists every retained future (index, sampler, plausible/contrastive, text) with
its top candidates and probabilities. Accepted tokens are highlighted green, union
members orange; the horizon filter and byte-boundary trim are reported when they fire.
The trace lives in `data/consensus/<utt_id>.json` (loaded lazily per case,
`--top-candidates`, default 8, caps the candidates stored per future per step) and the
case header links to the raw log under `raw/verbose/`. Two extra metrics appear per
case: consensus steps and horizon drops.

Rebuild from a previously packaged bundle without cluster access:

```bash
python3 data_synthesis/tools/trajectory_viewer/build_review_bundle.py \
  --raw-dir <old_bundle>/raw \
  --order-from <old_bundle>/data/review.json \
  --output-dir <new_bundle> --limit 100 --skip-audio --overwrite
```

`--raw-dir` expects the flat `per_utt/` + `verbose/` layout of a bundle's `raw/`
folder; `--order-from` reuses the row order, task names and audio metadata of the
earlier `review.json` so case numbering stays stable.
Use a different output directory when rebuilding: `--overwrite` refuses to delete
a bundle containing its own input data. The viewer can also be updated in place
without `--overwrite`.

## Packaged 100-case review set

The shared bundle is stored at:

```text
/data/group_data/li_lab/haolingp/data_synthesis/trajectory_reviews/ambiguity-q38-gemma-q36-first100
```

It contains:

- `raw/per_utt/`: generated trajectory JSONs.
- `raw/verbose/`: complete future-generation and filtering logs.
- `audio/`: extracted source clips.
- `data/review.json`: browser-ready data for all 100 cases.
- `index.html`, `styles.css`, and `app.js`: the review website.

`/data/group_data` is mounted on compute nodes, not `login2`. From the login node,
use `sbatch` as shown below or enter an existing allocation with
`srun --jobid=<job_id> --overlap --pty bash` before listing the bundle.

## Build a 100-case bundle on a BABEL compute node

```bash
python3 data_synthesis/tools/trajectory_viewer/build_review_bundle.py \
  --input-tsv /data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv \
  --decode-root /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/consensus_decoding_prod/ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831 \
  --output-dir /data/group_data/li_lab/haolingp/data_synthesis/trajectory_reviews/ambiguity-q38-gemma-q36-first100 \
  --limit 100 \
  --run-name ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831 \
  --overwrite
```

The selection is deterministic: the first 100 TSV rows that have both a complete JSON
and a matching verbose log. Raw JSONs and logs are retained under `raw/`.

## Launch on BABEL

Submit the CPU-only server:

```bash
mkdir -p ~/slurm_logs
sbatch --export=ALL,BUNDLE_DIR=/data/group_data/li_lab/haolingp/data_synthesis/trajectory_reviews/ambiguity-q38-gemma-q36-first100,PORT=8765 \
  data_synthesis/tools/trajectory_viewer/launch_server.sbatch
```

Read the job output to get the assigned compute node. If it reports `babel-x9-32`,
open a tunnel from the laptop:

```bash
ssh -N -L 8765:babel-x9-32:8765 babel
```

Then visit `http://127.0.0.1:8765`.

## Launch locally

If the bundle is copied to the laptop:

```bash
python3 data_synthesis/tools/trajectory_viewer/server.py /path/to/bundle --port 8765
```

## Frozen paired experiments

`experiments.html` compares the same utterance ID across the historical baseline,
completed source-only boundary pilot, and the v3 suffix-ICL rerun. The registry
`experiments.json` carries immutable run IDs, prompt versions, expected IDs, job
IDs, and published-bundle state. It is not a live Slurm status API.

Before installing this UI, archive the entire old bundle with
`experimental/stage_paired_prompt_pilot.py`. That command copies all original
artifacts and verifies every SHA256, then stages a separate runtime/selection.
It never submits a job or reselects cases. The decoder guard accepts missing
prompt-version metadata only for historical v2, never for a v3 result.

```bash
python3 data_synthesis/tools/trajectory_viewer/manage_experiments.py init \
  --root /path/to/existing/bundle --manifest /path/to/new/run_manifest.json
```

The existing root comparison is retained. Each arm gains an Experiments tab
that preserves the selected case. Pending results show no invented metrics.
The score table includes every case, with both positive and negative changes.
Chunk views show Chinese deltas, cumulative Chinese, exact logged sampling
prefixes, skip reasons, translator context, all retained futures, and boundary
audits. Char-BLEU and word-based text-LAAL are synthesis diagnostics, not speech
BLEU or milliseconds.

After the CPU report job creates `review/READY.json`, copy that whole review to
a durable local incoming directory, then publish:

```bash
python3 data_synthesis/tools/trajectory_viewer/manage_experiments.py publish \
  --root /path/to/existing/bundle --incoming /path/to/new/verified/review
```

Publication checks all 50 exact IDs, the input TSV checksum, prompt version,
unchanged non-prompt decoder settings, source/reference/chunk alignment and
raw evidence before exposing the new arm. Existing published arms are never
overwritten. Only presentation assets change in historical served bundles;
their raw logs, JSONs, metrics and frozen archive remain untouched. An open
Experiments page checks for a newly published registry every 60 seconds.

Use `manage_experiments.py ui --root ...` to refresh UI assets without changing
any result data. Browser QA: `node test_experiments_browser.cjs <bundle-url>`;
its synthetic results are intercepted in the browser and never written to a
published bundle. Unit QA: `python3 -m unittest discover -s
data_synthesis/tools/trajectory_viewer -p 'test_*.py'`.
