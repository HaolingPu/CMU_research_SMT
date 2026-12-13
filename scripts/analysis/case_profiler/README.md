# Consensus case profiler

Sentence-level comparison of every en→zh synthesis method on ACL 60/60 dev and Simul-tst COMMON at all four chunk
sizes, published as a private Claude artifact: https://claude.ai/artifact/GtxqBBxxQX2iPiPkiFZcWg (built 2026-09-16).

- `extract_cases.py` — run on a BABEL compute node in the `evaluation` env. Reads each export's
  `segmentation_output/instances.resegmented.jsonl`, the test-set source/reference files and yaml, and writes one
  `data/<test>_<seg>.js` per test set and chunk size (12 systems: 6 families × w0.2/w0.5). Sentence chrF and BLEU
  are sacrebleu sentence scores with the zh tokenizer, reference and hypothesis both NFKC (the fixed scoring);
  LAAL is an approximation from `emission_cu`. Output on BABEL: `~/slurm_runs/wordalign_turnend_20260914/case_profiler_data/`.
- `index.html` — the page. Loads `data/*.js` on demand; tags and notes go to the artifact's `db` (collection `notes`,
  doc id `<test>_<seg>_<index>`) with a localStorage fallback. Republish with the Artifact tool using the same URL.

## Corpus-level scoring and the BLEU-gap diagnosis (2026-09-17)

- `corpus_scores.py` — one uniform corpus-level pass over every zh export. Recomputes corpus BLEU (sacrebleu, zh
  tokenizer) and corpus chrF from `segmentation_output/instances.resegmented.jsonl` with reference and hypothesis both
  NFKC-normalized, scored against the canonical reference file, and carries XCOMET / LongYAAL (CU) from the eval's
  `scores.tsv`. Output `corpus_scores.tsv` (291 rows, 46 exports, both test sets, 4 chunk sizes).
  Validation: where a `segmentation_output_nfkc/` re-score exists, the recomputation agrees to a median 0.008 BLEU.
  26 older exports had no re-score and were still carrying the pre-fix asymmetric BLEU, 1.7 to 6.0 BLEU too low.
- `diagnose_gap.py` — counterfactual re-scoring (no punctuation, talk-level, BLEU-1/2, order-free char F1, order
  agreement, length/omission rates) that rules out mechanical causes of the consensus-vs-hibiki/word-align BLEU gap.
- `word_shift.py` — jieba word-frequency shifts against the reference plus matched-length example sentences.
- `ref_style.py` — the decisive test: same outputs scored against the monotonic Simul-tst COMMON references and
  against the original offline MuST-C tst-COMMON references, plus the interpreter-corrected vs raw-GPT line split.

## Per-sentence XCOMET in the profiler (2026-09-18)

- The profiler no longer shows sentence BLEU (unreliable on single sentences). It shows per-sentence XCOMET-XL with the
  reference, the error spans XCOMET marks (minor / major / critical), reference-free XCOMET at 1920 ms, chrF, and each
  system's corpus BLEU over the whole test set.
- `per_sentence_xcomet.py` / `per_sentence_xcomet_qe.py` recompute the segment scores the eval discards; their mean
  reproduces the stored corpus XCOMET (0.8698 vs 0.8700). Every job computes all missing chunk sizes. Do not pass several
  chunk sizes through `sbatch --export`: Slurm splits the value on commas.
- `merge_xcomet.py` folds the per-sentence files into `data/*.js` (drops sentence BLEU, drops the ~0.5% of spans whose
  offsets don't match the text) and adds corpus BLEU from `corpus_scores.tsv`. Re-run it and republish when more
  XCOMET files arrive.
