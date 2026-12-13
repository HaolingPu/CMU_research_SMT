import base64, json, pathlib
S = pathlib.Path(__file__).parent
L = []
def p(x=""): L.append(x)
def table(header, rows):
    p("| " + " | ".join(header) + " |"); p("| " + " | ".join(["---"]*len(header)) + " |")
    for r in rows: p("| " + " | ".join(r) + " |")
    p()
LAT = ["Version", "960 ms", "1920 ms", "2880 ms", "3840 ms"]
SUMMARIES = []
def summary(t): SUMMARIES.append(t); p(t); p()
p("# Future-consensus: 5 method versions"); p()
p("Sample several possible English continuations, translate under each one, and commit only the Chinese that **all** of them agree on. If they disagree, wait. Below are the five versions so far. Click ▸ to open details."); p()
summary("Shared setup (same for every version)")
p("- Source data: `/data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv` (GigaSpeech-XL, ASR-filtered, frozen LLM reference).")
p("- Pipeline: decode → SEGALE align → MetricX QE ≤ 3.0 → length filter → 12,500 training rows → LoRA on Qwen3-Omni-30B.")
p("- Evaluation: ACL 6060 dev and Simul-tst-COMMON, en→zh, at 960 / 1920 / 2880 / 3840 ms segments. Primary metric is XCOMET.")
p("- “35k” / “40k” in run names is the decoded pool size, not the training size."); p()
p("## At a glance"); p()
table(["Version", "Big change", "Takeaway"], [
  ["**v1** Futures-200", "200 random continuations from two base models", "Baseline"],
  ["**v2** Five-axis", "20 continuations steered along 5 directions", "Better on every metric with 10× fewer futures"],
  ["**v3** Ambiguity-ICL", "One generic prompt: 10 plausible + 10 contrastive continuations; newer models", "BLEU +6–8, XCOMET −0.02"],
  ["**v4** Sentence boundary", "Translate directly at sentence end; window anchored to the sentence", "XCOMET recovers; best at low latency"],
  ["**v5** Source as candidate", "True continuation votes as one extra future; sampled translator", "Running"]])
p("## Performance on ACL 6060 dev"); p()
p("**XCOMET** (higher is better)"); p()
table(LAT, [["v1 Futures-200", ".777", ".797", ".799", ".806"], ["v2 Five-axis", ".787", "**.808**", "**.812**", "**.817**"],
  ["v3 Ambiguity-ICL", ".767", ".791", ".803", ".799"], ["v4 Sentence boundary", "**.793**", ".801", ".806", ".809"],
  ["v5 Source as candidate", "pending", "pending", "pending", "pending"], ["*hibiki (reference-based)*", "*.780*", "*.812*", "*.814*", "*.820*"]])
p("**BLEU**"); p()
table(LAT, [["v1 Futures-200", "32.4", "35.2", "34.7", "37.4"], ["v2 Five-axis", "34.9", "39.6", "40.1", "40.1"],
  ["v3 Ambiguity-ICL", "40.8", "**47.4**", "48.5", "**48.4**"], ["v4 Sentence boundary", "**45.0**", "46.8", "**49.0**", "48.4"],
  ["v5 Source as candidate", "pending", "pending", "pending", "pending"], ["*hibiki (reference-based)*", "*43.0*", "*45.7*", "*46.3*", "*46.8*"]])
p("Bold marks the best of v1–v4 in each column. v4 and v5 also train with the empty-turn loss fix; v1–v3 rows do not."); p()
summary("Latency and Simul-tst-COMMON results")
p("**ACL 6060 latency** (LongYAAL, ms, lower is faster)"); p()
table(LAT, [["v1", "1319", "1883", "2378", "2855"], ["v2", "1461", "2176", "2745", "3107"], ["v3", "1431", "2126", "2756", "3243"], ["v4", "2182", "2438", "2796", "3289"], ["hibiki", "1512", "2148", "2742", "3326"]])
p("**Simul-tst-COMMON XCOMET**"); p()
table(LAT, [["v1", "—", "—", "—", "—"], ["v2", ".831", ".859", ".867", ".872"], ["v3 (no loss fix, repetition loops)", ".800", ".828", ".830", ".846"], ["v3 + loss fix w0.2", ".857", ".861", ".863", ".865"], ["v4", ".859", ".866", ".867", ".859"], ["hibiki", ".838", ".861", ".866", ".869"]])
p("**Simul-tst-COMMON BLEU**"); p()
table(LAT, [["v1", "—", "—", "—", "—"], ["v2", "27.5", "32.1", "34.1", "34.2"], ["v3 (no loss fix, repetition loops)", "23.9", "31.8", "39.9", "42.2"], ["v3 + loss fix w0.2", "42.7", "44.9", "45.9", "45.4"], ["v4", "43.1", "46.1", "46.1", "45.3"], ["hibiki", "38.3", "40.4", "40.8", "41.1"]])
p("## The five versions"); p()
R = ["Metric", "960", "1920", "2880", "3840"]
def version(tag, title, bullets, params, results, notes, extra=None):
    p(f"### {title}"); p()
    for b in bullets: p(f"- {b}")
    p()
    summary(f"{tag} details: parameters, results, notes")
    p("**Parameters**"); p(); table(["Setting", "Value"], params)
    if extra: extra()
    p("**Results**"); p(); table(R, results)
    p("**Notes**"); p()
    for n in notes: p(f"- {n}")
    p()
version("v1", "v1 — Futures-200",
  ["**Idea:** let two base models freely write 200 continuations and keep only what all 200 agree on.",
   "**Models:** samplers gemma-4-E2B (base) + Qwen3-4B-Base; translator Qwen3-30B-A3B-Instruct.",
   "**Lesson:** random continuations agree too easily; more samples is not the lever."],
  [["Futures per step", "200 (100 per model), 20 tokens each"], ["Sampler prompt", "none, free continuation"], ["Translator", "`Qwen3-30B-A3B-Instruct-2507-FP8`, greedy"], ["Commit rule", "intersection of top-5 candidates"], ["Training rows", "12,764"], ["Checkpoint", "`consensus-topk5`"]],
  [["ACL XCOMET", ".7773", ".7965", ".7986", ".8059"], ["ACL BLEU", "32.44", "35.21", "34.73", "37.42"], ["ACL LongYAAL ms", "1319", "1883", "2378", "2855"], ["Simul-tst", "not evaluated", "—", "—", "—"]],
  ["Built on Siqi's pipeline, `scripts/topk/run_topk5_25k_futures200_half.sbatch`."])
version("v2", "v2 — Five-axis",
  ["**Idea:** instead of random text, ask for 20 continuations along 5 directions: same subject continues, a named person enters, time shifts, quoted speech, factual aside.",
   "**Models:** samplers gemma-4-E2B-it + Qwen3-30B-A3B-Instruct; translator Qwen3-30B-A3B-Instruct.",
   "**Result:** beats v1 everywhere with 10× fewer futures; still the best XCOMET at 1920–3840 ms."],
  [["Futures per step", "20 = 5 axes × ~4"], ["Axes", "`subject_continues`, `named_actor_enters`, `time_pivot`, `direct_speech`, `factual_aside`"], ["Sampler context", "observed English + committed Chinese"], ["Translator", "`Qwen3-30B-A3B-Instruct-2507-FP8`, greedy"], ["Commit rule", "intersection, top-5 candidates"], ["Training rows", "12,500"], ["Checkpoint", "`consensus-top5-axis5` (run J_40k)"]],
  [["ACL XCOMET", ".7867", ".8083", ".8117", ".8174"], ["ACL BLEU", "34.91", "39.61", "40.12", "40.14"], ["ACL LongYAAL ms", "1461", "2176", "2745", "3107"], ["Simul-tst XCOMET", ".831", ".859", ".867", ".872"], ["Simul-tst BLEU", "27.5", "32.1", "34.1", "34.2"]],
  ["Loosening the vote to a 75 % majority made results worse; 100 futures only tied.", "Later attempts to fix its wording (post-editing, anchor-and-veto, best-of-N selection) all failed.", "Open: the production vote threshold (0.75 or 1.0) still needs checking in the original run manifest."])
version("v3", "v3 — Ambiguity-ICL",
  ["**Idea:** one generic prompt with examples asks each model for 10 likely continuations and 10 that resolve an ambiguity differently. A token must survive both.",
   "**Models:** samplers gemma-4-E2B-it + Qwen3.8-27B; translator upgraded to Qwen3.6-35B-A3B.",
   "**Result:** BLEU +6–8 but XCOMET −0.01 to −0.02: output became more literal."],
  [["Prompt", "`future_set_v2_two_groups`: 10 plausible + 10 contrastive per model"], ["Samplers", "`gemma-4-E2B-it` + `Qwen3.8-27B-FP8`"], ["Translator", "`Qwen3.6-35B-A3B-FP8`, greedy"], ["Candidate filter", "drop prefix repeats and near-duplicates (Jaccard ≥ 0.65)"], ["Commit rule", "unanimous vote (ratio 1.0), top-6 candidates, min horizon 2"], ["Sampler window", "current source unit + committed Chinese"], ["Training rows", "12,500 sampled from 17,306 QE survivors"], ["Run", "`ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831`"]],
  [["ACL XCOMET", ".7671", ".7906", ".8027", ".7987"], ["ACL BLEU", "40.78", "47.41", "48.48", "48.42"], ["ACL LongYAAL ms", "1431", "2126", "2756", "3243"], ["Simul-tst XCOMET (no fix)", ".8000", ".8280", ".8303", ".8455"], ["Simul-tst BLEU (no fix)", "23.92", "31.80", "39.87", "42.20"], ["Simul-tst BLEU (+ loss fix w0.2)", "42.70", "44.88", "45.86", "45.42"]],
  ["Six things changed at once (prompt, both samplers, translator, filter, top-k); no ablation separates them.", "The sampler window reset mid-sentence, which lost gender or negation and sometimes invented content at sentence ends.", "Without the loss fix, the trained model loops on non-speech audio in Simul-tst."])
version("v4", "v4 — Sentence boundary",
  ["**Idea:** when a source sentence ends, skip the futures and translate it directly. Anchor the sampler to the current sentence and show it English only.",
   "**Models:** same as v3. Prompt upgraded with 5 ambiguity examples and JSON output.",
   "**Result:** XCOMET comes back at every latency and commits earlier; best system at 960 ms."],
  [["New flags", "`--targeted-sampler-context source-only`, `--future-source-window-mode sentence-anchor`, `--sentence-end-completion`"], ["Prompt", "`future_set_v3_suffix_icl`, JSON-schema output"], ["Candidates per step", "~13.5 (v3: ~40)"], ["Commit rule", "unchanged"], ["Training", "12,500 rows + empty-turn loss fix (w = 0.5)"], ["Run", "`v3json-boundary-q38-gemma-q36-strict-35k-20260908`"]],
  [["ACL XCOMET", ".7930", ".8005", ".8055", ".8091"], ["ACL BLEU", "45.03", "46.75", "48.95", "48.40"], ["ACL LongYAAL ms", "2182", "2438", "2796", "3289"], ["Simul-tst XCOMET", ".8587", ".8664", ".8667", ".8589"], ["Simul-tst BLEU", "43.09", "46.09", "46.09", "45.25"]],
  ["Diagnostic case AUD0000000003_1015: invented phrase removed, 24 → 66 char-BLEU.", "Also includes the training loss fix, so v3 → v4 mixes two changes.", "Still 0.008–0.013 XCOMET below v2 at 1920–3840 ms; 2–3 of 27 Simul-tst talks still loop."])
def v5_pilots():
    p("**Pilots before launch**"); p()
    table(["Pilot", "Result"], [["True continuation as a shadow voter (50 cases)", "would have blocked 5 of 2,141 commits (0.23 %)"], ["Sampled vs greedy translator (500 cases)", "char-BLEU −0.03 (95 % CI −0.54 to +0.49); no repetition in either"]])
version("v5", "v5 — Source as candidate (running)",
  ["**Idea:** add the real source continuation as one more candidate future. It can only block a token, never add one, so it guards against futures that missed an ambiguity.",
   "**Also:** translator distribution sampled at temperature 0.6 / top-p 0.95 / top-k 20 instead of greedy.",
   "**Status:** 35k decode running (16,027 / 35,000 on Sep 12). Pilots predict a result close to v4."],
  [["Base", "v4, unchanged"], ["New flags", "`--oracle-future-vote`, `--probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20`"], ["Voters per step", "sampled futures + 1 true continuation"], ["Training", "same as v4"], ["Run", "`v3json-oracle-probe-35k-20260912`"]],
  [["ACL and Simul-tst", "pending", "pending", "pending", "pending"]],
  ["The two new flags are tested together; if results move, a one-flag ablation is needed.", "Compare against v4 once scored."], extra=v5_pilots)
summary("Open questions before writing the paper")
p("- Which v2 → v3 change gave the BLEU jump.")
p("- Whether v5's two flags matter after training.")
p("- How to close the XCOMET gap to v2 and hibiki at higher latency.")
p("- How to handle the remaining Simul-tst repetition loops fairly.")
md = "\n".join(L).rstrip() + "\n"
(S/"notion_concise.md").write_text(md, encoding="utf-8")
(S/"notion_concise_md.b64").write_text(base64.b64encode(md.encode()).decode())
(S/"notion_summaries.json").write_text(json.dumps(SUMMARIES, ensure_ascii=False))
print(len(md), len(base64.b64encode(md.encode())))
print(json.dumps(SUMMARIES, ensure_ascii=False))
