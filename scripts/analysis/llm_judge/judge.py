#!/usr/bin/env python3
"""LLM-as-a-judge, following the WMT25 metrics shared task (Lavie et al., 2025, Appendix A / section 4.1.3).

One segment per call, reference-free (source + one translation), the shared task's 0-100 prompt verbatim, "standard
API" settings: no temperature or sampling options are sent unless asked for, so the model runs at its defaults, the
way the shared task called it. The system score is the mean of the segment scores, as in the shared task's own
meta-evaluation.

Segments are the 468 ACL 60/60 reference sentences; each system's Chinese is the SoftSegmenter slice for that
sentence from segmentation_output/instances.resegmented.jsonl, NFKC-normalized, which is exactly the text XCOMET and
BLEU were scored on.

Every raw response and its token usage is written as it arrives, so a run can be stopped and resumed, and the cost
can be read off the log instead of estimated.

Usage:
  export GEMINI_API_KEY=...            # or put the key in ~/.keys/gemini (chmod 600)
  python judge.py --system consensus_v5_w02 --rows 100          # pilot
  python judge.py --system consensus_v5_w02                     # all 468
  python judge.py --report consensus_v5_w02 hibiki_qwen36_w02   # compare finished runs
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "scores")
SOURCE_LANG = "English"
TARGET_LANG = "Chinese"

# Verbatim from Appendix A of the WMT25 findings paper (CC BY 4.0).
PROMPT = (
    "Score the following translation from {source_lang} to\n"
    "{target_lang} on a scale from 0 to 100, where a score of 0 means a\n"
    "broken or poor translation; 33 indicates a flawed translation\n"
    "with significant issues; 66 indicates a good translation with\n"
    "only minor issues in grammar, fluency, or consistency; and 100\n"
    "represents a perfect translation in both meaning and grammar.\n"
    "Answer with only a whole number representing the score, and\n"
    "nothing else.\n"
    "{source_lang} source text:\n"
    "{source_seg}\n"
    "{target_lang} translation:\n"
    "{target_seg}"
)

# USD per million tokens, Gemini 2.5 Pro at up to 200k context. Override with --price-in / --price-out if they change.
DEFAULT_PRICE_IN = 1.25
DEFAULT_PRICE_OUT = 10.0


def read_key():
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if key:
        return key
    key_file = os.path.expanduser("~/.keys/gemini")
    if os.path.exists(key_file):
        return open(key_file, encoding="utf-8").read().strip()
    # Fallback: a git-ignored .env at the repo root with a GEMINI_API_KEY=... line.
    env_file = os.path.join(HERE, "..", "..", "..", ".env")
    if os.path.exists(env_file):
        for line in open(env_file, encoding="utf-8"):
            name, _, value = line.strip().partition("=")
            if name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY") and value:
                return value.strip().strip("'\"")
    sys.exit("no API key: export GEMINI_API_KEY, write it to ~/.keys/gemini, or put GEMINI_API_KEY=... in the repo's .env")


def load_segments(system, test, seg):
    sources = open(os.path.join(DATA_DIR, f"{test}.en.txt"), encoding="utf-8").read().splitlines()
    rows = [json.loads(line) for line in open(os.path.join(DATA_DIR, f"{system}.{test}.seg{seg}.jsonl"), encoding="utf-8") if line.strip()]
    assert len(rows) == len(sources), f"{system}: {len(rows)} rows vs {len(sources)} sources"
    return [(i, sources[i], unicodedata.normalize("NFKC", row["prediction"])) for i, row in enumerate(rows)]


def call_gemini(key, model, prompt, thinking_budget, max_retries=6):
    """Google's own endpoint. Returns (answer_text, prompt_tokens, answer_tokens, thought_tokens, finish, provider, cost)."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if thinking_budget is not None:
        body["generationConfig"] = {"thinkingConfig": {"thinkingBudget": thinking_budget}}
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    response = post_with_retries(request, max_retries)
    candidate = response.get("candidates", [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    usage = response.get("usageMetadata", {})
    return (text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0),
            usage.get("thoughtsTokenCount", 0), candidate.get("finishReason"), "google", None)


def call_openrouter(key, model, prompt, thinking_budget, max_retries=6):
    """OpenRouter's OpenAI-style endpoint; it reports the USD cost of each call and which provider served it."""
    slug = model if "/" in model else f"google/{model}"
    # max_tokens covers thinking + answer. The answer is one number; 4,096 leaves room to think and keeps a runaway
    # response from costing more than a cent. OpenRouter also rejects the model default (65,536) on low-limit keys.
    body = {"model": slug, "messages": [{"role": "user", "content": prompt}], "usage": {"include": True},
            "max_tokens": 4096}
    if thinking_budget is not None:
        body["reasoning"] = {"max_tokens": thinking_budget}
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                 "HTTP-Referer": "https://github.com/LeiLiLab/Open-LiveTranslate", "X-Title": "SimulST LLM judge"},
    )
    response = post_with_retries(request, max_retries)
    choice = response.get("choices", [{}])[0]
    text = choice.get("message", {}).get("content", "") or ""
    usage = response.get("usage", {})
    thought = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0
    return (text, usage.get("prompt_tokens", 0), max(usage.get("completion_tokens", 0) - thought, 0), thought,
            choice.get("finish_reason"), response.get("provider"), usage.get("cost"))


def post_with_retries(request, max_retries):
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            if error.code in (408, 429, 500, 502, 503, 524) and attempt + 1 < max_retries:
                wait = 2 ** attempt + random.random()
                print(f"  HTTP {error.code}, retry in {wait:.0f}s: {detail}", flush=True)
                time.sleep(wait)
            else:
                raise RuntimeError(f"HTTP {error.code}: {detail}") from error
        except OSError as error:
            # Network-level failures (read timeout, connection reset, URLError) are all OSError; the 2026-09-25 Hibiki
            # run died on a timeout and then on a reset. HTTPError is handled above, so it never reaches here.
            if attempt + 1 < max_retries:
                wait = 2 ** attempt + random.random()
                print(f"  network error ({error}), retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("retries exhausted")


def parse_score(text, finish_reason="stop"):
    """The prompt asks for a bare whole number. Anything else (a truncated think-aloud, an empty provider error)
    is recorded as unparsed rather than mined for the first number that happens to appear."""
    if finish_reason not in ("stop", "STOP"):
        return None
    match = re.fullmatch(r"\s*(?:score\s*[:=]?\s*)?(100|\d{1,2})\s*\.?\s*", text, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def score_system(args):
    key = read_key()
    segments = load_segments(args.system, args.test, args.seg)
    if args.rows:
        segments = segments[: args.rows]
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{args.system}.{args.test}.seg{args.seg}.{args.model}.jsonl")
    done = set()
    if os.path.exists(out_path):
        records = [json.loads(line) for line in open(out_path, encoding="utf-8") if line.strip()]
        if args.retry_failed:
            # Drop the failed rows from the log so they are scored again; keep everything that parsed.
            kept = [r for r in records if r["score"] is not None]
            with open(out_path, "w", encoding="utf-8") as out:
                for r in kept:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"retrying {len(records) - len(kept)} failed rows", flush=True)
            records = kept
        done = {r["index"] for r in records}
    todo = [s for s in segments if s[0] not in done]
    print(f"{args.system}: {len(segments)} segments, {len(done)} already scored, {len(todo)} to go -> {out_path}", flush=True)

    call = call_openrouter if args.backend == "openrouter" else call_gemini
    usage_in = usage_out = usage_thought = 0
    billed = 0.0
    with open(out_path, "a", encoding="utf-8") as out:
        for n, (index, source, target) in enumerate(todo, 1):
            prompt = PROMPT.format(source_lang=SOURCE_LANG, target_lang=TARGET_LANG, source_seg=source, target_seg=target)
            text, prompt_tokens, answer_tokens, thought_tokens, finish, provider, cost = call(
                key, args.model, prompt, args.thinking_budget)
            record = {
                "index": index, "system": args.system, "test": args.test, "seg": args.seg, "model": args.model,
                "backend": args.backend, "provider": provider,
                "source": source, "target": target, "response": text, "score": parse_score(text, finish),
                "prompt_tokens": prompt_tokens, "answer_tokens": answer_tokens, "thought_tokens": thought_tokens,
                "finish_reason": finish, "billed_usd": cost,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            usage_in += prompt_tokens
            usage_out += answer_tokens + thought_tokens
            usage_thought += thought_tokens
            billed += cost or 0.0
            if n % 10 == 0 or n == len(todo):
                estimate = usage_in / 1e6 * args.price_in + usage_out / 1e6 * args.price_out
                shown = billed if billed else estimate
                print(f"  {n}/{len(todo)}  score={record['score']}  tokens in={usage_in} out={usage_out} "
                      f"(thinking {usage_thought})  cost so far ${shown:.3f}", flush=True)
            time.sleep(args.sleep)

    estimate = usage_in / 1e6 * args.price_in + usage_out / 1e6 * args.price_out
    cost = billed if billed else estimate
    calls = len(todo)
    if calls:
        source = "billed by OpenRouter" if billed else "estimated from list prices"
        print(f"\nthis run: {calls} calls, {usage_in} input tokens, {usage_out} output tokens "
              f"({usage_thought} thinking), ${cost:.3f} {source} -> ${cost / calls * 1000:.2f} per 1,000 calls")
        print(f"projected: all 468 segments x 2 systems = ${cost / calls * 936:.2f}; "
              f"x 4 chunk sizes = ${cost / calls * 3744:.2f}")
    report([args.system], args)


def report(systems, args):
    scores = {}
    for system in systems:
        path = os.path.join(OUT_DIR, f"{system}.{args.test}.seg{args.seg}.{args.model}.jsonl")
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        scores[system] = {r["index"]: r["score"] for r in rows}
        valid = [s for s in scores[system].values() if s is not None]
        unparsed = sum(s is None for s in scores[system].values())
        print(f"{system:22s} n={len(valid):4d}  mean {statistics.mean(valid):6.2f}  median {statistics.median(valid):5.1f}"
              f"  unparsed {unparsed}")
    if len(systems) == 2:
        a, b = systems
        shared = [i for i in scores[a] if i in scores[b] and scores[a][i] is not None and scores[b][i] is not None]
        diffs = [scores[a][i] - scores[b][i] for i in shared]
        if not diffs:
            return
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        mean_diff = statistics.mean(diffs)
        rng = random.Random(0)
        extreme = 0
        for _ in range(10000):
            flipped = statistics.mean(d if rng.random() < 0.5 else -d for d in diffs)
            extreme += abs(flipped) >= abs(mean_diff)
        print(f"\npaired on {len(shared)} segments: {a} - {b} = {mean_diff:+.2f}; "
              f"{a} better {wins}, tie {len(diffs) - wins - losses}, {b} better {losses}; "
              f"permutation p = {extreme / 10000:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", help="e.g. consensus_v5_w02, hibiki_qwen36_w02, east_even_w02")
    parser.add_argument("--report", nargs="+", help="compare finished runs instead of scoring")
    parser.add_argument("--test", default="acl_6060")
    parser.add_argument("--seg", type=int, default=1920)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument("--backend", choices=["google", "openrouter"], default=None,
                        help="default: openrouter if the key starts with sk-or-, else google")
    parser.add_argument("--rows", type=int, default=0, help="score only the first N segments (0 = all)")
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="cap Gemini's thinking tokens; unset = API default, as the shared task ran it")
    parser.add_argument("--sleep", type=float, default=0.5, help="seconds between calls")
    parser.add_argument("--retry-failed", action="store_true", help="re-score rows that have no parsed score")
    parser.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN)
    parser.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT)
    args = parser.parse_args()
    if args.backend is None:
        args.backend = "openrouter" if read_key().startswith("sk-or-") else "google"
    if args.report:
        report(args.report, args)
    elif args.system:
        score_system(args)
    else:
        parser.error("give --system to score or --report to compare")


if __name__ == "__main__":
    main()
