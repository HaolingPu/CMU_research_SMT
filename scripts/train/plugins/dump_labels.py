#!/usr/bin/env python3
"""Show which tokens of a chat manifest row the trainer actually supervises.

Runs INSIDE the ms-swift image, on the login node, no GPU (the processor is
loaded, the weights are not):

    apptainer exec --bind /data $SWIFT_SIF python3 finetune/scripts/dump_labels.py \\
        --model /data/user_data/$USER/ckpts/pretrained/llm/Qwen3-Omni-30B-A3B-Instruct \\
        --manifest manifests/train_s_zh_m1_phrase.jsonl --rows 2 \\
        --loss-scale assistant_turn_end \\
        --external-plugins finetune/scripts/swift_plugins/assistant_turn_end.py

It encodes rows with the SAME template, loss scale and plugin the recipe passes
to `megatron sft` (template.set_mode('train'), no packing) and prints, per assistant turn, the clip it
follows, the target text from the manifest, the text the labels decode to, and
whether the turn's end token carries a label. The totals at the end are the
check that matters: with the default loss scale an intermediate EMPTY turn has
no supervised token and its end token is unlabelled; with assistant_turn_end
every assistant turn's end token is labelled, and nothing outside the
assistant turns is. --json writes the same per-token account for a reader.

Why a script and not a test: the template needs the model's processor and the
image's ms-swift; neither is in any uv environment, so the tests stub the
plugin's API and this is the run against the real thing.
"""
import argparse
import json
import os
import sys

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the HF base checkpoint (its processor is loaded)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--template", default="qwen3_omni")
    ap.add_argument("--loss-scale", default="default")
    ap.add_argument("--external-plugins", action="append", default=[],
                    help="plugin file(s) to import first, as the recipe's --external_plugins")
    ap.add_argument("--rows", type=int, default=2, help="rows to dump (default 2)")
    ap.add_argument("--skip", type=int, default=0, help="rows to skip first")
    ap.add_argument("--max-length", type=int, default=2048, help="the recipe's --max_length")
    ap.add_argument("--json", default=None, help="also write the per-token account here")
    return ap.parse_args()


def turns_of(tokens, labels):
    """Split the encoded row into assistant turns: (start, end) index pairs
    covering the content after '<|im_start|>assistant\\n' up to and including
    the '<|im_end|>' that closes it."""
    turns = []
    i = 0
    while i < len(tokens):
        if tokens[i] == IM_START and i + 2 < len(tokens) and tokens[i + 1] == "assistant":
            start = i + 3   # skip <|im_start|>, 'assistant', '\n'
            j = start
            while j < len(tokens) and tokens[j] != IM_END:
                j += 1
            turns.append((start, min(j, len(tokens) - 1)))
            i = j + 1
        else:
            i += 1
    return turns


def main():
    a = parse_args()
    from swift.utils import import_external_file
    for plugin in a.external_plugins:
        import_external_file(plugin)
    from swift.llm import get_model_tokenizer, get_template
    _, processor = get_model_tokenizer(a.model, load_model=False)
    template = get_template(a.template, processor, max_length=a.max_length, loss_scale=a.loss_scale)
    template.set_mode("train")
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    dumped = []
    seen = 0
    with open(a.manifest, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            seen += 1
            if seen <= a.skip:
                continue
            encoded = template.encode(row)
            ids, labels = encoded["input_ids"], encoded["labels"]
            # a non-binary loss scale (weighted_turn_end.py) puts a per-token weight
            # beside the labels; the default and assistant_turn_end scales emit none
            weights = encoded.get("loss_scale")
            tokens = tokenizer.convert_ids_to_tokens(ids)
            assistant = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
            users = [m["content"] for m in row["messages"] if m["role"] == "user"]
            turns = turns_of(tokens, labels)
            if len(turns) != len(assistant):
                sys.exit(f"{a.manifest}:{lineno}: found {len(turns)} assistant turns in the encoding "
                         f"but the row has {len(assistant)}; the template is not the one assumed here")
            print(f"== row {lineno}: {len(users)} user turns "
                  f"({sum(u == '<audio>' for u in users)} audio, "
                  f"{sum(u != '<audio>' for u in users)} text), {len(ids)} tokens")
            record = {"line": lineno, "n_tokens": len(ids), "turns": []}
            clip = 0
            for t, (start, end) in enumerate(turns):
                user = users[t]
                content_ids = [ids[k] for k in range(start, end) if labels[k] != -100]
                content_all = [ids[k] for k in range(start, end)]
                end_labelled = labels[end] != -100 and tokens[end] == IM_END
                end_weight = (float(weights[end]) if weights is not None else (1.0 if end_labelled else 0.0))
                which = f"clip {clip}" if user == "<audio>" else "text user turn"
                if user == "<audio>":
                    clip += 1
                target = assistant[t]
                decoded = tokenizer.decode(content_ids)
                status = "ok" if decoded == target else "MISMATCH"
                print(f"  turn {t:2d} after {which:12s} target={target!r:32s} "
                      f"labelled={decoded!r:32s} {status}  end-token labelled: {end_labelled}"
                      + (f" weight {end_weight:g}" if weights is not None else ""))
                record["turns"].append({
                    "turn": t, "after": which, "target": target, "labelled_text": decoded,
                    "content_tokens": len(content_all), "labelled_content_tokens": len(content_ids),
                    "end_token_labelled": end_labelled, "end_token_weight": end_weight})
            inside = set()
            for start, end in turns:
                inside.update(range(start, end + 1))
            stray = [k for k, lab in enumerate(labels) if lab != -100 and k not in inside]
            if stray:
                print(f"  !! {len(stray)} labelled tokens OUTSIDE the assistant turns: "
                      f"{tokenizer.decode([ids[k] for k in stray[:20]])!r}")
            record["labelled_outside_assistant_turns"] = len(stray)
            dumped.append(record)
            if len(dumped) >= a.rows:
                break

    if not dumped:
        sys.exit("no row matched")
    n_turns = sum(len(r["turns"]) for r in dumped)
    n_empty = sum(1 for r in dumped for t in r["turns"] if not t["target"])
    n_end = sum(1 for r in dumped for t in r["turns"] if t["end_token_labelled"])
    n_end_empty = sum(1 for r in dumped for t in r["turns"] if not t["target"] and t["end_token_labelled"])
    n_mismatch = sum(1 for r in dumped for t in r["turns"] if t["labelled_text"] != t["target"])
    n_stray = sum(r["labelled_outside_assistant_turns"] for r in dumped)
    w_empty = sorted({t["end_token_weight"] for r in dumped for t in r["turns"] if not t["target"]})
    w_full = sorted({t["end_token_weight"] for r in dumped for t in r["turns"] if t["target"]})
    print(f"== {len(dumped)} rows, {n_turns} assistant turns ({n_empty} empty): end token labelled on "
          f"{n_end}/{n_turns} turns ({n_end_empty}/{n_empty} of the empty ones); "
          f"{n_mismatch} turns whose labelled text is not the target; "
          f"{n_stray} labelled tokens outside the assistant turns; end-token weights: empty turns "
          f"{w_empty}, non-empty turns {w_full}; loss scale {a.loss_scale}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as w:
            json.dump({"manifest": os.path.abspath(a.manifest), "template": a.template,
                       "loss_scale": a.loss_scale, "external_plugins": a.external_plugins,
                       "rows": dumped, "totals": {"rows": len(dumped), "assistant_turns": n_turns,
                                                  "empty_turns": n_empty, "end_token_labelled": n_end,
                                                  "empty_end_token_labelled": n_end_empty,
                                                  "mismatched_turns": n_mismatch,
                                                  "labelled_outside_assistant_turns": n_stray}},
                      w, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
