#!/bin/bash
# The item-by-item differences quoted in the paper's results and analysis: model A minus model B at the same chunk length and at the same delay,
# mean and 95 % half width over the items (../multi_latency_20261225/eval/paired_two.py, read only; it reads the model outputs of that folder).
# Delays come from data/paper_main_scores.tsv (paper_main_scores.py): on the hard sets an output that starts after the speech has ended counts with the whole speech length.
# Writes data/paper_main_paired/<A>__minus__<B>.txt.
# usage: python3 paper_main_scores.py && bash paper_main_paired.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
scores="$here/data/paper_main_scores.tsv"
mkdir -p "$here/data/paper_main_paired"
cd "$here/../multi_latency_20261225/eval/score"
for baseline in wordalign hibikilag0 hibiki east mustc; do
    echo "r13ndx4_consensus r13ndx4_$baseline"      # the six methods on the hard rows
    echo "nat10ndx4_consensus nat10x4_$baseline"    # the six methods on natural speech
done > "$here/data/paper_main_paired/pairs.txt"
echo "r13ndx4_consensus nat10ndx4_consensus" >> "$here/data/paper_main_paired/pairs.txt"   # our method: hard rows against natural speech
for baseline in wordalign hibikilag0 hibiki east mustc; do
    echo "r13ndx4_$baseline nat10x4_$baseline"      # each baseline: hard rows against natural speech
done >> "$here/data/paper_main_paired/pairs.txt"
comparison_pids=()
while read -r model_a model_b; do
    uv run --quiet --with sacrebleu==2.5.1 python3 ../paired_two.py "$scores" "$model_a" "$model_b" > "$here/data/paper_main_paired/${model_a}__minus__${model_b}.txt" &
    comparison_pids+=("$!")
done < "$here/data/paper_main_paired/pairs.txt"
for comparison_pid in "${comparison_pids[@]}"; do
    wait "$comparison_pid"   # a failed comparison stops the script here (set -e)
done
echo "$(wc -l < "$here/data/paper_main_paired/pairs.txt") comparisons written to data/paper_main_paired/"
