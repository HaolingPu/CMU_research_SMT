#!/bin/bash
# Builds the two pipeline figures of the paper as stand-alone PDF and PNG.
# The pictures themselves live in the paper repo: ~/Desktop/research/paper_draft/figures/{overview,data_pipeline}_tikz.tex
# Usage: bash build.sh            (run in this folder)
set -euo pipefail
PAPER="${HOME}/Desktop/research/paper_draft"
for name in overview data_pipeline; do
  TEXINPUTS="${PAPER}//:" pdflatex -interaction=nonstopmode -halt-on-error "${name}_standalone.tex" > "${name}.log"
  mv "${name}_standalone.pdf" "${name}.pdf"
  pdftoppm -r 300 -png -singlefile "${name}.pdf" "${name}"
  rm -f "${name}_standalone.aux" "${name}_standalone.log"
done
