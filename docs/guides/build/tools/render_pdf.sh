#!/usr/bin/env bash
# Shared Pandoc style for the guides and the combined results report.
set -euo pipefail

guide_build="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$1"
shift
style=(-V geometry:margin=2cm -V fontsize=10.5pt -V colorlinks=true -V linkcolor=NavyBlue -V urlcolor=NavyBlue
  -V documentclass=article)
# Helvetica Neue and Menlo come with macOS; other systems use the default TeX fonts.
if [ "$(uname -s)" = Darwin ]; then
  style+=(-V mainfont="Helvetica Neue" -V monofont="Menlo" -V monofontoptions="Scale=0.78")
fi
pandoc "$@" -o "$output" \
  --pdf-engine=xelatex --lua-filter "$guide_build/tools/include.lua" --lua-filter "$guide_build/tools/noalt.lua" \
  --highlight-style tango "${style[@]}" -H "$guide_build/tools/header.tex"
