#!/usr/bin/env bash
# Builds PDFs in docs/guides/ (pandoc + XeLaTeX). `build_pdf.sh 03` builds one chapter.
set -euo pipefail
G="$(cd "$(dirname "$0")/.." && pwd)"; cd "$G"
for md in chapters/${1:-}*.md; do
  base="$(basename "${md%.md}")"
  bash tools/render_pdf.sh "../$base.pdf" metadata.yaml "$md"
  echo "built ../$base.pdf"
done
