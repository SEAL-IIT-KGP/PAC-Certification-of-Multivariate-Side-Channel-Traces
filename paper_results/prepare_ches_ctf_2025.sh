#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="$repo/datasets/raw/ches_ctf_2025/CHES_Challenge.h5"
mkdir -p "$(dirname "$target")"
printf 'Place CHES_Challenge.h5 here: %s\n' "$target"
