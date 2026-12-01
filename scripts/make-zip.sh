#!/bin/bash
# Build a zip of the current commit to hand to a friend (no git or GitHub account needed on their side).
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-$HOME/Desktop/YuJa Offline.zip}"
git archive --format=zip --prefix="YuJa Offline/" -o "$out" HEAD \
  -- src pyproject.toml uv.lock README.md LICENSE install.sh Install.command "READ ME FIRST.txt" .python-version
echo "Wrote $out"
