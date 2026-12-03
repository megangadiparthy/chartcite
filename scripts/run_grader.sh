#!/usr/bin/env bash
# Run the LLM-grader benchmark with your own Anthropic API key.
#
#   bash scripts/run_grader.sh [grader-model] [writer-model]
#
# Asks for the key without echoing it and keeps it only in this process.
# About 420 API calls; responses are cached in results/grader_cache.jsonl,
# so if the run stops, running it again only pays for what is missing.
set -euo pipefail
cd "$(dirname "$0")/.."

GRADER_MODEL="${1:-claude-sonnet-5-5}"
WRITER_MODEL="${2:-claude-haiku-5-5}"

PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "ChartCite needs Python 3.10 or newer (for example: brew install python@3.12)." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Setting up a virtual environment with $PY ..."
  "$PY" -m venv .venv
fi
. .venv/bin/activate
pip install -q --upgrade pip >/dev/null
pip install -q -e . >/dev/null
python -m pytest -q tests 2>&1 | tail -1

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  printf "Paste your Anthropic API key (it won't be shown) and press Return: "
  read -rs ANTHROPIC_API_KEY
  echo
  export ANTHROPIC_API_KEY
fi

echo "Grader: $GRADER_MODEL   Summary writer: $WRITER_MODEL"
chartcite grade-eval --model "$GRADER_MODEL" --writer-model "$WRITER_MODEL" --patients 25 --review 10
echo
echo "Done. Results are in $(pwd)/results/"
