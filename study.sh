#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
action=${1:-help}
case "$action" in
  watch|snapshot) exec python3 report.py "$action" ;;
  prepare|test|pilot|report) ;;
  *) echo 'Usage: bash study.sh prepare|test|pilot|watch|snapshot|report'; exit 2 ;;
esac
euph=${EUPHASIA_DIR:-"$PWD/../euphasia-llm"}
if [[ ! -d "$euph/live" ]]; then
  echo 'Set EUPHASIA_DIR to the path of your Euphasia checkout.' >&2
  exit 1
fi
euph=$(cd "$euph" && pwd)
rev=40e5b26b2fa4ac73101039f4cce282b6dabf5ccc
if [[ "$(git -C "$euph" rev-parse HEAD)" != "$rev" ]]; then
  echo "Expected Euphasia $rev. Use a separate checkout (see README)." >&2
  exit 1
fi
py=${STUDY_PYTHON:-"$euph/.venv/bin/python"}
if [[ ! -x "$py" ]]; then
  (cd "$euph" && uv sync --locked --python 3.12 --extra cu126)
fi
export PYTHONPATH="$euph${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p data
if [[ "$action" == pilot || "$action" == prepare ]]; then
  if [[ ! -f "$euph/data/stage1/provenance.json" ]]; then
    (cd "$euph" && "$py" -m live.prepare)
  fi
  if [[ ! -f "$euph/data/detectors/installed.lock" ]]; then
    (cd "$euph" && bash scripts/detectors.sh "$py")
  fi
  for pair in euph:stage1 detectors:detectors; do
    target="$euph/data/${pair#*:}"
    link="data/${pair%:*}"
    if [[ ! -e "$link" && ! -L "$link" ]]; then ln -s "$target" "$link"; fi
    [[ "$link" -ef "$target" ]] || { echo "Check stale link $link"; exit 1; }
  done
  "$py" -c 'from live.detectors import detectors; detectors(["Detector setup check."])'
  if [[ "$action" == prepare || ! -s data/weights.json || ! -s data/inputs.json || ! -s data/graph.json ]]; then
    "$py" prepare.py
  fi
fi
if [[ "$action" == report ]]; then exec "$py" report.py report; fi
"$py" -m unittest -v
if [[ "$action" == pilot ]]; then exec "$py" pilot.py; fi
