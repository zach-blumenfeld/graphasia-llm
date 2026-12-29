#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
action=${1:-help}
case "$action" in
prepare|snapshot|watch|report) exec python3 -m northwind.runner "$action" ;;
test|pilot|odds) ;;
*) echo 'Usage: bash northwind.sh prepare|test|pilot|watch|snapshot|report|odds'; exit 2 ;;
esac
py=${STUDY_PYTHON:-"${EUPHASIA_DIR:-$HOME/euphasia-llm}/.venv/bin/python"}
[[ -x "$py" ]] || { echo 'Set STUDY_PYTHON to the existing Euphasia Python executable.'; exit 1; }
if [[ "$action" == odds ]]; then exec "$py" -m diagnostics.odds; fi
if [[ "$action" == test ]]; then exec "$py" -m unittest northwind.test_study -v; fi
exec "$py" -m northwind.runner pilot
