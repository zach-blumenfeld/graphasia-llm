#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=${STUDY_PYTHON:-"${EUPHASIA_DIR:-$HOME/euphasia-llm}/.venv/bin/python"}
[[ -x "$py" ]] || { echo 'Set STUDY_PYTHON to your Euphasia Python executable.'; exit 1; }
case "${1:-}" in
 prepare)
  "$py" -m autofix.bench prepare "${@:2}"
  exec bash autofix.sh test ;;
 test) exec "$py" -m unittest autofix.test_bench autofix.test_runner -v ;;
 pilot|watch|snapshot|report) exec "$py" -m autofix.runner "$1" ;;
 *) echo 'bash autofix.sh prepare|test|pilot|watch|snapshot|report'; exit 2 ;;
esac
