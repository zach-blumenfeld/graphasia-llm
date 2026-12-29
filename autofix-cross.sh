#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=${STUDY_PYTHON:-"${EUPHASIA_DIR:-$HOME/euphasia-llm}/.venv/bin/python"}
deps="$PWD/autofix/local/sqlglot-26.33.0"
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
 check|start)
 if [[ ! -f "$deps/sqlglot/__init__.py" ]]; then
   if command -v uv >/dev/null; then install=(uv pip install --python "$py"); else install=("$py" -m pip install); fi
   "${install[@]}" --no-cache --target "$deps" --require-hashes --only-binary=:all: -r autofix/nine/requirements.txt
 fi
 "$py" -m autofix.cross.run check
 if [[ "$1" == start ]]; then
    screen -dmS autofix-cross bash -c 'exec bash autofix-cross.sh pilot > autofix-cross.log 2>&1'
    echo 'Started screen autofix-cross. See autofix-cross.log for worker details.'
 fi ;;
 pilot|watch|snapshot|report) exec "$py" -m autofix.cross.run "$1" ;;
 test) exec "$py" -m unittest autofix.cross.test_cross -v ;;
 *) echo 'bash autofix-cross.sh start|check|pilot|watch|snapshot|report|test'; exit 2 ;;
esac
