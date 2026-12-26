#!/bin/bash
# Only needed to rebuild her or score her face. Downloads Python packages once.
set -e; cd "$(dirname "$0")"
for PY in $PYTHON python3.13 python3.12 python3.11 python3 ""; do
  [ -n "$PY" ] && "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && break
done
[ -n "$PY" ] || { echo "Needs Python 3.11 or newer. With Homebrew: brew install python@3.12"; exit 1; }
"$PY" -m venv .venv; .venv/bin/pip install -r requirements.txt
