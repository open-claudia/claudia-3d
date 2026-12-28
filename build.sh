#!/bin/bash
# Rebuilds app/assets from pipeline/. This replaces the skin and model files in app/assets.
set -e; cd "$(dirname "$0")/pipeline"; PY=../.venv/bin/python
"$PY" assets.py | tee t/assets.log | grep -E "^(ao|clip|strands)" || true
[ "$(grep -c '^ao ' t/assets.log)" = 16 ] || { echo "Stopped: expected 16 contact-shadow arrays. See pipeline/t/assets.log"; exit 1; }
"$PY" bake.py | grep photo
"$PY" pack.py
