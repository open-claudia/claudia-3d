#!/bin/bash
# Rebuilds app/assets from pipeline/. This replaces the skin and model files in app/assets.
set -e; cd "$(dirname "$0")/pipeline"; PY=../.venv/bin/python
# Same bytes every time: rounding changes with the thread count and with which CPU instructions are used.
export OPENBLAS_NUM_THREADS=1
[ "$(uname -m)" != x86_64 ] || export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
"$PY" assets.py | tee t/assets.log | grep -E "^(ao|clip|strands)" || true
[ "$(grep -c '^ao ' t/assets.log)" = 17 ] || { echo "Stopped: expected 17 contact-shadow arrays. See pipeline/t/assets.log"; exit 1; }
"$PY" bake.py | grep photo
"$PY" pack.py
