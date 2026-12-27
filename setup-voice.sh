#!/bin/bash
# Downloads what live-talk.html needs to speak: the public Supertonic 3 weights and the ONNX Runtime that runs them,
# about 440 MB into app/voice/ (never committed). Run once; after that speech works offline.
# Usage: ./setup-voice.sh [path/to/claudia.json]    The voice style isn't published; pass your own copy to install it.
set -e
STYLE="$1"; [ -z "$STYLE" ] || [ -f "$STYLE" ] || { echo "No voice file at $STYLE"; exit 1; }
[ -z "$STYLE" ] || STYLE="$(cd "$(dirname "$STYLE")" && pwd)/$(basename "$STYLE")"
cd "$(dirname "$0")"
OUT=app/voice
HF=https://huggingface.co/Supertone/supertonic-3/resolve/3cadd1ee6394adea1bd021217a0e650ede09a323
ORT=https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {   # url, file, sha256
  if [ -f "$2" ] && [ "$(sha "$2")" = "$3" ]; then echo "have  $2"; return; fi
  echo "fetch $2"; mkdir -p "$(dirname "$2")"; curl -fL --retry 3 --progress-bar -o "$2.part" "$1"
  [ "$(sha "$2.part")" = "$3" ] || { rm -f "$2.part"; echo "Stopped: checksum mismatch for $2"; exit 1; }
  mv "$2.part" "$2"
}

get "$HF/LICENSE"                          "$OUT/LICENSE"                          0d944a9110fed9a9602d60e0423a272903e7bd21ab060490774efc77c2275e9f
get "$HF/onnx/tts.json"                    "$OUT/onnx/tts.json"                    42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09
get "$HF/onnx/unicode_indexer.json"        "$OUT/onnx/unicode_indexer.json"        9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f
get "$HF/onnx/duration_predictor.onnx"     "$OUT/onnx/duration_predictor.onnx"     c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db
get "$HF/onnx/text_encoder.onnx"           "$OUT/onnx/text_encoder.onnx"           c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff
get "$HF/onnx/vector_estimator.onnx"       "$OUT/onnx/vector_estimator.onnx"       883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c
get "$HF/onnx/vocoder.onnx"                "$OUT/onnx/vocoder.onnx"                085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba

# ONNX Runtime Web (MIT): only the three files the page loads
if [ "$(sha "$OUT/ort/ort.webgpu.min.mjs" 2>/dev/null)" = 329cd956772397a1aedd668e911195d39afefb182f6fc14aafa4f08ac8d8f379 ] &&
   [ "$(sha "$OUT/ort/ort-wasm-simd-threaded.asyncify.mjs" 2>/dev/null)" = 59cf781530e1a16df2a291d78798e3ec1152467edaec402d6f9599d85047c302 ] &&
   [ "$(sha "$OUT/ort/ort-wasm-simd-threaded.asyncify.wasm" 2>/dev/null)" = ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec ]; then echo "have  $OUT/ort"
else
  TGZ="$OUT/ort.tgz"
  get "$ORT" "$TGZ" bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  tar -xzf "$TGZ" -C "$TMP" package/dist/ort.webgpu.min.mjs package/dist/ort-wasm-simd-threaded.asyncify.mjs package/dist/ort-wasm-simd-threaded.asyncify.wasm
  mkdir -p "$OUT/ort"; mv "$TMP"/package/dist/* "$OUT/ort/"; rm "$TGZ"
fi

[ -z "$STYLE" ] || { cp "$STYLE" "$OUT/claudia.json"; echo "voice $OUT/claudia.json"; }
echo
echo "Model licence: OpenRAIL-M, see $OUT/LICENSE. It has use restrictions, and speech must be labelled AI-generated."
[ -f "$OUT/claudia.json" ] || echo "Still missing: $OUT/claudia.json, the voice style. It isn't published; run ./setup-voice.sh path/to/claudia.json"
