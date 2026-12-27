// Type something and she says it: the worker makes the sound, the page plays it through the same ear and delay
// as any other audio, so lips and voice stay together.
const NEEDED = ['ort/ort.webgpu.min.mjs', 'ort/ort-wasm-simd-threaded.asyncify.mjs', 'ort/ort-wasm-simd-threaded.asyncify.wasm', 'onnx/tts.json', 'onnx/unicode_indexer.json', 'onnx/duration_predictor.onnx', 'onnx/text_encoder.onnx', 'onnx/vector_estimator.onnx', 'onnx/vocoder.onnx'];
const GAP = .25;     // breath between sentences

async function missing() {
  const has = async f => (await fetch('voice/' + f, { method: 'HEAD' })).ok;
  if (!(await Promise.all(NEEDED.map(has))).every(Boolean)) return 'The speech models aren\'t here yet. Run ./setup-voice.sh once, then press Speak again.';
  if (!await has('claudia.json')) return 'The voice file app/voice/claudia.json is missing. It isn\'t published with this project; if you have a copy, run ./setup-voice.sh path/to/claudia.json.';
}

// audio() wakes the AudioContext and gives { ctx, inputs }; on.start/on.end let the page switch over and back
export function createSpeech({ audio, on, note, wasm }) {
  let worker, id = 0, next = 0, playing = new Set(), started = false, finished = true, out;
  const log = [];
  function end() { if (!started) return; started = false; on.end(); }
  function stop() {
    const busy = !finished; id++; finished = true; worker?.postMessage({ id }); for (const s of playing) { s.onended = null; s.stop(); } playing.clear(); next = 0; if (busy) note(''); end();
  }
  function heard({ data: d }) {
    if (d.loading) return finished || note(d.loading);
    if (d.id !== id) return;
    if (d.error) { stop(); return note('She couldn\'t speak: ' + d.error); }
    if (d.done) { finished = true; if (!d.count) note('There is nothing to say in that text.'); if (!playing.size) end(); return; }
    const { ctx: c, inputs } = out, buffer = c.createBuffer(1, d.pcm.length, d.rate); buffer.copyToChannel(d.pcm, 0);
    const s = c.createBufferSource(); s.buffer = buffer; for (const n of inputs) s.connect(n);
    if (!started) { started = true; on.start(); }
    const at = Math.max(c.currentTime + .05, next); s.start(at); next = at + buffer.duration + GAP; playing.add(s);
    s.onended = () => { playing.delete(s); if (!playing.size && finished) end(); };
    log.push({ sentence: d.i + 1, of: d.count, seconds: buffer.duration, ms: d.ms, backend: d.backend });
    note(`AI-generated voice, ${d.backend === 'wasm' ? 'WASM' : 'WebGPU'}, sentence ${d.i + 1} of ${d.count}: ${buffer.duration.toFixed(1)} s made in ${(d.ms / 1000).toFixed(1)} s`);
  }
  async function say(text) {
    stop(); if (!text.trim()) return note('Type something for her to say.');
    const mine = ++id; out = await audio(); const why = await missing(); if (mine !== id) return; if (why) return note(why);
    if (!worker) {
      worker = new Worker(new URL('speech-worker.js', import.meta.url), { type: 'module' }); worker.onmessage = heard;
      worker.onerror = e => { stop(); worker.terminate(); worker = null; note('She couldn\'t speak: ' + (e.message || 'the speech worker stopped')); };
    }
    finished = false; note('Getting her voice ready'); worker.postMessage({ id, text, wasm });
  }
  return { say, stop, log, get talking() { return started; }, get busy() { return !finished || started; } };
}
