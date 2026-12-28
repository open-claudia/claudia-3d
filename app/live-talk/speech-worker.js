// Supertonic 3 speech, off the page's thread so her face keeps moving while it works: WebGPU, or WASM where that fails.
// The text clean-up and synthesis steps follow Supertone's web/helper.js (MIT, github.com/supertone-oss-archive/supertonic).
const BASE = new URL('../voice/', import.meta.url).href, STEPS = 8, SPEED = 1.05, MODELS = ['duration_predictor', 'text_encoder', 'vector_estimator', 'vocoder'];
const json = async name => (await fetch(BASE + name)).json();
let ort, cfg, indexer, style, sessions, backend, forced, job = 0, queue = Promise.resolve();

async function sessionsOn(ep) {
  for (const s of sessions ?? []) await s.release(); sessions = null; const made = [];
  for (const [i, n] of MODELS.entries()) { postMessage({ loading: `Loading the voice (${i + 1}/${MODELS.length}) on ${ep === 'wasm' ? 'WASM' : 'WebGPU'}` }); made.push(await ort.InferenceSession.create(`${BASE}onnx/${n}.onnx`, { executionProviders: [ep], graphOptimizationLevel: 'all' })); }
  sessions = made; backend = ep;
}
async function load() {
  if (!ort) { ort = await import(BASE + 'ort/ort.webgpu.min.mjs'); ort.env.wasm.wasmPaths = BASE + 'ort/'; ort.env.logLevel = 'error'; }
  if (!style) {
    [cfg, indexer] = await Promise.all([json('onnx/tts.json'), json('onnx/unicode_indexer.json')]); const v = await json('claudia.json');
    style = Object.fromEntries(['style_ttl', 'style_dp'].map(k => [k, new ort.Tensor('float32', Float32Array.from(v[k].data.flat(Infinity)), v[k].dims)]));
  }
  if (sessions) return;
  if (!forced && await navigator.gpu?.requestAdapter().catch(() => null)) try { return await sessionsOn('webgpu'); } catch (e) { console.warn('WebGPU speech failed, using WASM', e); }
  await sessionsOn('wasm');
}

function clean(text) {
  text = text.normalize('NFKD').replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}♥♡©\\]+/gu, '').replace(/[–‑—]/g, '-').replace(/[“”]/g, '"').replace(/[‘’´`]/g, "'").replace(/[_[\]|/#→←]/g, ' ')
    .replaceAll('@', ' at ').replaceAll('e.g.,', 'for example, ').replaceAll('i.e.,', 'that is, ').replace(/ ([,.!?;:'])/g, '$1').replace(/(["'])\1+/g, '$1').replace(/\s+/g, ' ').trim();
  return /[.!?;:,'"')\]}…]$/.test(text) ? text : text + '.';
}
// one sentence at a time, so she starts talking before the whole text is ready; very long ones break at a space
const sentences = text => text.split(/\n+|(?<!\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e|[A-Z])\.)(?<=[.!?…])\s+/).flatMap(s => s.match(/.{1,280}(?:\s|$)|.{1,280}/g) ?? []).map(s => s.trim()).filter(s => /[\p{L}\p{N}]/u.test(s));

async function synth(text, stale) {
  const ids = Array.from(`<en>${clean(text)}</en>`, c => indexer[c.codePointAt(0)] ?? -1).filter(i => i >= 0), n = ids.length;
  const text_ids = new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, n]), text_mask = new ort.Tensor('float32', new Float32Array(n).fill(1), [1, 1, n]);
  const [dp, te, ve, voc] = sessions, seconds = (await dp.run({ text_ids, text_mask, style_dp: style.style_dp })).duration.data[0] / SPEED;
  const { text_emb } = await te.run({ text_ids, text_mask, style_ttl: style.style_ttl });
  const rate = cfg.ae.sample_rate, chunk = cfg.ae.base_chunk_size * cfg.ttl.chunk_compress_factor, dim = cfg.ttl.latent_dim * cfg.ttl.chunk_compress_factor, len = Math.ceil(Math.floor(seconds * rate) / chunk);
  let latent = new ort.Tensor('float32', Float32Array.from({ length: dim * len }, () => Math.sqrt(-2 * Math.log(Math.max(1e-4, Math.random()))) * Math.cos(2 * Math.PI * Math.random())), [1, dim, len]);
  const latent_mask = new ort.Tensor('float32', new Float32Array(len).fill(1), [1, 1, len]), total_step = new ort.Tensor('float32', [STEPS], [1]);
  for (let i = 0; i < STEPS; i++) {
    await new Promise(r => setTimeout(r)); if (stale()) return null;      // lets a "stop" message in
    latent = (await ve.run({ noisy_latent: latent, text_emb, style_ttl: style.style_ttl, text_mask, latent_mask, current_step: new ort.Tensor('float32', [i], [1]), total_step })).denoised_latent;
  }
  const pcm = (await voc.run({ latent })).wav_tts.data.slice(0, Math.floor(seconds * rate));
  if (!pcm.every(Number.isFinite)) throw new Error('the model returned broken sound');
  return { pcm, rate };
}
async function say(id, text) {
  const stale = () => id !== job; if (stale()) return;
  try {
    await load(); const parts = sentences(text);
    for (const [i, part] of parts.entries()) {
      const t0 = performance.now(); let out;
      try { out = await synth(part, stale); }
      catch (e) { if (backend === 'wasm') throw e; console.warn('WebGPU speech failed, using WASM', e); forced = true; await sessionsOn('wasm'); out = await synth(part, stale); }
      if (!out || stale()) return;
      postMessage({ id, ...out, i, count: parts.length, ms: performance.now() - t0, backend }, [out.pcm.buffer]);
    }
    postMessage({ id, done: true, count: parts.length });
  } catch (e) { postMessage({ id, error: e?.message ?? String(e) }); }
}
onmessage = ({ data }) => { job = data.id; if (data.wasm) forced = true; if (data.text) queue = queue.then(() => say(data.id, data.text)); };
