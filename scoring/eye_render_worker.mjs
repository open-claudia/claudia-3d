// Persistent headless WebGPU render worker for programmatic eye tuning.
// Reads newline-delimited JSON commands on stdin and replies with JSON on stdout.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { serve } from '../serve.mjs';

const cropArg = process.argv.find(a => a.startsWith('--crop='));
// Default crop covers both eyes + lashes + brow bottoms; width aligned to 64px (256-byte row pitch).
const [cx, cy, cw, ch] = cropArg
  ? cropArg.slice('--crop='.length).split(',').map(Number)
  : [256, 384, 384, 144];

const server = await serve();
const home = `http://localhost:${server.address().port}`;
const soft = process.env.SOFTWARE_GPU
  ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan']
  : [];
const browser = await chromium.launch({
  ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--enable-unsafe-webgpu', ...soft],
});
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } });
const errors = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => {
  const u = r.request().url();
  if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue();
  return r.abort();
});

await page.goto(`${home}/index.html?test=1.8&photoFace`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
await page.evaluate('SHOT().then(() => { compare(true); run(.6); })');

// Install a fast crop reader using the same 4x MSAA RenderTarget setup as app/shot.js.
await page.evaluate(({ cx, cy, cw, ch }) => {
  const { THREE, renderer, scene, camera, stage, size } = window;
  size();
  camera.updateMatrixWorld();
  const w = stage.clientWidth, h = stage.clientHeight;
  const rt = new THREE.RenderTarget(w, h, { samples: 4 });
  const rgbBuf = new Uint8Array(cw * ch * 3);
  const b64Chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  function toBase64(bytes) {
    let out = '';
    const len = bytes.length;
    for (let i = 0; i < len; i += 3) {
      const a = bytes[i], b = i + 1 < len ? bytes[i + 1] : 0, c = i + 2 < len ? bytes[i + 2] : 0;
      const n = (a << 16) | (b << 8) | c;
      out += b64Chars[(n >> 18) & 63] + b64Chars[(n >> 12) & 63]
        + (i + 1 < len ? b64Chars[(n >> 6) & 63] : '=')
        + (i + 2 < len ? b64Chars[n & 63] : '=');
    }
    return out;
  }
  window.__EYE_CROP = async (params) => {
    if (params) window.C.setEyeParams(params);
    const prev = renderer.getOutputRenderTarget();
    const prevRT = renderer.getRenderTarget();
    renderer.setRenderTarget(null);
    renderer.setOutputRenderTarget(rt);
    await renderer.render(scene, camera);
    renderer.setOutputRenderTarget(prev);
    renderer.setRenderTarget(prevRT);
    const p = await renderer.readRenderTargetPixelsAsync(rt, cx, cy, cw, ch);
    const st = Math.ceil(cw * 4 / 256) * 256;
    const padded = p.length >= st * (ch - 1) + cw * 4 && p.length !== cw * ch * 4;
    let dst = 0;
    for (let y = 0; y < ch; y++) {
      let s = padded ? y * st : y * cw * 4;
      for (let x = 0; x < cw; x++, s += 4) {
        rgbBuf[dst++] = p[s];
        rgbBuf[dst++] = p[s + 1];
        rgbBuf[dst++] = p[s + 2];
      }
    }
    return toBase64(rgbBuf);
  };
  window.__EYE_FULL = async (params, blink = 0) => {
    window.C.mood = blink > 0 ? { eyeBlink_L: blink, eyeBlink_R: blink } : {};
    window.C.weights = blink > 0 ? { eyeBlink_L: blink, eyeBlink_R: blink } : {};
    if (params) window.C.setEyeParams(params);
    else { window.C.applied = null; window.C.gaze(0); window.C.face(0); window.C.root.updateMatrixWorld(true); }
    const dataUrl = await window.SHOT();
    if (blink > 0) {
      window.C.mood = {};
      window.C.weights = {};
      window.C.applied = null;
      window.C.face(0);
    }
    return dataUrl;
  };
  window.__EYE_DEFAULTS = () => ({ ...window.C.eyeParams });
}, { cx, cy, cw, ch });

const defaults = await page.evaluate(() => window.__EYE_DEFAULTS());
process.stdout.write(JSON.stringify({ ready: true, crop: [cx, cy, cw, ch], defaults, errors }) + '\n');

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  let req;
  try {
    req = JSON.parse(line);
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, error: e.message }) + '\n');
    continue;
  }
  try {
    if (req.cmd === 'eval') {
      const b64 = await page.evaluate(p => window.__EYE_CROP(p), req.params ?? null);
      process.stdout.write(JSON.stringify({ ok: true, w: cw, h: ch, b64 }) + '\n');
    } else if (req.cmd === 'full') {
      const dataUrl = await page.evaluate(({ params, blink }) => window.__EYE_FULL(params, blink), {
        params: req.params ?? null,
        blink: req.blink ?? 0,
      });
      if (req.out) {
        fs.mkdirSync(path.dirname(path.resolve(req.out)), { recursive: true });
        fs.writeFileSync(req.out, Buffer.from(dataUrl.split(',')[1], 'base64'));
        process.stdout.write(JSON.stringify({ ok: true, out: req.out }) + '\n');
      } else {
        process.stdout.write(JSON.stringify({ ok: true, dataUrl }) + '\n');
      }
    } else if (req.cmd === 'quit') {
      process.stdout.write(JSON.stringify({ ok: true }) + '\n');
      break;
    } else {
      process.stdout.write(JSON.stringify({ ok: false, error: `unknown cmd: ${req.cmd}` }) + '\n');
    }
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, error: e.message }) + '\n');
  }
}

await browser.close();
server.close();
process.exit(0);
