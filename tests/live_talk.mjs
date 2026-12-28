// Opens the live page, plays the clip in real time and checks it: errors, outside requests, frame rate, timing.
// Usage: node tests/live_talk.mjs [log.json] [--track] [--webgl] [--picture=page.png]   The log can be drawn by tests/render_talk.mjs.
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import { serve } from '../serve.mjs';
const out = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'pipeline/t/talk/live.json', shot = process.argv.find(a => a.startsWith('--picture='))?.slice(10);
const soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const server = await serve(), home = `http://localhost:${server.address().port}`, browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', '--autoplay-policy=no-user-gesture-required', '--mute-audio', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', ...soft] });
const page = await browser.newPage({ viewport: { width: 1440, height: 860 } }), outside = [], errors = [];
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => m.type() === 'error' && errors.push(m.text()));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(home + `/live-talk.html?photoFace${process.argv.includes('--webgl') ? '&webgl' : ''}`); await page.waitForFunction('window.LIVE', null, { timeout: 60000 }).catch(async e => { console.log(await page.textContent('#wait'), errors); process.exit(1); });
await page.waitForTimeout(2500); if (process.argv.includes('--track')) await page.click('#track');
await page.evaluate(() => { LIVE.late = 0; LIVE.log = []; }); await page.click('#play'); const fps = [];
for (let i = 0; i < 9; i++) { await page.waitForTimeout(1000); fps.push(await page.evaluate('LIVE.fps')); if (shot && i === 4) await page.screenshot({ path: shot }); }
await page.waitForFunction('LIVE.video.ended', null, { timeout: 15000 }); await page.waitForTimeout(400);
const r = await page.evaluate(() => { const l = LIVE.log; LIVE.log = null; const L = LIVE.listener, t0 = performance.now(), z = new Float32Array(160); for (let i = 0; i < 200; i++) L.hear(z, 0); return { log: l, duration: LIVE.video.duration, late: LIVE.late, msPerPiece: (performance.now() - t0) / 200, outputLatency: LIVE.ctx().outputLatency }; });
// a headless browser has no mic, so the clip's own sound stands in for one from getUserMedia onwards
await page.evaluate(async () => { const c = new AudioContext(), a = await c.decodeAudioData(await (await fetch('live-talk/reference.mp4')).arrayBuffer()); navigator.mediaDevices.getUserMedia = async () => { const s = c.createBufferSource(), d = c.createMediaStreamDestination(); s.buffer = a; s.connect(d); s.start(0, 1); return d.stream; }; });
await page.click('#mic'); await page.waitForFunction("document.getElementById('mic').getAttribute('aria-pressed') === 'true'", null, { timeout: 8000 }).catch(() => {});
const micOn = await page.getAttribute('#mic', 'aria-pressed'), micJaw = await page.evaluate(async () => { let m = 0; for (let i = 0; i < 40; i++) { await new Promise(r => setTimeout(r, 50)); m = Math.max(m, LIVE.claudia.weights.jawOpen ?? 0); } return m; }); await page.click('#mic'); const again = await page.textContent('#play');
const frames = [], n = Math.round(r.duration * 24); let k = 0; for (let i = 0; i < n; i++) { const t = (i + .5) / 24; while (k + 1 < r.log.length && r.log[k + 1].media <= t) k++; const { w, head, eye, chest } = r.log[k]; frames.push({ w, head, eye, chest }); }
fs.writeFileSync(out, JSON.stringify({ fps: 24, live: true, frames }));
console.log(JSON.stringify({ out, screenFrames: r.log.length, fps, answersLateBySeconds: +Math.max(0, r.late).toFixed(4), networkMsPer10ms: +r.msPerPiece.toFixed(3), outputLatency: r.outputLatency, mic: micOn === 'true', micWidestJaw: micJaw, button: again, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
