// Opens the live page with outside requests blocked, types a line and checks she says it while her mouth moves.
// Usage: node tests/speech.mjs [--wasm] [--webgl] [--picture=page.png] [--mouths=track.json]   Needs ./setup-voice.sh and app/voice/claudia.json.
// Without a graphics card: SOFTWARE_GPU=1 and --webgl (slow).
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import { serve } from '../serve.mjs';
const flag = n => process.argv.includes('--' + n), shot = process.argv.find(a => a.startsWith('--picture='))?.slice(10), mouths = process.argv.find(a => a.startsWith('--mouths='))?.slice(9);
const soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const server = await serve(), home = `http://localhost:${server.address().port}`;
// the resolver rule also cuts off workers from anything but this computer
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', '--autoplay-policy=no-user-gesture-required', '--mute-audio', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost', ...soft] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } }), outside = [], errors = [];
page.context().on('request', r => { if (!r.url().startsWith(home) && !/^(data|blob):/.test(r.url())) outside.push(r.url()); });
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
await page.goto(`${home}/live-talk.html?${flag('wasm') ? 'speech=wasm&' : ''}${flag('webgl') ? 'webgl' : ''}`); await page.waitForFunction('window.LIVE', null, { timeout: 300000 });
const t0 = Date.now(); await page.click('#speak');
await page.waitForFunction("LIVE.speech.talking || /couldn|missing|aren't/.test(document.getElementById('voice').textContent)", null, { timeout: 900000 });
const wait = (Date.now() - t0) / 1000; let jaw = 0, picture = false; const frames = [];
while (await page.evaluate('LIVE.speech.busy')) {
  const w = await page.evaluate('({ ...LIVE.claudia.weights })'); jaw = Math.max(jaw, w.jawOpen ?? 0); frames.push({ w });
  if (shot && !picture && jaw > .15) { picture = true; await page.screenshot({ path: shot }); }
  await page.waitForTimeout(40);
}
if (mouths) fs.writeFileSync(mouths, JSON.stringify({ fps: 24, frames }));      // tests/render_talk.mjs can draw these
const sentences = await page.evaluate('LIVE.speech.log'), message = await page.textContent('#voice');
console.log(JSON.stringify({ secondsUntilSpeaking: wait, sentences, widestJaw: jaw, fps: await page.evaluate('LIVE.fps'), message, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length || !sentences.length || jaw < .1 ? 1 : 0);
