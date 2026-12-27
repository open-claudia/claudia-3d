// Runs the page's own listener.js over raw 16 kHz mono float32 sound, as ear.js would hand it over.
// Usage: node scoring/live_talk_run.mjs app/live-talk sound.f32 mouth.f32   One row of channels every 10 ms.
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url';
const [dir, inp, out] = process.argv.slice(2), { Listener } = await import(pathToFileURL(path.resolve(dir, 'listener.js')));
const man = JSON.parse(fs.readFileSync(path.join(dir, 'net.json'))), load = f => new Float32Array(new Uint8Array(fs.readFileSync(f)).buffer);
const ear = new Listener(man, load(path.join(dir, 'net.bin'))), x = load(inp), n = Math.floor(x.length / 160), y = new Float32Array(n * man.channels.length);
for (let i = 0; i < n; i++) { ear.hear(x.subarray(i * 160, i * 160 + 160), (i + 1) * .01); const e = ear.events.at(-1); man.channels.forEach((c, k) => { y[i * man.channels.length + k] = e.m[c]; }); }
fs.writeFileSync(out, y); console.log(JSON.stringify({ pieces: n, look: ear.look }));
