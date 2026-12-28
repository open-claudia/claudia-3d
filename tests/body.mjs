// Turnaround sheet of her body from front, three-quarter, side and back.
// Usage: node tests/body.mjs out.jpg [--wear=trousers,jacket] [--hide=top,pants] [--clay] [--rest] [--y=.9 --dist=5.2] [--clip=dance --at=2]
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const opt = Object.fromEntries(process.argv.slice(2).filter(a => a.startsWith('--')).map(a => [a.slice(2).split('=')[0], a.split('=')[1] ?? true]));
const out = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'body.jpg';
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: 520, height: 1100 } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1&photoFace=0`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
const shots = await page.evaluate(async o => {
  const { C, THREE, camera, controls, aim, run } = window, out = [];
  C.wear(false);
  const wear = (o.wear ?? '').split(',');
  if (wear.includes('trousers')) C.dress({ bottom: 'trousers' });
  for (const k of ['coat', 'jacket']) if (wear.includes(k)) C.wear(k);
  for (const k of (o.hide ?? '').split(',').filter(Boolean)) C.parts[k].visible = false;
  if (o.clay) { const m = new THREE.MeshStandardNodeMaterial({ color: 0x9a9a9a, roughness: .65, side: THREE.DoubleSide }); for (const k of ['body', 'h_skin']) C.parts[k].material = m; }
  if (o.clip) { C.play(o.clip, .01); run(+(o.at ?? 1)); } else { C.frozen = true; C.lookAmount = 0; run(.6); }
  const y = +(o.y ?? .9), d = +(o.dist ?? 5.2);
  for (const deg of [0, 45, 90, 180]) {
    const a = deg * Math.PI / 180; controls.target.set(0, y, 0); camera.up.set(0, 1, 0); camera.fov = 20;
    camera.position.set(Math.sin(a) * d, y + .03, Math.cos(a) * d); camera.lookAt(controls.target); camera.updateProjectionMatrix(); aim(); C.update(0);
    if (o.rest) { C.skeleton.bones.forEach(b => b.quaternion.identity()); C.root.updateMatrixWorld(true); }
    out.push(await window.SHOT());
  }
  return out;
}, opt);
const sheet = await page.evaluate(async list => {
  const imgs = await Promise.all(list.map(s => new Promise(r => { const i = new Image(); i.onload = () => r(i); i.src = s; })));
  const c = document.createElement('canvas'), w = imgs[0].width; c.width = w * imgs.length; c.height = imgs[0].height;
  imgs.forEach((i, k) => c.getContext('2d').drawImage(i, k * w, 0));
  return c.toDataURL('image/jpeg', .9);
}, shots);
fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true }); fs.writeFileSync(out, Buffer.from(sheet.split(',')[1], 'base64'));
console.log(JSON.stringify({ out, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
