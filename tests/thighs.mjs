// Open coat over the base layer (issue #43): coat and briefs, coat hidden, coat and shorts, from one pose.
// Fails if the coat's arm mask cuts skin out of a thigh. Usage: node tests/thighs.mjs out.jpg [--webgl] [--clip=dance --at=7.5 --then=.6]
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const opt = Object.fromEntries(process.argv.slice(2).filter(a => a.startsWith('--')).map(a => [a.slice(2).split('=')[0], a.split('=')[1] ?? true]));
const out = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'thighs.jpg';
const server = await serve(), home = `http://localhost:${server.address().port}`, soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: 760, height: 1100 } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1&photoFace=0${opt.webgl ? '&webgl' : ''}`);
await page.waitForFunction('window.READY', null, { timeout: 90000 });
const result = await page.evaluate(async o => {
  const { C, THREE, camera, controls, aim, run, renderer } = window;
  C.dress({ top: false, bottom: null, outer: 'coat' }); C.tint.coat.value.set(0x1d1e21);   // the black coat over the bra and briefs
  C.play(o.clip ?? 'dance', .01); run(+(o.at ?? 7.5)); if (o.then) { C.play('idle', .4); run(+o.then); }
  const trail = new THREE.Vector3().setFromMatrixPosition(C.bone.hips.matrixWorld).setY(0);
  controls.target.set(0, .9, 0).add(trail); camera.up.set(0, 1, 0); camera.fov = 20; camera.position.set(.5, 1.2, 5.4).add(trail); camera.lookAt(controls.target); camera.updateProjectionMatrix(); aim();
  // SHOT reads WebGL 2 back bottom row first
  const load = s => new Promise(r => { const i = new Image(); i.onload = () => { const c = document.createElement('canvas'); c.width = i.width; c.height = i.height; const x = c.getContext('2d');
    if (!renderer.backend.isWebGPUBackend) { x.translate(0, i.height); x.scale(1, -1); } x.drawImage(i, 0, 0); r(c); }; i.src = s; });
  const shot = async (bottom, coat) => { C.dress({ bottom }); C.wear(coat); C.layers(); return load(await window.SHOT()); };
  const shots = [await shot(null, 'coat'), await shot(null, null), await shot('shorts', 'coat')];
  // holes: thigh pixels that change when only the coat's skin mask is switched, with every cloth and hair hidden
  C.dress({ bottom: null }); C.wear('coat'); C.layers();
  const hide = []; C.root.traverse(m => { if (m.isMesh && m.visible && m !== C.parts.body) { m.visible = false; hide.push(m); } });
  const pixels = async mask => { C.uCoat.value = mask; const i = await load(await window.SHOT()); return i.getContext('2d').getImageData(0, 0, i.width, i.height); };
  const a = await pixels(1), b = await pixels(0); hide.forEach(m => m.visible = true); C.uCoat.value = 1;
  const at = (x, y) => { const v = new THREE.Vector3(x, y, 0).add(trail).project(camera); return [(v.x + 1) / 2 * a.width, (1 - v.y) / 2 * a.height]; };
  const [x0, y0] = at(-.21, .98), [x1, y1] = at(.21, .55); let holes = 0;
  for (let y = y0 | 0; y < y1; y++) for (let x = x0 | 0; x < x1; x++) { const k = (y * a.width + x) * 4; if (Math.abs(a.data[k] - b.data[k]) + Math.abs(a.data[k + 1] - b.data[k + 1]) + Math.abs(a.data[k + 2] - b.data[k + 2]) > 30) holes++; }
  const c = document.createElement('canvas'), w = shots[0].width; c.width = w * shots.length; c.height = shots[0].height;
  shots.forEach((i, k) => c.getContext('2d').drawImage(i, k * w, 0));
  return { sheet: c.toDataURL('image/jpeg', .92), holes, backend: renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGL 2' };
}, opt);
fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true }); fs.writeFileSync(out, Buffer.from(result.sheet.split(',')[1], 'base64'));
console.log(JSON.stringify({ out, backend: result.backend, holes: result.holes, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(result.holes || errors.length || outside.length ? 1 : 0);
