// Close-ups of her neck and shoulders with the coat off: front, three-quarter, side, back, over the left shoulder (issue #51).
// Rows: rest pose, head turned with shoulders raised, and the live Stand. Usage: node tests/neck.mjs out.jpg [--clay] [--coat] [--bare] [--plain] [--webgl]
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const opt = Object.fromEntries(process.argv.slice(2).filter(a => a.startsWith('--')).map(a => [a.slice(2).split('=')[0], a.split('=')[1] ?? true]));
const out = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'neck.jpg';
const server = await serve(), home = `http://localhost:${server.address().port}`, soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: 520, height: 600 } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1${opt.plain ? '&photoFace=0' : ''}${opt.webgl ? '&webgl' : ''}`);
await page.waitForFunction('window.READY', null, { timeout: 420000 });
const sheet = await page.evaluate(async o => {
  const { C, THREE, camera, controls, aim, run, renderer } = window, rows = [];
  C.wear(!!o.coat && 'coat'); if (o.bare) C.parts.top.visible = false;
  for (const k of ['hair', 'clip']) if (C.parts[k]) C.parts[k].visible = false;
  if (o.clay) { const m = new THREE.MeshStandardNodeMaterial({ color: 0x9a9a9a, roughness: .65, side: THREE.DoubleSide }); for (const k of ['body', 'h_skin']) { m.alphaTest = .5; const c = C.parts[k].material.clone(); c.colorNode = m.colorNode; c.color.set(0x9a9a9a); c.emissiveNode = null; c.clearcoat = 0; C.parts[k].material = c; } }
  C.frozen = true; C.lookAmount = 0; run(.6);
  const turn = (n, y, z) => C.bone[n].quaternion.setFromEuler(new THREE.Euler(0, y * Math.PI / 180, z * Math.PI / 180));
  for (const pose of ['rest', 'turned', 'stand']) {
    if (pose === 'stand') { C.frozen = false; C.play('idle', .01); run(.6); }
    const shots = [];
    for (const [deg, up] of [[0, 0], [45, 0], [90, 0], [180, 0], [145, .55]]) {
      const a = deg * Math.PI / 180, d = 2.6; controls.target.set(0, 1.5, 0); camera.up.set(0, 1, 0); camera.fov = 2 * Math.atan(.25 / d) * 180 / Math.PI;
      camera.position.set(Math.sin(a) * d, 1.5 + up, Math.cos(a) * d); camera.lookAt(controls.target); camera.updateProjectionMatrix(); aim(); C.update(0);
      if (pose !== 'stand') { C.skeleton.bones.forEach(b => b.quaternion.identity()); if (pose === 'turned') { turn('neck', 17, 0); turn('head', 23, 0); turn('clavL', 0, 18); turn('clavR', 0, -18); turn('armL', 0, -18); turn('armR', 0, 18); } C.root.updateMatrixWorld(true); }
      shots.push(await window.SHOT());
    }
    rows.push(shots);
  }
  const imgs = await Promise.all(rows.map(r => Promise.all(r.map(s => new Promise(f => { const i = new Image(); i.onload = () => f(i); i.src = s; })))));
  const c = document.createElement('canvas'), w = imgs[0][0].width, h = imgs[0][0].height; c.width = w * 5; c.height = h * rows.length;
  const x = c.getContext('2d'), flip = !renderer.backend.isWebGPUBackend;
  imgs.forEach((r, j) => r.forEach((i, k) => { x.save(); x.translate(k * w, j * h + (flip ? h : 0)); x.scale(1, flip ? -1 : 1); x.drawImage(i, 0, 0); x.restore(); }));
  return c.toDataURL('image/jpeg', .92);
}, opt);
fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true }); fs.writeFileSync(out, Buffer.from(sheet.split(',')[1], 'base64'));
console.log(JSON.stringify({ out, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
