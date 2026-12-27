// Draws her outfit from the sheet's camera and from set angles, with garment masks, bone matrices and cameras.
// Usage: node scoring/clothes_render_worker.mjs <outDir> [view,view] ; scoring/tune_clothes.py calls it.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const out = path.resolve(process.argv[2] ?? 'scoring/renders/clothes'); fs.mkdirSync(out, { recursive: true });
const VIEWS = {
  bust: { sheet: true },
  front: { az: 0, y: 1.27, span: .95 }, full: { az: 0, y: .86, span: 1.86 },
  angle: { az: 58, y: .86, span: 1.86 }, side: { az: 90, y: .86, span: 1.86 }, back: { az: 160, y: .86, span: 1.86 },
  fullStand: { stand: 1, az: 0, y: .92, span: 2.0 }, angleStand: { stand: 1, az: 58, y: .92, span: 2.0 }, sideStand: { stand: 1, az: 90, y: .92, span: 2.0 }, backStand: { stand: 1, az: 160, y: .92, span: 2.0 },
  feet: { stand: 1, az: 52, y: .16, span: .52 }, feetSide: { stand: 1, az: 90, y: .16, span: .52 }, feetFront: { stand: 1, az: 0, y: .16, span: .52 },
  torsoAngle: { az: 48, y: 1.27, span: .95 }, torsoSide: { az: 90, y: 1.27, span: .95 }, torsoBack: { az: 170, y: 1.27, span: .95 },
};
const names = (process.argv[3] ?? Object.keys(VIEWS).join(',')).split(',');
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: 1200, height: 1500 } }), outside = [], errors = [];
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(home + '/index.html?test=1&photoFace'); await page.waitForFunction('window.READY', null, { timeout: 90000 });
const save = (n, u) => fs.writeFileSync(path.join(out, n), Buffer.from(u.split(',')[1], 'base64')), info = {};
await page.evaluate("SHOT().then(()=>{C.wear(false);compare(true);run(.6)})");
for (const n of names) {
  const v = VIEWS[n];
  await page.evaluate(v => {
    window.compare(!!v.sheet); C.frozen = !!v.sheet || !v.stand; C.wear(false); size(); if (v.stand) run(1.2);
    if (!v.sheet) { const d = 6, a = v.az * Math.PI / 180, x = C.bone.hips.matrixWorld.elements[12], z = 0; controls.minDistance = .1; controls.maxDistance = 20; controls.target.set(x, v.y, z); camera.position.set(x + Math.sin(a) * d, v.y + .02, z + Math.cos(a) * d); camera.fov = 2 * Math.atan(v.span / 2 / d) * 180 / Math.PI; camera.updateProjectionMatrix(); }
    if (!v.stand) run(.1);
    if (!v.sheet) { camera.lookAt(controls.target); aim(); }
  }, v);
  save(n + '.jpg', await page.evaluate(() => SHOT()));
  info[n] = await page.evaluate(() => { const inv = C.skeleton.boneInverses, M = C.skeleton.bones.map((b, i) => new THREE.Matrix4().multiplyMatrices(b.matrixWorld, inv[i]).elements); return { w: stage.clientWidth, h: stage.clientHeight, vp: new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements, bones: M }; });
}
fs.writeFileSync(path.join(out, 'views.json'), JSON.stringify(info));
console.log(JSON.stringify({ out, views: names, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
