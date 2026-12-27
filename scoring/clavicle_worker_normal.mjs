// Persistent headless WebGPU render worker for skin tuning. Newline-delimited JSON on stdin, JSON replies on stdout.
//   mesh   {}                     rest positions, UVs and triangles of the head and body skin
//   view   {cam, zoom}            posed skin in that camera: [x px, y px, depth] and facing (1 = square on)
//   render {cam, zoom, out}       900 x 1123 picture from that camera, with the sheet tile at the top left. cam 'front' is the front portrait's own.
//   face   {file}                 swap the photo-face texture
//   tone   {body, lid, falloff}   the values of PHOTO_SKIN_DEFAULTS in app/claudia.js
//   head   {ids, xyz}             move points of the built head, before the page fits its profile; the rest stay as built
//   posed  {}                     where the head skin is now, in the world
// Other cams are {yaw, pitch, roll, scale, x, y}, as in profile_render_worker.mjs.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { serve } from '../serve.mjs';

const server = await serve(), home = 'http://localhost:' + server.address().port;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
if (process.env.CLAVICLE_SET) await page.route('**/claudia.js', async r => {
  const js = await (await r.fetch()).text(), set = 'Object.assign(CLAVICLE, ' + process.env.CLAVICLE_SET + ');\nfunction shapeClavicle(';
  if (!js.includes('function shapeClavicle(')) throw new Error('shapeClavicle not found');
  await r.fulfill({ contentType: 'text/javascript', body: js.replace('function shapeClavicle(', set) });
});
await page.goto(home + '/index.html?test=1&photoFace=0');
await page.waitForFunction('window.READY', null, { timeout: 60000 });
await page.evaluate('SHOT().then(()=>{compare(true);run(1.5)})');
await page.evaluate(() => {
  const { C, THREE, camera, controls, scene, renderer } = window, DIST = 2, TARGET = new THREE.Vector3(0, 1.6, .03), rad = THREE.MathUtils.degToRad;
  const W = 900, H = 1123;   // one picture size throughout: the test renderer can't switch
  const aimAt = (c, zoom) => {
    window.size();   // also refits the front camera, because the page is comparing
    if (c !== 'front') {
      const inv = new THREE.Quaternion().setFromEuler(new THREE.Euler(rad(c.pitch), rad(c.yaw), rad(c.roll), 'ZXY')).invert();
      camera.up.set(0, 1, 0); camera.aspect = W / H; camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(H / 2 / (c.scale * DIST * zoom)));
      camera.quaternion.copy(inv); camera.position.set(0, 0, DIST).applyQuaternion(inv).add(TARGET); controls.target.copy(TARGET);
      camera.setViewOffset(W, H, W / 2 - (c.x + .5) * zoom, H / 2 - (c.y + .5) * zoom, W, H); camera.updateProjectionMatrix();
      C.uPixel.value = 2 * Math.tan(rad(camera.fov / 2)) / H;
    }
    window.aim(); camera.updateMatrixWorld();
  };
  window.__S = {
    mesh() { return Object.fromEntries(['h_skin', 'body'].map(n => { const g = C.parts[n].geometry; return [n, { rest: Array.from(g.attributes.rest.array), uv: Array.from(g.attributes.uv?.array ?? []), tri: Array.from(g.index.array) }]; })); },
    view({ cam, zoom = 1 }) {
      aimAt(cam, zoom); const out = {}, vp = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      for (const n of ['h_skin', 'body']) {
        const mesh = C.parts[n], g = mesh.geometry, N = g.attributes.position.count, P = new Float32Array(N * 3), v = new THREE.Vector3(), q = new THREE.Vector4(), pts = [];
        mesh.updateMatrixWorld(true);
        for (let i = 0; i < N; i++) { mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld); P.set([v.x, v.y, v.z], i * 3); q.set(v.x, v.y, v.z, 1).applyMatrix4(vp); pts.push([(q.x / q.w + 1) * W / 2 - .5, (1 - q.y / q.w) * H / 2 - .5, q.w]); }
        const posed = new THREE.BufferGeometry(); posed.setAttribute('position', new THREE.BufferAttribute(P, 3)); posed.setIndex(g.index); posed.computeVertexNormals(); const m = posed.attributes.normal;
        out[n] = { pts, facing: pts.map((_, i) => { v.set(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]).subVectors(camera.position, v).normalize(); return v.x * m.getX(i) + v.y * m.getY(i) + v.z * m.getZ(i); }), world: Array.from(P) };
      }
      return out;
    },
    async render({ cam, zoom = 1 }) { aimAt(cam, zoom); const { shot } = await import('./shot.js'); return shot(THREE, renderer, () => renderer.render(scene, camera), W, H, .97); },
    async face({ url }) { const i = new Image(); i.src = url; await i.decode(); C.maps.face.image = i; C.maps.face.needsUpdate = true; },
    head({ ids, xyz }) {
      const base = new Float32Array(C.man.nHead * 3);
      for (const { src, name } of C.faceMeshes) { const p = C.arr(name + '.p'); src.forEach((v, i) => base.set(p.subarray(i * 3, i * 3 + 3), v * 3)); }
      ids.forEach((v, i) => base.set(xyz.slice(i * 3, i * 3 + 3), v * 3));
      C.fitPhotoProfile(base); C.fitted = base; C.setProfileParams();
    },
    posed() { const mesh = C.parts.h_skin, n = mesh.geometry.attributes.position.count, out = [], v = new THREE.Vector3(); mesh.updateMatrixWorld(true); for (let i = 0; i < n; i++) out.push(...mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld).toArray()); return out; },
    tone(values) { for (const k in values) C.skinTone[k].value.set(...values[k]); },
  };
});
const say = o => process.stdout.write(JSON.stringify(o) + '\n');
say({ ready: true, errors, outside });
for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  try {
    const { cmd, ...req } = JSON.parse(line);
    if (cmd === 'quit') break;
    if (cmd === 'face') req.url = 'data:image/png;base64,' + fs.readFileSync(req.file).toString('base64');
    const value = await page.evaluate(({ cmd, req }) => window.__S[cmd](req), { cmd, req });
    if (cmd === 'render') { fs.mkdirSync(path.dirname(path.resolve(req.out)), { recursive: true }); fs.writeFileSync(req.out, Buffer.from(value.split(',')[1], 'base64')); say({ ok: true }); }
    else say({ ok: true, value: value ?? null });
  } catch (e) { say({ ok: false, error: e.message }); }
}
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
