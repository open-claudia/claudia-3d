// Persistent headless WebGPU render worker for profile tuning.
// Reads newline-delimited JSON commands on stdin and replies with JSON on stdout.
//   set      {params}               apply profile weights
//   mesh                            posed head and body, for camera fitting
//   outline  {cam, rows, cols, neck} silhouette of the posed mesh, in sheet-tile pixels
//   hair     {cam, cols, rows}      bob outline from the guide strands: top, hem and fringe by column, face edge by row
//   render   {cam, out}             picture from that camera
// cam = {yaw, pitch, roll, scale, x, y}: head rotation in degrees, tile pixels per metre, and tile position of TARGET.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { serve } from '../serve.mjs';

const arg = (name, fallback) => process.argv.find(a => a.startsWith('--' + name + '='))?.split('=')[1] ?? fallback;
const [tileW, tileH] = arg('tile', '264,524').split(',').map(Number), zoom = +arg('zoom', 4);
const server = await serve(), home = `http://localhost:${server.address().port}`;
const soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: tileW * zoom, height: tileH * zoom } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1${process.argv.includes('--standard') ? '' : '&photoFace'}`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
await page.evaluate('SHOT().then(()=>{compare(true);run(.6)})');

await page.evaluate(({ tileW, tileH, zoom }) => {
  const { C, THREE, camera, controls } = window, DIST = 2, TARGET = new THREE.Vector3(0, 1.6, .03), rad = THREE.MathUtils.degToRad;
  const spin = c => new THREE.Quaternion().setFromEuler(new THREE.Euler(rad(c.pitch), rad(c.yaw), rad(c.roll), 'ZXY'));
  const posed = name => {
    const mesh = C.parts[name], n = mesh.geometry.attributes.position.count, out = new Float32Array(n * 3), v = new THREE.Vector3();
    mesh.updateMatrixWorld(true);
    for (let i = 0; i < n; i++) { mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld); out.set([v.x, v.y, v.z], i * 3); }
    return { p: out, i: mesh.geometry.index.array };
  };
  const project = (p, c) => {
    const q = spin(c), v = new THREE.Vector3(), out = new Float32Array(p.length);
    for (let i = 0; i < p.length; i += 3) { v.set(p[i], p[i + 1], p[i + 2]).sub(TARGET).applyQuaternion(q); const k = c.scale * DIST / (DIST - v.z); out[i] = c.x + v.x * k; out[i + 1] = c.y - v.y * k; out[i + 2] = v.z; }
    return out;
  };
  // Extreme of the projected triangles along each scan line: axis 1 scans rows for the leftmost x, axis 0 columns for the lowest y.
  const extreme = (list, at, axis) => {
    const best = at.map(() => axis ? Infinity : -Infinity), first = at[0];
    for (const { s, i } of list) for (let t = 0; t < i.length; t += 3) for (let e = 0; e < 3; e++) {
      const a = i[t + e] * 3, b = i[t + (e + 1) % 3] * 3, u0 = s[a + axis], u1 = s[b + axis], lo = Math.min(u0, u1), hi = Math.max(u0, u1);
      if (hi === lo) continue;
      for (let k = Math.max(0, Math.ceil(lo - first)); k < at.length && at[k] <= hi; k++) {
        const w = (at[k] - u0) / (u1 - u0), o = s[a + 1 - axis] + (s[b + 1 - axis] - s[a + 1 - axis]) * w;
        best[k] = axis ? Math.min(best[k], o) : Math.max(best[k], o);
      }
    }
    return best.map(v => Number.isFinite(v) ? v : null);
  };
  // the lip corner on the near side: the outermost vertex on the edge of the mouth opening
  const corner = (() => {
    const src = C.faceMeshes[0].src, tri = C.skinTri, seen = new Map(), P = C.base;
    for (let t = 0; t < tri.length; t += 3) for (let e = 0; e < 3; e++) { const a = tri[t + e], b = tri[t + (e + 1) % 3], k = Math.min(a, b) * 1e6 + Math.max(a, b); seen.set(k, (seen.get(k) ?? 0) + 1); }
    let best = -1;
    for (const [k, n] of seen) if (n === 1) { const v = Math.floor(k / 1e6), y = P[v * 3 + 1]; if (y > 1.58 && y < 1.612 && P[v * 3] < .035 && P[v * 3 + 2] > .08 && (best < 0 || P[v * 3] > P[best * 3])) best = v; }
    return best < 0 ? -1 : src.indexOf(best);
  })();
  const pick = (list, q) => { if (list.length < 12) return null; list.sort((a, b) => a - b); return list[Math.floor(q * (list.length - 1))]; };
  window.__P = {
    set(params) { C.setProfileParams(params); C.root.updateMatrixWorld(true); },
    mesh() {
      const skin = posed('h_skin'), body = posed('body'), eyes = C.eyes.map(e => { e.updateMatrixWorld(true); return new THREE.Vector3(0, 0, C.man.eyes.r).applyMatrix4(e.matrixWorld).toArray(); });
      return { skin: Array.from(skin.p), tri: Array.from(skin.i), rest: Array.from(C.parts.h_skin.geometry.attributes.rest.array), body: Array.from(body.p), bodyTri: Array.from(body.i), eyes, target: TARGET.toArray(), dist: DIST };
    },
    outline({ cam, rows, cols, neck }) {
      const skin = posed('h_skin'), head = [{ s: project(skin.p, cam), i: skin.i }], out = { rows: extreme(head, rows, 1), cols: extreme(head, cols, 0) };
      const at = corner * 3;
      out.corner = corner < 0 ? null : Array.from(project(skin.p.slice(at, at + 3), cam).slice(0, 2));
      if (neck) { const body = posed('body'); out.neck = extreme([...head, { s: project(body.p, cam), i: body.i }], neck, 1); }
      return out;
    },
    hair({ cam, cols, rows, step }) {
      const rest = C.hairBuffer.array, K = C.man.hair.k, info = C.arr('hair.a'), n = rest.length / 4, w = new Float32Array(n * 3), v = new THREE.Vector3(), m = C.bone.head.matrixWorld;
      for (let i = 0; i < n; i++) { v.set(rest[i * 4], rest[i * 4 + 1], rest[i * 4 + 2]).applyMatrix4(m); w.set([v.x, v.y, v.z], i * 3); }
      const s = project(w, cam), top = cols.map(() => []), hem = cols.map(() => []), fringe = cols.map(() => []), edge = rows.map(() => []);
      for (let i = 0; i < n; i++) {
        const x = s[i * 3], y = s[i * 3 + 1], c = Math.round((x - cols[0]) / step), bang = info[Math.floor(i / K) * 4 + 3] > 127, near = w[i * 3] > .01;
        if (cols[c] !== undefined) { top[c].push(y); if (near && i % K === K - 1) (bang ? fringe : hem)[c].push(y); }
        const r = Math.round((y - rows[0]) / step); if (near && !bang && rows[r] !== undefined) edge[r].push(x);
      }
      return { top: top.map(l => pick(l, .02)), hem: hem.map(l => pick(l, .6)), fringe: fringe.map(l => pick(l, .6)), edge: edge.map(l => pick(l, .02)) };
    },
    async render(c) {
      const q = spin(c), inv = q.clone().invert(), w = tileW * zoom, h = tileH * zoom, f = c.scale * DIST * zoom;
      camera.up.set(0, 1, 0); camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / f));
      camera.quaternion.copy(inv); camera.position.set(0, 0, DIST).applyQuaternion(inv).add(TARGET);
      const real = camera.updateProjectionMatrix;
      const set = () => camera.setViewOffset(w, h, w / 2 - (c.x + .5) * zoom, h / 2 - (c.y + .5) * zoom, w, h);
      controls.target.copy(TARGET); set(); real.call(camera); window.aim(); C.uPixel.value = 2 * Math.tan(rad(camera.fov / 2)) / h;
      const { shot } = await import('./shot.js');
      camera.updateMatrixWorld();
      return shot(THREE, window.renderer, () => window.renderer.render(window.scene, camera), w, h, .95);
    },
    settle(s) { window.run(s); },
  };
}, { tileW, tileH, zoom });

const say = o => process.stdout.write(JSON.stringify(o) + '\n');
say({ ready: true, errors, defaults: await page.evaluate(() => window.C.profileParams ?? null) });
for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  try {
    const { cmd, ...req } = JSON.parse(line);
    if (cmd === 'quit') break;
    if (cmd === 'render') {
      const url = await page.evaluate(c => window.__P.render(c), req.cam);
      fs.mkdirSync(path.dirname(path.resolve(req.out)), { recursive: true }); fs.writeFileSync(req.out, Buffer.from(url.split(',')[1], 'base64')); say({ ok: true, out: req.out });
    } else say({ ok: true, value: await page.evaluate(({ cmd, req }) => window.__P[cmd](cmd === 'set' ? req.params : cmd === 'settle' ? req.seconds : req), { cmd, req }) ?? null });
  } catch (e) { say({ ok: false, error: e.message }); }
}
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
