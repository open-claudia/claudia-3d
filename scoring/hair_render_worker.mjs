// Persistent headless WebGPU render worker for hair tuning.
// Reads newline-delimited JSON commands on stdin and replies with JSON on stdout.
//   set    {params}                 apply hair weights
//   settle {seconds}                let the simulated strands come to rest
//   eyes   {view}                   centres of her irises in picture pixels, her left first
//   clip   {views}                  where the star clip sits in each view, in picture pixels
//   shot   {view, zoom, mask, out}  picture, or flat mask (green hair, blue streak, red clip, black elsewhere)
// view = "front" (the portrait's own camera, 900 x 1123) or
//        {w, h, cam: {yaw, pitch, roll, scale, x, y, dist}}, the camera of scoring/profile_render_worker.mjs
//        with the distance to her head in metres (2 if left out).
import { chromium } from '../tests/node_modules/playwright-core/index.mjs';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { serve } from '../serve.mjs';

const server = await serve(), home = `http://localhost:${server.address().port}`;
const soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } }), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1&photoFace`);
await page.waitForFunction('window.READY', null, { timeout: 90000 });
await page.evaluate(async () => {
  const { C, THREE, camera, scene, renderer, stage } = window, DIST = 2, TARGET = new THREE.Vector3(0, 1.6, .03), rad = THREE.MathUtils.degToRad;
  const { mix, vec3 } = await import('three/tsl');
  const strand = C.mat.hair, flat = (r, g, b) => new THREE.MeshBasicNodeMaterial({ color: new THREE.Color(r, g, b), side: THREE.DoubleSide, toneMapped: false });
  const hairMask = flat(1, 1, 1); hairMask.positionNode = strand.positionNode; hairMask.colorNode = mix(vec3(0, 1, 0), vec3(0, 0, 1), strand.userData.streak);
  const clipMask = flat(1, 0, 0), dark = flat(0, 0, 0);
  // point the camera, and return the picture size
  const aimAt = (view, zoom) => {
    if (view === 'front') { window.size(); const h = stage.clientHeight; C.uPixel.value = 2 * Math.tan(rad(camera.fov / 2)) / h; camera.updateMatrixWorld(); return [stage.clientWidth, h]; }
    const c = view.cam, far = c.dist ?? DIST, q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rad(c.pitch), rad(c.yaw), rad(c.roll), 'ZXY')).invert(), w = view.w * zoom, h = view.h * zoom;
    renderer.setSize(w, h, false); camera.up.set(0, 1, 0); camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / (c.scale * far * zoom)));
    camera.quaternion.copy(q); camera.position.set(0, 0, far).applyQuaternion(q).add(TARGET); camera.aspect = w / h;
    camera.setViewOffset(w, h, w / 2 - (c.x + .5) * zoom, h / 2 - (c.y + .5) * zoom, w, h); camera.updateProjectionMatrix();
    C.uPixel.value = 2 * Math.tan(rad(camera.fov / 2)) / h; camera.updateMatrixWorld(); return [w, h];
  };
  // one render target for every size: three.js 0.180 only draws to the first output target it is given
  let target = null;
  const picture = async (w, h) => {
    if (!target) target = new THREE.RenderTarget(w, h, { samples: 4 }); else if (target.width !== w || target.height !== h) target.setSize(w, h);
    renderer.setOutputRenderTarget(target); renderer.render(scene, camera); renderer.setOutputRenderTarget(null);
    const data = await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h), row = Math.ceil(w * 4 / 256) * 256, canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d'), image = ctx.createImageData(w, h), tight = data.length === w * h * 4;
    for (let y = 0; y < h; y++) { const s = y * (tight ? w * 4 : row); image.data.set(data.subarray(s, s + w * 4), y * w * 4); }
    for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255;
    ctx.putImageData(image, 0, 0); return canvas.toDataURL('image/jpeg', .95);
  };
  const toPixels = (v, w, h) => { v.project(camera); return [(v.x + 1) * w / 2 - .5, (1 - v.y) * h / 2 - .5]; };
  window.size(); await picture(stage.clientWidth, stage.clientHeight); window.compare(true); window.run(.6);
  window.__H = {
    set({ params }) { C.setHairParams(params); C.root.updateMatrixWorld(true); },
    settle({ seconds }) { window.run(seconds); },
    eyes({ view }) { const [w, h] = aimAt(view, 1); C.root.updateMatrixWorld(true); return C.eyes.map(e => { e.updateMatrixWorld(true); return new THREE.Vector3(0, 0, C.man.eyes.r).applyMatrix4(e.matrixWorld); }).sort((a, b) => b.x - a.x).map(p => toPixels(p, w, h)); },
    clip({ views }) { return views.map(view => { const [w, h] = aimAt(view, 1); C.root.updateMatrixWorld(true); return toPixels(new THREE.Vector3().setFromMatrixPosition(C.parts.clip.matrixWorld), w, h); }); },
    async shot({ view, zoom = 1, mask }) {
      const [w, h] = aimAt(view, zoom), swapped = [], bg = scene.background;
      if (view !== 'front') window.controls.target.copy(TARGET); window.aim();
      if (mask) {
        scene.background = new THREE.Color(0, 0, 0);
        scene.traverse(o => { if (!o.isMesh || (o.parent === C.hair)) return; swapped.push([o, o.material]); o.material = o === C.hair ? hairMask : o === C.parts.clip ? clipMask : Array.isArray(o.material) ? o.material.map(() => dark) : dark; });
      }

      const url = await picture(w, h);
      scene.background = bg; for (const [o, m] of swapped) o.material = m;
      return url;
    },
  };
});

const say = o => process.stdout.write(JSON.stringify(o) + '\n');
say({ ready: true, errors, defaults: await page.evaluate(() => window.C.hairParams) });
for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  try {
    const { cmd, ...req } = JSON.parse(line);
    if (cmd === 'quit') break;
    const value = await page.evaluate(({ cmd, req }) => window.__H[cmd](req), { cmd, req }) ?? null;
    if (cmd !== 'shot') { say({ ok: true, value }); continue; }
    fs.mkdirSync(path.dirname(path.resolve(req.out)), { recursive: true }); fs.writeFileSync(req.out, Buffer.from(value.split(',')[1], 'base64')); say({ ok: true, value: req.out });
  } catch (e) { say({ ok: false, error: e.message }); }
}
say({ errors, outside });
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
