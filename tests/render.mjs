// Draws her from the reference photo's camera, with the photo face as the live viewer shows her by default.
// --plain draws the older face without it (?photoFace=0); the photo overlay is rebuilt from a --plain baseline.
// Usage: node tests/render.mjs [out.jpg] [--plain] [--photo-face] [--face-projection=file.json]   (--photo-face is kept for old commands; it is the default now)
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const out = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'render.jpg';
const server = await serve(), home = `http://localhost:${server.address().port}`, soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } }), outside = [], errors = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
const plain = process.argv.includes('--plain');   // --photo-face is accepted and does nothing: the photo face is the default
const projection = process.argv.find(a => a.startsWith('--face-projection='))?.slice('--face-projection='.length);
await page.goto(`${home}/index.html?test=1.8${plain ? '&photoFace=0' : ''}`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
await page.evaluate("SHOT().then(()=>{compare(true);run(.6)})");
const picture = await page.evaluate(() => window.SHOT());
fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true }); fs.writeFileSync(out, Buffer.from(picture.split(',')[1], 'base64'));
if (projection) {
  const face = await page.evaluate(() => {
    const { C, THREE, camera, stage } = window;
    const mesh = C.parts.h_skin;
    const { position, uv } = mesh.geometry.attributes;
    const modelView = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld);
    const point = new THREE.Vector3(), clip = new THREE.Vector4(), points = [];
    for (let i = 0; i < position.count; i++) {
      mesh.getVertexPosition(i, point).applyMatrix4(modelView);
      clip.set(point.x, point.y, point.z, 1).applyMatrix4(camera.projectionMatrix);
      points.push([(clip.x / clip.w + 1) * stage.clientWidth / 2 - .5,
        (1 - clip.y / clip.w) * stage.clientHeight / 2 - .5, clip.w]);
    }
    return { points, uv: Array.from(uv.array), indices: Array.from(mesh.geometry.index.array) };
  });
  fs.writeFileSync(projection, JSON.stringify(face));
}
console.log(JSON.stringify({ out, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
