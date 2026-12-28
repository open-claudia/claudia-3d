// Draws her from the reference camera with a trial face fit, for tune_face.py.
// Reads JSON lines {fit, out}; writes the picture and, for every head vertex, where it lands on screen.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import readline from 'node:readline'; import { serve } from '../serve.mjs';
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } }), errors = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); return u.startsWith(home) || /^(data|blob):/.test(u) ? r.continue() : r.abort(); });
await page.goto(`${home}/index.html?test=1.8`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
await page.evaluate("SHOT().then(()=>{compare(true);run(.6)})");
console.log(JSON.stringify({ ready: true }));
for await (const line of readline.createInterface({ input: process.stdin })) {
  const { fit, out } = JSON.parse(line);
  if (fit) await page.evaluate(f => { window.C.setFaceFitParams(f); window.run(.1); }, fit);
  const picture = await page.evaluate(() => window.SHOT());
  fs.writeFileSync(out, Buffer.from(picture.split(',')[1], 'base64'));
  const mesh = await page.evaluate(() => {
    const { C, THREE, camera, stage } = window, m = C.parts.h_skin, g = m.geometry, src = C.faceMeshes.find(f => f.name === 'h_skin').src;
    const view = new THREE.Matrix4().multiplyMatrices(camera.matrixWorldInverse, m.matrixWorld), v = new THREE.Vector3(), c = new THREE.Vector4(), points = [], rest = [];
    for (let i = 0; i < g.attributes.position.count; i++) {
      m.getVertexPosition(i, v).applyMatrix4(view); c.set(v.x, v.y, v.z, 1).applyMatrix4(camera.projectionMatrix);
      points.push([(c.x / c.w + 1) * stage.clientWidth / 2, (1 - c.y / c.w) * stage.clientHeight / 2, c.w]);
      const s = src[i] * 3; rest.push([C.base[s], C.base[s + 1], C.base[s + 2]]);
    }
    return { points, rest, indices: Array.from(g.index.array), focal: camera.projectionMatrix.elements[5] * stage.clientHeight / 2 };
  });
  console.log(JSON.stringify({ mesh, errors }));
}
await browser.close(); server.close(); process.exit(errors.length ? 1 : 0);
