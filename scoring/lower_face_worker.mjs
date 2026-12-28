// Persistent render worker for the lower face. Draws her from the reference photo's camera with a neutral,
// closed mouth. Newline-delimited JSON on stdin: {cmd:'shot', out, params, mood} or {cmd:'quit'}.
// A shot also returns the jaw outline: for each column, the lowest point of the front-facing chin and jaw.
import { chromium } from '../tests/node_modules/playwright-core/index.mjs';
import fs from 'node:fs'; import readline from 'node:readline';
import { serve } from '../serve.mjs';
const server = await serve(), home = `http://localhost:${server.address().port}`, errors = [], outside = [];
const soft = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu', ...soft] });
const page = await browser.newPage({ viewport: { width: 900, height: 1123 } });
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1${process.argv.includes('--plain') ? '&photoFace=0' : '&photoFace'}`);
await page.waitForFunction('window.READY', null, { timeout: 120000 });
await page.evaluate("SHOT().then(()=>{compare(true);run(.6)})");
console.log(JSON.stringify({ ok: true }));
for await (const line of readline.createInterface({ input: process.stdin })) {
  const m = JSON.parse(line); if (m.cmd === 'quit') break;
  try {
    const { url, outline } = await page.evaluate(async ({ params, mood }) => {
      const { C, THREE, camera, stage } = window;
      if (params) C.setLowerFaceParams(params);
      C.mood = mood ?? {}; window.run(mood ? 1.5 : .1);
      const url = await window.SHOT(), mesh = C.parts.h_skin, g = mesh.geometry, rest = g.attributes.rest, index = g.index.array;
      const at = [], v = new THREE.Vector3(), w = 900 / stage.clientWidth;
      for (let i = 0; i < g.attributes.position.count; i++) {
        mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld).project(camera);
        at.push([(v.x + 1) * stage.clientWidth / 2 * w, (1 - v.y) * stage.clientHeight / 2 * w]);
      }
      const outline = {};
      for (let t = 0; t < index.length; t += 3) {
        const tri = [index[t], index[t + 1], index[t + 2]];
        if (!tri.every(i => rest.getY(i) > 1.541 && rest.getY(i) < 1.66 && rest.getZ(i) > (rest.getY(i) < 1.575 ? .066 : .02))) continue;
        const [a, b, c] = tri.map(i => at[i]);
        if ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) >= 0) continue;   // facing away
        for (const [p, q] of [[a, b], [b, c], [c, a]]) {
          const [l, r] = p[0] < q[0] ? [p, q] : [q, p];
          for (let x = Math.ceil(l[0]); x <= r[0]; x++) { const y = l[1] + (r[1] - l[1]) * (x - l[0]) / (r[0] - l[0] || 1); if (!(outline[x] >= y)) outline[x] = y; }
        }
      }
      return { url, outline: Object.entries(outline).map(([x, y]) => [+x, y]).sort((a, b) => a[0] - b[0]) };
    }, m);
    fs.writeFileSync(m.out, Buffer.from(url.split(',')[1], 'base64'));
    console.log(JSON.stringify({ ok: !errors.length && !outside.length, error: [...errors, ...outside].join('; '), outline }));
  } catch (e) { console.log(JSON.stringify({ ok: false, error: e.message })); }
}
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
