// Plays every move frame by frame and fails if a foot goes through the floor, with sneakers, socks and barefoot.
// Usage: node tests/ground.mjs
import { chromium } from './node_modules/playwright-core/index.mjs'; import { serve } from '../serve.mjs';
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage(), errors = [], outside = [];
page.on('pageerror', e => errors.push(e.message));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1&photoFace=0`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
const rows = await page.evaluate(() => {
  const { C, THREE } = window, p = new THREE.Vector3(), rows = [];
  for (const [feet, mesh, wear] of [['sneakers', 'shoes', { shoes: true, socks: true }], ['socks', 'footsocks', { shoes: false, socks: true }], ['barefoot', 'body', { shoes: false, socks: false }]]) {
    C.dress(wear);
    const m = C.parts[mesh], a = m.geometry.attributes.position, ids = [[], []];
    for (let i = 0; i < a.count; i++) if (a.getY(i) < .12) ids[+(a.getX(i) < 0)].push(i);
    for (const clip of Object.keys(C.mot.clips)) {
      C.clip = 'idle'; C.prev = null; C.play(clip, .01); C.fade = 1;
      const n = C.mot.clips[clip].n, row = { feet, clip, left: Infinity, right: Infinity, stanceHigh: -Infinity };
      for (let f = 0; f < n - 17; f++) {   // the last half second of a one-off move fades back to standing
        C.time = f / 30; C.pose(0); C.root.updateMatrixWorld(true);
        const low = ids.map(list => list.reduce((min, i) => Math.min(min, m.getVertexPosition(i, p).applyMatrix4(m.matrixWorld).y), Infinity));
        row.left = Math.min(row.left, low[0] * 1000); row.right = Math.min(row.right, low[1] * 1000); row.stanceHigh = Math.max(row.stanceHigh, Math.min(...low) * 1000);
      }
      for (const k of ['left', 'right', 'stanceHigh']) row[k] = +row[k].toFixed(1);
      rows.push(row);
    }
  }
  return rows;
});
console.table(rows);
const sunk = rows.filter(r => Math.min(r.left, r.right) < -1);
console.log(JSON.stringify({ sunk: sunk.length, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(sunk.length || errors.length || outside.length ? 1 : 0);
