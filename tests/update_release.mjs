// Run with node tests/update_release.mjs. Two real releases behind one server, with a warm HTTP cache.
// Release 2 changes an asset (the Walk speed in motion.json). Update now must load the new asset, not the cached one.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from './node_modules/playwright-core/index.mjs';

const app = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'app');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.jpg': 'image/jpeg', '.png': 'image/png', '.bin': 'application/octet-stream' };
let release = '100', requests = [];

// Release 2 is the same build with one changed number in the motion file.
function body(name) {
  if (name === 'index.html') return fs.readFileSync(path.join(app, name), 'utf8').replaceAll('BUILD_VERSION', release);
  if (name === 'assets/motion.json' && release === '101') {
    const motion = JSON.parse(fs.readFileSync(path.join(app, name), 'utf8'));
    motion.clips.walk.speed = 1.25;
    return JSON.stringify(motion);
  }
  return fs.readFileSync(path.join(app, name));
}

const server = http.createServer((q, r) => {
  const url = new URL(q.url, 'http://x'), name = decodeURIComponent(url.pathname).slice(1) || 'index.html';
  requests.push(name + url.search);
  if (name === 'version.json') {
    r.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    return r.end(JSON.stringify({ version: release }));
  }
  const file = path.join(app, name);
  if (!file.startsWith(app + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { r.writeHead(404); return r.end(); }
  const type = TYPES[path.extname(file)] || 'application/octet-stream', data = body(name);
  // Pages serves assets for 10 minutes and the page itself is revalidated on every load.
  r.writeHead(200, {
    'content-type': type, 'content-length': Buffer.byteLength(data),
    'cache-control': name === 'index.html' ? 'no-cache' : 'max-age=600',
    'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp'
  });
  r.end(data);
});
await new Promise(done => server.listen(0, '127.0.0.1', done));
const base = 'http://127.0.0.1:' + server.address().port;

const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage();
  page.on('pageerror', e => console.error('pageerror', e.message));
  const ready = () => page.waitForFunction(() => window.READY);
  const walk = () => page.evaluate(() => C.mot.clips.walk.speed);

  await page.goto(base + '/index.html?webgl&test=1&ui');
  await ready();
  assert.equal(await walk(), 0.9221392737154573);
  const motionRequests = () => requests.filter(r => r.startsWith('assets/motion.json'));
  assert.deepEqual(motionRequests(), ['assets/motion.json?v=100']);

  // Release 2 goes live. The open tab finds it on the next visible check and shows the notice.
  release = '101';
  const check = page.waitForRequest(r => r.url().includes('version.json'));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await check;
  await page.locator('#update').waitFor();

  // The warm cache holds release 1's motion.json under its own URL. Update now must ask for the new one.
  await Promise.all([page.waitForEvent('domcontentloaded'), page.locator('#update button').click()]);
  await ready();
  assert.equal(await walk(), 1.25, 'Update now loaded the old motion file from the cache');
  assert.deepEqual(motionRequests(), ['assets/motion.json?v=100', 'assets/motion.json?v=101']);
  for (const name of ['assets/skin.jpg?v=101', 'assets/skin2.jpg?v=101', 'assets/photo-face.png?v=101', 'assets/motion.data.json?v=101', 'assets/claudia.data.json?v=101']) {
    assert.ok(requests.includes(name), `release 2 did not request ${name}`);
  }
  console.log('Two-release update checks passed');
} finally {
  await browser.close();
  server.close();
}
