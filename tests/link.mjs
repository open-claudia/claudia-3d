// The P2P link (issue #69), end to end through public Nostr relays, so it needs the internet:
// the studio with ?link=1, and the stdio bridge in mcp/claudia-3d-mcp (npm install there first).
// Usage: node tests/link.mjs [folder]                  both ends on this machine
//        node tests/link.mjs [folder] --host-only=60   only the studio, for that many minutes: prints the pairing for a bridge elsewhere
import assert from 'node:assert/strict';
import fs from 'node:fs'; import path from 'node:path';
import { spawn } from 'node:child_process';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { chromium } from './node_modules/playwright-core/index.mjs';
import { serve } from '../serve.mjs';

const folder = process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'renders/link'; fs.mkdirSync(folder, { recursive: true });
const minutes = +(process.argv.find(a => a.startsWith('--host-only='))?.split('=')[1] ?? 0);
const bridge = fileURLToPath(new URL('../mcp/claudia-3d-mcp/bin.js', import.meta.url));
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--enable-unsafe-webgpu', ...(process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [])] });
let child;
try {
  const page = await browser.newPage({ viewport: { width: 800, height: 900 } }), errors = [], sockets = [];
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
  page.on('pageerror', e => errors.push(e.message)); page.on('websocket', s => sockets.push(s.url()));
  const ready = () => page.waitForFunction('window.READY', null, { timeout: 420000 });

  // without ?link=1 the page talks to nobody
  await page.goto(`${home}/index.html?test=1&ui`); await ready(); await page.waitForTimeout(2000);
  assert.deepEqual(sockets, [], 'joined a room without being asked');

  await page.goto(`${home}/index.html?test=1&ui&link=1`); await ready();
  await page.waitForFunction(() => document.getElementById('linkStatus').textContent.startsWith('On.'), null, { timeout: 60000 });
  await page.locator('#linkCopy').click();
  await page.waitForFunction(() => /--host \w/.test(document.getElementById('linkStatus').textContent) || document.getElementById('linkStatus').textContent === 'Copied.');
  const pairing = await page.evaluate(async () => { const t = document.getElementById('linkStatus').textContent; return (t === 'Copied.' ? await navigator.clipboard.readText() : t).match(/--room .*$/)[0].split(' '); });
  assert.ok(!page.url().includes(pairing[3]), 'the password is in the address');

  if (minutes) {
    await page.locator('#linkWrites').evaluate(e => e.click());
    console.log('PAIRING ' + pairing.join(' '));
    await page.waitForTimeout(minutes * 60000);
  } else {
    child = spawn(process.execPath, [bridge, ...pairing], { stdio: ['pipe', 'pipe', 'inherit'] });
    const waiting = new Map(); let n = 0;
    readline.createInterface({ input: child.stdout }).on('line', l => { const m = JSON.parse(l); waiting.get(m.id)?.(m); });
    const ask = (method, params) => new Promise((done, fail) => {
      const id = ++n, timer = setTimeout(() => fail(new Error(method + ' was not answered')), 120000);
      waiting.set(id, m => { clearTimeout(timer); m.error ? fail(new Error(m.error.message)) : done(m.result); });
      child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
    });
    const call = (name, args = {}) => ask('tools/call', { name, arguments: args });
    await ask('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test', version: '1' } });

    const names = async () => (await ask('tools/list', {})).tools.map(t => t.name).sort();
    assert.deepEqual(await names(), ['capture_screenshot', 'list_poses'], 'read-only by default');
    assert.ok((await call('set_pose', { pose: 'turned' })).isError);
    console.log('connected, read-only');
    await page.locator('#linkWrites').evaluate(e => e.click());
    assert.equal((await names()).length, 8);
    assert.equal((await call('set_pose', { pose: 'bow.deepest' })).structuredContent.pose, 'bow.deepest');
    assert.equal((await call('set_view', { view: 'back' })).structuredContent.pose, 'bow.deepest');
    const picture = (await call('capture_screenshot')).content.find(c => c.type === 'image');
    const bytes = Buffer.from(picture.data, 'base64'); assert.equal(picture.mimeType, 'image/jpeg'); assert.equal(bytes.readUInt16BE(0), 0xffd8); assert.ok(bytes.length > 10000);
    fs.writeFileSync(path.join(folder, 'bow-deepest-back.jpg'), bytes);
    assert.equal(await page.evaluate(async () => (await import('./tools.js')).state().pose), 'bow.deepest');
    console.log(`set bow.deepest from the back, received ${bytes.length} bytes of picture`);
    // a new secret shuts the old bridge out
    await page.locator('#linkRotate').evaluate(e => e.click());
    await assert.rejects(call('list_poses'));
    console.log('after "New secret" the old pairing no longer works');
  }
  assert.deepEqual(errors, []);
  console.log('P2P link checks passed');
} finally {
  child?.kill(); await browser.close(); server.close();
}
