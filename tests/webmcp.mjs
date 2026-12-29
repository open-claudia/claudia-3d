// WebMCP (issue #69): lists the studio's tools, holds a pose by label and takes its picture, through Chrome's own testing
// surface (document.modelContext under --enable-features=WebMCPTesting). Without it, the adapter is called directly.
// Usage: node tests/webmcp.mjs [folder for the pictures]
import assert from 'node:assert/strict';
import fs from 'node:fs'; import path from 'node:path';
import { chromium } from './node_modules/playwright-core/index.mjs';
import { serve } from '../serve.mjs';

const folder = process.argv[2] ?? 'renders/webmcp'; fs.mkdirSync(folder, { recursive: true });
const server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--enable-unsafe-webgpu', '--enable-features=WebMCPTesting,WebMCP', ...(process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] : [])] });
try {
  const page = await browser.newPage({ viewport: { width: 800, height: 900 } }), errors = [], outside = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
  await page.goto(`${home}/index.html?test=1&ui`);
  await page.waitForFunction('window.READY', null, { timeout: 420000 });
  const { surface, names, call } = await page.evaluate(async () => {
    const studio = await import('./tools.js'), { offerTools } = await import('./webmcp.js');
    let host = document.modelContext, surface = 'document.modelContext';
    if (!host?.executeTool) {   // no testing surface in this Chrome: stand in for the host
      surface = 'the adapter';
      const list = []; host = { registerTool: t => list.push(t), getTools: () => list, executeTool: (t, args) => t.execute(args) };
      Object.defineProperty(window, 'toolManager', { value: host });
      offerTools(studio.TOOLS, studio.callTool);
    }
    const tools = await host.getTools();
    window.call = async (name, args = {}) => { const r = await host.executeTool(tools.find(t => t.name === name), args); return typeof r === 'string' ? JSON.parse(r) : r; };
    return { surface, names: tools.map(t => t.name) };
  });
  console.log(`tools through ${surface}: ${names.join(', ')}`);
  assert.deepEqual(names.sort(), ['capture_screenshot', 'list_poses', 'pause', 'play', 'set_mood', 'set_outfit', 'set_pose', 'set_view']);
  const run = (name, args) => page.evaluate(([n, a]) => window.call(n, a), [name, args]);

  const listed = await run('list_poses');
  assert.ok(listed.poses.includes('turned')); assert.ok('bow.deepest' in listed.moves.bow.markers);
  const state = await run('set_pose', { pose: 'bow.deepest' });
  assert.equal(state.pose, 'bow.deepest'); assert.equal(state.paused, true);
  await run('set_view', { view: 'back' });
  const shot = await run('capture_screenshot');
  assert.match(shot.dataUrl, /^data:image\/jpeg;base64,/); assert.ok(shot.dataUrl.length > 20000);
  fs.writeFileSync(path.join(folder, 'bow-deepest-back.jpg'), Buffer.from(shot.dataUrl.split(',')[1], 'base64'));
  await run('set_outfit', { outer: null }); await run('set_mood', { mood: 'Warm' });
  for (const [pose, view] of [['turned', 'front'], ['turned', 'over-left-shoulder'], ['shrug', 'back'], ['arms-up', 'front']]) {
    await run('set_pose', { pose }); await run('set_view', { view });
    fs.writeFileSync(path.join(folder, `${pose}-${view}.jpg`), Buffer.from((await run('capture_screenshot')).dataUrl.split(',')[1], 'base64'));
  }
  await assert.rejects(run('set_pose', { pose: 'bow.nowhere' }));
  await assert.rejects(run('set_pose', { move: 'bow', t: 'late' }));
  assert.equal((await run('play', { move: 'wave' })).paused, false);
  assert.equal((await run('pause')).paused, true);
  assert.deepEqual(errors, []); assert.deepEqual(outside, []);
  console.log('WebMCP checks passed');
} finally {
  await browser.close(); server.close();
}
