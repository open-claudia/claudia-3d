// Frame links, named poses, pause and scrubbing (issue #69), on the live page. Usage: node tests/frame.mjs [folder for the pictures]
import assert from 'node:assert/strict';
import fs from 'node:fs'; import path from 'node:path';
import { chromium } from './node_modules/playwright-core/index.mjs';
import { serve } from '../serve.mjs';

const folder = process.argv[2] ?? 'renders/frame'; fs.mkdirSync(folder, { recursive: true });
const server = await serve(), home = `http://localhost:${server.address().port}`;
// WebGL: it can be shown on screen without a graphics card. llvmpipe where there is one, else SwiftShader.
const gl = process.env.SOFTWARE_GPU ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : ['--use-angle=gl-egl'];
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: [...gl, '--ignore-gpu-blocklist'] });
const errors = [], outside = [];
try {
  const page = await browser.newPage({ viewport: { width: 900, height: 720 } });
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
  const open = async query => {
    page.setDefaultTimeout(180000);   // a software renderer draws a frame or less a second
    await page.goto(`${home}/index.html?webgl${query}`);
    await page.waitForSelector('#wait', { state: 'detached', timeout: 420000 });
    await page.waitForTimeout(1500);
  };
  const tools = body => page.evaluate(`import('./tools.js').then(async studio => { ${body} })`);
  const pose = () => tools("const { claudia: C } = await import('./studio.js'); return C.skeleton.bones.flatMap(b => b.quaternion.toArray().map(n => +n.toFixed(5)));");
  const picture = async name => {
    const style = await page.addStyleTag({ content: '#head,#view,#panel{visibility:hidden!important}' });
    const png = await page.screenshot({ path: path.join(folder, name + '.png'), clip: { x: 0, y: 0, width: 900 - 328, height: 720 } });
    await style.evaluate(e => e.remove()); return png;
  };

  // how many pixels of two screenshots differ. The software renderer now and then flips single pixels of the finest
  // hair strands from one run to the next, so a couple in a thousand may.
  const unlike = (a, b) => page.evaluate(async urls => {
    const [x, y] = await Promise.all(urls.map(async u => { const i = new Image(); i.src = u; await i.decode(); const c = new OffscreenCanvas(i.width, i.height).getContext('2d'); c.drawImage(i, 0, 0); return c.getImageData(0, 0, i.width, i.height).data; }));
    let n = 0; for (let k = 0; k < x.length; k += 4) if (x[k] !== y[k] || x[k + 1] !== y[k + 1] || x[k + 2] !== y[k + 2]) n++;
    return n / (x.length / 4);
  }, [a, b].map(p => 'data:image/png;base64,' + p.toString('base64')));

  // one link, opened twice: the same pose, camera and picture
  for (const [name, query] of [['bow', '&move=bow&t=1.2&view=back'], ['bow-deepest', '&pose=bow.deepest&view=back'], ['turned', '&pose=turned&view=side']]) {
    const seen = [];
    for (const n of [1, 2]) {
      await open(query);
      seen.push({ state: await tools('return studio.state();'), pose: await pose(), png: await picture(`${name}-${n}`) });
    }
    assert.deepEqual(seen[1].state, seen[0].state, name + ': state');
    assert.deepEqual(seen[1].pose, seen[0].pose, name + ': pose');
    const differ = await unlike(seen[0].png, seen[1].png);
    assert.ok(differ < .002, `${name}: ${(differ * 100).toFixed(2)}% of pixels differ`);
    assert.ok(seen[0].state.paused);
    console.log(`same after reload: ${query} (${(differ * 100).toFixed(3)}% of pixels differ)`);
  }

  // every move pauses, holds, scrubs to both ends and plays on
  await open('');
  const moves = await tools('return Object.keys(studio.listPoses().moves);');
  for (const move of moves) {
    await page.locator('#move-' + move).click();
    await page.waitForTimeout(700);
    await page.locator('#playPause').click();
    const held = await pose(), at = await tools('return studio.state().t;');
    await page.waitForTimeout(600);
    assert.deepEqual(await pose(), held, move + ': moved while paused');
    assert.equal(await tools('return studio.state().t;'), at);
    const length = +await page.locator('#scrub').getAttribute('max');
    for (const t of [0, length / 2, length]) {
      await page.locator('#scrub').fill(t.toFixed(2));
      const s = await tools('return studio.state();');
      assert.equal(s.move, move); assert.ok(Math.abs(s.t - t) < .02, `${move}: asked for ${t}, got ${s.t}`);
    }
    await page.locator('#scrub').fill((length / 3).toFixed(2));
    const from = +await page.locator('#scrub').inputValue();
    await page.locator('#playPause').click();
    await page.waitForFunction(t => !window.never && +document.getElementById('scrub').value !== t, from);
    console.log(`pause, scrub, play: ${move}`);
  }

  // idle keeps breathing and speech still moves her mouth, after all that
  await page.locator('#move-idle').click();
  const before = await pose(); await page.waitForTimeout(1000); assert.notDeepEqual(await pose(), before, 'idle stopped');
  const jaw = () => tools("const { claudia: C } = await import('./studio.js'); return { speech: !!C.speech, clip: C.clip };");
  await page.locator('#voice').evaluate(e => { e.closest('section').scrollIntoView(); e.checked = false; });
  await page.locator('#tab-card-say').evaluate(e => e.click());
  await page.locator('#playPause').click();   // saying something while paused plays on
  await page.locator('#speak').click();
  assert.deepEqual(await jaw(), { speech: true, clip: 'talk' });
  await page.locator('#playPause').click(); await page.waitForTimeout(3000); assert.ok((await jaw()).speech, 'speech ran on while paused');
  await page.locator('#playPause').click();
  await page.waitForFunction(() => document.getElementById('speak').textContent === 'Say it', null, { timeout: 420000 });
  assert.equal((await jaw()).clip, 'idle');
  console.log('idle and speech still work');

  // markers are ticks to click, and the copied link reopens what is on screen
  await page.locator('#move-bow').click(); await page.locator('#mark-deepest').click();
  assert.equal(await tools('return studio.state().pose;'), 'bow.deepest');
  await page.mouse.move(200, 350); await page.mouse.down(); await page.mouse.move(340, 330, { steps: 5 }); await page.mouse.up();
  await page.waitForTimeout(1500);
  await picture('panel-before');
  const link = await tools('return studio.frameLink();');
  assert.match(link, /pose=bow\.deepest&cam=/); assert.doesNotMatch(link, /password|room/);
  const was = await tools('return studio.state();'), there = await pose();
  await page.screenshot({ path: path.join(folder, 'controls.png') });
  await open('&' + new URL(link).searchParams.toString().replace('webgl=&', ''));
  const now = await tools('return studio.state();');
  assert.equal(now.pose, was.pose); assert.deepEqual(await pose(), there);
  now.camera.position.forEach((n, i) => assert.ok(Math.abs(n - was.camera.position[i]) < .001, 'camera'));
  console.log('copied link reopens the frame: ' + link.replace(home, ''));

  assert.deepEqual(errors, []); assert.deepEqual(outside, []);
  console.log('Frame link checks passed');
} finally {
  await browser.close(); server.close();
}
