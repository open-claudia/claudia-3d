// Run with node tests/updates.mjs. Use the studio's manual clock without drawing frames.
import assert from 'node:assert/strict';
import { chromium } from './node_modules/playwright-core/index.mjs';
import { serve } from '../serve.mjs';

const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }),
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const server = await serve();
try {
  const page = await browser.newPage();
  page.on('pageerror', console.error);
  let stamp = 'BUILD_VERSION', version = '99', checks = 0;
  await page.route('**/index.html?*', async route => {
    const response = await route.fetch();
    await route.fulfill({ response, body: (await response.text()).replaceAll('BUILD_VERSION', stamp) });
  });
  await page.route('**/version.json?*', route => {
    checks++;
    assert.match(route.request().url(), /version.json\?t=\d+$/);
    return version ? route.fulfill({ json: { version } }) : route.abort();
  });
  const ready = () => page.waitForFunction(() => window.READY);
  await page.goto('http://127.0.0.1:' + server.address().port + '/index.html?webgl&test=1&ui');
  await ready();
  assert.equal(checks, 0);
  stamp = '100';
  await page.reload();
  await ready();
  const notice = page.locator('#update');
  const check = async next => {
    version = next;
    const request = page.waitForRequest('**/version.json?*');
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await request;
  };
  await page.waitForTimeout(100);
  assert.equal(checks, 1);
  for (const next of [null, '100', 'invalid', '101']) {
    assert.ok(await notice.isHidden());
    await check(next);
    await page.waitForTimeout(100);
  }
  await notice.waitFor();
  await page.evaluate(() => {
    for (const id of ['move-dance', 'mood-amused', 'layer-hair', 'coat-black', 'eyes', 'shot-full']) document.getElementById(id).click();
    for (const id of ['muscle-jaw', 'wind']) {
      const i = document.getElementById(id); i.value = 42; i.dispatchEvent(new Event('input'));
    }
    run(1);
  });
  const state = () => page.evaluate(() => ({
    position: camera.position.toArray().map(n => n.toFixed(6)), target: controls.target.toArray(),
    mood: C.mood, clip: C.clip, time: C.time, visible: C.parts.hair.visible, eyes: C.lookAmount,
    colour: C.tint.coat.value.getHex(), wind: C.uWind.value.toArray(), jaw: document.getElementById('muscle-jaw').value
  }));
  const before = await state();
  async function update() {
    stamp = version;
    await Promise.all([page.waitForEvent('domcontentloaded'), notice.locator('button').click()]);
    await ready();
    assert.ok(await notice.isHidden());
    assert.equal(await page.evaluate(() => sessionStorage.length), 0);
  }
  await update();
  assert.deepEqual(await state(), before);
  await page.locator('#compare').click();
  await page.locator('#wipeAt').fill('72');
  await check('102');
  await update();
  assert.ok(await page.locator('#sheet').isVisible());
  assert.equal(await page.locator('#wipeAt').inputValue(), '72');
  console.log('Viewer update checks passed');
} finally {
  await browser.close();
  server.close();
}
