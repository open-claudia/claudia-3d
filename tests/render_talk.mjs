// Plays an audio-driven face track on her and draws every frame in one WebGPU session.
// Usage: node tests/render_talk.mjs [track.json] [--frames=dir] [--size=1024] [--stage=stage.json] [--plate=image] [--only=0,12,40]
// Nothing in app/ is changed: the pose is laid over her from here, once per frame.
import { chromium } from './node_modules/playwright-core/index.mjs'; import fs from 'node:fs'; import path from 'node:path'; import { serve } from '../serve.mjs';
const flag = (n, d) => process.argv.find(a => a.startsWith(`--${n}=`))?.slice(n.length + 3) ?? d;
const track = JSON.parse(fs.readFileSync(process.argv.slice(2).find(a => !a.startsWith('--')) ?? 'pipeline/t/talk/track.json'));
const dir = flag('frames', 'pipeline/t/talk/frames'), size = +flag('size', 1024), only = flag('only')?.split(',').map(Number);
const stageFile = flag('stage', 'pipeline/t/talk/stage.json'), look = fs.existsSync(stageFile) ? JSON.parse(fs.readFileSync(stageFile)) : {};
const plateFile = flag('plate', 'pipeline/t/talk/plate.png'), plate = fs.existsSync(plateFile) ? 'data:image/png;base64,' + fs.readFileSync(plateFile).toString('base64') : null;
fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
const began = Date.now(), server = await serve(), home = `http://localhost:${server.address().port}`;
const browser = await chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' }), args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: size, height: size } }), outside = [], errors = [];
page.on('pageerror', e => errors.push(e.message)); page.on('console', m => m.type() === 'error' && errors.push(m.text()));
await page.route('**/*', r => { const u = r.request().url(); if (u.startsWith(home) || /^(data|blob):/.test(u)) return r.continue(); outside.push(u); return r.abort(); });
await page.goto(`${home}/index.html?test=1&photoFace`);
await page.waitForFunction('window.READY', null, { timeout: 60000 });
const info = await page.evaluate(async ({ look, plate, size }) => {
  await SHOT();
  const L = { midX: .5, midY: .372, eye: .172, distance: 1.5, height: 0, coat: true, headPitch: 0,
    // soft key from the lens, cool cabin light behind: colour, strength, direction
    ...(plate ? { key: [0xf6f4f6, 2.05, -.25, .75, 2], fill: [0xc9d8ea, .55, 1.4, .1, 1.7], rim: [0xa9cdf2, 1.2, .9, 1.1, -2.4], env: .34, amb: .32 } : {}), ...look };
  setLight(L.preset ?? 'flash');
  const lights = scene.children.filter(o => o.isDirectionalLight);
  for (const [i, k] of ['key', 'fill', 'rim'].entries()) if (L[k]) { const [c, n, x, y, z] = L[k]; lights[i].color.set(c); lights[i].intensity = n; lights[i].dirv = new THREE.Vector3(x, y, z).normalize(); }
  if (L.env != null) scene.environmentIntensity = L.env; if (L.amb != null) C.uLight.amb.value.setScalar(L.amb); if (L.exposure) renderer.toneMappingExposure = L.exposure;
  if (plate) {   // stand her in front of the plate instead of the paper
    scene.children.filter(o => o.isMesh && o.geometry.type === 'LatheGeometry').forEach(o => { o.visible = false; });
    const t = await new THREE.TextureLoader().loadAsync(plate); t.colorSpace = THREE.SRGBColorSpace; scene.background = t; scene.backgroundIntensity = L.plateGain ?? 1;
  }
  // A wide-open mouth has no light of its own: without this the rim light glints on the inner cheeks.
  for (const k of ['h_mouth', 'h_sock']) { const m = C.parts[k].material; m.roughness = 1; m.specularIntensity = 0; m.envMapIntensity = 0; }
  for (const k of ['h_teeth', 'h_gums']) { const m = C.parts[k].material; m.clearcoat = 0; m.roughness = .7; m.specularIntensity = .15; m.envMapIntensity = .2; m.needsUpdate = true; }
  // The clock stays ours: no idle clip, no random blinks or glances, only the track.
  C.frozen = true; C.wear(L.coat); controls.enabled = false; C.mood = {}; C.weights = {};
  const q = new THREE.Quaternion(), e = new THREE.Euler(), turn = (b, p, y, r) => b.quaternion.multiply(q.setFromEuler(e.set(p, y, r, 'YXZ')));
  let now = { w: {}, head: [0, 0, 0], eye: [0, 0], chest: 0 };
  const gaze = C.gaze.bind(C);
  C.gaze = dt => {
    gaze(dt); const [p, y, r] = now.head, pitch = p + L.headPitch;
    turn(C.bone.chest, -now.chest, 0, 0); turn(C.bone.neck, pitch * .4 + now.chest, y * .4, r * .35); turn(C.bone.head, pitch * .6, y * .6, r * .65); C.root.updateMatrixWorld(true);
    // eyes stay on the lens while the head moves, plus the track's own glances
    const E = C.eye, P = C.eyeParams; E.yaw = -y + now.eye[0]; E.pitch = pitch + now.eye[1];
    C.eyes[0].rotation.set(-E.pitch - P.gazePitchL, E.yaw + P.gazeYawL, 0, 'YXZ'); C.eyes[1].rotation.set(-E.pitch - P.gazePitchR, E.yaw + P.gazeYawR, 0, 'YXZ');
  };
  const step = dt => { C.mood = { ...now.w }; C.weights = { ...now.w }; aim(); C.uPixel.value = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / size; C.look.copy(camera.position); C.update(dt); };
  step(0);
  // camera: level, in front of her, zoomed and shifted until her eyes sit where they sit in the reference
  const a = new THREE.Vector3().setFromMatrixPosition(C.eyes[0].matrixWorld), b = new THREE.Vector3().setFromMatrixPosition(C.eyes[1].matrixWorld), mid = a.clone().add(b).multiplyScalar(.5);
  const front = L.distance, f = L.eye * front / Math.abs(a.x - b.x);   // focal length in frame widths
  camera.up.set(0, 1, 0); camera.position.set(mid.x, mid.y + L.height, mid.z + front); controls.target.copy(mid).add(new THREE.Vector3(0, -.06, -.03)); camera.lookAt(mid); camera.near = .2;
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(.5 / f)); camera.setViewOffset(size, size, (.5 - L.midX) * size, (.5 - L.midY) * size, size, size); camera.updateProjectionMatrix();
  window.POSE = (f, dt) => { now = { chest: 0, eye: [0, 0], head: [0, 0, 0], ...f }; step(dt); };
  POSE({ w: {} }, 0); for (let i = 0; i < 40; i++) step(1 / 24);
  return { children: scene.children.map(o => o.type + ':' + (o.geometry?.type ?? '')), fov: camera.fov, mid: mid.toArray() };
}, { look, plate, size });
const ready = Date.now(), dt = 1 / track.fps, wanted = new Set(only ?? track.frames.map((_, i) => i)), last = Math.max(...wanted);
if (!track.probe) await page.evaluate(([f, dt]) => { for (let i = 0; i < 24; i++) POSE(f, dt); }, [track.frames[0], dt]);
for (let i = 0; i <= last; i++) {
  if (track.probe) await page.evaluate(([f, dt]) => { for (let i = 0; i < 6; i++) POSE(f, dt); }, [track.frames[i], dt]);
  else await page.evaluate(([f, dt]) => POSE(f, dt), [track.frames[i], dt]);
  if (!wanted.has(i)) continue;
  const u = await page.evaluate(() => SHOT()); fs.writeFileSync(path.join(dir, String(i).padStart(4, '0') + '.jpg'), Buffer.from(u.split(',')[1], 'base64'));
}
console.log(JSON.stringify({ dir, frames: wanted.size, size, setupSeconds: (ready - began) / 1000, drawSeconds: (Date.now() - ready) / 1000, ...info, outsideRequests: outside, errors }));
await browser.close(); server.close(); process.exit(errors.length || outside.length ? 1 : 0);
