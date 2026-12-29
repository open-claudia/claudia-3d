import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Claudia, HEAD } from './claudia.js';
import { Fn, If, Loop, PCFSoftShadowFilter, texture, sqrt, cos, sin, color, float, fract, abs, fwidth, mix, smoothstep, uniform, positionWorld, length, vec2, vec3, screenCoordinate } from 'three/tsl';

const $ = id => document.getElementById(id), params = new URLSearchParams(location.search);
const stage = $('stage');
const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: params.has('webgl') });
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = .92; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
await renderer.init();
stage.append(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, 1, .05, 60);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.minDistance = .45; controls.maxDistance = 7; controls.maxPolarAngle = 1.75; controls.enablePan = false;

// ---- a photo studio: seamless paper, one key, one fill, one rim
const mark = uniform(.10); const paper = uniform(new THREE.Color(0xa9b0b3)), tread = uniform(0), trail = new THREE.Vector3(), stood = uniform(trail);
const sweep = (() => {
  const pts = [[0, 0], [5.4, 0]]; for (let i = 1; i <= 16; i++) { const a = i / 16 * Math.PI / 2; pts.push([5.4 + Math.sin(a) * 1.6, 1.6 - Math.cos(a) * 1.6]); } pts.push([7, 9]);
  const g = new THREE.LatheGeometry(pts.map(p => new THREE.Vector2(...p)), 72), m = new THREE.MeshStandardNodeMaterial({ roughness: .95, side: THREE.DoubleSide });
  const d = length(positionWorld.xz), z = positionWorld.z.add(tread), line = smoothstep(.006, .002, abs(fract(z.div(.5)).sub(.5)).mul(.5)).mul(smoothstep(.36, .34, abs(positionWorld.x))).mul(smoothstep(2.2, .8, d));
  m.colorNode = paper.mul(line.mul(mark).oneMinus());
  // her shadow fades out on the floor behind her: far off, the top of her head's showed past her shoulder as a grey blob
  m.receivedShadowNode = shadow => mix(shadow, float(1), smoothstep(1.8, 3.4, length(positionWorld.xz.sub(stood.xz))));
  m.emissiveNode = paper.mul(.24).mul(fract(fract(screenCoordinate.x.mul(.06711056).add(screenCoordinate.y.mul(.00583715))).mul(52.9829189)).sub(.5).mul(.05).add(1)); const s = new THREE.Mesh(g, m); s.receiveShadow = true; return s;
})(); scene.add(sweep);
const light = (c, i, shadow) => { const l = new THREE.DirectionalLight(c, i); l.target = new THREE.Object3D(); scene.add(l, l.target); if (shadow) { l.castShadow = true; l.shadow.mapSize.set(2048, 2048); l.shadow.bias = -.0007; l.shadow.normalBias = .011; l.shadow.radius = 5; } return l; };
const key = light(0xffffff, 3, true), fill = light(0xffffff, 1), rim = light(0xffffff, 1);
// the jaw's shadow on her neck is soft (#68): a wide blur there only, so her face and fringe keep their shading
const throat = uniform(new THREE.Vector3()), soft = uniform(0);
key.shadow.filterNode = Fn(({ depthTexture, shadowCoord, shadow, depthLayer }) => {
  const near = smoothstep(.13, .08, length(positionWorld.sub(throat)));
  const out = float(PCFSoftShadowFilter({ depthTexture, shadowCoord, shadow, depthLayer })).toVar();
  If(near.greaterThan(0), () => {
    const sum = float(0).toVar();
    Loop(48, ({ i }) => {   // a spiral that fills the disc evenly, the same at every pixel, so it adds no grain
      const r = sqrt(float(i).add(.5).div(48)).mul(soft), a = float(i).mul(2.399963);
      sum.addAssign(texture(depthTexture, shadowCoord.xy.add(vec2(cos(a), sin(a)).mul(r))).compare(shadowCoord.z));
    });
    out.assign(mix(out, sum.div(48), near));
  });
  return out;
});
const envScene = new THREE.Scene(), env = {}; const pmrem = new THREE.PMREMGenerator(renderer);
const softbox = (x, y, z, w, h, k) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(k, k, k), side: THREE.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); envScene.add(m); };
envScene.background = new THREE.Color(.32, .33, .34); softbox(-3, 3, 4, 2.4, 2.4, 5); softbox(5, 1.5, 1, 1.2, 4, 2.2); softbox(0, 5, 0, 5, 5, 1.3); softbox(-5, 1, -2, 1, 4, 2);
const envMap = pmrem.fromScene(envScene, .03).texture; scene.environment = envMap;

export let comparing = false;
export const LIGHTS = {
  flash: { name: 'Flash', paper: 0x8f989d, key: [0xfff4ea, 2.35, -.16, .74, 2], fill: [0xeef1f6, .95, 1.5, .15, 1.7], rim: [0xffffff, 1.3, 1.1, 1.0, -1.8], amb: .5, env: .60 },
  window: { name: 'Window', paper: 0xb9b2a6, key: [0xffe9d2, 3.3, -2, 1, .9], fill: [0xbfd0e6, .55, 2, .3, 1.4], rim: [0xffffff, .7, 1.4, .8, -2], amb: .46, env: .56 },
  stage: { name: 'Stage', paper: 0x1c1b20, key: [0xffe3cf, 2.9, 1.3, 1.5, 1.6], fill: [0x6f8dff, .55, -2, .2, 1], rim: [0xff8a55, 3.6, -1.6, 1.0, -1.7], amb: .16, env: .16 },
};
export const claudia = new Claudia(renderer);
const total = 21993920; let got = 0;
await claudia.load('assets/', n => {
  got += n; $('waitBar').style.width = Math.min(100, got / total * 100) + '%';
  $('waitText').textContent = got < total ? `Loading her, ${(got / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB` : 'Putting her together';
}, { photoFace: params.get('photoFace') !== '0' });
scene.add(claudia.root);

let lightName; export function setLight(n) {
  const L = LIGHTS[lightName = n]; paper.value.set(L.paper); document.body.style.background = '#' + new THREE.Color(L.paper).getHexString();
  for (const [l, a] of [[key, L.key], [fill, L.fill], [rim, L.rim]]) { l.color.set(a[0]); l.intensity = a[1]; l.dirv = new THREE.Vector3(a[2], a[3], a[4]).normalize(); }
  scene.environmentIntensity = L.env; claudia.uLight.amb.value.setScalar(L.amb); aim();
}
// the shadow map follows what the camera frames, so close-ups get fine shadows
export function aim() {
  const t = controls.target, r = THREE.MathUtils.clamp(camera.position.distanceTo(t) * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.5, .34, 1.35);
  for (const l of [key, fill, rim]) { l.target.position.copy(t); l.position.copy(t).addScaledVector(l.dirv, 4); l.target.updateMatrixWorld(); l.updateMatrixWorld(); }
  const c = key.shadow.camera; if (Math.abs(c.right - r) > .02) { c.left = c.bottom = -r; c.right = c.top = r; c.near = 1.5; c.far = 13; c.updateProjectionMatrix(); }
  throat.value.setFromMatrixPosition(claudia.bone.neck.matrixWorld).y += .03; soft.value = .012 / (c.right - c.left);   // 12 mm
  claudia.setLights([key, fill, rim]);
}
export const SHOTS = { face: [[.14, 1.60, 1.30], [-.05, 1.575, .03]], bust: [[.35, 1.52, 2.9], [0, 1.40, 0]], full: [[.7, 1.25, 5.4], [0, .92, 0]] };
export function frame(n) { const [p, t] = SHOTS[n]; controls.target.set(...t).add(trail); const k = Math.max(1, .78 / camera.aspect); camera.position.set(...p).add(trail).sub(controls.target).multiplyScalar(k).add(controls.target); camera.lookAt(controls.target); controls.update(); aim(); }
function size() { const w = stage.clientWidth || innerWidth, h = stage.clientHeight || innerHeight; renderer.setPixelRatio(params.has('test') ? +params.get('test') || 1 : size.steps[size.level]); renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); if (comparing) fitSheet(); }
// hair thinner than a pixel is widened to about one, so it never breaks into dots
const grain = () => { claudia.uPixel.value = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / (stage.clientHeight * renderer.getPixelRatio() || 1); };
size.steps = devicePixelRatio >= 1.75 ? [1, 1.4, Math.min(devicePixelRatio, 2.25)] : [.8, 1, 1.5, 2]; size.level = 2; size(); setLight('flash'); frame('face');
// ---- the sheet's own camera, recovered while fitting the face
let wore = 'coat';
export function compare(on) {
  if (on === comparing) return;
  comparing = on; claudia.frozen = on; controls.enabled = !on; claudia.mood = {}; $('sheet').hidden = !on;
  if (on) wore = claudia.outfit.outer; claudia.wear(on ? null : wore);
  if (on) { camera.userData.keep = [camera.position.clone(), camera.fov]; fitSheet(); } else { camera.up.set(0, 1, 0); camera.fov = camera.userData.keep[1]; camera.clearViewOffset(); camera.updateProjectionMatrix(); camera.position.copy(camera.userData.keep[0]); controls.update(); }
}
export function fitSheet() {
  const c = claudia.man.cam, j = claudia.bone.head.rest, eye = new THREE.Vector3().fromArray(c.pos).sub(j).multiplyScalar(HEAD).add(j), w = stage.clientWidth, h = stage.clientHeight, k = Math.min(w / c.w, h / c.h);   // screen pixels per sheet pixel
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(h / 2 / (c.focal * k))); camera.up.fromArray(c.up); camera.position.copy(eye); camera.lookAt(eye.clone().add(new THREE.Vector3().fromArray(c.fwd)));
  const x0 = (w - c.w * k) / 2, y0 = (h - c.h * k) / 2; camera.setViewOffset(w, h, w / 2 - (x0 + c.cx * k), h / 2 - (y0 + c.cy * k), w, h); camera.updateProjectionMatrix();
  Object.assign($('ref').style, { left: x0 + 'px', top: y0 + 'px', width: c.w * k + 'px', height: c.h * k + 'px' });
}
// the camera walks with her, a little behind, so big moves stay in frame
const step = new THREE.Vector3(), hips = new THREE.Vector3();
function follow(dt) {
  hips.setFromMatrixPosition(claudia.bone.hips.matrixWorld); step.set(hips.x, 0, hips.z + .055).sub(trail).multiplyScalar(1 - Math.exp(-3.2 * dt));
  trail.add(step); controls.target.add(step); camera.position.add(step);
}
export function tick(dt) { if (!comparing) { if (!claudia.paused) follow(dt); controls.update(); } aim(); grain(); claudia.look.copy(camera.position); claudia.update(dt); if (!claudia.paused) tread.value += claudia.speed * dt; }
// a held frame: the camera is put where the walk would have brought it, so the same frame is always seen from the same place
export function settle() { hips.setFromMatrixPosition(claudia.bone.hips.matrixWorld); step.set(hips.x, 0, hips.z + .055).sub(trail); trail.add(step); controls.target.add(step); camera.position.add(step); tread.value = 0; controls.update(); aim(); }
export { trail, renderer, scene, camera, controls, THREE, size, stage };
import('./ui.js').then(async ui => {
  if (!params.has('test')) return ui.start();
  const { bench } = await import('./shot.js'); bench({ claudia, THREE, renderer, scene, camera, controls, tick, frame, setLight, compare, aim, size, stage, ui });
});
