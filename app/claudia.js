// Claudia: a rigged, simulated character for three.js WebGPU.
// Face: USC ICT-FaceKit fitted to her reference sheet. Body: MakeHuman. Motion: CMU mocap.
import * as THREE from 'three/webgpu';
import { neckTarget, nearest } from './neck.js';
import { Fn, attribute, cameraPosition, clamp, color, cross, dFdx, dFdy, dot, float, floor, fract, fwidth, instanceIndex, instancedArray, int, ivec2, Loop, max, mix, mx_noise_float, normalize, normalLocal, normalView, positionLocal, positionView, positionWorld, pow, select, sin, smoothstep, sqrt, step, textureLoad, texture, uniform, uniformArray, uv, varying, vec2, vec3, vec4, length, abs, cos, exp, faceDirection, If, normalWorld } from 'three/tsl';

const TYPES = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array, int16: Int16Array, uint8: Uint8Array };
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const damp = (a, b, k, dt) => a + (b - a) * (1 - Math.exp(-k * dt));

async function bytes(url, onBytes, init) {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onBytes?.(value.length); }
  const out = new Uint8Array(n); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return unpack(out);
}

// The binary travels as one base64 JSON string, because a published page serves .json to every visitor but not .bin
const DIGIT = new Uint8Array(128); [...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => { DIGIT[c.charCodeAt(0)] = i; });
function unpack(s) {
  const end = s.lastIndexOf(34), pad = s[end - 2] === 61 ? 2 : s[end - 1] === 61 ? 1 : 0, n = (end - 1) / 4 * 3, out = new Uint8Array(n);
  for (let i = 1, o = 0; i < end; i += 4) {
    const v = DIGIT[s[i]] << 18 | DIGIT[s[i + 1]] << 12 | DIGIT[s[i + 2]] << 6 | DIGIT[s[i + 3]];
    out[o++] = v >> 16; out[o++] = v >> 8; out[o++] = v;
  }
  return out.buffer.slice(0, n - pad);
}

// Bump from any height field, using screen derivatives (heights in metres)
const bump = Fn(([h, k]) => {
  const p = positionView, dx = dFdx(p), dy = dFdy(p), n = normalView;
  const r1 = cross(dy, n), r2 = cross(n, dx), det = dot(dx, r1);
  const g = r1.mul(dFdx(h)).add(r2.mul(dFdy(h))).mul(det.sign()).mul(k);
  return normalize(n.mul(abs(det)).sub(g));
});

// height of her navel in metres, just above the waist of the shorts, as on the sheet
const NAVEL_Y = 1.112;
// her head against her shoulders, measured from the photo
export const HEAD = .87;
const SOLE = .036;   // the lift of her sneakers, LIFT in pipeline/assets.py
const THIGH_CLEAR = .125;   // the coat's pinned parts stay this far from a thigh's axis, outside her shorts

// Tunable eye appearance, gaze, lash and lid-shape weights for photoFace mode.
// Every shader parameter is uniform-backed so the programmatic eye tuner
// (scoring/tune_eyes.py) can evaluate candidates live without recompiling materials.
export const PHOTO_EYE_DEFAULTS = {
  // Neutral gaze alignment (radians, applied on top of dynamic gaze)
  gazePitchL: .057, gazePitchR: .0888, gazeYawL: .0888, gazeYawR: .0116,
  // Iris & pupil shader (colors in sRGB 0..1)
  irisRadius: .4469, irisEdgeOut: 1.1241, irisEdgeIn: .8759,
  irisBaseR: .27, irisBaseG: .35, irisBaseB: .44,
  irisLightR: .3433, irisLightG: .5083, irisLightB: .5297,
  irisRingR: .24, irisRingG: .30, irisRingB: .40,
  irisRingStart: .817, irisFiberLo: .1962, irisFiberHi: .653, irisLowerGlow: .025,
  pupilR: .05, pupilG: .055, pupilB: .065,
  pupilOut: .42, pupilIn: .30,
  // Sclera & eyeball shading
  scleraBaseR: .6768, scleraBaseG: .7213, scleraBaseB: .7303,
  scleraCornerR: .871, scleraCornerG: .6603, scleraCornerB: .477,
  scleraCornerLo: .4714,
  eyeTintR: .902, eyeTintG: .78, eyeTintB: .7995,
  eyeCornerLo: .3545, eyeCornerDark: .79,
  eyeLidShadowLo: -.29, eyeLidShadowHi: .11, eyeLidShadow: .6163,
  eyeTopShadowLo: -.0435, eyeTopShadowHi: .2038, eyeTopShadow: .5988,
  eyeClearcoat: .22, eyeSpec: .24, eyeRoughness: .38, tearOpacity: .0394,
  // Eyelid skin shading (outer canthus, lower waterline, tear duct, upper liner)
  cornerXScale: 1.58, cornerYOff: -.002, cornerRadOut: .0149, cornerRadIn: .007, cornerDark: .46,
  rimYOff: .0072, rimCurve: 6, rimWidthOut: .0016, rimWidthIn: .001, rimStrength: .5984,
  ductX: .0127, ductY: .006, ductStrength: .055,
  rimInwardHi: .0182, rimInwardLo: .015,
  rimTintR: .48, rimTintG: .4724, rimTintB: .6637,
  upperLinerY: .0052, upperLinerCurve: 21.9375, upperLinerWidth: .0028, upperLinerDark: .3903, upperLinerOuterBias: .638,
  // Eyelid mesh shape (metres) & neutral openness
  openL: -.0085, openR: -.037,
  innerShiftL: -.0009, innerShiftR: .0011,
  outerShiftL: .0011, outerShiftR: .0006,
  lowerDropL: .0005, lowerDropR: .00025, lowerZ: .0017,
  upperDropL: -.00066, upperDropR: -.00077,
  // Lashes (shader & curl)
  lashR: .09, lashG: .08, lashB: .08,
  lashDensityUpper: 59, lashDensityLower: 52.5, lashLowerWarp: .05,
  lashWidthRoot: .16, lashWidthTip: .0636, lashLowerWidthScale: .72,
  lashLowerTipScale: 1.4482, lashLowerAlpha: .36, lashAlpha: .54,
  lashRndLo: 0, lashRndHi: .404,
  lashLowerDuctLo: .0279, lashLowerDuctHi: .0335,
  lashLowerCutHi: .7363, lashLowerCutLo: .38, lashLowerStrandVar: .12,
  lashCurlUpper: .0027, lashCurlLower: .0005,
};

// Skin tone gains for photoFace mode, linear RGB. scoring/tune_skin.py fits them with
// the photo-face texture: the body skin below the jaw, and the eyelids while they are shut.
// falloff darkens skin that turns away from the viewer, as the flash on the photographer's camera did.
// Her outer cheeks are dark in the front portrait and bright from the side for that reason alone.
export const PHOTO_SKIN_DEFAULTS = {
  body: [0.8112, 0.8357, 0.8572],
  lid: [1.0021, 1.014, 1.0421],
  falloff: [0.426, 0.3367, 0.4854],
};

// Side-view weights for photoFace mode, in millimetres. scoring/tune_profile.py
// fits them to the profile portrait on the sheet; live via claudia.setProfileParams().
export const PHOTO_PROFILE_DEFAULTS = {
  depth: [0, -0, 0, 0.46, 0.14, 0.84, -0.52, -0.12, -0.27, -0.04, -0.82, -0.48, -0.02, -0.16, -0.77, -0.38, 0.28, 0.97, 1.09, 0.02],
  under: [1.58, -0.91, -0.36, 1.35, 2.87],
  mouthCorner: 1.6,
  hemFront: 12, hemBack: 2.3, lockBack: -1.8, lockTip: 28, backVolume: 32, crownBack: 9.4, fringeLift: 0.1,
  skinBump: 0.24,
};

// Hair weights for photoFace mode, fitted to the front, three-quarter and profile portraits by
// scoring/tune_hair.py; live via claudia.setHairParams(). Lengths are millimetres.
//   bob: how far the hair stands out, by azimuth (rows, front lock to nape) and height (columns, crown to hem)
//   crown: height of the top, front to back; lock: front edge of the side hair, brow to hem; hem: lift, front lock to nape
//   *Soft, *Clump, *Point: uneven ends, strands gathering into tufts, and how pointed the tufts are
//   the last row is the shading: mirror-like glint, broad sheen, and how much single strands differ
export const PHOTO_HAIR_DEFAULTS = {
  bob: [[-6.9, -7.7, -7.3, -4.2, 0.1, 14.6, -6.2], [-1.8, -8.6, -9.7, -7.4, -2.5, 3.8, 9.7], [-7.6, -2.8, 2.5, 7.6, 13, 18.5, 24.3], [-18.3, -10.9, -3.2, 4.4, 12, 19.5, 27]],
  crown: [-16, -14.6, 5.6], crownSide: 2.8, lock: [-13.1, -11.5, 15.1], hem: [16, 9.1, 19, 17.2], hemSoft: 6, hemClump: 0.35, fill: 0.6,
  bangLeft: -1, bangRight: -4, bangOut: -3.6, bangSoft: 5, bangClump: 0.15, bangPoint: 1.5, bangFeather: 8,
  streakFrom: 0.3, streakTo: 6.6, streakLayer: 0.3, streakLong: 7, streakGather: 0.65, streakLift: 2.5, streakTurn: [-0.4, -11, -2.5], clip: [0.5, -9, -19.5], clipTurn: 12, clipSeat: 1,
  glint: 0.05, glintPower: 110, sheen: 0.27, sheenPower: 12, sparkle: 0.6, streaky: 0.55, soft: 0.22, warm: 0.4, body: 0.36, shade: 0.6, width: 0.145, streakTone: 0.4, streakRed: 0.55,
};
const HAIR_AZ = [62, 100, 140, 180], HAIR_Y = [1.820, 1.775, 1.730, 1.685, 1.640, 1.595, 1.550];
// the shading outside photoFace mode
const HAIR_LOOK = { glint: .075, glintPower: 240, sheen: .3, sheenPower: 42, sparkle: 1, streaky: 1, soft: .22, warm: 0, body: .3, shade: .4, width: .145, streakTone: 1, streakRed: 0 };
const hash = (a, b) => { const v = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return v - Math.floor(v); };
// heights of the depth weights, forehead to chin, and depths of the under-chin weights, front to throat
const PROFILE_Y = [1.712, 1.700, 1.690, 1.680, 1.670, 1.660, 1.650, 1.642, 1.634, 1.627, 1.620, 1.613, 1.606, 1.600, 1.593, 1.586, 1.578, 1.570, 1.562, 1.554];
const PROFILE_Z = [.116, .106, .096, .086, .076];
// half-width of the strip each part of the outline carries with it: [height, full strength, faded out]
const PROFILE_WIDTH = [[1.712, .010, .050], [1.690, .005, .022], [1.670, .003, .014], [1.645, .003, .014], [1.630, .004, .017], [1.616, .006, .022], [1.600, .006, .030], [1.580, .007, .034], [1.554, .008, .040]];
// Catmull-Rom through weights on falling knots, held flat past both ends
const curve = (knots, v, at) => {
  const n = knots.length; if (at >= knots[0]) return v[0]; if (at <= knots[n - 1]) return v[n - 1];
  let k = 0; while (at < knots[k + 1]) k++;
  const u = (knots[k] - at) / (knots[k] - knots[k + 1]), a = v[Math.max(0, k - 1)], b = v[k], c = v[k + 1], d = v[Math.min(n - 1, k + 2)];
  return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u * u * u);
};

// The head and torso overlap at the collar. Use the same rest-space
// displacement on both meshes and blend out before the clavicles.

// Front-view width of the lower face, set against the jaw edge of the sheet portrait and video frame 0
// (scoring/measure_lower_face.py); live via claudia.setLowerFaceParams(). The share of width taken off
// at the chin, mid-jaw and lips. Heights stay as they are: raising the chin spoiled the side profile.
export const LOWER_FACE_DEFAULTS = { chin: .06, jaw: .025, mouth: .035 };
function shapeLowerFace(p, { chin, jaw, mouth }) {
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2], ax = Math.abs(x);
    if (y < 1.525 || y > 1.625 || z < .045 || ax > .065) continue;
    const narrow = curve(LOWER_Y, [0, jaw * .3, jaw, chin, chin], y) * smooth(.05, .085, z) * smooth(1.530, 1.548, y);
    const lips = mouth * Math.exp(-(((y - 1.596) / .012) ** 4)) * smooth(.050, .026, ax) * smooth(.07, .10, z);
    p[i] = x * (1 - narrow) * (1 - lips);
  }
}
const LOWER_Y = [1.595, 1.581, 1.566, 1.555, 1.540];

// Clavicle outline, shaped after fitNeck so the collar fit cannot flatten it.
// Ridge, the hollow above it, the notch and the lower sternocleidomastoid, on the skin the tank leaves open.
const CLAVICLE = { ridge: .0039, hollow: .0035, notch: .0024, below: .0011, scm: .0010, yc: 1.4805, slope: -.03, curve: .08, wr: .0065, hoff: .010, hw: .0075, on: 1 };
function shapeClavicle(geometry) {
  const K = CLAVICLE; if (!K.on) return;
  const pos = geometry.attributes.position, n = pos.count;
  geometry.computeVertexNormals();
  const nrm = geometry.attributes.normal;
  const sm = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
  const neck = { rx: 0.07118, ry: 0.07248, yc: 1.50759, back: 0.06, p: 2.01724 };
  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i), ax = Math.abs(x), u = Math.max(ax - .016, 0);
    const yc = K.yc + K.slope * u + K.curve * u * u;
    const front = sm(-.005, .035, z) * (1 - sm(.112, .140, ax));
    const span = sm(.010, .020, ax), dy = y - yc;
    const ridge = Math.exp(-((dy / K.wr) ** 2));
    const hollow = Math.exp(-(((dy - K.hoff) / K.hw) ** 2));
    const below = Math.exp(-(((dy + .0100) / .0065) ** 2));
    const notch = Math.exp(-((x / .0105) ** 2) - (((y - (K.yc + .0045)) / .0085) ** 2));
    const t = Math.min(1, Math.max(0, (1.492 - y) / .044)), xs = .036 - .024 * t, ds = Math.abs(ax - xs);
    const scm = Math.exp(-((ds / .0065) ** 2)) * sm(1.446, 1.456, y) * (1 - sm(1.486, 1.498, y));
    let d = K.ridge * ridge * span - K.hollow * hollow * span - K.below * below * span - K.notch * notch + K.scm * scm;
    d *= front * sm(1.404, 1.417, y) * (1 - sm(1.492, 1.504, y));
    const fr = Math.min(1, Math.max(0, (z + .01) / .04));
    const rxv = neck.rx * fr + (neck.rx + .006) * (1 - fr), ryv = neck.ry * fr + neck.back * (1 - fr);
    const nf = (Math.pow(Math.pow(Math.abs(x / rxv), neck.p) + Math.pow(Math.abs((y - neck.yc) / ryv), neck.p), 1 / neck.p) - 1) * .07;
    const exposed = sm(-.004, -.014, nf);
    d = d > 0 ? d * exposed : d * exposed;
    if (Math.abs(d) < 1e-7) continue;
    pos.setXYZ(i, x + nrm.getX(i) * d, y + nrm.getY(i) * d, z + nrm.getZ(i) * d);
  }
  pos.needsUpdate = true;
}

function fitNeck(points, photoFace) {
  for (let i = 0; i < points.length; i += 3) {
    const x = points[i], y = points[i + 1], z = points[i + 2];
    if (y < 1.435 || y > 1.565) continue;
    if (photoFace) {
      const neck = smooth(1.435, 1.501, y) * smooth(1.565, 1.539, y);
      const throat = smooth(-.022, .055, z) * smooth(.104, .071, z);
      points[i + 2] -= .023 * neck * throat * smooth(.077, .032, Math.abs(x));
    }
    // Project both sides of the join onto the same circular cylinder.
    // Anchor its front edge at the fitted throat in each mode.
    const radius = .048;
    const center = (photoFace ? .045 : .065) - radius;
    const offset = z - .015;
    const distance = Math.hypot(x, offset);
    const blend = smooth(1.445, 1.504, y) * smooth(1.544, 1.518, y)
      * smooth(.128, .074, distance) * smooth(.097, .074, z);
    if (blend > 0) {
      const flare = Math.max(0, 1.504 - y) * (.32 + .68 * smooth(.05, .092, distance));
      const scale = (radius + flare) / Math.max(distance, .001);
      points[i] += blend * (x * scale - x);
      points[i + 2] += blend * (center + offset * scale - points[i + 2]);
    }
    // Her sheet's neck tucks in under the jaw and curves out into the shoulders. Sideways only, so the profile stays.
    const side = Math.abs(points[i]);
    points[i] += Math.sign(points[i]) * NECK_FLARE * Math.exp(-(((y - 1.498) / .017) ** 2)) * smooth(.022, .052, side) * smooth(.11, .05, side) * smooth(.097, .074, z);
  }
}
// Her sheet's chest and its grain on her skin (photo face only). ?chest=plain leaves them out.
const CHEST = new URLSearchParams(globalThis.location?.search).get('chest') !== 'plain';
const NECK_FLARE = .028;   // each side at the base of the neck; fit_neck in pipeline/clothes.py matches

export class Claudia {
  constructor(renderer) {
    this.renderer = renderer;
    this.gpu = !!renderer.backend.isWebGPUBackend;
    this.root = new THREE.Group();
    this.parts = {};
    this.weights = {};            // expression weights in use
    this.look = new THREE.Vector3(0, 1.62, 3);
    this.lookAmount = 1;
    this.clip = 'idle'; this.time = 0; this.fade = 1; this.prev = null;
    this.speed = 0; this.frozen = false;
    this.eye = { yaw: 0, pitch: 0, sx: 0, sy: 0, next: 1 };
    this.headTurn = { yaw: 0, pitch: 0 };
    this.blink = { t: -1, next: 2.2 };
    this.clock = 0;
    this.mood = {}; this.speech = null;
    this.eyeParams = { ...PHOTO_EYE_DEFAULTS };
    this.eyeUniforms = null;
    this.profileParams = structuredClone(PHOTO_PROFILE_DEFAULTS);
    this.lowerFaceParams = { ...LOWER_FACE_DEFAULTS };
    this.hairParams = structuredClone(PHOTO_HAIR_DEFAULTS);
    this.lights = { dir: [0, 1, 2].map(() => new THREE.Vector3(0, 1, 0)), col: [0, 1, 2].map(() => new THREE.Vector3(1, 1, 1)) };
  }

  async load(base = 'assets/', progress, { photoFace = false } = {}) {
    const loader = new THREE.TextureLoader();
    // The model files are rebuilt under the same names, and GitHub Pages lets a browser reuse them for 10 minutes.
    // Each release stamps its own version on every asset URL, so a new release never reuses an old file from the cache.
    // Check the model files with the server every time as well, so an old face or a mismatched pair is never loaded.
    const fresh = { cache: 'no-cache' };
    const stamp = '?v=' + (document.querySelector('meta[name="viewer-version"]')?.content ?? '');
    const asset = name => base + name + stamp;
    const [man, mot, bin, motion, skin, skin2, face] = await Promise.all([
      fetch(asset('claudia.json'), fresh).then(r => r.json()), fetch(asset('motion.json'), fresh).then(r => r.json()),
      bytes(asset('claudia.data.json'), progress, fresh), bytes(asset('motion.data.json'), progress, fresh),
      loader.loadAsync(asset('skin.jpg')), loader.loadAsync(asset('skin2.jpg')),
      photoFace ? loader.loadAsync(asset('photo-face.png')) : null]);
    this.man = man; this.mot = mot; this.motion = motion;
    this.arr = n => { const [o, l, t] = man.arrays[n]; return new TYPES[t](bin, o, l); };
    skin.colorSpace = THREE.SRGBColorSpace;
    for (const t of [skin, skin2]) { t.anisotropy = 8; t.repeat.set(.5, 1); t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; }
    if (face) { face.colorSpace = THREE.SRGBColorSpace; face.anisotropy = 8; }
    const [chest, grain] = face && CHEST ? await Promise.all([loader.loadAsync(asset('photo-chest.png')), loader.loadAsync(asset('skin-grain.png'))]) : [null, null];
    if (grain) { grain.wrapS = grain.wrapT = THREE.RepeatWrapping; grain.anisotropy = 8; }
    this.maps = { skin, skin2, face, chest, grain };
    this.makeSkeleton(); this.makeMaterials(); this.makeMeshes(); this.makeFace(); this.makeHair(); this.makeSkirt(); this.makeClip();
    this.pose(0); this.root.updateMatrixWorld(true); this.resetSim = true;
    return this;
  }

  // ------------------------------------------------------------------ rig
  makeSkeleton() {
    this.bone = {};
    const bones = this.man.bones.map(([name, parent, rest]) => {
      const b = new THREE.Bone(); b.name = name; b.rest = new THREE.Vector3(...rest); this.bone[name] = b;
      const p = parent < 0 ? null : this.man.bones[parent];
      b.position.copy(b.rest); if (p) b.position.sub(new THREE.Vector3(...p[2]));
      return b;
    });
    this.man.bones.forEach(([, p], i) => (p < 0 ? this.root : bones[p]).add(bones[i]));
    this.root.updateMatrixWorld(true);
    this.skeleton = new THREE.Skeleton(bones);
    this.hipRest = this.bone.hips.rest.clone(); this.bone.head.scale.setScalar(HEAD);
  }

  skinned(name, material, opts = {}) {
    const g = new THREE.BufferGeometry(), pos = this.arr(name + '.p').slice();
    if (name === 'body' || name === 'bra') fitNeck(pos, this.maps.face);
    if (name === 'top' && !this.maps.face) pos.set(this.arr('top.plain'));   // the collar has a different shape without the photo face
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('rest', new THREE.BufferAttribute(pos.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(this.arr(name + '.i'), 1));
    if (name === 'body') shapeClavicle(g);
    if (this.man.arrays[name + '.uv']) g.setAttribute('uv', new THREE.BufferAttribute(this.arr(name + '.uv'), 2));
    if (this.man.arrays[name + '.bind']) g.setAttribute('trim', new THREE.BufferAttribute(this.arr(name + '.bind'), 1));
    if (this.man.arrays[name + '.ao']) g.setAttribute('ao', new THREE.BufferAttribute(Float32Array.from(this.arr(name + '.ao'), v => v / 255), 1));
    if (name === 'body') {
      // two buffers of four: WebGPU allows only eight per mesh. under: inside the tank, shorts, bra, briefs. extra: inside the socks, shoes, trousers, and the shadow with nothing worn
      const legs = this.arr('body.legs'), bare = this.arr('body.bare'), extra = new Float32Array(bare.length * 4);
      for (let i = 0; i < bare.length; i++) extra.set([legs[i * 3], legs[i * 3 + 1], legs[i * 3 + 2], bare[i] / 255], i * 4);
      g.setAttribute('under', new THREE.BufferAttribute(this.arr('body.under'), 4)); g.setAttribute('extra', new THREE.BufferAttribute(extra, 4));
    }
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(Uint16Array.from(this.arr(name + '.si')), 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(Float32Array.from(this.arr(name + '.sw'), v => v / 255), 4));
    if (name === 'body' || name === 'h_skin' || name === 'top' || name === 'bra') {
      // Keep the collar circular when the clavicles move. Fade back to
      // the original weights toward the shoulders and upper neck.
      const neck = this.skeleton.bones.indexOf(this.bone.neck);
      const indices = g.attributes.skinIndex.array, weights = g.attributes.skinWeight.array;
      for (let i = 0; i < pos.length; i += 3) {
        const y = pos[i + 1], radius = Math.hypot(pos[i], pos[i + 2] - .01);
        const amount = smooth(1.455, 1.493, y) * smooth(1.54, 1.512, y) * smooth(.119, .08, radius);
        if (!amount) continue;
        const start = i / 3 * 4;
        let slot = start;
        for (let j = start; j < start + 4; j++) {
          if (indices[j] === neck) { slot = j; break; }
          if (weights[j] < weights[slot]) slot = j;
        }
        indices[slot] = neck;
        for (let j = start; j < start + 4; j++) weights[j] *= 1 - amount;
        weights[slot] += amount;
      }
    }
    g.computeVertexNormals();
    const m = new THREE.SkinnedMesh(g, material);
    m.bind(this.skeleton, new THREE.Matrix4()); m.frustumCulled = false; m.name = name;
    m.castShadow = opts.cast ?? true; m.receiveShadow = opts.receive ?? true;
    this.root.add(m); this.parts[name] = m; return m;
  }

  // Moves the body's neck and trapezius onto the shared surface (neck.js); what she wears there follows the skin.
  joinNeck() {
    const body = this.parts.body.geometry, B = body.attributes.position.array, was = B.slice(), N = body.attributes.normal.array;
    const ao = body.attributes.ao.array, extra = body.attributes.extra.array, move = new Float32Array(B.length);
    for (let i = 0; i < B.length; i += 3) {
      const t = neckTarget(B[i], B[i + 1], B[i + 2], this.maps.face); if (!t) continue;
      for (let c = 0; c < 3; c++) { move[i + c] = t.p[c] - B[i + c]; B[i + c] = t.p[c]; }
    }
    body.attributes.rest.array.set(B); body.computeVertexNormals();
    // one smooth contact shadow round the neck, whatever she wears: the new shape was not there when it was baked
    const near = nearest(B, (x, y, z) => y > 1.40 && Math.abs(x) < .19);
    const soft = Float32Array.from(ao);
    for (let v = 0; v < ao.length; v++) {
      const i = v * 3, t = neckTarget(B[i], B[i + 1], B[i + 2], this.maps.face); if (!t) continue;
      const l = Math.hypot(...[0, 1, 2].map(c => N[i + c] * (1 - t.w) + t.n[c] * t.w)) || 1;
      for (let c = 0; c < 3; c++) N[i + c] = (N[i + c] * (1 - t.w) + t.n[c] * t.w) / l;
      const around = near(B[i], B[i + 1], B[i + 2], 40, 2).reduce((s, [j]) => s + ao[j], 0) / 40;
      soft[v] = ao[v] + (Math.max(around, .85) - ao[v]) * t.w;
    }
    for (let v = 0; v < ao.length; v++) if (soft[v] !== ao[v]) { extra[v * 4 + 3] += (soft[v] - extra[v * 4 + 3]) * smooth(1.45, 1.49, B[v * 3 + 1]); ao[v] = soft[v]; }
    this.neckNear = near;
    const skin = nearest(was, (x, y, z) => y > 1.39 && Math.abs(x) < .2);
    for (const k of ['bra', 'top', 'coat', 'jacket']) {
      const g = this.parts[k].geometry, P = g.attributes.position.array;
      for (let i = 0; i < P.length; i += 3) {
        if (P[i + 1] < 1.40 || Math.abs(P[i]) > .19) continue;
        const close = skin(P[i], P[i + 1], P[i + 2], 8, 3); if (!close.length) continue;
        const f = smooth(.036, .016, close[0][2]);
        for (let c = 0; c < 3; c++) P[i + c] += f * close.reduce((s, [j, w]) => s + w * move[j * 3 + c], 0);
      }
      // the back of the coat collar stands 6 mm further out: her nape now reaches it when the head turns
      if (k === 'coat') for (let i = 0; i < P.length; i += 3) P[i + 2] -= .006 * smooth(1.455, 1.48, P[i + 1]) * smooth(1.53, 1.51, P[i + 1]) * smooth(.10, .06, Math.abs(P[i])) * smooth(-.02, -.04, P[i + 2]);
      g.attributes.rest.array.set(P); g.computeVertexNormals();
    }
  }

  // The same surface for the head mesh, which also takes the body's bone weights and contact shadow there.
  // Weights are shared by the drawn position, so HEAD's scale is undone on the way back.
  joinNeckHead(base) {
    const g = this.parts.h_skin.geometry, src = this.arr('h_skin.src'), h = this.bone.head.rest, head = this.skeleton.bones.indexOf(this.bone.head);
    const body = this.parts.body.geometry.attributes, BI = body.skinIndex.array, BW = body.skinWeight.array, BN = body.ao.array;
    this.headBind ??= { si: g.attributes.skinIndex.array.slice(), sw: g.attributes.skinWeight.array.slice(), ao: g.attributes.ao.array.slice() };
    const { si, sw, ao } = this.headBind, seen = new Map(), before = base.slice();
    const shares = new Float32Array(src.length), normals = new Int16Array(src.length * 3);
    for (let i = 0; i < src.length; i++) {
      const v = src[i], b = v * 3;
      let j = seen.get(v);
      if (!j) {
        const bones = new Map();
        for (let k = i * 4; k < i * 4 + 4; k++) bones.set(si[k], (bones.get(si[k]) ?? 0) + sw[k]);
        const own = bones.get(head) ?? 0;
        const d = [h.x, h.y, h.z].map((c, a) => base[b + a] + own * (HEAD - 1) * (base[b + a] - c));
        const t = neckTarget(...d, this.maps.face), join = smooth(1.548, 1.505, d[1]) * (t ? 1 : 0);
        let shade = ao[i];
        if (join) {
          const close = this.neckNear(...t.p, 6, 3);
          if (close.length) {
            for (const [k, w] of bones) bones.set(k, w * (1 - join));
            for (const [n, w] of close) for (let k = n * 4; k < n * 4 + 4; k++) bones.set(BI[k], (bones.get(BI[k]) ?? 0) + BW[k] * w * join);
            shade += (close.reduce((s, [n, w]) => s + BN[n] * w, 0) - shade) * join;
          }
        }
        const four = [...bones].sort((p, q) => q[1] - p[1]).slice(0, 4), sum = four.reduce((s, [, w]) => s + w, 0);
        while (four.length < 4) four.push([0, 0]);
        if (t) {
          const wh = (four.find(([k]) => k === head)?.[1] ?? 0) / sum, scale = 1 + wh * (HEAD - 1);
          [h.x, h.y, h.z].forEach((c, a) => { base[b + a] = (t.p[a] + wh * (HEAD - 1) * c) / scale; });
        }
        seen.set(v, j = { four, sum, shade, t });
      }
      j.four.forEach(([k, w], n) => { g.attributes.skinIndex.array[i * 4 + n] = k; g.attributes.skinWeight.array[i * 4 + n] = w / j.sum; });
      g.attributes.ao.array[i] = j.shade;
      if (j.t) { shares[i] = j.t.w; for (let a = 0; a < 3; a++) normals[i * 3 + a] = Math.round(j.t.n[a] * 32767); }
    }
    g.attributes.skinIndex.needsUpdate = g.attributes.skinWeight.needsUpdate = g.attributes.ao.needsUpdate = true;
    this.smoothNeck(base, shares, src);
    // where the two overlap, the head mesh lies just inside the body mesh, or the pair drew in patches
    for (const [v, { t }] of seen) if (t) { const k = .0011 * t.w * smooth(1.512, 1.500, base[v * 3 + 1]); for (let a = 0; a < 3; a++) base[v * 3 + a] -= t.n[a] * k; }
    // the skin's paint is laid out by rest position: it moves with the skin, or the collar colour misses the collar
    const rest = g.attributes.rest.array; this.headRest ??= rest.slice();
    for (let i = 0; i < src.length; i++) for (let a = 0; a < 3; a++) rest[i * 3 + a] = this.headRest[i * 3 + a] + base[src[i] * 3 + a] - before[src[i] * 3 + a];
    g.attributes.rest.needsUpdate = true;
    // the normals made at build time still shade what lies outside the shared surface (without the photo face)
    for (let v = 0; v < shares.length; v++) {
      const old = this.maps.face ? 0 : this.neck0[v], w = shares[v], mix = w + old * (1 - w);
      this.neck[v] = mix;
      for (let a = 0; a < 3; a++) this.neckN[v * 3 + a] = mix ? Math.round((normals[v * 3 + a] * w + this.neckN0[v * 3 + a] * old * (1 - w)) / mix) : 0;
    }
  }

  // Irons the fine folds out of the neck between the shared surface and the jaw (Taubin smoothing, which keeps its girth).
  smoothNeck(base, shares, src) {
    const tri = this.parts.h_skin.geometry.index.array, links = new Map(), held = new Float32Array(base.length / 3);
    const link = (a, b) => (links.get(a) ?? links.set(a, new Set()).get(a)).add(b);
    for (let t = 0; t < tri.length; t += 3) for (let k = 0; k < 3; k++) { const a = src[tri[t + k]], b = src[tri[t + (k + 1) % 3]]; link(a, b); link(b, a); }
    for (let i = 0; i < src.length; i++) held[src[i]] = shares[i];
    const move = [];
    for (const [v, near] of links) {
      const y = base[v * 3 + 1], z = base[v * 3 + 2], x = Math.abs(base[v * 3]), front = smooth(.02, .06, z);
      // not the jaw line, the ears or the edge of the mesh
      const w = smooth(1.488, 1.505, y) * smooth(1.575 - .04 * front, 1.552 - .037 * front, y) * smooth(.085, .065, x) * (1 - held[v]);
      if (w > .001) move.push([v, w, [...near]]);
    }
    const out = new Float32Array(move.length * 3);
    for (let pass = 0; pass < 60; pass++) {
      const k = pass % 2 ? -.53 : .5;
      move.forEach(([v, w, near], m) => { for (let c = 0; c < 3; c++) out[m * 3 + c] = base[v * 3 + c] + k * w * (near.reduce((s, n) => s + base[n * 3 + c], 0) / near.length - base[v * 3 + c]); });
      move.forEach(([v], m) => base.set(out.subarray(m * 3, m * 3 + 3), v * 3));
    }
  }

  // ------------------------------------------------------------------ materials
  makeMaterials() {
    const L = this.lights, M = this.mat = {};
    this.uLight = { dir: uniformArray(L.dir, 'vec3'), col: uniformArray(L.col, 'vec3'), amb: uniform(new THREE.Color(.5, .5, .55)) };
    const rest = attribute('rest', 'vec3');
    // skin: light bleeds a little past the shadow edge, redder than the surface
    const glow = (albedo, thin) => Fn(() => {
      const n = normalWorld, sum = vec3(0).toVar();
      Loop({ start: int(0), end: int(3) }, ({ i }) => {
        const nl = dot(n, this.uLight.dir.element(i)), wrap = clamp(nl.add(.42).div(1.42), 0, 1).pow(1.6).sub(clamp(nl, 0, 1)).max(0);
        const back = clamp(nl.negate(), 0, 1).mul(thin).mul(.5);
        sum.addAssign(this.uLight.col.element(i).mul(wrap.mul(.30).add(back)));
      });
      return sum.mul(albedo).mul(vec3(1, .30, .18)).mul(.32);
    })();
    const uvs = uv().mul(vec2(.5, 1));
    const skin = texture(this.maps.skin, uvs), dat = texture(this.maps.skin2, uvs);
    const face = this.maps.face && texture(this.maps.face, uvs);
    this.uShut = uniform(new THREE.Vector2());   // each eye's blink: left, right
    let albedo = skin.rgb;
    this.skinTone = Object.fromEntries(Object.entries(PHOTO_SKIN_DEFAULTS).map(([k, v]) => [k, uniform(new THREE.Vector3(...(face ? v : [1, 1, 1])))]));
    const ep = this.eyeParams;
    let eu = null;
    if (face) {
      const srgb = (r, g, b) => new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
      eu = this.eyeUniforms = {
        irisRadius: uniform(ep.irisRadius), irisEdgeOut: uniform(ep.irisEdgeOut), irisEdgeIn: uniform(ep.irisEdgeIn),
        irisBase: uniform(srgb(ep.irisBaseR, ep.irisBaseG, ep.irisBaseB)),
        irisLight: uniform(srgb(ep.irisLightR, ep.irisLightG, ep.irisLightB)),
        irisRing: uniform(srgb(ep.irisRingR, ep.irisRingG, ep.irisRingB)),
        irisRingStart: uniform(ep.irisRingStart), irisFiberLo: uniform(ep.irisFiberLo), irisFiberHi: uniform(ep.irisFiberHi),
        irisLowerGlow: uniform(ep.irisLowerGlow),
        pupil: uniform(srgb(ep.pupilR, ep.pupilG, ep.pupilB)),
        pupilOut: uniform(ep.pupilOut), pupilIn: uniform(ep.pupilIn),
        scleraBase: uniform(srgb(ep.scleraBaseR, ep.scleraBaseG, ep.scleraBaseB)),
        scleraCorner: uniform(srgb(ep.scleraCornerR, ep.scleraCornerG, ep.scleraCornerB)),
        scleraCornerLo: uniform(ep.scleraCornerLo),
        eyeTint: uniform(new THREE.Vector3(ep.eyeTintR, ep.eyeTintG, ep.eyeTintB)),
        eyeCornerLo: uniform(ep.eyeCornerLo), eyeCornerDark: uniform(ep.eyeCornerDark),
        eyeLidShadowLo: uniform(ep.eyeLidShadowLo), eyeLidShadowHi: uniform(ep.eyeLidShadowHi), eyeLidShadow: uniform(ep.eyeLidShadow),
        eyeTopShadowLo: uniform(ep.eyeTopShadowLo), eyeTopShadowHi: uniform(ep.eyeTopShadowHi), eyeTopShadow: uniform(ep.eyeTopShadow),
        eyeClearcoat: uniform(ep.eyeClearcoat), eyeSpec: uniform(ep.eyeSpec), eyeRoughness: uniform(ep.eyeRoughness),
        tearOpacity: uniform(ep.tearOpacity),
        cornerXScale: uniform(ep.cornerXScale), cornerYOff: uniform(ep.cornerYOff),
        cornerRadOut: uniform(ep.cornerRadOut), cornerRadIn: uniform(ep.cornerRadIn), cornerDark: uniform(ep.cornerDark),
        rimYOff: uniform(ep.rimYOff), rimCurve: uniform(ep.rimCurve),
        rimWidthOut: uniform(ep.rimWidthOut), rimWidthIn: uniform(ep.rimWidthIn), rimStrength: uniform(ep.rimStrength),
        ductX: uniform(ep.ductX), ductY: uniform(ep.ductY), ductStrength: uniform(ep.ductStrength),
        rimInwardHi: uniform(ep.rimInwardHi), rimInwardLo: uniform(ep.rimInwardLo),
        rimTint: uniform(new THREE.Vector3(ep.rimTintR, ep.rimTintG, ep.rimTintB)),
        upperLinerY: uniform(ep.upperLinerY), upperLinerCurve: uniform(ep.upperLinerCurve),
        upperLinerWidth: uniform(ep.upperLinerWidth), upperLinerDark: uniform(ep.upperLinerDark),
        upperLinerOuterBias: uniform(ep.upperLinerOuterBias),
        lashColor: uniform(srgb(ep.lashR, ep.lashG, ep.lashB)),
        lashDensityUpper: uniform(ep.lashDensityUpper), lashDensityLower: uniform(ep.lashDensityLower), lashLowerWarp: uniform(ep.lashLowerWarp),
        lashWidthRoot: uniform(ep.lashWidthRoot), lashWidthTip: uniform(ep.lashWidthTip), lashLowerWidthScale: uniform(ep.lashLowerWidthScale),
        lashLowerTipScale: uniform(ep.lashLowerTipScale), lashLowerAlpha: uniform(ep.lashLowerAlpha), lashAlpha: uniform(ep.lashAlpha),
        lashRndLo: uniform(ep.lashRndLo), lashRndHi: uniform(ep.lashRndHi),
        lashLowerDuctLo: uniform(ep.lashLowerDuctLo), lashLowerDuctHi: uniform(ep.lashLowerDuctHi),
        lashLowerCutHi: uniform(ep.lashLowerCutHi), lashLowerCutLo: uniform(ep.lashLowerCutLo), lashLowerStrandVar: uniform(ep.lashLowerStrandVar),
      };
      // The photo's iris, lashes and crease are painted on the lids, and smear as a
      // lid slides over the eye. Each lid returns to the rig's own skin as it closes.
      const coverage = this.man.eyes.c.map((center, k) => {
        const d = rest.sub(vec3(...center)), y = d.y.div(mix(float(.012), float(.0145), smoothstep(-.004, .004, d.y)));
        const lid = smoothstep(1.3, .9, length(vec2(d.x.div(.022), y))).mul(smoothstep(-.01, .002, d.z));
        return lid.mul(smoothstep(0, .45, k ? this.uShut.y : this.uShut.x)).oneMinus();
      });
      albedo = mix(skin.rgb.mul(this.skinTone.lid), face.rgb, face.a.mul(coverage[0]).mul(coverage[1]));
      // Feather the shadow from the lash roots across the outer canthus.
      for (const [k, center] of this.man.eyes.c.entries()) {
        const shut = smoothstep(.2, 1, k ? this.uShut.y : this.uShut.x);
        const corner = rest.sub(vec3(float(center[0]).mul(eu.cornerXScale), float(center[1]).add(eu.cornerYOff), float(center[2] + .011)));
        const shadow = smoothstep(eu.cornerRadOut, eu.cornerRadIn, length(corner.mul(vec3(.85, 1.25, 1)))).mul(shut.mul(-.55).add(1));
        albedo = albedo.mul(shadow.mul(eu.cornerDark.negate()).add(1));
        // Warm the lower waterline and tear duct, fading into adjacent skin.
        const local = rest.sub(vec3(...center));
        const inward = local.x.mul(-Math.sign(center[0]));
        const rim = smoothstep(eu.rimWidthOut, eu.rimWidthIn, abs(local.y.add(eu.rimYOff).sub(local.x.mul(local.x).mul(eu.rimCurve))));
        const duct = smoothstep(.005, .001, length(vec2(inward.sub(eu.ductX), local.y.add(eu.ductY))));
        const tint = rim.mul(eu.rimStrength).add(duct.mul(eu.ductStrength)).mul(smoothstep(eu.rimInwardHi, eu.rimInwardLo, abs(inward))).mul(smoothstep(.008, .013, local.z)).mul(shut.oneMinus());
        albedo = albedo.mul(mix(vec3(1), eu.rimTint, clamp(tint, 0, 1)));
        // Optional subtle upper lashline / eyeliner root darkening along the upper lid arch.
        const outward = local.x.mul(Math.sign(center[0]));
        const upperArch = eu.upperLinerY.sub(local.x.mul(local.x).mul(eu.upperLinerCurve));
        const upperBand = smoothstep(eu.upperLinerWidth, float(.0005), abs(local.y.sub(upperArch)));
        const upperSpan = smoothstep(.019, .013, abs(inward)).mul(smoothstep(.008, .013, local.z)).mul(shut.mul(-.55).add(1));
        const outerBias = mix(float(1), smoothstep(-.012, .012, outward), eu.upperLinerOuterBias);
        albedo = albedo.mul(upperBand.mul(upperSpan).mul(outerBias).mul(eu.upperLinerDark.negate()).add(1));
      }
    }
    // Her photo covers only the middle of the face. Carry the freckles on over the outer cheeks, as on her sheet.
    if (face) {
      const off = abs(rest.x), flank = smoothstep(.034, .048, off).mul(smoothstep(.070, .082, off).oneMinus()).mul(smoothstep(1.545, 1.575, rest.y)).mul(smoothstep(1.648, 1.672, rest.y).oneMinus()).mul(smoothstep(0, .02, rest.z));
      const spots = smoothstep(.22, .50, mx_noise_float(rest.mul(440))).add(smoothstep(.34, .60, mx_noise_float(rest.mul(270).add(7.3)))).mul(mx_noise_float(rest.mul(90)).mul(.5).add(.9));
      albedo = albedo.mul(mix(vec3(1), vec3(.88, .69, .55), clamp(spots, 0, 1).mul(flank).mul(.75)));
    }
    M.skin = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, specularIntensity: .62, ior: 1.42 });
    // the soft plane under her jaw turns away from the light, which is what draws the chin
    const under = smoothstep(-.15, -.75, normalLocal.y).mul(smoothstep(1.556, 1.535, rest.y)), neck = smoothstep(1.475, 1.53, rest.y).mul(smoothstep(.092, .066, rest.z)).mul(smoothstep(1.575, 1.55, rest.y));
    const base = smoothstep(1.535, 1.492, rest.y);   // the painted neck melts into the body's own colour
    M.skin.colorNode = vec4(mix(albedo, color(0xbd8a77).mul(this.skinTone.body), base).mul(mix(vec3(1), vec3(.62, .50, .46), max(under, neck.mul(.25)))), 1); M.skin.roughnessNode = dat.r; M.skin.emissiveNode = glow(albedo, dat.b.mul(base.oneMinus()));
    const collar = smoothstep(1.524, 1.504, rest.y);   // below this the head is drawn exactly as the body
    this.skinBump = uniform((face ? this.profileParams.skinBump : .34) / 1000);
    // nor on the neck, where the paint is stretched and the bump drew dotted specks (#68)
    const throatSkin = smoothstep(1.575, 1.545, rest.y).mul(smoothstep(.092, .066, rest.z));
    M.skin.normalNode = bump(dat.g, max(collar, throatSkin).oneMinus().mul(this.skinBump));
    M.skin.clearcoat = .22; M.skin.clearcoatRoughnessNode = dat.r.mul(.75);
    // how much open sky each point sees at rest, measured when the model was built
    const ao = attribute('ao', 'float'), shut = (m, k = .55) => { m.aoNode = ao; const c = m.colorNode; m.colorNode = vec4(c.rgb.mul(mix(float(1 - k), float(1), smoothstep(.0, .62, ao))), 1); };
    const tone = mx_noise_float(rest.mul(24)).mul(.5).add(mx_noise_float(rest.mul(70)).mul(.25));
    const fk = smoothstep(.62, .80, mx_noise_float(rest.mul(330))).mul(smoothstep(1.2, 1.36, rest.y)).mul(.30);
    // same base colour as the painted head where the two meet
    const bodyCol = mix(mix(color(0xbd8a77), color(0xb07c68), clamp(tone.mul(.5).add(.12), 0, .5).mul(smoothstep(1.50, 1.44, rest.y))), color(0xb07a58), fk.mul(smoothstep(1.50, 1.46, rest.y))).mul(this.skinTone.body);
    // her navel, between the tank and the shorts: the body mesh is far too coarse to hold it, so it is drawn as
    // a height field for the light (a small upright hollow, a soft fold over it) with a little shade inside
    const navel = vec2(rest.x.div(.0048), rest.y.sub(NAVEL_Y).div(.0078)), bellyFront = smoothstep(.06, .09, rest.z);
    const pit = exp(dot(navel, navel).pow(2).negate()).mul(bellyFront);
    const hood = exp(dot(navel.sub(vec2(0, 1.15)).mul(vec2(.75, 1.9)), navel.sub(vec2(0, 1.15)).mul(vec2(.75, 1.9))).negate()).mul(bellyFront);
    const hollow = mix(vec3(1), vec3(.66, .54, .50), pit.mul(smoothstep(-.9, .6, navel.y).mul(.55).add(.45)));
    M.body = new THREE.MeshPhysicalNodeMaterial({ roughness: .5, specularIntensity: .62, ior: 1.42 });
    M.body.colorNode = bodyCol.mul(hollow); M.body.emissiveNode = glow(bodyCol.mul(hollow), float(0));
    // her collarbones and the notch between them, traced on the sheet portrait, as a height field like the navel
    const boneAt = abs(rest.x), sideOut = max(boneAt.sub(.016), 0), dy = rest.y.sub(float(1.4885).sub(sideOut.mul(.22)).add(sideOut.mul(sideOut).mul(2.2)));
    const bell = v => exp(v.mul(v).negate());
    const here = smoothstep(-.005, .035, rest.z).mul(smoothstep(.112, .140, boneAt).oneMinus()).mul(smoothstep(1.404, 1.417, rest.y)).mul(smoothstep(1.494, 1.502, rest.y).oneMinus());
    const span = smoothstep(.010, .024, boneAt), crease = bell(dy.add(.0095).div(.0080)).mul(span).mul(here);
    const notch = bell(length(vec2(rest.x.div(.0105), rest.y.sub(1.489).div(.0085))));
    const collarbone = bell(dy.div(.0095)).mul(.0019).mul(span).sub(crease.mul(.0006)).sub(notch.mul(.0011)).mul(here);
    const chestShade = mix(vec3(1), vec3(.93, .89, .87), clamp(crease.add(notch.mul(here).mul(.5)), 0, 1));
    M.body.normalNode = bump(hood.mul(.0006).sub(pit.mul(.0022)).add(this.maps.chest ? collarbone.mul(.4).add(mx_noise_float(rest.mul(650)).mul(.000045)) : collarbone), float(1));
    // ?chest=photo: her sheet's own chest instead, as its ratio to its broad tone (128 = no change), thrown onto
    // the body as the sheet camera sees it.
    let chestPaint = chestShade;
    if (this.maps.chest) {
      // rest position to sheet pixel, read off a render banded by rest height and width
      const px = rest.x.mul(2650).add(472), py = float(1.5).sub(rest.y).mul(2825).add(871).sub(rest.x.mul(rest.x).mul(5200));
      const sheet = texture(this.maps.chest, vec2(px.sub(230).div(460), py.sub(760).div(320).oneMinus())).rgb.mul(255 / 128);
      const on = smoothstep(.015, .04, rest.z).mul(smoothstep(1.494, 1.502, rest.y).oneMinus()).mul(smoothstep(.10, .13, abs(rest.x)).oneMinus());
      chestPaint = mix(vec3(1), sheet, on);
    }
    M.body.colorNode = M.body.colorNode.mul(chestPaint);
    M.skin.colorNode = vec4(mix(M.skin.colorNode.rgb, bodyCol, collar), 1);
    M.skin.roughnessNode = mix(dat.r, float(.5), collar);
    M.skin.clearcoatNode = collar.oneMinus().mul(.22);
    M.skin.emissiveNode = glow(mix(albedo, bodyCol, collar), dat.b.mul(base.oneMinus()));
    if (face) {
      const away = clamp(dot(normalize(positionView.negate()), normalView), 0, 1).oneMinus(), outer = max(smoothstep(.028, .055, abs(rest.x)), smoothstep(1.565, 1.54, rest.y));   // the front plane keeps the portrait's own shading
      const flash = k => exp(this.skinTone.falloff.mul(away).mul(k).negate());
      M.skin.colorNode = vec4(M.skin.colorNode.rgb.mul(flash(outer)), 1); M.body.colorNode = bodyCol.mul(hollow).mul(chestPaint).mul(flash(float(1)));
    }
    // The grain and mottling of her sheet's chest, laid over all the skin below the face from three sides at rest,
    // at two sizes so the tile doesn't show, with a little uneven warmth on top.
    if (this.maps.grain) {
      // (the body already uses all eight vertex buffers, so the rest normal comes from the screen derivatives)
      const n = abs(normalize(cross(dFdx(rest), dFdy(rest)))), w0 = n.mul(n).mul(n).mul(n), w = w0.div(w0.x.add(w0.y).add(w0.z).add(1e-5));
      const tri = (size, shift) => { const q = rest.div(size).add(shift), at = uvq => texture(this.maps.grain, uvq).rgb.mul(255 / 128).sub(1); return at(q.zy).mul(w.x).add(at(q.xz).mul(w.y)).add(at(q.xy).mul(w.z)); };
      const detail = tri(float(.09), float(0)).add(tri(float(.217), float(.37)).mul(.7));
      const warm = clamp(mx_noise_float(rest.mul(70)).add(mx_noise_float(rest.mul(190)).mul(.6)), 0, 1), shade = mx_noise_float(rest.mul(38).add(3.1));
      const skinPaint = amount => detail.mul(amount.mul(1.5)).add(1).mul(mix(vec3(1), vec3(1.035, .955, .925), warm.mul(amount))).mul(shade.mul(amount).mul(.035).add(1));
      const chestOn = smoothstep(.015, .04, rest.z).mul(smoothstep(1.40, 1.43, rest.y)).mul(smoothstep(1.494, 1.502, rest.y).oneMinus()).mul(smoothstep(.07, .10, abs(rest.x)).oneMinus());
      M.body.colorNode = M.body.colorNode.mul(skinPaint(chestOn.mul(-.55).add(1)));
      M.skin.colorNode = vec4(M.skin.colorNode.rgb.mul(skinPaint(smoothstep(1.535, 1.575, rest.y).oneMinus())), 1);
    }
    const mouthDark = smoothstep(.035, .085, positionLocal.z);   // the throat falls into shadow
    M.mouth = new THREE.MeshPhysicalNodeMaterial({ color: 0x7c2f2c, roughness: .42, side: THREE.DoubleSide });
    M.mouth.colorNode = color(0x7c2f2c).mul(smoothstep(.10, .145, rest.z).mul(.9).add(.06));
    M.gums = new THREE.MeshPhysicalNodeMaterial({ roughness: .28 }); M.gums.colorNode = color(0xb65a56).mul(smoothstep(.085, .145, rest.z).mul(.85).add(.12));
    M.teeth = new THREE.MeshPhysicalNodeMaterial({ roughness: .22, clearcoat: .4, clearcoatRoughness: .15 }); M.teeth.colorNode = color(0xeee6da).mul(smoothstep(.098, .142, rest.z).mul(.78).add(.12));
    M.sock = new THREE.MeshStandardNodeMaterial({ color: 0x8a4a42, roughness: .6, side: THREE.DoubleSide });
    // eyes, drawn in the eyeball's own space (looks down +Z)
    const e = attribute('rest', 'vec3').div(this.man.eyes.r), r = length(e.xy), a = e.y.atan(e.x);
    const R = face ? eu.irisRadius : float(.425), ir = r.div(R);
    const fib = mx_noise_float(vec3(cos(a).mul(9), sin(a).mul(9), ir.mul(1.3))).mul(.5).add(mx_noise_float(vec3(cos(a).mul(24), sin(a).mul(24), ir.mul(2.2))).mul(.4)).add(.5);
    let iris = mix(color(0x26365f), color(0x7d98c8), clamp(fib, 0, 1).mul(smoothstep(.25, .75, ir)));
    iris = mix(iris, color(0xa89a78), smoothstep(.62, .34, ir).mul(.42));
    iris = iris.mul(smoothstep(1.02, .80, ir).mul(.85).add(.15));
    if (face) {
      const fibers = clamp(fib, 0, 1).mul(smoothstep(eu.irisFiberLo, eu.irisFiberHi, ir));
      iris = mix(eu.irisBase, eu.irisLight, fibers);
      iris = mix(iris, eu.irisRing, smoothstep(eu.irisRingStart, float(1), ir));
      iris = iris.mul(smoothstep(.05, -.35, e.y).mul(eu.irisLowerGlow).add(1));
    }
    const vein = smoothstep(.45, .8, mx_noise_float(vec3(e.x.mul(5), e.y.mul(22), e.z.mul(5)))).mul(smoothstep(.45, .95, abs(e.x))).mul(.25);
    let sclera = mix(color(0xb3a7a4), color(0x9c6c66), smoothstep(.55, 1., abs(e.x)).mul(.5).add(vein));
    if (face) sclera = mix(eu.scleraBase, eu.scleraCorner, smoothstep(eu.scleraCornerLo, float(.95), abs(e.x)).add(vein));
    const front = smoothstep(0, .2, e.z);
    let ec = mix(sclera, iris, smoothstep(face ? eu.irisEdgeOut : float(1.03), face ? eu.irisEdgeIn : float(.95), ir).mul(front));
    ec = mix(ec, face ? eu.pupil : color(0x050506), smoothstep(face ? eu.pupilOut : float(.36), face ? eu.pupilIn : float(.32), ir).mul(front));
    M.eye = new THREE.MeshPhysicalNodeMaterial({ roughness: .32, clearcoat: 1, clearcoatRoughness: .02, specularIntensity: .5 });
    // the upper lid shades the ball
    this.uLid = uniform(.36);
    M.eye.colorNode = ec.mul(smoothstep(this.uLid, this.uLid.sub(.42), e.y).mul(.74).add(.26)).mul(smoothstep(-.75, -.35, e.y).mul(.25).add(.75));
    if (face) {
      // Soften the transition from the photographed lids to the rotating eyes.
      const corners = smoothstep(eu.eyeCornerLo, float(.95), abs(e.x));
      const lidShadow = smoothstep(eu.eyeLidShadowLo, eu.eyeLidShadowHi, e.y);
      M.eye.colorNode = M.eye.colorNode.mul(eu.eyeTint)
        .mul(corners.mul(eu.eyeCornerDark.negate()).add(1)).mul(lidShadow.mul(eu.eyeLidShadow.negate()).add(1))
        .mul(smoothstep(eu.eyeTopShadowLo, eu.eyeTopShadowHi, e.y).mul(eu.eyeTopShadow.negate()).add(1));
      M.eye.clearcoatNode = eu.eyeClearcoat;
      M.eye.specularIntensityNode = eu.eyeSpec;
      M.eye.roughnessNode = eu.eyeRoughness;
    }
    M.tear = new THREE.MeshPhysicalNodeMaterial({ color: 0xffffff, roughness: .05, transparent: true, opacity: face ? .04 : .16, depthWrite: false });
    if (face) M.tear.opacityNode = eu.tearOpacity;
    M.occ = new THREE.MeshBasicNodeMaterial({ color: 0x2a0f0c, transparent: true, depthWrite: false }); M.occ.opacityNode = float(0);
    // lashes: hairs drawn along the strip, thinner once the lids meet and both rows overlap
    const lu = uv(), lowerRow = smoothstep(.51, .49, lu.y);
    const spacing = lu.x.mul(face ? eu.lashDensityLower : float(50)).add(sin(lu.x.mul(114)).mul(face ? eu.lashLowerWarp : float(.22)));
    const cell = face ? mix(lu.x.mul(eu.lashDensityUpper), spacing, lowerRow) : lu.x.mul(95), id = floor(cell), rnd = fract(sin(id.mul(12.9898)).mul(43758.5));
    M.lash = new THREE.MeshBasicNodeMaterial({ color: face ? 0x302521 : 0x171010, side: THREE.DoubleSide, transparent: true, depthWrite: false });
    if (face) M.lash.colorNode = eu.lashColor;
    const row6 = fract(lu.y.sub(.0005).mul(6)), tip = float(1).sub(row6), hx = abs(fract(cell.add(tip.mul(tip).mul(rnd.sub(.5)).mul(1.6))).sub(.5));
    const upper = smoothstep(.49, .51, lu.y);
    const wdBase = mix(face ? eu.lashWidthRoot : float(.21), face ? eu.lashWidthTip : float(.06), tip);
    const wd = face ? wdBase.mul(mix(eu.lashLowerWidthScale, float(1), upper)) : wdBase;
    M.lash.opacityNode = smoothstep(wd.add(fwidth(cell).mul(.6)), wd.sub(fwidth(cell).mul(.4)), hx).mul(smoothstep(rnd.mul(.3).add(.72), rnd.mul(.3).add(.5), tip.mul(mix(face ? eu.lashLowerTipScale : float(1.7), float(1), upper)))).mul(mix(face ? eu.lashLowerAlpha : float(.5), float(1), upper)).mul(smoothstep(.2, 1, mix(this.uShut.y, this.uShut.x, step(0, rest.x))).mul(-.55).add(1));
    if (face) {
      // Vary lower strand lengths independently of opacity, thinning near the duct.
      const strand = fract(sin(id.mul(7.13)).mul(18537.2));
      const lower = smoothstep(eu.lashLowerDuctLo, eu.lashLowerDuctHi, abs(rest.x)).mul(smoothstep(eu.lashLowerCutHi, eu.lashLowerCutLo, tip.sub(strand.mul(eu.lashLowerStrandVar))));
      M.lash.opacityNode = M.lash.opacityNode.mul(eu.lashAlpha).mul(smoothstep(eu.lashRndLo, eu.lashRndHi, rnd)).mul(mix(lower, float(1), upper));
    }
    // cloth
    const weave = (f) => sin(rest.x.mul(f)).mul(sin(rest.y.mul(f)));
    const calm = f => clamp(float(1.6).sub(fwidth(rest.x.mul(f)).add(fwidth(rest.y.mul(f)))), 0, 1);
    this.tint = { top: uniform(new THREE.Color(0xf0f5f8)), pants: uniform(new THREE.Color(0x17181b)), coat: uniform(new THREE.Color(0x59636b)), jacket: uniform(new THREE.Color(0x33465c)), trousers: uniform(new THREE.Color(0x8f897c)), base: uniform(new THREE.Color(0x8b8d93)), streak: uniform(new THREE.Color(0xd97757)), hair: uniform(new THREE.Color(0x110f12)) };
    const trim = attribute('trim', 'float');
    const heatherFine = p => mx_noise_float(p.mul(vec3(700, 500, 700))).mul(clamp(float(1.4).sub(length(fwidth(p)).mul(900)), 0, 1)).mul(.09).add(1);
    // the fuzz on cloth catches light where it turns away from you
    const nap = k => pow(float(1).sub(clamp(abs(dot(normalView, normalize(positionView))), 0, 1)), 3).mul(k).add(1);
    // her tank: fine upright ribs wound round her with the uv, flat binding at the neck and arms (trim < 1), a stitched hem
    const O = this.man.outfit ?? {}, fit = { rib_pitch: .0025, rib_shade: .10, rib_depth: .00011, top: 0xf0f5f8, pants: 0x17181b, shoes: 0xe4e3dc, sock: 0xeceef0, tank_hem: 1.185, ...O };
    for (const k of ['top', 'pants']) this.tint[k].value.set(fit[k]);
    const knit = (u, pitch) => { const p = u.mul(2 * Math.PI / pitch); return sin(p).add(sin(p.mul(2)).mul(.22)).mul(clamp(float(1.9).sub(fwidth(p).mul(.8)), 0, 1)); };
    const ribs = knit(uv().x, fit.rib_pitch), cross_ = knit(uv().y, fit.rib_pitch), bound = smoothstep(.96, 1.0, trim), up = rest.y.sub(fit.tank_hem);
    const line = (v, at, w) => { const e = fwidth(v).add(w); return smoothstep(e, float(0), abs(v.sub(at))).mul(clamp(float(w).div(fwidth(v).max(1e-5)).mul(2), .25, 1)); };
    const sewn = max(max(line(trim, 1.0, .06), line(trim, 1.16, .04).mul(.6)), max(line(up, .0150, .0006), line(up, .0125, .0005).mul(.6)).mul(bound)).mul(smoothstep(1.480, 1.440, rest.y));   // the two bindings meet on the strap: no seam there
    M.top = new THREE.MeshPhysicalNodeMaterial({ roughness: .92, specularIntensity: .35, side: THREE.DoubleSide });
    M.top.colorNode = this.tint.top.mul(mix(cross_.mul(.7), ribs, bound).mul(.5).sub(.5).mul(fit.rib_shade).add(1)).mul(sewn.mul(-.22).add(1));
    // no bump on the binding: it drew black specks along the edges
    M.top.normalNode = mix(normalView, bump(ribs.mul(fit.rib_depth).add(mx_noise_float(rest.mul(vec3(30, 13, 30))).mul(.0010)), float(1)), smoothstep(1.05, 1.2, trim)).normalize();
    this.uCoat = uniform(1); this.uJacket = uniform(0);
    const coatOn = this.uCoat.greaterThan(.5), jacketOn = this.uJacket.greaterThan(.5);
    // what either outer layer covers of the back and sides; the jacket stops at the waist
    const behind = abs(rest.x).greaterThan(mix(float(.098), float(.080), smoothstep(1.05, 1.3, rest.y))).or(rest.z.lessThan(.03));
    M.top.opacityNode = select(behind.and(coatOn).or(behind.or(abs(rest.x).greaterThan(.090)).and(rest.y.greaterThan(1.17)).and(jacketOn)).or(rest.y.lessThan(1.045)), float(0), float(1)); M.top.alphaTest = .5;
    const hd = this.bone.handL.rest, fo = this.bone.foreL.rest.clone().sub(hd).normalize(), along = abs(rest.x).sub(hd.x).mul(fo.x).add(rest.y.sub(hd.y).mul(fo.y)).add(rest.z.sub(hd.z).mul(fo.z));
    // her whole body is there; a garment hides the skin well inside it, only while it is worn
    const cloth = attribute('under', 'vec4'), extra = attribute('extra', 'vec4');
    const worn = this.uWorn = uniform(new THREE.Vector3(1, 1, 0)), feet = this.uFeet = uniform(new THREE.Vector2(1, 1));   // top, shorts, trousers; socks, shoes
    const hid = (field, on) => field.greaterThan(0).and(on.greaterThan(.5));
    const covered = hid(cloth.x, worn.x).or(hid(cloth.y, worn.y)).or(hid(extra.z, worn.z)).or(hid(extra.x, feet.x)).or(hid(extra.y, feet.y))
      .or(hid(cloth.z, worn.x.oneMinus())).or(hid(cloth.w, max(worn.y, worn.z).oneMinus()));
    const sleeve = abs(rest.x).greaterThan(.125).and(along.greaterThan(.035)).and(rest.y.greaterThan(1.09));   // without the height it cut a wedge out of each thigh
    const back = abs(rest.x).lessThan(.3).and(rest.z.lessThan(.0)).and(rest.y.greaterThan(1.1)).and(rest.y.lessThan(1.478));
    const side = abs(rest.x).greaterThan(.088).and(abs(rest.x).lessThan(.3)).and(rest.z.lessThan(.035)).and(rest.y.greaterThan(1.34));
    // the top of her shoulder outside the standing collar: the coat moves with other bone weights there, and Bow and Wave pushed skin through it (#49)
    const rim = length(vec2(rest.x.div(.083), rest.z.sub(.012).div(.080)));
    const shoulder = abs(rest.x).greaterThan(.07).and(rim.greaterThan(1.12)).and(abs(rest.x).lessThan(.3)).and(rest.y.greaterThan(1.44));
    const inCoat = sleeve.or(back).or(side).or(shoulder).and(coatOn);
    // the head mesh overlaps the body there, so it goes too, or it stands out through the collar as a wedge in Bow (#60)
    M.skin.opacityNode = select(shoulder.and(abs(rest.x).greaterThan(.084)).and(rest.y.lessThan(1.52)).and(coatOn), float(0), float(1)); M.skin.alphaTest = .5;
    const armpit = abs(rest.x).greaterThan(.10).and(abs(rest.x).lessThan(.21)).and(rest.y.greaterThan(1.22)).and(rest.y.lessThan(1.40));
    const inJacket = sleeve.and(abs(rest.x).greaterThan(.2)).or(back.and(rest.y.greaterThan(1.17)).and(rest.y.lessThan(1.44))).or(side).or(armpit).and(jacketOn);
    M.body.opacityNode = select(covered.or(inCoat).or(inJacket), float(0), float(1)); M.body.alphaTest = .5;
    M.base = new THREE.MeshPhysicalNodeMaterial({ roughness: .85, specularIntensity: .4, side: THREE.DoubleSide });
    M.pants = new THREE.MeshPhysicalNodeMaterial({ roughness: .82, specularIntensity: .5, side: THREE.DoubleSide });
    // black stretch shorts: matt jersey, a narrow turned edge, one seam down the front and back
    const mid = smoothstep(.0011, .0002, abs(rest.x)).mul(smoothstep(.0012, .0004, fwidth(rest.x)));
    M.pants.opacityNode = select(rest.z.lessThan(-.005).and(this.uCoat.greaterThan(.5)), float(0), float(1)); M.pants.alphaTest = .5;
    M.pants.colorNode = this.tint.pants.mul(nap(.7)).mul(float(1).sub(max(mid.mul(.4), line(trim, 1.0, .05).mul(.35))));
    M.pants.normalNode = mix(normalView, bump(weave(2600).mul(calm(2600)).mul(.00004).add(mx_noise_float(rest.mul(vec3(13, 30, 13))).mul(.0011)), float(1)), smoothstep(.95, 1.1, trim)).normalize();
    // straight cotton trousers, cut like the shorts
    M.trousers = M.pants.clone();
    M.trousers.opacityNode = select(rest.z.lessThan(-.02).and(rest.y.greaterThan(.86)).or(abs(rest.x).greaterThan(.09).and(rest.y.greaterThan(.99))).and(coatOn), float(0), float(1));
    M.trousers.colorNode = this.tint.trousers.mul(nap(.5)).mul(heatherFine(rest)).mul(float(1).sub(max(mid.mul(.4), line(trim, 1.0, .05).mul(.35))));
    // cropped cotton jacket with a darker ribbed band on each edge (trim 1); no bump on the band, which would speckle it
    M.jacket = new THREE.MeshPhysicalNodeMaterial({ roughness: .86, specularIntensity: .4, side: THREE.DoubleSide });
    const band = smoothstep(.4, .6, trim);
    M.jacket.colorNode = this.tint.jacket.mul(heatherFine(rest)).mul(band.mul(-.25).add(1)).mul(select(faceDirection.greaterThan(0), float(1), float(.5)));
    M.jacket.normalNode = mix(bump(mx_noise_float(rest.mul(vec3(24, 14, 24))).mul(.0024), float(1)), normalView, band).normalize();
    M.coat = new THREE.MeshPhysicalNodeMaterial({ roughness: .9, side: THREE.DoubleSide });
    // wool twill: diagonal yarns, a little uneven in colour, edges stitched
    const face2 = normalLocal.mul(normalLocal), yarn = (u, v) => { const p = u.mul(1500).add(v.mul(1700)); return sin(p).mul(clamp(float(1.5).sub(fwidth(p).mul(1.3)), 0, 1)); };
    const twill = yarn(rest.x, rest.y).mul(face2.z).add(yarn(rest.z, rest.y).mul(face2.x)).add(yarn(rest.x, rest.z).mul(face2.y)), far = clamp(float(1.4).sub(length(fwidth(rest)).mul(900)), 0, 1);
    const heather = mx_noise_float(rest.mul(vec3(900, 260, 900))).mul(far).mul(.10).add(mx_noise_float(rest.mul(vec3(40, 22, 40))).mul(.05)).add(1);
    const horn = select(trim.greaterThan(3.5), float(1), float(0)), wool = this.tint.coat.mul(heather.add(twill.mul(.07))).mul(nap(.55));
    const stitch = line(trim, 2.12, .025).mul(select(trim.greaterThan(2.7), float(0), float(1)));   // smoothed by pixel size: a hard edge drew it as dark dots (#57)
    M.coat.colorNode = mix(wool.mul(stitch.mul(-.35).add(1)), color(0x1a1412), horn).mul(select(faceDirection.greaterThan(0), float(1), float(.45))); M.coat.roughnessNode = mix(float(.9), float(.28), horn);
    const seam = smoothstep(.0016, .0, abs(rest.x)).mul(smoothstep(.0, -.02, rest.z));
    M.coat.normalNode = bump(mx_noise_float(rest.mul(vec3(22, 10, 22))).mul(.0011).add(twill.mul(.00009)).sub(seam.mul(.0012)), float(1));
    M.skirt = M.coat.clone();
    M.skirt.colorNode = M.coat.colorNode.mul(.98); M.skirt.normalNode = bump(mx_noise_float(rest.mul(vec3(26, 14, 26))).mul(.0006).add(twill.mul(.00007)), float(1));
    // off-white leather sneakers on a rubber sole, cotton laces, ribbed socks (tags 0 to 3)
    M.shoes = new THREE.MeshPhysicalNodeMaterial({ roughness: .55, side: THREE.DoubleSide });
    const isSock = trim.greaterThan(2.5), kSock = knit(uv().x, .0030);
    M.shoes.colorNode = select(isSock, color(fit.sock).mul(kSock.mul(.5).sub(.5).mul(.16).add(1)), color(fit.shoes).mul(select(trim.greaterThan(1.5), float(1.06), select(trim.greaterThan(.5), float(.97), float(1)))));
    M.shoes.roughnessNode = select(isSock, float(.93), select(trim.greaterThan(1.5), float(.85), select(trim.greaterThan(.5), float(.62), float(.46))));
    M.shoes.normalNode = mix(normalView, bump(kSock.mul(.00012), float(1)), smoothstep(2.4, 2.6, trim)).normalize();
    M.clay = new THREE.MeshPhysicalNodeMaterial({ roughness: .3, clearcoat: .8, clearcoatRoughness: .12 }); M.clay.colorNode = color(face ? 0xdc6a2c : 0xf08a1c); if (face) { M.clay.roughness = .55; M.clay.clearcoat = .15; }
    // contact shadows on her skin: the clothed set by height while that garment is worn, the bare set otherwise
    const tankAt = smoothstep(1.13, 1.19, rest.y), shoeAt = smoothstep(.36, .30, rest.y);
    const clothed = mix(mix(max(worn.y, worn.z), worn.x, tankAt), max(feet.x, feet.y), shoeAt);
    M.body.aoNode = mix(extra.w, ao, clothed);
    M.body.colorNode = vec4(M.body.colorNode.rgb.mul(mix(float(.62), float(1), smoothstep(.0, .62, M.body.aoNode))), 1);
    M.base.aoNode = ao; M.base.colorNode = this.tint.base.mul(mix(float(.55), float(1), smoothstep(.0, .62, ao)));
    for (const m of [M.skin, M.top, M.pants, M.trousers, M.shoes]) shut(m, m === M.skin ? .38 : .55); shut(M.coat, .5); shut(M.jacket, .5); shut(M.mouth, .3); shut(M.gums, .3); shut(M.teeth, .3);
  }

  makeMeshes() {
    const M = this.mat;
    this.skinned('h_skin', M.skin); this.skinned('body', M.body);
    this.skinned('h_mouth', M.mouth, { cast: false }); this.skinned('h_sock', M.sock, { cast: false });
    this.skinned('h_gums', M.gums, { cast: false }); this.skinned('h_teeth', M.teeth, { cast: false });
    this.skinned('h_tear', M.tear, { cast: false, receive: false });
    this.skinned('h_lash', M.lash, { cast: false, receive: false });
    this.skinned('bra', M.base, { cast: false }); this.skinned('briefs', M.base, { cast: false }); this.skinned('top', M.top, { cast: false }); this.skinned('pants', M.pants); this.skinned('shoes', M.shoes); this.skinned('socks', M.shoes); this.skinned('footsocks', M.shoes); this.skinned('coat', M.coat);
    this.skinned('trousers', M.trousers).visible = false; this.skinned('jacket', M.jacket).visible = false;
    this.joinNeck();
    // eyeballs turn about their own centres
    this.eyes = ['L', 'R'].map((s, k) => {
      const c = this.man.eyes.c[k], p = this.arr('h_eye' + s + '.p').slice();
      for (let i = 0; i < p.length; i += 3) { p[i] -= c[0]; p[i + 1] -= c[1]; p[i + 2] -= c[2]; }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('rest', new THREE.BufferAttribute(p.slice(), 3));
      g.setIndex(new THREE.BufferAttribute(this.arr('h_eye' + s + '.i'), 1)); g.computeVertexNormals();
      const m = new THREE.Mesh(g, M.eye), h = this.bone.head.rest; m.position.set(c[0] - h.x, c[1] - h.y, c[2] - h.z); m.receiveShadow = true;
      this.bone.head.add(m); this.parts['eye' + s] = m; return m;
    });
  }

  // ------------------------------------------------------------------ face
  makeFace() {
    const n = this.man.nHead, base = new Float32Array(n * 3);
    this.faceMeshes = ['h_skin', 'h_mouth', 'h_sock', 'h_gums', 'h_teeth', 'h_tear', 'h_lash'].map(k => {
      const src = this.arr(k + '.src'), p = this.arr(k + '.p');
      for (let i = 0; i < src.length; i++) for (let c = 0; c < 3; c++) base[src[i] * 3 + c] = p[i * 3 + c];
      return { src, geo: this.parts[k].geometry, name: k };
    });
    if (this.maps.face) {
      this.fitPhotoProfile(base);
      this.fitted = base.slice();
      this.fitSideOutline(base);
    } else this.fitted = base.slice();
    shapeLowerFace(base, this.lowerFaceParams);
    fitNeck(base, this.maps.face);
    this.neck0 = this.arr('h_skin.neck'); this.neckN0 = this.arr('h_skin.nn'); const split = this.neck0.length; this.neck = new Float32Array(split); this.neckN = new Int16Array(split * 3);
    this.joinNeckHead(base);
    this.base = base; this.cur = base.slice(); this.shapes = {};
    for (const [name, mx, len] of this.man.shapes) this.shapes[name] = { i: this.arr('x_' + name + '.i'), d: this.arr('x_' + name + '.d'), k: mx / 32767, len };
    // merged triangles for normals that ignore uv seams
    const s = this.arr('h_skin.src'), idx = this.arr('h_skin.i'); this.skinTri = Uint32Array.from(idx, i => s[i]);
    this.nrm = new Float32Array(n * 3);
    // vertices each lid moves: they must ride over the eyeball, not through it
    const lashSrc = new Set(this.arr('h_lash.src'));
    this.lids = ['L', 'R'].map((q, k) => { const b = this.shapes['eyeBlink_' + q], c = this.man.eyes.c[k]; return { c, v: Array.from(b.i).filter(i => base[i * 3 + 2] > c[2] - .002 && Math.hypot(base[i * 3] - c[0], base[i * 3 + 1] - c[1]) < .026).map(i => [i, lashSrc.has(i) ? .0006 : .0003]) }; });
    this.applied = null; this.morph({});
  }

  fitPhotoProfile(base) {
    // The front silhouette is widest relative to the portrait at the jaw
    // angles. Taper the correction into the chin, cheeks and neck.
    for (let i = 0; i < base.length; i += 3) {
      const x = base[i], y = base[i + 1], z = base[i + 2];
      // Side portrait: soften the convex bridge and define the tip. Fade
      // laterally into the cheeks so the nostril wings keep their width.
      const ridge = smooth(.019, .003, Math.abs(x)) * smooth(.112, .13, z);
      const bridge = Math.exp(-(((y - 1.662) / .014) ** 2));
      const tip = Math.exp(-(((y - 1.634) / .007) ** 2));
      base[i + 2] += ridge * (.0044 * tip - .008 * bridge);
      const side = smooth(.038, .059, Math.abs(x));
      const jaw = smooth(1.538, 1.572, y) * smooth(1.645, 1.59, y);
      const front = smooth(.015, .054, z);
      base[i] += (x < 0 ? .0025 : -.0039) * side * jaw * front;

      // Taper the cheek toward the mouth, leaving the eye sockets and
      // outer temples in place. Most of the correction is in depth.
      const width = Math.abs(x);
      const cheek = smooth(.037, .057, width) * smooth(.067, .091, z)
        * smooth(1.59, 1.64, y) * smooth(1.674, 1.651, y);
      base[i] -= Math.sign(x) * .0014 * cheek;
      base[i + 2] -= .004 * cheek;
      const chin = smooth(.041, .019, Math.abs(x)) * smooth(1.568, 1.55, y) * smooth(.08, .11, z);
      base[i] -= .0008 * chin;
      const corner = Math.exp(-(((Math.abs(x) - .019) / .008) ** 2));
      base[i + 1] += (.0006 + .0012 * corner) * chin;
      // Retract the chin pad gradually below the lower lip.
      const pad = smooth(.04, .012, Math.abs(x)) * smooth(1.585, 1.563, y) * smooth(.07, .112, z);
      base[i + 2] -= (.002 - .0017 * Math.exp(-(((y - 1.566) / .009) ** 2))) * pad;
      base[i + 1] -= .001 * chin;

      // Blend the low central ridge into a continuous slope under the chin.
      // The soft lower bound preserves curvature across the jaw.
      const underside = smooth(.049, .02, Math.abs(x)) * smooth(.069, .078, z) * smooth(.123, .11, z);
      if (underside > 0) {
        const slope = 1.547 + .004 * smooth(.11, .077, z);
        const lift = slope - base[i + 1];
        base[i + 1] += underside * .5 * (lift + Math.hypot(lift, .0012));
      }
      // Round the jaw on either side of the chin without lifting the throat.
      const jawCurve = smooth(.008, .027, width) * smooth(.054, .032, width)
        * smooth(.072, .098, z) * smooth(1.594, 1.562, y);
      base[i + 1] += .0003 * jawCurve;
      base[i + 2] -= .0006 * jawCurve;

      // Compress the lip border toward the closed seam, preserving the
      // opening and carrying the inner mouth with the moving corners.
      const seam = 1.596 - .002 * smooth(.006, .026, Math.abs(x));
      const height = y - seam;
      const lip = smooth(.041, .024, Math.abs(x)) * smooth(.028, .014, Math.abs(height)) * smooth(.102, .12, z);
      base[i] -= .0018 * smooth(0, .025, x) * lip;
      base[i + 1] -= height * .105 * lip;
      const upperLip = smooth(1.58, 1.607, y) * smooth(1.624, 1.614, y);
      base[i + 2] -= .0018 * upperLip * smooth(.029, .008, Math.abs(x)) * smooth(.107, .128, z);
    }
  }

  // Slide a rest-space point in depth along its sight line from the portrait's
  // camera, so the side view changes while the front view stays where it is.
  slide(p, i, dz) {
    const eye = this.man.cam.pos, k = dz / (p[i + 2] - eye[2]);
    p[i] += (p[i] - eye[0]) * k; p[i + 1] += (p[i + 1] - eye[1]) * k; p[i + 2] += dz;
  }

  fitSideOutline(base) {
    const { depth, under, mouthCorner } = this.profileParams;
    const full = PROFILE_WIDTH.map(w => w[1]), gone = PROFILE_WIDTH.map(w => w[2]), at = PROFILE_WIDTH.map(w => w[0]);
    for (let i = 0; i < base.length; i += 3) {
      const width = Math.abs(base[i]), y = base[i + 1], z = base[i + 2];
      if (y < 1.53 || y > 1.76 || z < .05 || width > .06) continue;
      const low = smooth(1.590, 1.572, y);
      const front = smooth(.098 - .03 * low, .113 - .005 * low, z) * smooth(1.76, 1.72, y);
      let dz = curve(PROFILE_Y, depth, y) * smooth(curve(at, gone, y), curve(at, full, y), width) * front;
      // the corners of the mouth wrap round the teeth
      dz -= mouthCorner * smooth(.010, .022, width) * smooth(.044, .027, width) * Math.exp(-(((y - 1.597) / .013) ** 2)) * smooth(.07, .10, z);
      base[i + 1] += curve(PROFILE_Z, under, z) / 1000 * smooth(1.574, 1.558, y) * smooth(.052, .022, width) * smooth(.060, .076, z);
      this.slide(base, i, dz / 1000);
    }
  }

  setProfileParams(patch = {}) {
    if (!this.maps?.face) return;
    Object.assign(this.profileParams, structuredClone(patch));
    this.skinBump.value = this.profileParams.skinBump / 1000;
    this.reshape();
  }

  setLowerFaceParams(patch = {}) {
    Object.assign(this.lowerFaceParams, patch);
    this.reshape();
  }

  reshape() {
    const base = this.fitted.slice();
    if (this.maps.face) this.fitSideOutline(base);
    shapeLowerFace(base, this.lowerFaceParams); fitNeck(base, this.maps.face); this.joinNeckHead(base);
    this.base = base; this.applied = null; this.face(0);
    if (this.hairBuffer) {
      this.hairBuffer.array.set(this.hairRest()); this.hairBuffer.needsUpdate = true;
      this.renderer.compute(this.hairInit);
    }
    this.root.updateMatrixWorld(true);
  }

  morph(w) {
    const key = Object.entries(w).filter(([, v]) => Math.abs(v) > .002).map(([k, v]) => k + v.toFixed(3)).join();
    if (key === this.applied) return; this.applied = key;
    const cur = this.cur; cur.set(this.base);
    for (const k in w) {
      const v = w[k], s = this.shapes[k]; if (!s || Math.abs(v) < .002) continue;
      const f = v * s.k, d = s.d;
      for (let j = 0, i = s.i; j < i.length; j++) { const o = i[j] * 3, q = j * 3; cur[o] += d[q] * f; cur[o + 1] += d[q + 1] * f; cur[o + 2] += d[q + 2] * f; }
    }
    const R = this.man.eyes.r;
    for (const { c, v } of this.lids) for (const [i, gap] of v) {
      const o = i * 3;
      let z = cur[o + 2] - c[2];
      let x = cur[o] - c[0];
      let y = cur[o + 1] - c[1];
      if (this.maps.face) {
        const ep = this.eyeParams;
        // Fit the inner corners and lower arc in the reference camera.
        const inner = smooth(.004, .016, -Math.sign(c[0]) * x);
        const rim = smooth(.026, .017, Math.hypot(x, y)) * smooth(.013, .005, Math.abs(y));
        x += (c[0] > 0 ? ep.innerShiftL : ep.innerShiftR) * inner * rim;
        // Widen the outer corners and taper the upper arch into them.
        const outer = Math.sign(c[0]) * x;
        x += Math.sign(c[0]) * (c[0] > 0 ? ep.outerShiftL : ep.outerShiftR) * smooth(-.004, .015, outer) * rim;
        cur[o] = c[0] + x;
        const lower = smooth(-.001, -.005, y) * smooth(-.016, -.008, y);
        const arc = smooth(.016, .002, Math.abs(x));
        const blink = w[c[0] > 0 ? 'eyeBlink_L' : 'eyeBlink_R'] ?? 0;
        const openArc = lower * arc * (1 - smooth(0, 1, blink));
        const drop = (c[0] > 0 ? ep.lowerDropL : ep.lowerDropR) * openArc;
        // Bring the lower rim toward the camera, fading out during blinks.
        z += ep.lowerZ * openArc;
        cur[o + 2] = c[2] + z;
        const upper = smooth(0, .003, y) * smooth(.012, .006, y);
        y -= drop + (c[0] > 0 ? ep.upperDropL : ep.upperDropR) * upper * rim * (1 - smooth(0, 1, blink));
        cur[o + 1] = c[1] + y;
      }
      const d = Math.hypot(x, y, z), m = R + gap + .0009 * smooth(R * .5, R * .1, Math.hypot(x, y));
      if (d < m && z > 0) { const k = m / d; cur[o] = c[0] + x * k; cur[o + 1] = c[1] + y * k; cur[o + 2] = c[2] + z * k; }
    }
    for (const { src, geo, name } of this.faceMeshes) {
      const p = geo.attributes.position; for (let i = 0; i < src.length; i++) { const a = i * 3, b = src[i] * 3; p.array[a] = cur[b]; p.array[a + 1] = cur[b + 1]; p.array[a + 2] = cur[b + 2]; }
      if (name === 'h_lash' && this.maps.face) {
        // Each of the six UV bands runs from tip to root. Curl only the
        // free ends, relaxing the extra lift as the upper lid closes.
        const uv = geo.attributes.uv, ep = this.eyeParams;
        for (let i = 0; i < src.length; i++) {
          const v = uv.getY(i), tip = smooth(.93, .08, (v * 6) % 1);
          const fan = smooth(.018, .039, Math.abs(cur[src[i] * 3]));
          p.array[3 * i + 1] += tip * fan * (v > .5 ? ep.lashCurlUpper * (1 - smooth(.2, 1, cur[src[i] * 3] > 0 ? this.uShut.value.x : this.uShut.value.y)) : ep.lashCurlLower);
        }
      }
      p.needsUpdate = true; if (name === 'h_gums' || name === 'h_teeth') continue;
      if (name === 'h_skin') this.skinNormals(src, geo);
    }
  }

  skinNormals(src, geo) {
    const N = this.nrm, P = this.cur, T = this.skinTri; N.fill(0);
    for (let t = 0; t < T.length; t += 3) {
      const a = T[t] * 3, b = T[t + 1] * 3, c = T[t + 2] * 3;
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      N[a] += x; N[a + 1] += y; N[a + 2] += z; N[b] += x; N[b + 1] += y; N[b + 2] += z; N[c] += x; N[c + 1] += y; N[c + 2] += z;
    }
    const n = geo.attributes.normal, A = n.array;
    for (let i = 0; i < src.length; i++) {
      const s = src[i] * 3, a = i * 3, l = Math.hypot(N[s], N[s + 1], N[s + 2]) || 1, t = this.neck[i], q = t / 32767, u = (1 - t) / l;
      A[a] = N[s] * u + this.neckN[a] * q; A[a + 1] = N[s + 1] * u + this.neckN[a + 1] * q; A[a + 2] = N[s + 2] * u + this.neckN[a + 2] * q;
    }
    n.needsUpdate = true;
  }

  // Each guide strand at rest, relative to the head, with its segment lengths.
  hairRest() {
    const H = this.man.hair, n = H.n, K = H.k, q = this.arr('hair.p'), at = this.arr('hair.a'), h = this.bone.head.rest;
    const p = new Float32Array(n * K * 3), rest = new Float32Array(n * K * 4);
    for (let i = 0; i < p.length; i++) p[i] = H.lo[i % 3] + q[i] / 65535 * (H.hi[i % 3] - H.lo[i % 3]);
    if (this.maps.face) { this.fitSideHair(p, at, n, K); this.shapeHair(p, this.hairInfo().map(v => v * 255), n, K); }
    for (let i = 0; i < n * K; i++) { rest[i * 4] = p[i * 3] - h.x; rest[i * 4 + 1] = p[i * 3 + 1] - h.y; rest[i * 4 + 2] = p[i * 3 + 2] - h.z; }
    for (let s = 0; s < n; s++) for (let k = 1; k < K; k++) { const a = (s * K + k) * 4; rest[a + 3] = HEAD * Math.hypot(rest[a] - rest[a - 4], rest[a + 1] - rest[a - 3], rest[a + 2] - rest[a - 2]); }
    this.restHair = rest; return rest;
  }

  // Shape the bob to the profile portrait: a level hem at the chin, front
  // locks that curve in to the jaw, and more volume behind the crown.
  fitSideHair(p, at, n, K) {
    const f = this.profileParams;
    for (let s = 0; s < n; s++) {
      const tip = (s * K + K - 1) * 3, tipY = p[tip + 1], bang = at[s * 4 + 3] > 127;
      const front = smooth(-.035, .035, p[tip + 2]), top = bang ? 1.75 : 1.67;
      const lift = bang ? f.fringeLift * smooth(.018, .055, Math.abs(p[tip])) : f.hemBack + (f.hemFront - f.hemBack) * front;
      for (let k = 1; k < K; k++) {
        const i = (s * K + k) * 3;
        const hang = Math.max(0, Math.min(1, (top - p[i + 1]) / Math.max(.01, top - tipY)));
        p[i + 1] += lift / 1000 * hang;
        const y = p[i + 1], z = p[i + 2];
        let dz = -f.crownBack * smooth(1.735, 1.80, y) - f.backVolume * smooth(.03, -.07, z) * Math.exp(-(((y - 1.715) / .085) ** 2));
        if (!bang) dz += front * (f.lockTip * smooth(1.595, 1.540, y) - f.lockBack * Math.exp(-(((y - 1.625) / .035) ** 2)));
        this.slide(p, i, dz / 1000);
      }
    }
  }

  // Shape the bob, fringe and ends to the three portraits. Runs after fitSideHair, on the same rest-space strands.
  shapeHair(p, at, n, K) {
    const f = this.hairParams, deg = 180 / Math.PI, axis = .016, up = HAIR_AZ.map(a => -a), q = new Float32Array(K * 3);
    const across = (v, a) => curve(up, v, -a);
    // the middle of the streak at each step along its strands
    const streak = new Float32Array(K); let dyedCount = 0;
    for (let s = 0; s < n; s++) if (at[s * 4 + 1] === 255) { dyedCount++; for (let k = 1; k < K; k++) { const i = (s * K + k) * 3; streak[k] += Math.atan2(p[i], p[i + 2] - axis); } }
    for (let k = 1; k < K; k++) streak[k] /= dyedCount || 1;
    // where the tuft nearest an azimuth has its middle
    const tuft = (a, step, seed) => { const c = Math.round(a / step); return (c + (hash(c, seed) - .5) * .7) * step; };
    for (let s = 0; s < n; s++) {
      const o = s * K * 3, tip = o + (K - 1) * 3, bang = at[s * 4 + 3] > 127;
      // length: resample the strand to its new end
      const side = Math.atan2(p[tip], p[tip + 2] - axis) * deg, a = Math.abs(side), long = Math.pow(hash(s, 1), 3);
      let less, turn;
      if (bang) {
        const to = tuft(side, 6.5, 3) - side;
        turn = to * f.bangClump; less = (side > 0 ? f.bangLeft : f.bangRight) + f.bangSoft * (long + hash(Math.round(side / 6.5), 5) - .5) + f.bangPoint * Math.min(1, Math.abs(to) / 4) + f.bangFeather * (hash(s, 12) ** 2 - .33);   // a few end early, so the edge is soft
      } else {
        const to = tuft(side, 4.5, 4) - side;
        turn = to * f.hemClump; less = across(f.hem, a) + f.hemSoft * (long + .5 * hash(Math.round(side / 4.5), 6) - .25) + f.hemSoft * .5 * Math.min(1, Math.abs(to) / 3);
      }
      const dyed = at[s * 4 + 1] === 255;
      if (dyed) { turn = 0; less -= f.streakLong; }
      let len = 0; for (let k = 1; k < K; k++) { const i = o + k * 3; len += Math.hypot(p[i] - p[i - 3], p[i + 1] - p[i - 2], p[i + 2] - p[i - 1]); }
      const keep = Math.max(.35, 1 - less / 1000 / len);
      for (let k = 0; k < K; k++) { const t = k * keep, j = Math.min(K - 2, Math.floor(t)), u = t - j; for (let c = 0; c < 3; c++) q[k * 3 + c] = p[o + j * 3 + c] * (1 - u) + p[o + j * 3 + 3 + c] * u; }
      p.set(q, o);
      for (let k = 1; k < K; k++) {
        const i = o + k * 3, t = k / (K - 1), x = p[i], y = p[i + 1], z = p[i + 2] - axis, r = Math.hypot(x, z), az = Math.atan2(x, z), w = Math.abs(az) * deg;
        let out = 0; if (w > 40 || !bang) { let v = []; for (const row of f.bob) v.push(curve(HAIR_Y, row, y)); out = across(v, w); }
        if (bang) out = f.bangOut * smooth(1.79, 1.72, y) + (out - f.bangOut * smooth(1.79, 1.72, y)) * smooth(40, 62, w);
        let A = az + turn / deg * t * t * t;
        if (dyed) { A += (streak[k] - az) * f.streakGather * smooth(0, .35, t) + curve([1, .5, 0], [f.streakTurn[2], f.streakTurn[1], f.streakTurn[0]], t) / deg; out += f.streakLift * smooth(0, .3, t); }   // one ribbon, lying over the black
        if (!bang && out > 0) out *= 1 - f.fill * hash(s, 9) * smooth(1.66, 1.60, y);   // the inner hair stays by the jaw
        const R = r + out / 1000 * smooth(0, .075, r);
        p[i] = Math.sin(A) * R; p[i + 2] = axis + Math.cos(A) * R;
        const high = smooth(1.755, 1.835, y);
        if (high > 0) p[i + 1] += high / 1000 * (curve([.09, .02, -.06], f.crown, p[i + 2]) + f.crownSide * smooth(.015, .075, Math.abs(x)));
        if (!bang) p[i + 2] += curve([1.665, 1.605, 1.550], f.lock, y) / 1000 * smooth(105, 66, w) * smooth(1.71, 1.66, y);
      }
    }
  }

  // Per-strand layer, streak, random and fringe flags. The photos have one unbroken streak, so in
  // photoFace mode it is the strands rooted side by side in one narrow band.
  hairInfo() {
    const H = this.man.hair, n = H.n, K = H.k, q = this.arr('hair.p'), at = this.arr('hair.a'), info = Float32Array.from(at, v => v / 255);
    if (!this.maps.face) return info;
    const f = this.hairParams, root = (s, c) => H.lo[c] + q[s * K * 3 + c] / 65535 * (H.hi[c] - H.lo[c]);
    for (let s = 0; s < n; s++) {
      const x = root(s, 0), y = root(s, 1) - 1.70, z = root(s, 2) - .016, az = Math.atan2(x - .002, z + .001) * 180 / Math.PI;
      const wide = az + (hash(s, 7) - .5) * 1.2, tip = (s * K + K - 1) * 3, falls = H.lo[0] + q[tip] / 65535 * (H.hi[0] - H.lo[0]) > .012;   // to her left of the parting
      info[s * 4 + 1] = info[s * 4 + 3] > .5 && falls && wide > f.streakFrom && wide < f.streakTo && info[s * 4] > f.streakLayer && y / Math.hypot(x, y, z) < .788 ? 1 : 0;
    }
    return info;
  }

  setHairParams(patch = {}) {
    if (!this.maps?.face) return;
    Object.assign(this.hairParams, structuredClone(patch));
    for (const k in this.hairLook) this.hairLook[k].value = this.hairParams[k];
    this.uWidth.value = this.hairParams.width / 1000;
    if (this.hairBuffer) {
      this.hairBuffer.array.set(this.hairRest()); this.hairBuffer.needsUpdate = true;
      this.infoBuffer.array.set(this.hairInfo()); this.infoBuffer.needsUpdate = true;
      this.renderer.compute(this.hairInit);
    }
    this.placeClip();
  }

  // ------------------------------------------------------------------ hair: every strand is simulated in a compute shader
  makeHair() {
    const H = this.man.hair, n = H.n, K = H.k;
    const rest = this.hairRest();
    const info = this.hairInfo(), look = this.maps.face ? this.hairParams : HAIR_LOOK;
    const F = this.hairLook = {}; for (const k in HAIR_LOOK) F[k] = uniform(look[k]);
    this.uHead = uniform(new THREE.Matrix4()); this.uLag = uniform(new THREE.Vector3()); this.uWind = uniform(new THREE.Vector3()); this.uTime = uniform(0);
    // colliders: skull, jaw, neck, shoulders
    this.ball = Array.from({ length: 7 }, () => new THREE.Vector4()); const balls = uniformArray(this.ball, 'vec4');
    const W = 1024, tex = (d, w, f = THREE.RGBAFormat) => { const t = new THREE.DataTexture(d, w, d.length / 4 / w, f, THREE.FloatType); t.needsUpdate = true; return t; };
    let point, meta;
    if (this.gpu) {
      const R = instancedArray(rest, 'vec4'), pos = instancedArray(n * K, 'vec4'), old = instancedArray(n * K, 'vec4'), I = instancedArray(info, 'vec4'); this.hairBuffer = R.value; this.infoBuffer = I.value;
      const home = id => this.uHead.mul(vec4(R.element(id).xyz, 1)).xyz;
      this.hairInit = Fn(() => { const p = home(instanceIndex); pos.element(instanceIndex).assign(vec4(p, 0)); old.element(instanceIndex).assign(vec4(p, 0)); })().compute(n * K);
      this.hairStep = Fn(() => {
        const s = instanceIndex.mul(K).toVar(), inf = I.element(instanceIndex), rootP = home(s);
        pos.element(s).assign(vec4(rootP, 0));
        const above = rootP.toVar(), ph = inf.z.mul(6.283);
        Loop({ start: int(1), end: int(K) }, ({ i }) => {
          const id = s.add(i), t = float(i).div(K - 1), p = pos.element(id).xyz.toVar(), o = old.element(id).xyz, goal = home(id), len = R.element(id).w;
          const gust = this.uWind.mul(sin(this.uTime.mul(3.1).add(ph).add(p.x.mul(9))).mul(.5).add(.6));
          const q = p.add(p.sub(o).mul(.955)).add(vec3(0, -.0006, 0)).add(gust.mul(t)).toVar();
          // the cut remembers its shape: firm at the root, loose at the tip; the fringe is firmer
          const hold = mix(float(.62), float(.085), pow(t, .55)).add(inf.w.mul(.10));
          q.assign(mix(q, goal, hold));
          Loop({ start: int(0), end: int(7), name: 'b', type: 'int' }, ({ b }) => {
            const B = balls.element(b), d = q.sub(B.xyz), l = length(d);
            If(l.lessThan(B.w), () => { q.assign(B.xyz.add(d.div(l.max(1e-5)).mul(B.w))); });
          });
          q.assign(above.add(normalize(q.sub(above)).mul(len)));
          old.element(id).assign(vec4(p, 0)); pos.element(id).assign(vec4(q, 0)); above.assign(q);
        });
      })().compute(n);
      point = id => pos.element(id).xyz; meta = id => I.element(id);
    } else {
      // WebGL 2 fallback: the styled hair follows the head and leans with its motion
      const a = rest.length / 4, pad = new Float32Array(Math.ceil(a / W) * W * 4); pad.set(rest); const T = tex(pad, W);
      const b = new Float32Array(Math.ceil(n / W) * W * 4); b.set(info); const J = tex(b, W);
      point = id => { const k = int(id); const t = float(k.mod(K)).div(K - 1); return this.uHead.mul(vec4(textureLoad(T, ivec2(k.mod(W), k.div(W))).xyz, 1)).xyz.add(this.uLag.mul(t.mul(t))); };
      meta = id => textureLoad(J, ivec2(id.mod(W), id.div(W)));
    }
    const g = new THREE.BufferGeometry(), rows = [], ix = [];
    for (let k = 0; k < K; k++) rows.push(k, -1, 0, k, 1, 0);
    for (let k = 0; k < K - 1; k++) { const a = k * 2; ix.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    g.setAttribute('position', new THREE.Float32BufferAttribute(rows, 3)); g.setIndex(ix);
    const mat = this.mat.hair = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    // every simulated guide carries a small lock of finer strands
    const KIDS = this.kids = this.gpu ? 6 : 4, slot = int(instanceIndex), guide = slot.div(KIDS), kid = slot.mod(KIDS);
    const rnd = k => fract(sin(float(slot).mul(12.9898).add(k * 78.233)).mul(43758.5453));
    const row = attribute('position', 'vec3').x, side = attribute('position', 'vec3').y, first = guide.mul(K), kk = int(row), t = row.div(K - 1);
    const info1 = meta(guide), spread = vec3(rnd(1), rnd(2), rnd(3)).sub(.5).mul(2).mul(select(kid.equal(0), float(0), float(1)));
    const wander = vec3(sin(t.mul(7).add(rnd(4).mul(6.3))), 0, sin(t.mul(6).add(rnd(5).mul(6.3)))).mul(.0007).mul(t);
    const stray = select(rnd(11).greaterThan(.975), rnd(12).mul(5).add(1), float(1)).mul(select(kid.equal(0), float(1), float(1)));   // a few hairs that never lie flat
    const lock = this.uHead.mul(vec4(spread.mul(mix(float(.0036), float(.0017), t)).mul(mix(float(1), stray, sin(t.mul(2.6)))).add(wander), 0)).xyz;
    const fringe = step(.5, info1.w), cutAt = float(1).sub(rnd(6).mul(rnd(7)).mul(mix(float(.10), float(.16), fringe)));           // no two ends are quite level
    const along = t.mul(cutAt), slide = along.mul(K - 1), ka = int(floor(slide)).min(K - 2), kf = slide.sub(float(ka));
    const g0 = point(first.add(ka.sub(1).max(0))), g1 = point(first.add(ka)), g2 = point(first.add(ka.add(1))), g3 = point(first.add(ka.add(2).min(K - 1)));
    const f2 = kf.mul(kf), f3 = f2.mul(kf);   // Catmull-Rom, so the curve has no corners
    const onCurve = g1.mul(2).add(g2.sub(g0).mul(kf)).add(g0.mul(2).sub(g1.mul(5)).add(g2.mul(4)).sub(g3).mul(f2)).add(g1.mul(3).sub(g0).sub(g2.mul(3)).add(g3).mul(f3)).mul(.5);
    this.uClip = uniform(new THREE.Vector3(0, -9, 0)); this.uClipN = uniform(new THREE.Vector3(0, 0, 1));
    const free = onCurve.add(lock), fromClip = free.sub(this.uClip), above = dot(fromClip, this.uClipN), press = smoothstep(.021, .012, length(fromClip.sub(this.uClipN.mul(above))));
    const P = free.sub(this.uClipN.mul(max(above.add(.001), 0).mul(press).mul(smoothstep(.03, .02, above)))), tan = normalize(mix(g2.sub(g0), g3.sub(g1), kf)), eye = normalize(cameraPosition.sub(P)), across = normalize(cross(tan, eye));
    this.uWidth = uniform(look.width / 1000); this.uPixel = uniform(.0004);     // uPixel: size of a pixel one metre away
    const taper = float(1).sub(pow(t, 4).mul(.75)), px = length(cameraPosition.sub(P)).mul(this.uPixel);
    const wisp = float(1).sub(smoothstep(.72, 1, t).mul(mix(float(.45), float(.65), fringe)));   // ends thin away instead of stopping square
    mat.positionNode = P.add(across.mul(side).mul(max(this.uWidth.mul(taper), px.mul(.42)).mul(wisp)));
    const vT = varying(tan, 'vHairT'), vM = varying(info1, 'vHairM'), vt = varying(t, 'vHairK'), vR = varying(vec3(rnd(8), rnd(9), rnd(10)), 'vHairR');
    const vG = varying(fract(sin(float(guide).mul(91.3458)).mul(47453.5453)), 'vHairG');   // one value for a whole lock
    this.uSkull = uniform(new THREE.Vector3());
    mat.colorNode = Fn(() => {
      const T = normalize(vT), V = normalize(cameraPosition.sub(positionWorld)), out = positionWorld.sub(this.uSkull).mul(vec3(1, .75, 1));
      const N = normalize(out.sub(T.mul(dot(out, T)))), dye = this.tint.streak.mul(mix(vec3(.62, .30, .14), vec3(1.05, .80, .52), mix(float(.5), vR.x, F.streaky))).mul(F.streakTone).mul(mix(vec3(1), vec3(1, .55, .42), F.streakRed))
        // darker and lighter locks and strands, as in the black around it; one strand's difference alone averages out
        .mul(select(vG.lessThan(.28), float(.42), vG.mul(.7).add(.72)).mul(vR.x.mul(.7).add(.65)));
      const base = mix(this.tint.hair.mul(mix(float(1), vR.x.mul(.9).add(.55), F.streaky)).mul(mix(vec3(1), vec3(1.25, 1, .80), F.warm)), dye, vM.y).toVar();
      // strands near the scalp sit in the shade of the ones above
      const deep = mix(F.shade, float(1), smoothstep(.10, .85, vM.x.add(vM.w.mul(.30)))).mul(mix(float(.55), float(1), smoothstep(0, .30, vt))).mul(mix(float(1), vR.y.mul(.6).add(.7), F.streaky));
      const sum = base.mul(this.uLight.amb).mul(N.y.mul(.35).add(.65)).mul(.8).toVar(), jit = vR.x.sub(.5).mul(F.soft), glint = mix(float(.85), vR.z.mul(vR.z).mul(2.2).add(.12), F.sparkle), cool = mix(vec3(.90, .96, 1.08), vec3(1.06, .96, .86), F.warm);
      Loop({ start: int(0), end: int(3) }, ({ i }) => {
        const L = this.uLight.dir.element(i), C = this.uLight.col.element(i), Hh = normalize(L.add(V)), nl = dot(N, L), lit = smoothstep(-.25, .9, nl);
        const tl = dot(T, L), diff = sqrt(max(float(1).sub(tl.mul(tl)), 0)).mul(lit);
        const lobe = (sh, p) => { const th = dot(normalize(T.add(N.mul(sh))), Hh); return pow(sqrt(max(float(1).sub(th.mul(th)), 0)), p); };
        const s1 = lobe(jit.add(.07), F.glintPower), s2 = lobe(jit.sub(.13), F.sheenPower);
        const rim = pow(float(1).sub(abs(dot(N, V))), 4).mul(clamp(dot(L, V).negate().mul(.6).add(.4), 0, 1)).mul(.5);
        sum.addAssign(C.mul(base.mul(diff).mul(F.body).add(cool.mul(s1).mul(lit).mul(glint).mul(F.glint)).add(base.mul(2.2).add(vM.y.mul(.045).add(.010)).mul(s2).mul(lit).mul(glint).mul(F.sheen)).add(base.add(.03).mul(rim))));
      });
      const clipShade = smoothstep(.007, .021, length(positionWorld.sub(this.uClip).add(vec3(0, .003, 0))));   // a little lower than the clip, away from the lights   // hair lies in the clip's shadow
      return sum.mul(deep).mul(mix(float(.3), float(1), clipShade));
    })();
    mat.userData.streak = vM.y;   // lets scoring/hair_render_worker.mjs draw hair and streak as flat masks
    const m = new THREE.Mesh(g, mat); m.count = n * KIDS; m.frustumCulled = false; m.name = 'hair';
    this.hair = m; this.parts.hair = m; this.root.add(m); this.strands = n * KIDS;
    // the guides alone, a little wider, are enough to cast the shadow
    const sm = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, colorWrite: false, depthWrite: false }), i1 = int(instanceIndex).mul(K).add(kk);
    const s0 = point(i1), sd = normalize(point(int(instanceIndex).mul(K).add(kk.add(1).min(K - 1))).sub(point(int(instanceIndex).mul(K).add(kk.sub(1).max(0)))));
    sm.positionNode = s0.add(normalize(cross(sd, this.uLight.dir.element(0))).mul(side).mul(.0009).mul(step(.5, meta(int(instanceIndex)).w)));
    const shade = new THREE.Mesh(g, sm); shade.count = n; shade.frustumCulled = false; shade.castShadow = true; m.add(shade);
  }

  makeClip() {
    // the little amber star from her photo: five soft arms with a beaded rim
    const H = this.man.hair, s = new THREE.Shape(), N = 240;
    for (let i = 0; i <= N; i++) {
      const a = i / N * Math.PI * 2, arm = Math.abs(((a * 5 / (Math.PI * 2) + .5) % 1) - .5) * 2;   // 0 on an arm, 1 between two
      const q = .0156 / (1 + 1.02 * Math.pow(arm, .82)) + .00042 * Math.abs(Math.sin(a * 22.5)) - .0004;
      s[i ? 'lineTo' : 'moveTo'](Math.sin(a + .12) * q, Math.cos(a + .12) * q);
    }
    const g = new THREE.ExtrudeGeometry(s, { depth: .0014, bevelEnabled: true, bevelSize: .0007, bevelThickness: .0008, bevelSegments: 3 });
    const m = new THREE.Mesh(g, this.mat.clay); m.castShadow = true;
    this.bone.head.add(m); this.parts.clip = m; this.placeClip();
  }

  placeClip() {
    const m = this.parts.clip, H = this.man.hair, h = this.bone.head.rest, f = this.hairParams, by = this.maps.face ? f.clip : [0, 0, 0]; if (!m) return;
    m.position.set(H.clip[0] - h.x + by[0] / 1000, H.clip[1] - h.y + by[1] / 1000, H.clip[2] - h.z + by[2] / 1000);
    const out = new THREE.Vector3(...H.clipn); if (this.maps.face) out.applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(f.clipTurn));
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), out);
    if (!this.maps.face || !f.clipSeat) return;
    // rest it on the hair under it, wherever the bob's weights have put that
    const p = this.restHair, c = m.position, near = [];
    for (let i = 0; i < p.length; i += 4) {
      const x = p[i] - c.x, y = p[i + 1] - c.y, z = p[i + 2] - c.z, deep = x * out.x + y * out.y + z * out.z;
      if (x * x + y * y + z * z - deep * deep < .012 ** 2 && Math.abs(deep) < .04) near.push(deep);
    }
    near.sort((a, b) => a - b); if (near.length) c.addScaledVector(out, near[Math.floor(near.length * .93)] + .001);   // bedded in the hair, which the shader presses down under it
  }

  // ------------------------------------------------------------------ coat skirt: a coarse cloth drives the one you see
  makeSkirt() {
    const { cols: C, rows: R, len } = this.man.skirt, S = this.sk = { C, R, len };
    S.anchor = this.arr('skirt.p'); S.si = this.arr('skirt.si'); S.sw = this.arr('skirt.sw');
    S.p = new Float32Array(C * R * 3); S.o = new Float32Array(C * R * 3); S.top = new Float32Array(C * 3);
    S.dy = len / (R - 1); S.dx = new Float32Array(R * (C - 1));
    const A = S.anchor, cx = 0, cz = .02;
    for (let j = 0; j < R; j++) for (let i = 0; i < C; i++) {
      const x = A[i * 3], z = A[i * 3 + 2] - cz, l = Math.hypot(x, z) || 1, f = 1 + j / (R - 1) * .34, o = (j * C + i) * 3;
      S.p[o] = x * f; S.p[o + 1] = A[i * 3 + 1] - j * S.dy; S.p[o + 2] = z * f + cz;
    }
    S.rest = S.p.slice(); S.o.set(S.p);
    for (let j = 0; j < R; j++) for (let i = 0; i < C - 1; i++) { const a = (j * C + i) * 3; S.dx[j * (C - 1) + i] = Math.hypot(S.p[a] - S.p[a + 3], S.p[a + 2] - S.p[a + 5]); }
    const U = S.U = 3, c = S.c = (C - 1) * U + 1, r = S.r = (R - 1) * U + 1, ix = [];
    for (let j = 0; j < r - 1; j++) for (let i = 0; i < c - 1; i++) { const a = j * c + i; ix.push(a, a + 1, a + c, a + 1, a + c + 1, a + c); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(c * r * 3), 3)); g.setIndex(ix);
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(c * r * 3), 3));
    g.setAttribute('rest', new THREE.BufferAttribute(new Float32Array(c * r * 3), 3)); g.setAttribute('trim', new THREE.BufferAttribute(new Float32Array(c * r), 1));
    const m = new THREE.Mesh(g, this.mat.skirt); m.frustumCulled = false; m.castShadow = m.receiveShadow = true; m.name = 'skirt';
    this.parts.skirt = m; this.root.add(m); this.refine(S.p, g.attributes.rest.array);
  }

  anchors() {
    const S = this.sk, B = this.skeleton.bones, m = new THREE.Matrix4(), v = new THREE.Vector3(), inv = this.skeleton.boneInverses;
    const cache = {};
    for (let i = 0; i < S.C; i++) {
      let x = 0, y = 0, z = 0;
      for (let k = 0; k < 4; k++) { const w = S.sw[i * 4 + k] / 255; if (!w) continue; const b = S.si[i * 4 + k]; const M = cache[b] ??= new THREE.Matrix4().multiplyMatrices(B[b].matrixWorld, inv[b]); v.fromArray(S.anchor, i * 3).applyMatrix4(M); x += v.x * w; y += v.y * w; z += v.z * w; }
      S.top[i * 3] = x; S.top[i * 3 + 1] = y; S.top[i * 3 + 2] = z;
    }
  }

  stepSkirt(dt, reset = false) {
    const S = this.sk, { C, R, p, o } = S; this.anchors();
    const cap = this.legs(), hips = this.bone.hips.matrixWorld;
    for (let i = 0; i < C; i++) this.clearThighs(S.top, i * 3, cap);   // the pinned row has to get out of the way too
    if (reset) { const d = [S.top[0] - S.anchor[0], S.top[1] - S.anchor[1], S.top[2] - S.anchor[2]]; for (let i = 0; i < p.length; i++) p[i] = S.rest[i] + d[i % 3]; o.set(p); }
    const g = -9.8 * dt * dt * .8, w = this.uWind.value, back = -this.speed * dt * .012;
    for (let i = C * 3; i < p.length; i += 3) {
      const x = p[i], y = p[i + 1], z = p[i + 2];
      p[i] += (x - o[i]) * .972 + w.x * .5; p[i + 1] += (y - o[i + 1]) * .972 + g; p[i + 2] += (z - o[i + 2]) * .972 + back + w.z * .5;
      o[i] = x; o[i + 1] = y; o[i + 2] = z;
    }
    const link = (a, b, L, s, fixA) => {
      const x = p[b] - p[a], y = p[b + 1] - p[a + 1], z = p[b + 2] - p[a + 2], d = Math.hypot(x, y, z) || 1e-6, k = (d - L) / d * s;
      if (fixA) { p[b] -= x * k; p[b + 1] -= y * k; p[b + 2] -= z * k; } else { const h = k * .5; p[a] += x * h; p[a + 1] += y * h; p[a + 2] += z * h; p[b] -= x * h; p[b + 1] -= y * h; p[b + 2] -= z * h; }
    };
    for (let it = 0; it < 9; it++) {
      p.set(S.top, 0);
      for (let j = 1; j < R; j++) for (let i = 0; i < C; i++) link(((j - 1) * C + i) * 3, (j * C + i) * 3, S.dy, 1, j === 1);
      for (let j = 1; j < R; j++) for (let i = 0; i < C - 1; i++) link((j * C + i) * 3, (j * C + i + 1) * 3, S.dx[j * (C - 1) + i], .8);
      if (it % 3 === 0) for (let j = 1; j < R; j++) for (let i = 0; i < C - 2; i++) link((j * C + i) * 3, (j * C + i + 2) * 3, S.dx[j * (C - 1) + i] + S.dx[j * (C - 1) + i + 1], .4);
      if (it % 2 === 0) for (let i = C * 3; i < p.length; i += 3) for (const [a, b, r0, r1] of cap) {
        const bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z, t = Math.min(1, Math.max(0, ((p[i] - a.x) * bx + (p[i + 1] - a.y) * by + (p[i + 2] - a.z) * bz) / (bx * bx + by * by + bz * bz)));
        const x = p[i] - a.x - bx * t, y = p[i + 1] - a.y - by * t, z = p[i + 2] - a.z - bz * t, d = Math.hypot(x, y, z), r = r0 + (r1 - r0) * t;
        if (d < r && d > 1e-6) { const k = r / d; p[i] += x * (k - 1); p[i + 1] += y * (k - 1); p[i + 2] += z * (k - 1); }
      }
    }
  }

  // A raised thigh pushes the front of the coat shell out of its way. Done here, on the few vertices round her hips:
  // where the bones would put each one, moved clear, then taken back into the bind pose for the GPU to skin.
  clearCoat() {
    const g = this.parts.coat.geometry, pos = g.attributes.position, rest = g.attributes.rest.array, si = g.attributes.skinIndex.array, sw = g.attributes.skinWeight.array;
    const near = this._coatHips ??= [...Array(pos.count).keys()].filter(i => Math.abs(rest[i * 3]) <= .2 && rest[i * 3 + 1] < 1.2);   // not the sleeves
    const cap = this.legs(), B = this.skeleton.bones, inv = this.skeleton.boneInverses, cache = [], M = new THREE.Matrix4(), back = new THREE.Matrix3(), d = new THREE.Vector3(), p = [0, 0, 0];
    for (const i of near) {
      const e = M.elements.fill(0);
      for (let k = 0; k < 4; k++) { const w = sw[i * 4 + k]; if (!w) continue; const b = si[i * 4 + k], m = (cache[b] ??= new THREE.Matrix4().multiplyMatrices(B[b].matrixWorld, inv[b])).elements; for (let j = 0; j < 16; j++) e[j] += m[j] * w; }
      const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
      for (let j = 0; j < 3; j++) p[j] = e[j] * x + e[j + 4] * y + e[j + 8] * z + e[j + 12];
      d.fromArray(p).negate(); this.clearThighs(p, 0, cap); d.add({ x: p[0], y: p[1], z: p[2] });
      if (d.lengthSq()) d.applyMatrix3(back.setFromMatrix4(M).invert());
      pos.setXYZ(i, x + d.x, y + d.y, z + d.z);
    }
    pos.needsUpdate = true;
  }

  // move a point sideways out of the thighs
  clearThighs(p, i, cap = this.legs()) {
    for (const [a, b] of [cap[0], cap[2]]) {
      const bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z, t = Math.min(1, Math.max(0, ((p[i] - a.x) * bx + (p[i + 1] - a.y) * by + (p[i + 2] - a.z) * bz) / (bx * bx + by * by + bz * bz)));
      const x = p[i] - a.x - bx * t, y = p[i + 1] - a.y - by * t, z = p[i + 2] - a.z - bz * t, d = Math.hypot(x, y, z);
      const wide = Math.hypot(x, z);
      if (d < THIGH_CLEAR && wide > 1e-6) { const k = Math.sqrt(THIGH_CLEAR ** 2 - y * y) / wide - 1; p[i] += x * k; p[i + 2] += z * k; }
    }
  }

  legs() {
    const P = n => new THREE.Vector3().setFromMatrixPosition(this.bone[n].matrixWorld), out = [];
    for (const s of 'LR') { const h = P('thigh' + s), k = P('shin' + s), f = P('foot' + s), side = h.clone().sub(P('hips')).setY(0).multiplyScalar(-.12); h.add(side); h.y -= .02; const t = this.parts.trousers.visible ? .014 : 0; out.push([h, k, Math.max(.112 + t, .125), .114 + t], [k, f, .114 + t, .112 + t]); /* at least .125 at the hip, to hold the skirt off her shorts */ }
    return out;
  }

  refine(p, out) {
    const { C, R, U, c, r } = this.sk, w = (t) => [-.5 * t ** 3 + t * t - .5 * t, 1.5 * t ** 3 - 2.5 * t * t + 1, -1.5 * t ** 3 + 2 * t * t + .5 * t, .5 * t ** 3 - .5 * t * t];
    const q0 = this.sk.smooth ??= new Float32Array(p.length); q0.set(p);
    for (let n = 0; n < 3; n++) for (let j = 1; j < R; j++) for (let i = 1, o = (j * C + 1) * 3, prev = q0.slice(j * C * 3, j * C * 3 + 3); i < C - 1; i++, o += 3) for (let a = 0; a < 3; a++) { const v = q0[o + a]; q0[o + a] = .5 * v + .25 * (prev[a] + q0[o + 3 + a]); prev[a] = v; }
    // ironing may only move cloth outward: inward would undo the sim's clearance from her legs and shorts
    let mx = 0, mz = 0; for (let i = 0; i < C; i++) { mx += p[i * 3] / C; mz += p[i * 3 + 2] / C; }
    for (let o = C * 3; o < p.length; o += 3) {
      const x = q0[o] - mx, z = q0[o + 2] - mz, k = Math.hypot(p[o] - mx, p[o + 2] - mz) / (Math.hypot(x, z) || 1);
      if (k > 1) { q0[o] = mx + x * k; q0[o + 2] = mz + z * k; }
    }
    p = q0;
    const W = [0, 1, 2].map(k => w(k / U)), tmp = this.sk.tmp ??= new Float32Array(R * c * 3), cl = (v, n) => v < 0 ? 0 : v >= n ? n - 1 : v;
    for (let j = 0; j < R; j++) for (let i = 0; i < c; i++) { const q = i / U | 0, k = W[i % U], o = (j * c + i) * 3; for (let a = 0; a < 3; a++) tmp[o + a] = k[0] * p[(j * C + cl(q - 1, C)) * 3 + a] + k[1] * p[(j * C + q) * 3 + a] + k[2] * p[(j * C + cl(q + 1, C)) * 3 + a] + k[3] * p[(j * C + cl(q + 2, C)) * 3 + a]; }
    for (let j = 0; j < r; j++) { const q = j / U | 0, k = W[j % U], r0 = cl(q - 1, R) * c, r1 = q * c, r2 = cl(q + 1, R) * c, r3 = cl(q + 2, R) * c; for (let i = 0; i < c * 3; i++) out[j * c * 3 + i] = k[0] * tmp[r0 * 3 + i] + k[1] * tmp[r1 * 3 + i] + k[2] * tmp[r2 * 3 + i] + k[3] * tmp[r3 * 3 + i]; }
    // soft godets: nothing at the waist or the front edges, deepest at the hem
    let cx = 0, cz = 0; for (let i = 0; i < C; i++) { cx += p[i * 3] / C; cz += p[i * 3 + 2] / C; }
    for (let j = 1; j < r; j++) { const depth = .012 * smooth(.08, 1, j / (r - 1)); for (let i = 0; i < c; i++) {
      const u = i / (c - 1), o = (j * c + i) * 3, x = out[o] - cx, z = out[o + 2] - cz, k = depth * smooth(0, .08, u) * smooth(1, .92, u) * (1 + Math.sin(u * Math.PI * 16 + .8 * Math.sin(u * Math.PI * 4))) / (Math.hypot(x, z) || 1);
      out[o] += x * k; out[o + 2] += z * k;
    } }
  }

  // ------------------------------------------------------------------ motion
  play(name, fade = .5) {
    if (name === this.clip && this.mot.clips[name].loop) return;
    this.prev = { clip: this.clip, time: this.time }; this.clip = name; this.time = 0; this.fade = 0; this.fadeTime = fade;
  }

  sample(clip, time, q, r) {
    const c = this.mot.clips[clip], n = c.n, B = this.mot.bones.length; let f = time * 30;
    f = c.loop ? ((f % n) + n) % n : Math.min(f, n - 1.001);
    const a = Math.floor(f), b = c.loop ? (a + 1) % n : Math.min(a + 1, n - 1), t = f - a;
    const Q = c.Q ??= new Int16Array(this.motion.slice(c.q, c.q + n * B * 8)), P = c.P ??= new Float32Array(this.motion.slice(c.r, c.r + n * 12));
    for (let i = 0; i < B; i++) {
      const u = (a * B + i) * 4, v = (b * B + i) * 4, s = Q[u] * Q[v] + Q[u + 1] * Q[v + 1] + Q[u + 2] * Q[v + 2] + Q[u + 3] * Q[v + 3] < 0 ? -1 : 1;
      q[i].set(Q[u] * (1 - t) + Q[v] * t * s, Q[u + 1] * (1 - t) + Q[v + 1] * t * s, Q[u + 2] * (1 - t) + Q[v + 2] * t * s, Q[u + 3] * (1 - t) + Q[v + 3] * t * s).normalize();
    }
    r.set(P[a * 3] * (1 - t) + P[b * 3] * t, P[a * 3 + 1] * (1 - t) + P[b * 3 + 1] * t, P[a * 3 + 2] * (1 - t) + P[b * 3 + 2] * t);
  }

  // Change what she wears; leave a key out to keep it. bottom is 'shorts', 'trousers' or null; outer is 'coat', 'jacket' or null.
  dress({ top, bottom, socks, shoes, outer } = {}) {
    const P = this.parts;
    if (top !== undefined) P.top.visible = !!top;
    if (bottom !== undefined) { P.pants.visible = bottom === 'shorts'; P.trousers.visible = bottom === 'trousers'; }
    if (socks !== undefined) P.socks.visible = !!socks;
    if (shoes !== undefined) P.shoes.visible = !!shoes;
    if (outer !== undefined) this.wear(outer);
    this.resetSim = true;
  }

  get outfit() {
    const P = this.parts;
    return { top: P.top.visible, bottom: P.pants.visible ? 'shorts' : P.trousers.visible ? 'trousers' : null, socks: P.socks.visible, shoes: P.shoes.visible, outer: P.coat.visible ? 'coat' : P.jacket.visible ? 'jacket' : null };
  }

  // The skin under a garment and the base layer follow from what is visible. The bra and briefs have no off switch of their own: she is never bare.
  layers() {
    const P = this.parts, body = P.body.visible;
    this.uWorn.value.set(+P.top.visible, +P.pants.visible, +P.trousers.visible); this.uFeet.value.set(+P.socks.visible, +P.shoes.visible);
    // inside a sneaker the sock stops at the instep; without it she needs the whole foot
    const bare = P.socks.visible && !P.shoes.visible; P.footsocks.visible = bare; P.socks.geometry.setDrawRange(0, bare ? 0 : Infinity);
    P.bra.visible = body && !P.top.visible; P.briefs.visible = body && !P.pants.visible && !P.trousers.visible;
    return P.shoes.visible ? 0 : SOLE;   // barefoot she stands on the floor, not on the platform soles
  }

  pose(dt) {
    const names = this.mot.bones, T = this._t ??= { a: names.map(() => new THREE.Quaternion()), b: names.map(() => new THREE.Quaternion()), ra: new THREE.Vector3(), rb: new THREE.Vector3(), q: new THREE.Quaternion(), e: new THREE.Euler(), v: new THREE.Vector3(), w: new THREE.Quaternion() };
    this.time += dt; const c = this.mot.clips[this.clip];
    if (!c.loop && this.time > c.n / 30 - .55) this.play(this.after ?? 'idle', .55);
    this.sample(this.clip, this.time, T.a, T.ra);
    let sp = this.mot.clips[this.clip].speed;
    if (this.fade < 1 && this.prev) {
      this.fade = Math.min(1, this.fade + dt / this.fadeTime); this.prev.time += dt; const w = smooth(0, 1, this.fade);
      this.sample(this.prev.clip, this.prev.time, T.b, T.rb); T.a.forEach((q, i) => q.copy(T.b[i].slerp(q, w))); T.ra.lerpVectors(T.rb, T.ra, w); sp = this.mot.clips[this.prev.clip].speed * (1 - w) + sp * w;
    }
    this.speed = this.frozen ? 0 : sp;
    const drop = this.layers(); names.forEach((n, i) => this.bone[n].quaternion.copy(T.a[i])); this.bone.hips.position.copy(T.ra); this.bone.hips.position.y -= drop; this.bone.hips.position.y += this.lift ??= this.hipRest.y - (this.hipRest.y - .036);
    // breathing
    const br = Math.sin(this.clock * 1.55) * .008; T.q.setFromEuler(T.e.set(-br, 0, 0)); this.bone.chest.quaternion.multiply(T.q);
    // forearm twist is shared between wrist and forearm
    for (const s of 'LR') {
      const h = this.bone['hand' + s], ax = T.v.copy(h.rest).sub(this.bone['fore' + s].rest).normalize(), q = h.quaternion, d = q.x * ax.x + q.y * ax.y + q.z * ax.z;
      T.w.set(ax.x * d, ax.y * d, ax.z * d, q.w).normalize(); T.q.identity().slerp(T.w, .5); this.bone['twist' + s].quaternion.copy(T.q); h.quaternion.premultiply(T.q.invert());
    }
    // room for the coat between arm and hip
    const ab = .13 * (this.parts.coat?.visible ? 1 : this.parts.jacket?.visible ? .8 : .45) * ({ idle: 1, talk: .8, walk: .9 }[this.clip] ?? .3); this.abduct = damp(this.abduct ?? ab, ab, 5, dt || 1);
    this.bone.armL.quaternion.premultiply(T.q.setFromAxisAngle(T.v.set(0, 0, 1), this.abduct)); this.bone.armR.quaternion.premultiply(T.q.setFromAxisAngle(T.v.set(0, 0, 1), -this.abduct));
    // relaxed hands
    const open = this.open = damp(this.open ?? 0, { wave: 1, shrug: .6, talk: .35, dance: .3 }[this.clip] ?? 0, 6, dt || 1);
    const rest = this.rest = damp(this.rest ?? 1, this.clip === 'idle' ? 1 : 0, 6, dt || 1);   // standing, the fingers sit a little closer together
    for (const s of 'LR') for (let f = 1; f <= 5; f++) for (let k = 1; k <= 3; k++) {
      // Added to the model's own slight curl; negative bends toward the palm. Open hands (waving) flatten out.
      const n = `f${f}${k}${s}`, curl = f === 1 ? [0, .06, .08][k - 1] : [.08, .10, .08][k - 1] + (f - 2) * [.045, .055, .03][k - 1];
      const a = curl * (1 - open) + (f === 1 ? 0 : [-.18, -.16, 0][k - 1]) * open + .02 * Math.sin(this.clock * .9 + f);
      this.bone[n].quaternion.setFromAxisAngle(T.v.fromArray(this.mot.curl[n]), -a);
      if (k === 1) this.bone[n].quaternion.premultiply(this.gather(f, s, open, rest));
    }
    // frozen: the legs go back to rest with the hips, or their mocap bend leaves her leaning with her feet off the floor
    if (this.frozen) { for (const n of ['hips', 'spine', 'spine1', 'chest', 'neck', 'head', 'clavL', 'clavR', 'thighL', 'shinL', 'footL', 'toeL', 'thighR', 'shinR', 'footR', 'toeR']) this.bone[n].quaternion.identity(); this.bone.hips.position.copy(this.hipRest); this.bone.hips.position.y -= drop; }
    else this.plant();
  }

  // The mocap was grounded by its joints, so a tilted foot can reach through the floor. Bend that leg, and only that one,
  // until its lowest point is on the floor; the foot keeps its angle, and the hips and the other foot stay put.
  plant() {
    const P = this.parts, m = P.shoes.visible ? P.shoes : P.socks.visible ? P.footsocks : P.body, pos = m.geometry.attributes.position;
    const feet = m.userData.feet ??= (() => {   // only the bottom 75 mm of each foot can touch: a foot on tiptoe lands on its rounded toe
      let base = Infinity; for (let i = 0; i < pos.count; i++) base = Math.min(base, pos.getY(i));
      const ids = [[], []]; for (let i = 0; i < pos.count; i++) if (pos.getY(i) < base + .075) ids[+(pos.getX(i) < 0)].push(i);
      return ids;
    })();
    const V = this._pv ??= Array.from({ length: 6 }, () => new THREE.Vector3()), Q = this._pq ??= Array.from({ length: 4 }, () => new THREE.Quaternion());
    const [p, H, K, A, u, v] = V, [was, r, up, n] = Q;
    const turn = (bone, by) => { bone.parent.getWorldQuaternion(up); bone.quaternion.premultiply(n.copy(up).invert().multiply(by).multiply(up)); bone.updateWorldMatrix(false, true); };
    this.root.updateMatrixWorld(true);
    const { bones, boneInverses } = this.skeleton, M = this._pm ??= bones.map(() => new THREE.Matrix4()), joint = m.geometry.attributes.skinIndex, weight = m.geometry.attributes.skinWeight;
    M.forEach((x, i) => x.multiplyMatrices(bones[i].matrixWorld, boneInverses[i]));
    ['L', 'R'].forEach((s, side) => {
      let low = 0;   // the skinned heights only: getVertexPosition costs 2 ms a frame over this many points
      for (const i of feet[side]) {
        const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i); let h = 0;
        for (let k = 0; k < 4; k++) { const w = weight.getComponent(i, k); if (w) { const e = M[joint.getComponent(i, k)].elements; h += w * (e[1] * x + e[5] * y + e[9] * z + e[13]); } }
        low = Math.min(low, h);
      }
      if (!low) return;
      const thigh = this.bone['thigh' + s], shin = this.bone['shin' + s], foot = this.bone['foot' + s];
      H.setFromMatrixPosition(thigh.matrixWorld); K.setFromMatrixPosition(shin.matrixWorld); A.setFromMatrixPosition(foot.matrixWorld); foot.getWorldQuaternion(was);
      const a = H.distanceTo(K), b = K.distanceTo(A), to = p.copy(A).setY(A.y - low).distanceTo(H);
      u.copy(K).sub(H); v.copy(A).sub(K); const bend = u.angleTo(v);
      if (u.cross(v).lengthSq() < 1e-10) u.set(1, 0, 0).applyQuaternion(this.bone.hips.getWorldQuaternion(up));   // a straight leg: the knee goes forward
      turn(shin, r.setFromAxisAngle(u.normalize(), Math.acos(THREE.MathUtils.clamp((to * to - a * a - b * b) / (2 * a * b), -1, 1)) - bend));
      A.setFromMatrixPosition(foot.matrixWorld);
      turn(thigh, r.setFromUnitVectors(u.copy(A).sub(H).normalize(), v.copy(p).sub(H).normalize()));
      foot.quaternion.copy(foot.parent.getWorldQuaternion(up).invert().multiply(was));
    });
  }

  // The mocap rolls the neck while the head is held level, so the neck cylinder
  // turns under the jaw and slides out sideways. Roll the neck with the head
  // (keeping the head's own orientation), and share half the neck/head twist.
  followHead(amount = 1) {
    const neck = this.bone.neck, H = this.bone.head;
    neck.updateWorldMatrix(true, true);
    const headWorld = H.getWorldQuaternion(new THREE.Quaternion());
    const neckWorld = neck.getWorldQuaternion(new THREE.Quaternion());
    const ne = new THREE.Euler().setFromQuaternion(neckWorld, 'YXZ'), he = new THREE.Euler().setFromQuaternion(headWorld, 'YXZ');
    const dz = Math.atan2(Math.sin(he.z - ne.z), Math.cos(he.z - ne.z));
    const dy = Math.atan2(Math.sin(he.y - ne.y), Math.cos(he.y - ne.y));
    const desired = new THREE.Quaternion().setFromEuler(new THREE.Euler(ne.x, ne.y + dy * (this.neckYawFollow ?? 0.5), ne.z + dz * amount, 'YXZ'));
    const parent = neck.parent.getWorldQuaternion(new THREE.Quaternion());
    neck.quaternion.copy(parent.invert().multiply(desired));
    neck.updateWorldMatrix(true, true);
    H.quaternion.copy(neck.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(headWorld));
    H.updateWorldMatrix(true, true);
  }

  gaze(dt) {
    const e = this.eye, H = this.bone.head, v = this._v ??= new THREE.Vector3(), q = this._q ??= new THREE.Quaternion(), eu = this._e ??= new THREE.Euler();
    this.root.updateMatrixWorld(true);
    const keep = { walk: .75, dance: .45, charleston: .25, bow: 0 }[this.clip] ?? 1, amount = this.frozen ? 0 : this.lookAmount * keep;
    // hold the head level: mocap necks carry the actor's lean
    const level = this.frozen ? 0 : ({ dance: .5, charleston: .4, bow: 0 }[this.clip] ?? .92); this.level = damp(this.level ?? level, level, 5, dt);
    q.identity().slerp(H.quaternion.clone().invert(), this.level * .6); H.quaternion.multiply(q); q.identity().slerp(this.bone.neck.quaternion.clone().invert(), this.level * .5); this.bone.neck.quaternion.multiply(q); H.parent.updateMatrixWorld(true);
    eu.setFromQuaternion(H.getWorldQuaternion(q), 'YXZ'); q.setFromAxisAngle(v.set(0, 0, 1), -eu.z * this.level); H.quaternion.multiply(q); H.updateMatrixWorld(true);
    // direction to the target in the chest's frame, minus what the motion already does
    v.setFromMatrixPosition(H.matrixWorld); v.y += .06; const to = this.look.clone().sub(v).normalize(), par = H.parent;
    const local = to.clone().applyQuaternion(H.getWorldQuaternion(q).invert());
    let yaw = Math.atan2(local.x, local.z), pitch = Math.asin(THREE.MathUtils.clamp(local.y, -1, 1)); const behind = smooth(1.9, 1.2, Math.abs(yaw));
    const hy = THREE.MathUtils.clamp(yaw * .72, -.95, .95) * amount * behind, hp = THREE.MathUtils.clamp(pitch * .6, -.4, .4) * amount * behind;
    this.headTurn.yaw = damp(this.headTurn.yaw, hy, 4.2, dt); this.headTurn.pitch = damp(this.headTurn.pitch, hp, 4.2, dt);
    const nod = this.speech ? Math.sin(this.clock * 5.1) * .018 + Math.sin(this.clock * 2.3) * .022 : 0, tilt = this.frozen ? 0 : Math.sin(this.clock * .41) * .028 + (this.tilt ?? 0);
    q.setFromEuler(eu.set(-this.headTurn.pitch * .4, this.headTurn.yaw * .4, 0, 'YXZ')); this.bone.neck.quaternion.multiply(q);
    q.setFromEuler(eu.set(-this.headTurn.pitch * .6 + nod, this.headTurn.yaw * .6, tilt, 'YXZ')); H.quaternion.multiply(q);
    H.updateWorldMatrix(true, true);
    if (!this.frozen && this.neckFollow !== 0) this.followHead(this.neckFollow ?? 1);
    local.copy(to).applyQuaternion(H.getWorldQuaternion(q).invert()); yaw = Math.atan2(local.x, local.z); pitch = Math.asin(THREE.MathUtils.clamp(local.y, -1, 1));
    if ((e.next -= dt) < 0) { e.next = .5 + Math.random() * 2.2; e.sx = (Math.random() - .5) * .07; e.sy = (Math.random() - .5) * .04; }
    const seen = Math.abs(yaw) < 1.1 ? this.lookAmount : 0, k = this.frozen ? 0 : 1;
    e.yaw = damp(e.yaw, THREE.MathUtils.clamp(yaw, -.5, .5) * seen * k + e.sx * k, 22, dt); e.pitch = damp(e.pitch, THREE.MathUtils.clamp(pitch, -.32, .3) * seen * k + e.sy * k, 22, dt);
    // Align the neutral visual axis with the portrait while retaining gaze motion.
    const photo = this.maps.face, ep = this.eyeParams;
    this.eyes[0].rotation.set(-e.pitch - (photo ? ep.gazePitchL : 0), e.yaw + (photo ? ep.gazeYawL : 0), 0, 'YXZ');
    this.eyes[1].rotation.set(-e.pitch - (photo ? ep.gazePitchR : 0), e.yaw + (photo ? ep.gazeYawR : 0), 0, 'YXZ');
  }

  setEyeParams(patch = {}) {
    Object.assign(this.eyeParams, patch);
    const ep = this.eyeParams, eu = this.eyeUniforms;
    if (eu) {
      const setSrgb = (u, r, g, b) => u.value.setRGB(r, g, b, THREE.SRGBColorSpace);
      setSrgb(eu.irisBase, ep.irisBaseR, ep.irisBaseG, ep.irisBaseB);
      setSrgb(eu.irisLight, ep.irisLightR, ep.irisLightG, ep.irisLightB);
      setSrgb(eu.irisRing, ep.irisRingR, ep.irisRingG, ep.irisRingB);
      setSrgb(eu.pupil, ep.pupilR, ep.pupilG, ep.pupilB);
      setSrgb(eu.scleraBase, ep.scleraBaseR, ep.scleraBaseG, ep.scleraBaseB);
      setSrgb(eu.scleraCorner, ep.scleraCornerR, ep.scleraCornerG, ep.scleraCornerB);
      setSrgb(eu.lashColor, ep.lashR, ep.lashG, ep.lashB);
      eu.eyeTint.value.set(ep.eyeTintR, ep.eyeTintG, ep.eyeTintB);
      eu.rimTint.value.set(ep.rimTintR, ep.rimTintG, ep.rimTintB);
      for (const k of [
        'irisRadius', 'irisEdgeOut', 'irisEdgeIn', 'irisRingStart', 'irisFiberLo', 'irisFiberHi', 'irisLowerGlow',
        'pupilOut', 'pupilIn', 'scleraCornerLo', 'eyeCornerLo', 'eyeCornerDark',
        'eyeLidShadowLo', 'eyeLidShadowHi', 'eyeLidShadow', 'eyeTopShadowLo', 'eyeTopShadowHi', 'eyeTopShadow',
        'eyeClearcoat', 'eyeSpec', 'eyeRoughness', 'tearOpacity',
        'cornerXScale', 'cornerYOff', 'cornerRadOut', 'cornerRadIn', 'cornerDark',
        'rimYOff', 'rimCurve', 'rimWidthOut', 'rimWidthIn', 'rimStrength',
        'ductX', 'ductY', 'ductStrength', 'rimInwardHi', 'rimInwardLo',
        'upperLinerY', 'upperLinerCurve', 'upperLinerWidth', 'upperLinerDark', 'upperLinerOuterBias',
        'lashDensityUpper', 'lashDensityLower', 'lashLowerWarp', 'lashWidthRoot', 'lashWidthTip', 'lashLowerWidthScale',
        'lashLowerTipScale', 'lashLowerAlpha', 'lashAlpha', 'lashRndLo', 'lashRndHi',
        'lashLowerDuctLo', 'lashLowerDuctHi', 'lashLowerCutHi', 'lashLowerCutLo', 'lashLowerStrandVar',
      ]) eu[k].value = ep[k];
    }
    this.applied = null;
    this.gaze(0);
    this.face(0);
    this.root.updateMatrixWorld(true);
  }

  face(dt) {
    const w = {}, add = (k, v) => { w[k] = (w[k] ?? 0) + v; }, target = this.mood;
    for (const k of new Set([...Object.keys(this.weights), ...Object.keys(target)])) { const v = damp(this.weights[k] ?? 0, target[k] ?? 0, 7, dt); if (Math.abs(v) < .001 && !target[k]) delete this.weights[k]; else { this.weights[k] = v; add(k, v); } }
    if (this.speech) for (const [k, v] of Object.entries(this.speak(dt))) add(k, v);
    const b = this.blink; if (!this.frozen) { if (b.t < 0 && (b.next -= dt) < 0) b.t = 0; if (b.t >= 0) { b.t += dt; const x = b.t < .075 ? smooth(0, .075, b.t) : 1 - smooth(.10, .26, b.t); add('eyeBlink_L', x); add('eyeBlink_R', x); if (b.t > .27) { b.t = -1; b.next = Math.random() < .15 ? .12 : 1.6 + Math.random() * 3.6; } } }
    const e = this.eye, X = Math.min(1, Math.abs(e.yaw) / .5), Y = Math.min(1, Math.abs(e.pitch) / .4);
    if (e.yaw > 0) { add('eyeLookOut_L', X); add('eyeLookIn_R', X); } else { add('eyeLookIn_L', X); add('eyeLookOut_R', X); }
    for (const s of ['_L', '_R']) add((e.pitch > 0 ? 'eyeLookUp' : 'eyeLookDown') + s, Y * .9);
    if (!this.frozen) { add('eyeWide_L', .03); add('eyeWide_R', .03); add('browInnerUp_L', Math.max(0, e.pitch) * .5); add('browInnerUp_R', Math.max(0, e.pitch) * .5); add('mouthSmile_L', .05 + .03 * Math.sin(this.clock * .5)); add('mouthSmile_R', .05); }
    // Fade the wider photo pose out as the eyelids close.
    for (const [key, openKey] of [['eyeBlink_L', 'openL'], ['eyeBlink_R', 'openR']]) {
      const openness = 1 - Math.min(1, w[key] ?? 0);
      add(key, this.maps.face ? this.eyeParams[openKey] * openness : -.13);
    }
    for (const s of ['_L', '_R']) if (w['eyeBlink' + s]) { w['eyeBlink' + s] = Math.min(1, w['eyeBlink' + s]); const o = 1 - w['eyeBlink' + s]; for (const k of ['eyeSquint', 'eyeWide', 'eyeLookDown', 'eyeLookUp']) if (w[k + s]) w[k + s] *= o; }
    add('jawOpen', -.055 * (1 - Math.min(1, (w.jawOpen ?? 0) * 8)));
    this.uShut.value.set(w.eyeBlink_L ?? 0, w.eyeBlink_R ?? 0);
    this.uLid.value = .36 - .5 * ((w.eyeBlink_L ?? 0) + (w.eyeBlink_R ?? 0)) / 2;
    this.morph(w);
  }

  // text to mouth shapes; the voice, if there is one, only sets the pace
  say(text, seconds) {
    const V = { a: { jawOpen: .42, mouthLowerDown_L: .22, mouthLowerDown_R: .22, mouthUpperUp_L: .12, mouthUpperUp_R: .12 }, e: { jawOpen: .24, mouthStretch_L: .28, mouthStretch_R: .28, mouthLowerDown_L: .22, mouthLowerDown_R: .22, mouthSmile_L: .1, mouthSmile_R: .1 }, i: { jawOpen: .15, mouthSmile_L: .26, mouthSmile_R: .26, mouthLowerDown_L: .2, mouthLowerDown_R: .2 }, o: { jawOpen: .32, mouthFunnel: .5, mouthPucker: .18 }, u: { jawOpen: .13, mouthPucker: .62, mouthFunnel: .22 }, m: { mouthPress_L: .3, mouthPress_R: .3, mouthRollLower: .28, mouthRollUpper: .2 }, f: { jawOpen: .07, mouthRollLower: .5, mouthUpperUp_L: .22, mouthUpperUp_R: .22 }, l: { jawOpen: .2, mouthLowerDown_L: .16, mouthLowerDown_R: .16 }, s: { jawOpen: .06, mouthStretch_L: .2, mouthStretch_R: .2, mouthLowerDown_L: .24, mouthLowerDown_R: .24, mouthUpperUp_L: .1, mouthUpperUp_R: .1 }, w: { jawOpen: .1, mouthPucker: .5 }, _: {} };
    const M = { b: 'm', p: 'm', m: 'm', f: 'f', v: 'f', w: 'w', q: 'w', r: 'w', o: 'o', u: 'u', a: 'a', e: 'e', i: 'i', y: 'i', s: 's', z: 's', c: 's', x: 's', j: 's', t: 'l', d: 'l', n: 'l', l: 'l', g: 'l', k: 'l', h: 'a' };
    const seq = []; let t = 0; const src = text.toLowerCase().replace(/oo|ou/g, 'u').replace(/ee|ea/g, 'i').replace(/th/g, 'l').replace(/sh|ch/g, 'w').replace(/ck/g, 'k').replace(/e\b(?<=\w\we)/g, '').replace(/(.)\1/g, '$1');
    const words = []; let start = true;
    for (const c of src) { const v = M[c]; const d = !v ? (/[.!?]/.test(c) ? .34 : /[,;:]/.test(c) ? .2 : .045) : 'aeiou'.includes(v) ? .115 : .07; if (!v) start = true; else if (start) { words.push(t); start = false; } seq.push([t, V[v ?? '_'], 'aeiou'.includes(v)]); t += d; }
    seq.push([t, V._, false]); const k = seconds ? seconds / t : 1; this.speech = { seq, end: t + .2, t: -.05, rate: 1 / k, cur: {}, words, brow: 0 }; return (t + .2) * k;
  }
  sync(wordIndex) { const s = this.speech; if (s && s.words[wordIndex] !== undefined) { const d = s.words[wordIndex] - s.t; if (Math.abs(d) > .06) s.t += d * .8; } }
  speak(dt) {
    const s = this.speech; s.t += dt * s.rate; let i = s.i ?? 0; while (i < s.seq.length - 1 && s.seq[i + 1][0] <= s.t + .05) i++; while (i > 0 && s.seq[i][0] > s.t + .05) i--; s.i = i;
    const goal = s.t < 0 ? {} : s.seq[i][1]; for (const k of new Set([...Object.keys(s.cur), ...Object.keys(goal)])) s.cur[k] = damp(s.cur[k] ?? 0, goal[k] ?? 0, 24, dt);
    const lift = .16 + .16 * Math.sin(s.t * 2.1), out = { ...s.cur, browOuterUp_L: Math.max(0, lift), browOuterUp_R: Math.max(0, lift), browInnerUp_L: Math.max(0, lift * .6), browInnerUp_R: Math.max(0, lift * .6) };
    if (s.t > s.end) { this.speech = null; this.onSpoken?.(); } return out;
  }

  // ------------------------------------------------------------------ frame
  update(dt) {
    dt = Math.min(dt, .1); this.clock += dt;
    this.pose(dt); this.gaze(dt); this.face(dt); this.root.updateMatrixWorld(true);
    this.simulate(dt);
  }

  // fingers rest side by side; the model was built with them spread
  gather(f, s, open, rest = 0) {
    const way = i => this.bone[`f${i}2${s}`].rest.clone().sub(this.bone[`f${i}1${s}`].rest).normalize();
    const q = (this._gather ??= {})[f + s] ??= new THREE.Quaternion().setFromUnitVectors(way(f), way(f).lerp(way(3), f === 1 ? .42 : .72).normalize());
    return (this._spread ??= new THREE.Quaternion()).identity().slerp(q, (1 - open * .7) * (1 + rest * .3));
  }

  simulate(dt) {
    const H = this.bone.head.matrixWorld, U = this.uHead.value, last = this._lh ??= new THREE.Matrix4().copy(H), now = H.clone(), v = new THREE.Vector3();
    const at = (n, x, y, z) => v.set(x, y, z).applyMatrix4(this.bone[n].matrixWorld), h = this.bone.head.rest;
    const reset = this.resetSim; this.resetSim = false;
    this.acc = Math.min((this.acc ?? 0) + dt, .05); let steps = 0; const step = 1 / 60; while (this.acc >= step - 1e-4) { this.acc -= step; steps++; }
    if (reset) steps = Math.max(steps, 1);
    // A reset drops the coat skirt on the pose she is in now and lets it settle before anything is drawn, so restoring a pose never shows it cutting through her
    if (reset && this.parts.skirt.visible) for (let i = 0; i < 120; i++) this.stepSkirt(step, i === 0);
    const head = (n, r, p) => this.ball[n].set(p.x, p.y, p.z, r);
    head(0, .083 * HEAD, at('head', 0, 1.69+.02 - h.y, .008 - h.z)); head(1, .080 * HEAD, at('head', 0, 1.683+.02 - h.y, .058 - h.z)); head(2, .058 * HEAD, at('head', 0, 1.60+.02 - h.y, .072 - h.z)); head(3, .052, at('neck', 0, .03, .0));
    const co = this.parts.coat.visible ? .022 : this.parts.jacket.visible ? .016 : 0; head(4, .070 + co, at('armL', -.03, .0, 0)); head(5, .070 + co, at('armR', .03, .0, 0)); head(6, .062 + co, at('neck', 0, -.03, .0));
    const a = new THREE.Vector3(), b = new THREE.Vector3(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1); last.decompose(a, qa, one); now.decompose(b, qb, one); one.setScalar(HEAD);
    for (let i = 1; i <= steps; i++) {
      const t = i / steps; U.compose(v.lerpVectors(a, b, t), qa.clone().slerp(qb, t), one); this.uTime.value += step;
      if (this.gpu) { if (reset && i === 1) this.renderer.compute(this.hairInit); if (this.hair.visible) this.renderer.compute(this.hairStep); }
      if (this.parts.skirt.visible) this.stepSkirt(step);
    }
    U.copy(now); if (steps) last.copy(now);
    if (this.parts.coat.visible) this.clearCoat();
    this.uClip.value.copy(this.parts.clip.position).applyMatrix4(U); this.uClipN.value.set(0, 0, 1).applyQuaternion(this.parts.clip.quaternion).transformDirection(U);
    if (!this.gpu) { const s = this._lag ??= { p: b.clone(), v: new THREE.Vector3() }; s.p.lerp(b, 1 - Math.exp(-9 * dt)); this.uLag.value.copy(s.p).sub(b).clampLength(0, .03); }
    this.uSkull.value.copy(at('head', 0, 1.675+.02 - h.y, .02 - h.z));
    if (this.parts.skirt.visible && steps) { this.sk.p.set(this.sk.top, 0); const g = this.parts.skirt.geometry; this.refine(this.sk.p, g.attributes.position.array); g.attributes.position.needsUpdate = true; g.computeVertexNormals(); }
  }

  // the outer layer: 'coat', 'jacket' or nothing (true means the coat). It hides what it covers, so sleeves never fight with the arms inside them
  wear(on) {
    const coat = on === true || on === 'coat', jacket = on === 'jacket';
    this.parts.coat.visible = this.parts.skirt.visible = coat; this.parts.jacket.visible = jacket; this.parts.top.castShadow = !(coat || jacket);
    this.uCoat.value = +coat; this.uJacket.value = +jacket; this.resetSim = true;
  }

  setLights(list) { list.forEach((l, i) => { this.lights.dir[i].copy(l.position).sub(l.target.position).normalize(); this.lights.col[i].set(l.color.r, l.color.g, l.color.b).multiplyScalar(l.intensity * (l.visible ? 1 : 0)); }); }
  get triangles() { let n = 0; this.root.traverse(o => { if (o.isMesh && o.visible) n += (o.geometry.index ?? o.geometry.attributes.position).count / 3 * (o.count ?? 1); }); return n; }
}

