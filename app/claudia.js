// Claudia: a rigged, simulated character for three.js WebGPU.
// Face: USC ICT-FaceKit fitted to her reference sheet. Body: MakeHuman. Motion: CMU mocap.
import * as THREE from 'three/webgpu';
import { Fn, attribute, cameraPosition, clamp, color, cross, dFdx, dFdy, dot, float, floor, fract, fwidth, instanceIndex, instancedArray, int, ivec2, Loop, max, mix, mx_noise_float, normalize, normalLocal, normalView, positionLocal, positionView, positionWorld, pow, select, sin, smoothstep, sqrt, textureLoad, texture, uniform, uniformArray, uv, varying, vec2, vec3, vec4, length, abs, cos, exp, faceDirection, If, normalWorld } from 'three/tsl';

const TYPES = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array, int16: Int16Array, uint8: Uint8Array };
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const damp = (a, b, k, dt) => a + (b - a) * (1 - Math.exp(-k * dt));

async function bytes(url, onBytes) {
  const res = await fetch(url);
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

// her head against her shoulders, measured from the photo
export const HEAD = .93;

// The head and torso overlap at the collar. Use the same rest-space
// displacement on both meshes and blend out before the clavicles.
function fitPhotoNeck(points) {
  for (let i = 0; i < points.length; i += 3) {
    const x = points[i], y = points[i + 1], z = points[i + 2];
    const neck = smooth(1.435, 1.501, y) * smooth(1.565, 1.539, y);
    const throat = smooth(-.022, .055, z) * smooth(.104, .071, z);
    points[i + 2] -= .023 * neck * throat * smooth(.077, .032, Math.abs(x));
  }
}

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
    this.lights = { dir: [0, 1, 2].map(() => new THREE.Vector3(0, 1, 0)), col: [0, 1, 2].map(() => new THREE.Vector3(1, 1, 1)) };
  }

  async load(base = 'assets/', progress, { photoFace = false } = {}) {
    const loader = new THREE.TextureLoader();
    const [man, mot, bin, motion, skin, skin2, face] = await Promise.all([
      fetch(base + 'claudia.json').then(r => r.json()), fetch(base + 'motion.json').then(r => r.json()),
      bytes(base + 'claudia.data.json', progress), bytes(base + 'motion.data.json', progress),
      loader.loadAsync(base + 'skin.jpg'), loader.loadAsync(base + 'skin2.jpg'),
      photoFace ? loader.loadAsync(base + 'photo-face.png') : null]);
    this.man = man; this.mot = mot; this.motion = motion;
    this.arr = n => { const [o, l, t] = man.arrays[n]; return new TYPES[t](bin, o, l); };
    skin.colorSpace = THREE.SRGBColorSpace;
    for (const t of [skin, skin2]) { t.anisotropy = 8; t.repeat.set(.5, 1); t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; }
    if (face) { face.colorSpace = THREE.SRGBColorSpace; face.anisotropy = 8; }
    this.maps = { skin, skin2, face };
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
    if (this.maps.face && name === 'body') fitPhotoNeck(pos);
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('rest', new THREE.BufferAttribute(pos.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(this.arr(name + '.i'), 1));
    if (this.man.arrays[name + '.uv']) g.setAttribute('uv', new THREE.BufferAttribute(this.arr(name + '.uv'), 2));
    if (this.man.arrays[name + '.bind']) g.setAttribute('trim', new THREE.BufferAttribute(this.arr(name + '.bind'), 1));
    if (this.man.arrays[name + '.ao']) g.setAttribute('ao', new THREE.BufferAttribute(Float32Array.from(this.arr(name + '.ao'), v => v / 255), 1));
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(Uint16Array.from(this.arr(name + '.si')), 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(Float32Array.from(this.arr(name + '.sw'), v => v / 255), 4));
    g.computeVertexNormals();
    const m = new THREE.SkinnedMesh(g, material);
    m.bind(this.skeleton, new THREE.Matrix4()); m.frustumCulled = false; m.name = name;
    m.castShadow = opts.cast ?? true; m.receiveShadow = opts.receive ?? true;
    this.root.add(m); this.parts[name] = m; return m;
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
    this.uShut = uniform(0);
    let albedo = skin.rgb;
    if (face) {
      // Photographed lashes stretch across a shut lid. Return to the rig's
      // painted eyelids locally while the blink is active.
      const lids = this.man.eyes.c.map(center => {
        const offset = rest.sub(vec3(...center)).mul(vec3(1, 1.5, 1));
        return smoothstep(.016, .026, length(offset));
      });
      const coverage = mix(float(1), lids[0].mul(lids[1]), this.uShut);
      albedo = mix(skin.rgb, face.rgb, face.a.mul(coverage));
    }
    M.skin = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, specularIntensity: .62, ior: 1.42 });
    // the soft plane under her jaw turns away from the light, which is what draws the chin
    const under = smoothstep(-.15, -.75, normalLocal.y).mul(smoothstep(1.556, 1.535, rest.y)), neck = smoothstep(1.475, 1.53, rest.y).mul(smoothstep(.092, .066, rest.z)).mul(smoothstep(1.575, 1.55, rest.y));
    const base = smoothstep(1.535, 1.492, rest.y);   // the painted neck melts into the body's own colour
    M.skin.colorNode = vec4(mix(albedo, color(0xbd8a77), base).mul(mix(vec3(1), vec3(.62, .50, .46), max(under, neck.mul(.25)))), 1); M.skin.roughnessNode = dat.r; M.skin.emissiveNode = glow(albedo, dat.b.mul(base.oneMinus()));
    const collar = face ? smoothstep(1.524, 1.504, rest.y) : float(0);
    M.skin.normalNode = bump(dat.g, collar.oneMinus().mul(.00034));
    M.skin.clearcoat = .22; M.skin.clearcoatRoughnessNode = dat.r.mul(.75);
    // how much open sky each point sees at rest, measured when the model was built
    const ao = attribute('ao', 'float'), shut = (m, k = .55) => { m.aoNode = ao; const c = m.colorNode; m.colorNode = vec4(c.rgb.mul(mix(float(1 - k), float(1), smoothstep(.0, .62, ao))), 1); };
    const tone = mx_noise_float(rest.mul(24)).mul(.5).add(mx_noise_float(rest.mul(70)).mul(.25));
    const fk = smoothstep(.62, .80, mx_noise_float(rest.mul(330))).mul(smoothstep(1.2, 1.36, rest.y)).mul(.30);
    // same base colour as the painted head where the two meet
    const bodyCol = mix(mix(color(0xbd8a77), color(0xb07c68), clamp(tone.mul(.5).add(.12), 0, .5).mul(smoothstep(1.50, 1.44, rest.y))), color(0xb07a58), fk.mul(smoothstep(1.50, 1.46, rest.y)));
    M.body = new THREE.MeshPhysicalNodeMaterial({ roughness: .5, specularIntensity: .62, ior: 1.42 });
    M.body.colorNode = bodyCol; M.body.emissiveNode = glow(bodyCol, float(0));
    if (face) {
      M.skin.colorNode = vec4(mix(M.skin.colorNode.rgb, bodyCol, collar), 1);
      M.skin.roughnessNode = mix(dat.r, float(.5), collar);
      M.skin.clearcoatNode = collar.oneMinus().mul(.22);
    }
    const mouthDark = smoothstep(.035, .085, positionLocal.z);   // the throat falls into shadow
    M.mouth = new THREE.MeshPhysicalNodeMaterial({ color: 0x7c2f2c, roughness: .42, side: THREE.DoubleSide });
    M.mouth.colorNode = color(0x7c2f2c).mul(smoothstep(.10, .145, rest.z).mul(.9).add(.06));
    M.gums = new THREE.MeshPhysicalNodeMaterial({ roughness: .28 }); M.gums.colorNode = color(0xb65a56).mul(smoothstep(.085, .145, rest.z).mul(.85).add(.12));
    M.teeth = new THREE.MeshPhysicalNodeMaterial({ roughness: .22, clearcoat: .4, clearcoatRoughness: .15 }); M.teeth.colorNode = color(0xeee6da).mul(smoothstep(.098, .142, rest.z).mul(.78).add(.12));
    M.sock = new THREE.MeshStandardNodeMaterial({ color: 0x8a4a42, roughness: .6, side: THREE.DoubleSide });
    // eyes, drawn in the eyeball's own space (looks down +Z)
    const e = attribute('rest', 'vec3').div(this.man.eyes.r), r = length(e.xy), a = e.y.atan(e.x);
    const R = face ? .46 : .425, ir = r.div(R);
    const fib = mx_noise_float(vec3(cos(a).mul(9), sin(a).mul(9), ir.mul(1.3))).mul(.5).add(mx_noise_float(vec3(cos(a).mul(24), sin(a).mul(24), ir.mul(2.2))).mul(.4)).add(.5);
    let iris = mix(color(0x26365f), color(0x7d98c8), clamp(fib, 0, 1).mul(smoothstep(.25, .75, ir)));
    iris = mix(iris, color(0xa89a78), smoothstep(.62, .34, ir).mul(.42));
    iris = iris.mul(smoothstep(1.02, .80, ir).mul(.85).add(.15));
    const vein = smoothstep(.45, .8, mx_noise_float(vec3(e.x.mul(5), e.y.mul(22), e.z.mul(5)))).mul(smoothstep(.45, .95, abs(e.x))).mul(.25);
    let sclera = mix(color(0xb3a7a4), color(0x9c6c66), smoothstep(.55, 1., abs(e.x)).mul(.5).add(vein));
    const front = smoothstep(0, .2, e.z);
    let ec = mix(sclera, iris, smoothstep(1.03, .95, ir).mul(front));
    ec = mix(ec, color(0x050506), smoothstep(.36, .32, ir).mul(front));
    M.eye = new THREE.MeshPhysicalNodeMaterial({ roughness: .32, clearcoat: 1, clearcoatRoughness: .02, specularIntensity: .5 });
    // the upper lid shades the ball
    this.uLid = uniform(.36);
    M.eye.colorNode = ec.mul(smoothstep(this.uLid, this.uLid.sub(.42), e.y).mul(.74).add(.26)).mul(smoothstep(-.75, -.35, e.y).mul(.25).add(.75));
    if (face) {
      // Soften the transition from the photographed lids to the rotating eyes.
      const corners = smoothstep(.38, .95, abs(e.x));
      const lidShadow = smoothstep(-.35, .16, e.y);
      M.eye.colorNode = M.eye.colorNode.mul(vec3(.79, .77, .64))
        .mul(corners.mul(-.6).add(1)).mul(lidShadow.mul(-.55).add(1));
      M.eye.clearcoat = .55;
    }
    M.tear = new THREE.MeshPhysicalNodeMaterial({ color: 0xffffff, roughness: .05, transparent: true, opacity: face ? .04 : .16, depthWrite: false });
    M.occ = new THREE.MeshBasicNodeMaterial({ color: 0x2a0f0c, transparent: true, depthWrite: false }); M.occ.opacityNode = float(0);
    // lashes: hairs drawn along the strip, thinner once the lids meet and both rows overlap
    const lu = uv(), cell = lu.x.mul(95), id = floor(cell), rnd = fract(sin(id.mul(12.9898)).mul(43758.5));
    M.lash = new THREE.MeshBasicNodeMaterial({ color: 0x171010, side: THREE.DoubleSide, transparent: true, depthWrite: false });
    const row6 = fract(lu.y.sub(.0005).mul(6)), tip = float(1).sub(row6), hx = abs(fract(cell.add(tip.mul(tip).mul(rnd.sub(.5)).mul(1.6))).sub(.5));
    const upper = smoothstep(.49, .51, lu.y), wd = mix(float(.21), float(.06), tip);
    M.lash.opacityNode = smoothstep(wd.add(fwidth(cell).mul(.6)), wd.sub(fwidth(cell).mul(.4)), hx).mul(smoothstep(rnd.mul(.3).add(.72), rnd.mul(.3).add(.5), tip.mul(mix(float(1.7), float(1), upper)))).mul(mix(float(.5), float(1), upper)).mul(this.uShut.mul(-.55).add(1));
    if (face) M.lash.opacityNode = M.lash.opacityNode.mul(.65);
    // cloth
    const weave = (f) => sin(rest.x.mul(f)).mul(sin(rest.y.mul(f)));
    const calm = f => clamp(float(1.6).sub(fwidth(rest.x.mul(f)).add(fwidth(rest.y.mul(f)))), 0, 1);
    this.tint = { top: uniform(new THREE.Color(0xf0f5f8)), pants: uniform(new THREE.Color(0x17181b)), coat: uniform(new THREE.Color(0x59636b)), streak: uniform(new THREE.Color(0xd97757)), hair: uniform(new THREE.Color(0x110f12)) };
    const trim = attribute('trim', 'float');
    // the fuzz on cloth catches light where it turns away from you
    const nap = k => pow(float(1).sub(clamp(abs(dot(normalView, normalize(positionView))), 0, 1)), 3).mul(k).add(1);
    const ribs = sin(rest.x.mul(1750)).mul(clamp(float(1.7).sub(fwidth(rest.x.mul(1750))), 0, 1)).mul(trim.oneMinus());
    M.top = new THREE.MeshPhysicalNodeMaterial({ roughness: .86, side: THREE.DoubleSide });
    M.top.colorNode = this.tint.top.mul(ribs.mul(.045).add(.955)); M.top.normalNode = select(trim.greaterThan(.5), normalView, bump(ribs.mul(.00016).add(mx_noise_float(rest.mul(vec3(34, 16, 34))).mul(.0011)), float(1)));
    this.uCoat = uniform(1);
    M.top.opacityNode = select(abs(rest.x).greaterThan(mix(float(.098), float(.080), smoothstep(1.05, 1.3, rest.y))).or(rest.z.lessThan(.03)).and(this.uCoat.greaterThan(.5)).or(rest.y.lessThan(1.045)), float(0), float(1)); M.top.alphaTest = .5;
    const hd = this.bone.handL.rest, fo = this.bone.foreL.rest.clone().sub(hd).normalize(), along = abs(rest.x).sub(hd.x).mul(fo.x).add(rest.y.sub(hd.y).mul(fo.y)).add(rest.z.sub(hd.z).mul(fo.z));
    M.body.opacityNode = select(abs(rest.x).greaterThan(.125).and(along.greaterThan(.035)).or(abs(rest.x).lessThan(.3).and(rest.z.lessThan(.0)).and(rest.y.greaterThan(1.1)).and(rest.y.lessThan(1.478))).or(abs(rest.x).greaterThan(.088).and(abs(rest.x).lessThan(.3)).and(rest.z.lessThan(.035)).and(rest.y.greaterThan(1.34))).and(this.uCoat.greaterThan(.5)), float(0), float(1)); M.body.alphaTest = .5;
    M.pants = new THREE.MeshPhysicalNodeMaterial({ roughness: .74, side: THREE.DoubleSide });
    const crease = smoothstep(.0045, .0, abs(abs(rest.x).sub(mix(float(.168), float(.112), smoothstep(.1, .9, rest.y))))).mul(smoothstep(.0, .05, rest.z)).mul(smoothstep(.95, .85, rest.y));
    M.pants.opacityNode = select(rest.z.lessThan(-.02).and(rest.y.greaterThan(.74)).and(this.uCoat.greaterThan(.5)), float(0), float(1)); M.pants.alphaTest = .5; M.pants.colorNode = this.tint.pants.mul(nap(1.2));
    // under the coat the trousers sit closer to the leg, so the two cloths never cross
    M.pants.positionNode = positionLocal.sub(normalLocal.mul(smoothstep(.06, .10, abs(rest.x)).mul(smoothstep(.40, .60, rest.y)).mul(this.uCoat).mul(.024)));
    M.pants.normalNode = bump(weave(2600).mul(calm(2600)).mul(.00006).add(mx_noise_float(rest.mul(vec3(17, 9, 17))).mul(.0034)).add(crease.mul(.0012)), float(1));
    M.coat = new THREE.MeshPhysicalNodeMaterial({ roughness: .9, side: THREE.DoubleSide });
    // wool twill: diagonal yarns, a little uneven in colour, edges stitched
    const face2 = normalLocal.mul(normalLocal), yarn = (u, v) => { const p = u.mul(1500).add(v.mul(1700)); return sin(p).mul(clamp(float(1.5).sub(fwidth(p).mul(1.3)), 0, 1)); };
    const twill = yarn(rest.x, rest.y).mul(face2.z).add(yarn(rest.z, rest.y).mul(face2.x)).add(yarn(rest.x, rest.z).mul(face2.y)), far = clamp(float(1.4).sub(length(fwidth(rest)).mul(900)), 0, 1);
    const heather = mx_noise_float(rest.mul(vec3(900, 260, 900))).mul(far).mul(.10).add(mx_noise_float(rest.mul(vec3(40, 22, 40))).mul(.05)).add(1);
    const horn = select(trim.greaterThan(3.5), float(1), float(0)), wool = this.tint.coat.mul(heather.add(twill.mul(.07))).mul(nap(.55));
    const stitch = smoothstep(.05, .0, abs(trim.sub(2.12))).mul(select(trim.greaterThan(2.7), float(0), float(1)));
    M.coat.colorNode = mix(wool.mul(stitch.mul(-.35).add(1)), color(0x1a1412), horn).mul(select(faceDirection.greaterThan(0), float(1), float(.45))); M.coat.roughnessNode = mix(float(.9), float(.28), horn);
    const seam = smoothstep(.0016, .0, abs(rest.x)).mul(smoothstep(.0, -.02, rest.z));
    M.coat.normalNode = bump(mx_noise_float(rest.mul(vec3(22, 10, 22))).mul(.0040).add(mx_noise_float(rest.mul(vec3(9, 34, 9))).mul(smoothstep(.17, .25, abs(rest.x))).mul(.0050)).add(twill.mul(.00009)).sub(seam.mul(.0012)), float(1));
    M.skirt = M.coat.clone();
    M.skirt.colorNode = M.coat.colorNode.mul(.88); M.skirt.normalNode = bump(mx_noise_float(rest.mul(vec3(26, 14, 26))).mul(.0016).add(twill.mul(.00007)), float(1));
    M.shoes = new THREE.MeshPhysicalNodeMaterial({ roughness: .55, side: THREE.DoubleSide });
    const panel = smoothstep(.0012, .0, abs(sin(rest.z.mul(46).add(rest.y.mul(30))).mul(.02))).mul(select(trim.lessThan(.5), float(1), float(0)));
    M.shoes.colorNode = mix(color(0xe4e3dc), color(0xd2d2cb), trim.mul(.5)).mul(panel.mul(-.18).add(1));
    M.clay = new THREE.MeshPhysicalNodeMaterial({ roughness: .3, clearcoat: .8, clearcoatRoughness: .12 }); M.clay.colorNode = color(0xf08a1c);
    for (const m of [M.skin, M.body, M.top, M.pants, M.shoes]) shut(m, m === M.skin || m === M.body ? .38 : .55); shut(M.coat, .5); shut(M.mouth, .3); shut(M.gums, .3); shut(M.teeth, .3);
  }

  makeMeshes() {
    const M = this.mat;
    this.skinned('h_skin', M.skin); this.skinned('body', M.body);
    this.skinned('h_mouth', M.mouth, { cast: false }); this.skinned('h_sock', M.sock, { cast: false });
    this.skinned('h_gums', M.gums, { cast: false }); this.skinned('h_teeth', M.teeth, { cast: false });
    this.skinned('h_tear', M.tear, { cast: false, receive: false });
    this.skinned('h_lash', M.lash, { cast: false, receive: false });
    this.skinned('top', M.top, { cast: false }); this.skinned('pants', M.pants); this.skinned('shoes', M.shoes); this.skinned('coat', M.coat);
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
      fitPhotoNeck(base);
    }
    this.base = base; this.cur = base.slice(); this.shapes = {};
    for (const [name, mx, len] of this.man.shapes) this.shapes[name] = { i: this.arr('x_' + name + '.i'), d: this.arr('x_' + name + '.d'), k: mx / 32767, len };
    // merged triangles for normals that ignore uv seams
    const s = this.arr('h_skin.src'), idx = this.arr('h_skin.i'); this.skinTri = Uint32Array.from(idx, i => s[i]);
    this.nrm = new Float32Array(n * 3); this.neck = this.arr('h_skin.neck'); this.neckN = this.arr('h_skin.nn');
    // Recompute lighting from the fitted surface instead of the original neck.
    if (this.maps.face) this.neck = new Float32Array(s.length);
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
        // Fit the inner corners and lower arc in the reference camera.
        const inner = smooth(.004, .016, -Math.sign(c[0]) * x);
        const rim = smooth(.026, .017, Math.hypot(x, y)) * smooth(.013, .005, Math.abs(y));
        x += (c[0] > 0 ? -.0018 : .001) * inner * rim;
        cur[o] = c[0] + x;
        const lower = smooth(-.001, -.005, y) * smooth(-.016, -.008, y);
        const arc = smooth(.016, .002, Math.abs(x));
        const blink = w[c[0] > 0 ? 'eyeBlink_L' : 'eyeBlink_R'] ?? 0;
        const openArc = lower * arc * (1 - smooth(0, 1, blink));
        const drop = (c[0] > 0 ? .00125 : .00065) * openArc;
        // Bring the lower rim toward the camera, fading out during blinks.
        z += .0016 * openArc;
        cur[o + 2] = c[2] + z;
        y -= drop;
        cur[o + 1] = c[1] + y;
      }
      const d = Math.hypot(x, y, z), m = R + gap + .0009 * smooth(R * .5, R * .1, Math.hypot(x, y));
      if (d < m && z > 0) { const k = m / d; cur[o] = c[0] + x * k; cur[o + 1] = c[1] + y * k; cur[o + 2] = c[2] + z * k; }
    }
    for (const { src, geo, name } of this.faceMeshes) {
      const p = geo.attributes.position; for (let i = 0; i < src.length; i++) { const a = i * 3, b = src[i] * 3; p.array[a] = cur[b]; p.array[a + 1] = cur[b + 1]; p.array[a + 2] = cur[b + 2]; }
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

  // ------------------------------------------------------------------ hair: every strand is simulated in a compute shader
  makeHair() {
    const H = this.man.hair, n = H.n, K = H.k, q = this.arr('hair.p'), at = this.arr('hair.a');
    const rest = new Float32Array(n * K * 4), h = this.bone.head.rest;
    for (let i = 0; i < n * K; i++) for (let c = 0; c < 3; c++) rest[i * 4 + c] = H.lo[c] + q[i * 3 + c] / 65535 * (H.hi[c] - H.lo[c]) - [h.x, h.y, h.z][c];
    for (let s = 0; s < n; s++) for (let k = 1; k < K; k++) { const a = (s * K + k) * 4; rest[a + 3] = HEAD * Math.hypot(rest[a] - rest[a - 4], rest[a + 1] - rest[a - 3], rest[a + 2] - rest[a - 2]); }
    const info = Float32Array.from(at, v => v / 255);
    this.uHead = uniform(new THREE.Matrix4()); this.uLag = uniform(new THREE.Vector3()); this.uWind = uniform(new THREE.Vector3()); this.uTime = uniform(0);
    // colliders: skull, jaw, neck, shoulders
    this.ball = Array.from({ length: 7 }, () => new THREE.Vector4()); const balls = uniformArray(this.ball, 'vec4');
    const W = 1024, tex = (d, w, f = THREE.RGBAFormat) => { const t = new THREE.DataTexture(d, w, d.length / 4 / w, f, THREE.FloatType); t.needsUpdate = true; return t; };
    let point, meta;
    if (this.gpu) {
      const R = instancedArray(rest, 'vec4'), pos = instancedArray(n * K, 'vec4'), old = instancedArray(n * K, 'vec4'), I = instancedArray(info, 'vec4');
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
    const cutAt = float(1).sub(rnd(6).mul(rnd(7)).mul(.10));           // no two ends are quite level
    const along = t.mul(cutAt), slide = along.mul(K - 1), ka = int(floor(slide)).min(K - 2), kf = slide.sub(float(ka));
    const g0 = point(first.add(ka.sub(1).max(0))), g1 = point(first.add(ka)), g2 = point(first.add(ka.add(1))), g3 = point(first.add(ka.add(2).min(K - 1)));
    const f2 = kf.mul(kf), f3 = f2.mul(kf);   // Catmull-Rom, so the curve has no corners
    const onCurve = g1.mul(2).add(g2.sub(g0).mul(kf)).add(g0.mul(2).sub(g1.mul(5)).add(g2.mul(4)).sub(g3).mul(f2)).add(g1.mul(3).sub(g0).sub(g2.mul(3)).add(g3).mul(f3)).mul(.5);
    const P = onCurve.add(lock), tan = normalize(mix(g2.sub(g0), g3.sub(g1), kf)), eye = normalize(cameraPosition.sub(P)), across = normalize(cross(tan, eye));
    this.uWidth = uniform(.000145); this.uPixel = uniform(.0004);     // uPixel: size of a pixel one metre away
    const taper = float(1).sub(pow(t, 4).mul(.75)), px = length(cameraPosition.sub(P)).mul(this.uPixel);
    mat.positionNode = P.add(across.mul(side).mul(max(this.uWidth.mul(taper), px.mul(.42))));
    const vT = varying(tan, 'vHairT'), vM = varying(info1, 'vHairM'), vt = varying(t, 'vHairK'), vR = varying(vec3(rnd(8), rnd(9), rnd(10)), 'vHairR');
    this.uSkull = uniform(new THREE.Vector3());
    mat.colorNode = Fn(() => {
      const T = normalize(vT), V = normalize(cameraPosition.sub(positionWorld)), out = positionWorld.sub(this.uSkull).mul(vec3(1, .75, 1));
      const N = normalize(out.sub(T.mul(dot(out, T)))), dye = this.tint.streak.mul(mix(vec3(.62, .30, .14), vec3(1.05, .80, .52), vR.x));
      const base = mix(this.tint.hair.mul(vR.x.mul(.9).add(.55)), dye, vM.y).toVar();
      // strands near the scalp sit in the shade of the ones above
      const deep = mix(float(.40), float(1), smoothstep(.10, .85, vM.x.add(vM.w.mul(.30)))).mul(mix(float(.55), float(1), smoothstep(0, .30, vt))).mul(vR.y.mul(.6).add(.7));
      const sum = base.mul(this.uLight.amb).mul(N.y.mul(.35).add(.65)).mul(.8).toVar(), jit = vR.x.sub(.5).mul(.22), glint = vR.z.mul(vR.z).mul(2.2).add(.12);
      Loop({ start: int(0), end: int(3) }, ({ i }) => {
        const L = this.uLight.dir.element(i), C = this.uLight.col.element(i), Hh = normalize(L.add(V)), nl = dot(N, L), lit = smoothstep(-.25, .9, nl);
        const tl = dot(T, L), diff = sqrt(max(float(1).sub(tl.mul(tl)), 0)).mul(lit);
        const lobe = (sh, p) => { const th = dot(normalize(T.add(N.mul(sh))), Hh); return pow(sqrt(max(float(1).sub(th.mul(th)), 0)), p); };
        const s1 = lobe(jit.add(.07), 240), s2 = lobe(jit.sub(.13), 42);
        const rim = pow(float(1).sub(abs(dot(N, V))), 4).mul(clamp(dot(L, V).negate().mul(.6).add(.4), 0, 1)).mul(.5);
        sum.addAssign(C.mul(base.mul(diff).mul(.30).add(vec3(.90, .96, 1.08).mul(s1).mul(lit).mul(glint).mul(.075)).add(base.mul(2.2).add(.010).mul(s2).mul(lit).mul(glint).mul(.30)).add(base.add(.03).mul(rim))));
      });
      return sum.mul(deep);
    })();
    const m = new THREE.Mesh(g, mat); m.count = n * KIDS; m.frustumCulled = false; m.name = 'hair';
    this.hair = m; this.parts.hair = m; this.root.add(m); this.strands = n * KIDS;
    // the guides alone, a little wider, are enough to cast the shadow
    const sm = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, colorWrite: false, depthWrite: false }), i1 = int(instanceIndex).mul(K).add(kk);
    const s0 = point(i1), sd = normalize(point(int(instanceIndex).mul(K).add(kk.add(1).min(K - 1))).sub(point(int(instanceIndex).mul(K).add(kk.sub(1).max(0)))));
    sm.positionNode = s0.add(normalize(cross(sd, this.uLight.dir.element(0))).mul(side).mul(.0009));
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
    const m = new THREE.Mesh(g, this.mat.clay), h = this.bone.head.rest;
    m.position.set(H.clip[0] - h.x, H.clip[1] - h.y, H.clip[2] - h.z);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...H.clipn)); m.castShadow = true;
    this.bone.head.add(m); this.parts.clip = m;
  }

  // ------------------------------------------------------------------ coat skirt: a coarse cloth drives the one you see
  makeSkirt() {
    const { cols: C, rows: R, len } = this.man.skirt, S = this.sk = { C, R, len };
    S.anchor = this.arr('skirt.p'); S.si = this.arr('skirt.si'); S.sw = this.arr('skirt.sw');
    S.p = new Float32Array(C * R * 3); S.o = new Float32Array(C * R * 3); S.top = new Float32Array(C * 3);
    S.dy = len / (R - 1); S.dx = new Float32Array(R * (C - 1));
    const A = S.anchor, cx = 0, cz = .02;
    for (let j = 0; j < R; j++) for (let i = 0; i < C; i++) {
      const x = A[i * 3], z = A[i * 3 + 2] - cz, l = Math.hypot(x, z) || 1, f = 1 + j / (R - 1) * .42, o = (j * C + i) * 3;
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

  stepSkirt(dt, reset) {
    const S = this.sk, { C, R, p, o } = S; this.anchors();
    const cap = this.legs(), hips = this.bone.hips.matrixWorld;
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
      if (it % 3 === 0) for (let j = 1; j < R; j++) for (let i = 0; i < C - 2; i++) link((j * C + i) * 3, (j * C + i + 2) * 3, S.dx[j * (C - 1) + i] + S.dx[j * (C - 1) + i + 1], .22);
      if (it % 2 === 0) for (let i = C * 3; i < p.length; i += 3) for (const [a, b, r0, r1] of cap) {
        const bx = b.x - a.x, by = b.y - a.y, bz = b.z - a.z, t = Math.min(1, Math.max(0, ((p[i] - a.x) * bx + (p[i + 1] - a.y) * by + (p[i + 2] - a.z) * bz) / (bx * bx + by * by + bz * bz)));
        const x = p[i] - a.x - bx * t, y = p[i + 1] - a.y - by * t, z = p[i + 2] - a.z - bz * t, d = Math.hypot(x, y, z), r = r0 + (r1 - r0) * t;
        if (d < r && d > 1e-6) { const k = r / d; p[i] += x * (k - 1); p[i + 1] += y * (k - 1); p[i + 2] += z * (k - 1); }
      }
    }
  }

  legs() {
    const P = n => new THREE.Vector3().setFromMatrixPosition(this.bone[n].matrixWorld), out = [];
    for (const s of 'LR') { const h = P('thigh' + s), k = P('shin' + s), f = P('foot' + s), side = h.clone().sub(P('hips')).setY(0).multiplyScalar(-.12); h.add(side); h.y -= .02; out.push([h, k, .112, .114], [k, f, .114, .112]); }
    return out;
  }

  refine(p, out) {
    const { C, R, U, c, r } = this.sk, w = (t) => [-.5 * t ** 3 + t * t - .5 * t, 1.5 * t ** 3 - 2.5 * t * t + 1, -1.5 * t ** 3 + 2 * t * t + .5 * t, .5 * t ** 3 - .5 * t * t];
    const W = [0, 1, 2].map(k => w(k / U)), tmp = this.sk.tmp ??= new Float32Array(R * c * 3), cl = (v, n) => v < 0 ? 0 : v >= n ? n - 1 : v;
    for (let j = 0; j < R; j++) for (let i = 0; i < c; i++) { const q = i / U | 0, k = W[i % U], o = (j * c + i) * 3; for (let a = 0; a < 3; a++) tmp[o + a] = k[0] * p[(j * C + cl(q - 1, C)) * 3 + a] + k[1] * p[(j * C + q) * 3 + a] + k[2] * p[(j * C + cl(q + 1, C)) * 3 + a] + k[3] * p[(j * C + cl(q + 2, C)) * 3 + a]; }
    for (let j = 0; j < r; j++) { const q = j / U | 0, k = W[j % U], r0 = cl(q - 1, R) * c, r1 = q * c, r2 = cl(q + 1, R) * c, r3 = cl(q + 2, R) * c; for (let i = 0; i < c * 3; i++) out[j * c * 3 + i] = k[0] * tmp[r0 * 3 + i] + k[1] * tmp[r1 * 3 + i] + k[2] * tmp[r2 * 3 + i] + k[3] * tmp[r3 * 3 + i]; }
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
    names.forEach((n, i) => this.bone[n].quaternion.copy(T.a[i])); this.bone.hips.position.copy(T.ra); this.bone.hips.position.y += this.lift ??= this.hipRest.y - (this.hipRest.y - .036);
    // breathing
    const br = Math.sin(this.clock * 1.55) * .008; T.q.setFromEuler(T.e.set(-br, 0, 0)); this.bone.chest.quaternion.multiply(T.q);
    // forearm twist is shared between wrist and forearm
    for (const s of 'LR') {
      const h = this.bone['hand' + s], ax = T.v.copy(h.rest).sub(this.bone['fore' + s].rest).normalize(), q = h.quaternion, d = q.x * ax.x + q.y * ax.y + q.z * ax.z;
      T.w.set(ax.x * d, ax.y * d, ax.z * d, q.w).normalize(); T.q.identity().slerp(T.w, .5); this.bone['twist' + s].quaternion.copy(T.q); h.quaternion.premultiply(T.q.invert());
    }
    // room for the coat between arm and hip
    const ab = .13 * (this.parts.coat?.visible ? 1 : .45) * ({ idle: 1, talk: .8, walk: .9 }[this.clip] ?? .3); this.abduct = damp(this.abduct ?? ab, ab, 5, dt || 1);
    this.bone.armL.quaternion.premultiply(T.q.setFromAxisAngle(T.v.set(0, 0, 1), this.abduct)); this.bone.armR.quaternion.premultiply(T.q.setFromAxisAngle(T.v.set(0, 0, 1), -this.abduct));
    // relaxed hands
    const open = this.open = damp(this.open ?? 0, { wave: 1, shrug: .6, talk: .35, dance: .3 }[this.clip] ?? 0, 6, dt || 1);
    for (const s of 'LR') for (let f = 1; f <= 5; f++) for (let k = 1; k <= 3; k++) {
      const n = `f${f}${k}${s}`, a = f === 1 ? [.10, .14, .20][k - 1] : ([.26, .42, .30][k - 1] + (f - 2) * .055) * (1 - open * .85) + .03 * Math.sin(this.clock * .9 + f);
      this.bone[n].quaternion.setFromAxisAngle(T.v.fromArray(this.mot.curl[n]), a * (this.curlSign ?? 1));
      if (k === 1) this.bone[n].quaternion.premultiply(this.gather(f, s, open));
    }
    if (this.frozen) { for (const n of ['hips', 'spine', 'spine1', 'chest', 'neck', 'head', 'clavL', 'clavR']) this.bone[n].quaternion.identity(); this.bone.hips.position.copy(this.hipRest); }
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
    local.copy(to).applyQuaternion(H.getWorldQuaternion(q).invert()); yaw = Math.atan2(local.x, local.z); pitch = Math.asin(THREE.MathUtils.clamp(local.y, -1, 1));
    if ((e.next -= dt) < 0) { e.next = .5 + Math.random() * 2.2; e.sx = (Math.random() - .5) * .07; e.sy = (Math.random() - .5) * .04; }
    const seen = Math.abs(yaw) < 1.1 ? this.lookAmount : 0, k = this.frozen ? 0 : 1;
    e.yaw = damp(e.yaw, THREE.MathUtils.clamp(yaw, -.5, .5) * seen * k + e.sx * k, 22, dt); e.pitch = damp(e.pitch, THREE.MathUtils.clamp(pitch, -.32, .3) * seen * k + e.sy * k, 22, dt);
    for (const m of this.eyes) m.rotation.set(-e.pitch, e.yaw, 0, 'YXZ');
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
    for (const key of ['eyeBlink_L', 'eyeBlink_R']) {
      const openness = 1 - Math.min(1, w[key] ?? 0);
      add(key, this.maps.face ? -.22 * openness : -.13);
    }
    for (const s of ['_L', '_R']) if (w['eyeBlink' + s]) { w['eyeBlink' + s] = Math.min(1, w['eyeBlink' + s]); const o = 1 - w['eyeBlink' + s]; for (const k of ['eyeSquint', 'eyeWide', 'eyeLookDown', 'eyeLookUp']) if (w[k + s]) w[k + s] *= o; }
    add('jawOpen', -.055 * (1 - Math.min(1, (w.jawOpen ?? 0) * 8)));
    this.uShut.value = smooth(.2, 1, ((w.eyeBlink_L ?? 0) + (w.eyeBlink_R ?? 0)) / 2);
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
  gather(f, s, open) {
    const way = i => this.bone[`f${i}2${s}`].rest.clone().sub(this.bone[`f${i}1${s}`].rest).normalize();
    const q = (this._gather ??= {})[f + s] ??= new THREE.Quaternion().setFromUnitVectors(way(f), way(f).lerp(way(3), f === 1 ? .42 : .72).normalize());
    return (this._spread ??= new THREE.Quaternion()).identity().slerp(q, 1 - open * .7);
  }

  simulate(dt) {
    const H = this.bone.head.matrixWorld, U = this.uHead.value, last = this._lh ??= new THREE.Matrix4().copy(H), now = H.clone(), v = new THREE.Vector3();
    const at = (n, x, y, z) => v.set(x, y, z).applyMatrix4(this.bone[n].matrixWorld), h = this.bone.head.rest;
    const reset = this.resetSim; this.resetSim = false;
    this.acc = Math.min((this.acc ?? 0) + dt, .05); let steps = 0; const step = 1 / 60; while (this.acc >= step - 1e-4) { this.acc -= step; steps++; }
    if (reset) steps = Math.max(steps, 1);
    const head = (n, r, p) => this.ball[n].set(p.x, p.y, p.z, r);
    head(0, .083 * HEAD, at('head', 0, 1.69+.02 - h.y, .008 - h.z)); head(1, .080 * HEAD, at('head', 0, 1.683+.02 - h.y, .058 - h.z)); head(2, .058 * HEAD, at('head', 0, 1.60+.02 - h.y, .072 - h.z)); head(3, .052, at('neck', 0, .03, .0));
    const co = this.parts.coat.visible ? .022 : 0; head(4, .070 + co, at('armL', -.03, .0, 0)); head(5, .070 + co, at('armR', .03, .0, 0)); head(6, .062 + co, at('neck', 0, -.03, .0));
    const a = new THREE.Vector3(), b = new THREE.Vector3(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1); last.decompose(a, qa, one); now.decompose(b, qb, one); one.setScalar(HEAD);
    for (let i = 1; i <= steps; i++) {
      const t = i / steps; U.compose(v.lerpVectors(a, b, t), qa.clone().slerp(qb, t), one); this.uTime.value += step;
      if (this.gpu) { if (reset && i === 1) this.renderer.compute(this.hairInit); if (this.hair.visible) this.renderer.compute(this.hairStep); }
      if (this.parts.skirt.visible) this.stepSkirt(step, reset && i === 1);
    }
    U.copy(now); if (steps) last.copy(now);
    if (!this.gpu) { const s = this._lag ??= { p: b.clone(), v: new THREE.Vector3() }; s.p.lerp(b, 1 - Math.exp(-9 * dt)); this.uLag.value.copy(s.p).sub(b).clampLength(0, .03); }
    this.uSkull.value.copy(at('head', 0, 1.675+.02 - h.y, .02 - h.z));
    if (this.parts.skirt.visible && steps) { this.sk.p.set(this.sk.top, 0); const g = this.parts.skirt.geometry; this.refine(this.sk.p, g.attributes.position.array); g.attributes.position.needsUpdate = true; g.computeVertexNormals(); }
  }

  // the coat hides what it covers, so sleeves never fight with the arms inside them
  wear(on) {
    this.parts.coat.visible = this.parts.skirt.visible = on; this.parts.top.castShadow = !on;
    this.uCoat.value = on ? 1 : 0; this.resetSim = true;
  }

  setLights(list) { list.forEach((l, i) => { this.lights.dir[i].copy(l.position).sub(l.target.position).normalize(); this.lights.col[i].set(l.color.r, l.color.g, l.color.b).multiplyScalar(l.intensity * (l.visible ? 1 : 0)); }); }
  get triangles() { let n = 0; this.root.traverse(o => { if (o.isMesh && o.visible) n += (o.geometry.index ?? o.geometry.attributes.position).count / 3 * (o.count ?? 1); }); return n; }
}
