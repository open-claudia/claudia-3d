// Claudia talking along with whatever is playing, worked out while it plays. Studio-free: uses claudia.js as it is.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Claudia } from './claudia.js';
import { Listener } from './live-talk/listener.js';
import { createSpeech } from './live-talk/speech.js';
const $ = id => document.getElementById(id), params = new URLSearchParams(location.search), HOME = 'live-talk/';
const HOLD = .17, LEAD = .065;     // played sound waits this long, so she can hear it first; lips arrive a little before the sound
const fail = e => { $('wait').hidden = false; $('wait').textContent = "She couldn't start here. This page needs a current Chrome, Edge or Safari. (" + (e?.message ?? e) + ')'; console.error(e); };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), damp = (a, b, k, dt) => a + (b - a) * (1 - Math.exp(-k * dt));

// ---- the set: same camera, light and backdrop as tests/render_talk.mjs
const stage = $('stage'), renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: params.has('webgl') });
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = .92; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(16, 1, .2, 60), lights = [[0xf6f4f6, 2.05, -.25, .75, 2], [0xc9d8ea, .55, 1.4, .1, 1.7], [0xa9cdf2, 1.2, .9, 1.1, -2.4]].map(([c, n, x, y, z], i) => {
  const l = new THREE.DirectionalLight(c, n); l.target = new THREE.Object3D(); l.dirv = new THREE.Vector3(x, y, z).normalize(); scene.add(l, l.target);
  if (!i) { l.castShadow = true; l.shadow.mapSize.set(2048, 2048); l.shadow.bias = -.0007; l.shadow.normalBias = .011; l.shadow.radius = 5; Object.assign(l.shadow.camera, { left: -.45, right: .45, top: .45, bottom: -.45, near: 1.5, far: 13 }); } return l;
});
const claudia = new Claudia(renderer), now = { w: {}, head: [0, 0, 0], eye: [0, 0], chest: 0 }; let controls, listener, track;

async function build() {
  await renderer.init(); stage.prepend(renderer.domElement);
  const room = new THREE.Scene(), box = (x, y, z, w, h, k) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(k, k, k), side: THREE.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m); };
  room.background = new THREE.Color(.32, .33, .34); box(-3, 3, 4, 2.4, 2.4, 5); box(5, 1.5, 1, 1.2, 4, 2.2); box(0, 5, 0, 5, 5, 1.3); box(-5, 1, -2, 1, 4, 2);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(room, .03).texture; scene.environmentIntensity = .34;
  scene.background = await new THREE.TextureLoader().loadAsync(HOME + 'plate.jpg'); scene.background.colorSpace = THREE.SRGBColorSpace;
  let got = 0; [listener, track] = await Promise.all([Listener.load(HOME), fetch(HOME + 'track.json').then(r => r.json()), claudia.load('assets/', n => { got += n; $('wait').textContent = `Loading her, ${(got / 1e6).toFixed(0)} MB`; }, { photoFace: params.get('photoFace') !== '0' })]);
  scene.add(claudia.root); claudia.curlSign = 1; claudia.uLight.amb.value.setScalar(.32); claudia.frozen = true; claudia.wear(true);
  for (const k of ['h_mouth', 'h_sock']) Object.assign(claudia.parts[k].material, { roughness: 1, specularIntensity: 0, envMapIntensity: 0 });
  for (const k of ['h_teeth', 'h_gums']) Object.assign(claudia.parts[k].material, { clearcoat: 0, roughness: .7, specularIntensity: .15, envMapIntensity: .2 });
  const gaze = claudia.gaze.bind(claudia), q = new THREE.Quaternion(), e = new THREE.Euler(), turn = (b, x, y, z) => b.quaternion.multiply(q.setFromEuler(e.set(x, y, z, 'YXZ'))), B = claudia.bone;
  claudia.gaze = dt => {      // her own idle look is replaced by ours, then the eyes are brought back to the lens
    gaze(dt); const [p, y, r] = now.head; turn(B.chest, -now.chest, 0, 0); turn(B.neck, p * .4 + now.chest, y * .4, r * .35); turn(B.head, p * .6, y * .6, r * .65); claudia.root.updateMatrixWorld(true);
    const E = claudia.eye, P = claudia.eyeParams ?? {}; E.yaw = -y + now.eye[0]; E.pitch = p + now.eye[1];
    claudia.eyes[0].rotation.set(-E.pitch - (P.gazePitchL ?? 0), E.yaw + (P.gazeYawL ?? 0), 0, 'YXZ'); claudia.eyes[1].rotation.set(-E.pitch - (P.gazePitchR ?? 0), E.yaw + (P.gazeYawR ?? 0), 0, 'YXZ');
  };
  step(0); const [a, b] = claudia.eyes.map(o => new THREE.Vector3().setFromMatrixPosition(o.matrixWorld)), mid = a.clone().add(b).multiplyScalar(.5);
  camera.position.set(mid.x, mid.y, mid.z + 1.5); camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(.5 * Math.abs(a.x - b.x) / (.1545 * 1.5)));
  controls = new OrbitControls(camera, renderer.domElement); Object.assign(controls, { enableDamping: true, enablePan: false, enableZoom: false, minAzimuthAngle: -1.2, maxAzimuthAngle: 1.2, minPolarAngle: 1.2, maxPolarAngle: 1.75 }); controls.target.copy(mid);
  controls.target.z -= .03; controls.update(); size(); new ResizeObserver(size).observe(stage); for (let i = 0; i < 40; i++) step(1 / 40);
}
// drops resolution before it drops frames
const steps = devicePixelRatio >= 1.75 ? [.8, 1, 1.4, 2] : [.7, .85, 1, 1.5]; let sharp = steps.length - 1;
function size() { const n = stage.clientWidth || 512; renderer.setPixelRatio(steps[sharp]); renderer.setSize(n, n); camera.aspect = 1; camera.setViewOffset(n, n, -.0044 * n, .1227 * n, n, n); camera.updateProjectionMatrix(); claudia.uPixel.value = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / (n * steps[sharp]); }
function step(dt) {
  const at = controls?.target ?? new THREE.Vector3(0, 1.62, .06); for (const l of lights) { l.target.position.copy(at); l.position.copy(at).addScaledVector(l.dirv, 4); l.target.updateMatrixWorld(); l.updateMatrixWorld(); }
  claudia.setLights(lights); claudia.mood = { ...now.w }; claudia.weights = { ...now.w }; claudia.look.copy(camera.position); claudia.update(dt);
}

// ---- mouth channels to her face shapes; the same table as shapes() in pipeline/audio_talk.py
function shapes(c) {
  const { seal, tuck } = c, o = 1 - seal, f = 1 - tuck, jaw = c.jaw * (1 - .45 * seal) * (1 - .5 * tuck), w = { jawOpen: jaw, mouthClose: jaw * seal * .96, mouthFunnel: c.funnel * (1 - .7 * seal) * f, mouthPucker: c.pucker * (1 - .4 * seal) * (1 - .6 * tuck), mouthRollLower: .1 * seal + .52 * tuck, mouthRollUpper: .08 * seal };
  for (const [s, g] of [['_L', 1.05], ['_R', .95]]) Object.assign(w, { ['mouthLowerDown' + s]: c.lower * o * f * g, ['mouthUpperUp' + s]: (c.upper * o * f + .24 * tuck) * g, ['mouthStretch' + s]: c.stretch * (1 - .5 * seal) * g, ['mouthSmile' + s]: c.smile * g + .02, ['mouthPress' + s]: .2 * seal * g, ['cheekSquint' + s]: .25 * c.smile });
  return w;
}
const rest = Object.fromEntries(['jaw', 'lower', 'upper', 'stretch', 'smile', 'funnel', 'pucker', 'seal', 'press', 'roll', 'tuck'].map(k => [k, 0])), life = { t: 0, nod: 0, brow: 0, blink: 9, wait: 2.5, spoke: false, glance: 0 };
function perform(h, dt) {
  const L = life, s = Math.sin; L.t += dt; L.blink += dt; L.wait -= dt; const m = h?.m ?? rest;
  if ((L.spoke && h && !h.speaking && L.blink > 1) || L.wait < 0) { L.blink = 0; L.wait = 2.6 + Math.random() * 2.6; } L.spoke = !!h?.speaking;       // she blinks as a phrase ends, or when it has been a while
  if ((L.glance -= dt) < 0) { L.glance = .6 + Math.random() * 1.1; L.gx = (Math.random() - .5) * .024; L.gy = (Math.random() - .5) * .014; }
  L.nod = damp(L.nod, h?.nod ?? 0, 9, dt); L.brow = damp(L.brow, h?.brow ?? 0, 12, dt);
  const b = L.blink, x = b < .085 ? b / .085 : clamp(1 - (b - .125) / .17, 0, 1), lid = x * x * (3 - 2 * x), deg = Math.PI / 180, w = shapes(m);
  for (const [k, g] of [['_L', 1.1], ['_R', .9]]) Object.assign(w, { ['eyeBlink' + k]: lid, ['browInnerUp' + k]: L.brow * .8 * g, ['browOuterUp' + k]: L.brow * .7 * g });
  now.w = w; now.head = [deg * (2.2 * L.nod + .5 * s(L.t * .83)), deg * (1.5 * s(L.t * .61 + 1) + .9 * s(L.t * 1.13)), deg * (.9 * s(L.t * .47 + 2) + .5 * s(L.t * 1.01))]; now.eye = [damp(now.eye[0], L.gx, 40, dt), damp(now.eye[1], L.gy, 40, dt)]; now.chest = .006 * s(L.t * 1.6);
}

// ---- sound: video or file through a short delay to the speakers, or the mic, which is only listened to
const video = $('video'), picture = $('picture').getContext('2d'), pictures = []; let ctx, delay, ear, player, mic, isHome = true, mode = 'live', url, asking = false;
async function wake() {
  if (!ctx) {
    ctx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' }); await ctx.audioWorklet.addModule(HOME + 'ear.js'); ear = new AudioWorkletNode(ctx, 'ear', { numberOfOutputs: 0 }); ear.port.onmessage = e => listener.hear(e.data.sound, e.data.t);
    delay = ctx.createDelay(1); delay.delayTime.value = HOLD; player = ctx.createMediaElementSource(video); player.connect(ear); player.connect(delay).connect(ctx.destination);
  }
  await ctx.resume();
}
const lag = () => HOLD + (ctx?.outputLatency || ctx?.baseLatency || 0);     // from an element's clock to your ears
async function open(blob, name, home = false) {
  speech.stop(); await micOff(); video.pause(); if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(blob); video.src = url; isHome = home; $('source').textContent = name; $('track').disabled = !home; if (!home) choose('live');
  await new Promise((ok, no) => { video.onloadeddata = ok; video.onerror = () => no(new Error("This browser can't play that file.")); }); pictures.length = 0; blank(); if (video.videoWidth) cover(video, video.videoWidth, video.videoHeight);
}
function blank() { picture.fillStyle = '#05070a'; picture.fillRect(0, 0, 768, 768); }
function cover(img, w, h) { const k = Math.min(768 / w, 768 / h); blank(); picture.drawImage(img, (768 - w * k) / 2, (768 - h * k) / 2, w * k, h * k); }
// the picture waits as long as the sound does
if (video.requestVideoFrameCallback) { const take = () => { const t = performance.now(); createImageBitmap(video).then(img => pictures.push({ t, img })).catch(() => {}); video.requestVideoFrameCallback(take); }; video.requestVideoFrameCallback(take); }
function show() {
  if (mic || speech.talking || !video.videoWidth) {       // nothing to see: draw the sound
    if (!listener) return; const s = listener.sound; blank(); picture.strokeStyle = '#ff7a45'; picture.lineWidth = 3; picture.beginPath(); for (let i = 0; i < 800; i += 2) picture.lineTo(i * .96, 384 + clamp(s[i] * 700, -330, 330)); picture.stroke(); return;
  }
  const due = performance.now() - lag() * 1000; let p; while (pictures.length && (pictures[0].t <= due || pictures.length > 40)) { p?.img.close(); p = pictures.shift(); } if (p) { cover(p.img, p.img.width, p.img.height); p.img.close(); }
}
async function micOff() { if (!mic) return; mic.src.disconnect(); mic.stream.getTracks().forEach(t => t.stop()); mic = null; $('mic').setAttribute('aria-pressed', false); $('mic').textContent = 'Use my mic'; $('source').textContent = fileName(); still(); }
const fileName = () => isHome ? 'Reference video' : 'Your file', still = () => { blank(); if (video.videoWidth) cover(video, video.videoWidth, video.videoHeight); };

// ---- speech made on this computer, played into the same ear and delay
const speech = createSpeech({
  wasm: params.get('speech') === 'wasm', note: s => $('voice').textContent = s || 'Speech is AI-generated.',
  audio: async () => { await wake(); return { ctx, inputs: [ear, delay] }; },
  on: { start() { listener.reset(); video.pause(); micOff(); choose('live'); $('source').textContent = 'AI-generated speech'; }, end() { if (!mic) { $('source').textContent = fileName(); still(); } } },
});
$('speech').onsubmit = async e => { e.preventDefault(); try { video.pause(); await micOff(); await speech.say($('text').value); } catch (e) { $('voice').textContent = e.message; } };
const label = () => { $('play').textContent = video.paused || video.ended ? 'Play' : 'Pause'; }; for (const e of ['play', 'pause', 'ended']) video.addEventListener(e, label);
$('play').onclick = async () => { try { speech.stop(); await wake(); if (mic) await micOff(); if (video.paused || video.ended) { if (video.ended || !video.currentTime) { listener.reset(); pictures.length = 0; } await video.play(); } else video.pause(); } catch (e) { note(e.message); } };
$('mic').onclick = async () => {
  if (mic) return micOff(); if (asking) return; asking = true; speech.stop();
  try { video.pause(); await wake(); note('Waiting for permission to use the mic'); const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true } }); listener.reset(); mic = { stream, src: ctx.createMediaStreamSource(stream) }; mic.src.connect(ear); choose('live'); $('mic').setAttribute('aria-pressed', true); $('mic').textContent = 'Stop the mic'; $('source').textContent = 'Your mic'; noteUntil = 0; }
  catch (e) { note(e.name === 'NotAllowedError' ? 'The mic is blocked for this page. Allow it in the address bar, then try again.' : 'No mic: ' + e.message); } asking = false;
};
const take = f => f && open(f, f.name).then(() => $('play').click()).catch(e => note(e.message)); $('file').onchange = e => { take(e.target.files[0]); e.target.value = ''; };
addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drop'); }); addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drop'); }); addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drop'); if (listener) take(e.dataTransfer.files[0]); });
function choose(m) { mode = m; for (const k of ['live', 'track']) $(k).setAttribute('aria-pressed', k === m); } $('live').onclick = () => choose('live'); $('track').onclick = () => { if (!mic && !speech.talking) choose('track'); };
let noteUntil = 0; function note(s) { $('say').textContent = s; noteUntil = performance.now() + 6000; }

// ---- every screen frame
let last = 0, frames = 0, since = 0, slow = 0; const live = { fps: 0, late: 0, log: null };
function loop(t) {
  requestAnimationFrame(loop); const dt = Math.min(.05, (t - last) / 1000 || .016); last = t; frames++;
  if (t - since > 1000) {
    live.fps = Math.round(frames * 1000 / (t - since)); frames = 0; since = t; if (t > noteUntil) $('say').textContent = `${live.fps} frames a second${ctx?.state === 'running' ? mic ? ', hearing your mic' : speech.talking ? ', AI-generated speech' : video.paused ? '' : mode === 'live' ? ', face worked out from the sound as it plays' : ', face from the prepared track' : ', drop any audio or video here'}`;
    if (!document.hidden && live.fps < 50) { if (++slow >= 2 && sharp) { sharp--; slow = 0; size(); } } else slow = 0;
  }
  const media = video.currentTime - (ctx ? lag() : 0), heard = ctx?.state === 'running' && (mic || speech.talking || !video.paused || listener.quiet < 200);
  if (mode === 'track' && !mic) { const f = track.frames[clamp(Math.floor(media * track.fps), 0, track.frames.length - 1)]; Object.assign(now, structuredClone(f)); }
  else { const h = heard ? mic ? listener.at(ctx.currentTime) : listener.at(ctx.currentTime - lag() + LEAD) : null; if (h && !mic) live.late = Math.max(live.late, h.late); perform(h, dt); }
  live.log?.push({ media, paused: video.paused, ...structuredClone(now) }); controls.update(); step(dt); renderer.render(scene, camera); show();
}
build().then(async () => {
  const r = await fetch(HOME + 'reference.mp4'); if (r.ok) await open(new Blob([await r.arrayBuffer()], { type: 'video/mp4' }), 'Reference video', true); $('play').disabled = $('mic').disabled = $('speak').disabled = false; $('wait').hidden = true; $('wait').style.display = 'none'; window.LIVE = Object.assign(live, { claudia, listener, speech, video, ctx: () => ctx }); requestAnimationFrame(loop);
}).catch(fail);
