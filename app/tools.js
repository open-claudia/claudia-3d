// The studio's actions, in one place: frame links, the timeline, WebMCP and the P2P link all go through here.
import { claudia as C, renderer, scene, camera, controls, THREE, stage, trail, frame, settle, tick, SHOTS } from './studio.js';
import { MOVES, ALIASES, MOODS, POSES, VIEWS } from './poses.js';
import { shot } from './shot.js';

export const events = new EventTarget();
// what the controls on the page do when an action comes from somewhere else; without a panel there is nothing to do
export const hooks = { leaveSheet() {}, viewed() {} };
const changed = () => events.dispatchEvent(new Event('change'));
const clipName = n => { const k = ALIASES[n] ?? n; if (!Object.hasOwn(MOVES, k)) throw new Error(`No move called "${n}". Moves: ${Object.keys(MOVES).join(', ')}`); return k; };
export let held = null;   // the name of the held pose she is in

// "turned" is a held pose, "bow.deepest" a marker in a clip
export function resolve(label) {
  if (Object.hasOwn(POSES, label)) return { pose: label };
  const [move, mark] = String(label).split('.'), clip = ALIASES[move] ?? move;
  const t = Object.hasOwn(C.markers, clip) && Object.hasOwn(C.markers[clip], mark) ? C.markers[clip][mark] : undefined;
  if (t === undefined) throw new Error(`No pose called "${label}". See list_poses.`);
  return { move: clip, t };
}
// the label of the frame she is on, if it has one
export function label() {
  if (held) return held;
  const [mark] = Object.entries(C.markers[C.clip]).find(([, t]) => Math.abs(t - C.time) < .005) ?? [];
  return mark && `${C.clip}.${mark}`;
}

export function setPose({ pose, move, t = 0 }) {
  if ((pose === undefined) === (move === undefined)) throw new Error('Give either pose or move (with t)');
  const at = pose === undefined ? { move: clipName(move), t } : resolve(pose);
  if (!Number.isFinite(at.t ?? 0)) throw new Error('t is a number of seconds');
  hooks.leaveSheet(); held = at.pose ?? null;
  C.after = at.move && C.mot.clips[at.move].loop ? at.move : 'idle';
  C.hold(at.pose ? { joints: POSES[at.pose] } : { clip: at.move, time: at.t });
  settle(); changed(); return state();
}
export function play({ move } = {}) {
  const n = move === undefined ? null : clipName(move);
  hooks.leaveSheet(); C.release(); held = null;
  if (n) { C.after = C.mot.clips[n].loop ? n : 'idle'; C.play(n); }
  changed(); return state();
}
export function pause() { hooks.leaveSheet(); C.paused = true; changed(); return state(); }

// Bust, face and full are the studio's own shots; the others circle her upper body, wherever the pose has put it.
export function setView({ view, position, target }) {
  if (view === undefined && !(position && target)) throw new Error('Give a view, or a position and a target');
  hooks.leaveSheet();
  if (view !== undefined && Object.hasOwn(SHOTS, view)) frame(view);
  else if (view !== undefined) {
    if (!Object.hasOwn(VIEWS, view)) throw new Error(`No view called "${view}"`);
    const [deg, up] = VIEWS[view], a = deg * Math.PI / 180, d = 3.4 * Math.max(1, .78 / camera.aspect);
    C.root.updateMatrixWorld(true); controls.target.setFromMatrixPosition(C.bone.neck.matrixWorld).y -= .2;
    // Seen from behind, the camera rises as she leans forward, or in a bow her own hips would hide her neck and back.
    const hips = new THREE.Vector3().setFromMatrixPosition(C.bone.hips.matrixWorld), neck = new THREE.Vector3().setFromMatrixPosition(C.bone.neck.matrixWorld);
    const lean = Math.max(0, Math.atan2(neck.z - hips.z, neck.y - hips.y)), e = Math.min(1.3, Math.atan2(1.3 + up - controls.target.y, d) + lean * Math.max(0, -Math.cos(a)));
    camera.position.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)).multiplyScalar(d).add(controls.target);
  } else { controls.target.fromArray(target); camera.position.fromArray(position); }
  camera.up.set(0, 1, 0); controls.update(); tick(0); hooks.viewed(view); changed(); return state();   // tick: the lights go round with the camera
}
export function setOutfit(outfit) { hooks.leaveSheet(); C.dress(outfit); tick(0); changed(); return state(); }
export function setMood({ mood }) {
  if (!Object.hasOwn(MOODS, mood)) throw new Error(`No mood called "${mood}"`);
  hooks.leaveSheet(); C.mood = { ...MOODS[mood] }; if (C.paused) C.weights = { ...C.mood }; tick(0); changed(); return state();
}

const round = v => v.toArray().map(n => +n.toFixed(4));
export const state = () => ({
  pose: label() ?? null, move: held ? null : C.clip, t: held ? null : +C.time.toFixed(3), paused: C.paused,
  camera: { position: round(camera.position), target: round(controls.target) }, outfit: C.outfit,
});
export const listPoses = () => ({
  poses: Object.keys(POSES),
  moves: Object.fromEntries(Object.keys(MOVES).map(k => [k, { seconds: +C.duration(k).toFixed(3), loops: !!C.mot.clips[k].loop, markers: Object.fromEntries(Object.entries(C.markers[k]).map(([m, t]) => [`${k}.${m}`, +t.toFixed(3)])) }])),
  views: [...Object.keys(VIEWS), ...Object.keys(SHOTS)], moods: Object.keys(MOODS),
});

// the frame as it is on screen, without the page's controls. Drawn twice: the very first draw leaves the hair unlit.
export async function captureScreenshot() {
  const w = stage.clientWidth, h = stage.clientHeight;
  tick(0); camera.updateMatrixWorld();
  const dataUrl = await shot(THREE, renderer, () => { renderer.render(scene, camera); renderer.render(scene, camera); }, w, h, .92, !renderer.backend.isWebGPUBackend);
  return { dataUrl, width: w, height: h };
}

// ---- frame links: ?pose=bow.deepest&view=back or ?move=bow&t=1.2&view=back, or cam=x,y,z,tx,ty,tz for any other angle
export function openLink(params) {
  const posed = params.has('pose') || params.has('move'), view = params.get('view'), cam = params.get('cam')?.split(',').map(Number);
  if (posed) setPose(params.has('pose') ? { pose: params.get('pose') } : { move: params.get('move'), t: Number(params.get('t') ?? 0) });
  if (cam?.length === 6 && cam.every(Number.isFinite)) setView({ position: cam.slice(0, 3), target: cam.slice(3) });
  else if (view) setView({ view });
}
// The link to what is on screen. She is put on the frame the link will open, so the two look the same. Nothing
// about the P2P link goes into it.
export function frameLink() {
  const name = label(), at = +C.time.toFixed(3);
  setPose(name ? { pose: name } : { move: C.clip, t: at });   // exactly what the link will ask for
  const url = new URL(location.href), q = new URLSearchParams();
  for (const k of ['webgl', 'photoFace']) if (url.searchParams.has(k)) q.set(k, url.searchParams.get(k));
  if (name) q.set('pose', name); else { q.set('move', C.clip); q.set('t', at); }
  q.set('cam', [...round(camera.position), ...round(controls.target)].join(','));   // the camera itself: it may have been turned by hand
  url.search = q.toString().replaceAll('%2C', ','); url.hash = ''; return url.href;
}

// ---- the tools agents see, the same over WebMCP and over the P2P link
const object = (properties = {}, required = []) => ({ type: 'object', properties, required, additionalProperties: false });
const string = (description, of) => ({ type: 'string', description, ...(of && { enum: of }) });
const vector = description => ({ type: 'array', description, items: { type: 'number' }, minItems: 3, maxItems: 3 });
const STATE = object({ pose: { type: ['string', 'null'] }, move: { type: ['string', 'null'] }, t: { type: ['number', 'null'] }, paused: { type: 'boolean' }, camera: { type: 'object' }, outfit: { type: 'object' } });
const tool = (name, description, inputSchema, run, outputSchema = STATE, readOnly = false) => ({ name, description, inputSchema, outputSchema, readOnly, run });
export const TOOLS = [
  tool('list_poses', 'List the held poses, moves with their markers, camera views and moods.', object(), listPoses, object({ poses: { type: 'array' }, moves: { type: 'object' }, views: { type: 'array' }, moods: { type: 'array' } }), true),
  tool('set_pose', 'Stop her on one frame: a label such as "turned" or "bow.deepest" (pose), or a move and a time in seconds (move, t).', object({ pose: string('Pose or marker label'), move: string('Move name', Object.keys(MOVES)), t: { type: 'number', description: 'Seconds into the move', minimum: 0 } }), setPose),
  tool('play', 'Play on from the current frame, or start a move.', object({ move: string('Move name', Object.keys(MOVES)) }), play),
  tool('pause', 'Stop her where she is.', object(), pause),
  tool('set_view', 'Move the camera to a named view, or to a position looking at a target (metres).', object({ view: string('Named view', [...Object.keys(VIEWS), 'face', 'bust', 'full']), position: vector('Camera position'), target: vector('Point looked at') }), setView),
  tool('set_outfit', 'Change what she wears. A part left out stays as it is.', object({ top: { type: 'boolean' }, bottom: { type: ['string', 'null'], enum: ['shorts', 'trousers', null] }, socks: { type: 'boolean' }, shoes: { type: 'boolean' }, outer: { type: ['string', 'null'], enum: ['coat', 'jacket', null] } }), setOutfit),
  tool('set_mood', 'Set her facial expression.', object({ mood: string('Mood name', Object.keys(MOODS)) }, ['mood']), setMood),
  tool('capture_screenshot', 'A picture of her as she is now, as a JPEG data URL.', object(), captureScreenshot, object({ dataUrl: { type: 'string' }, width: { type: 'integer' }, height: { type: 'integer' } }), true),
];

// only what the schemas above use
function check(schema, v, at) {
  const is = t => t === 'null' ? v === null : t === 'array' ? Array.isArray(v) : t === 'object' ? !!v && typeof v === 'object' && !Array.isArray(v) : t === 'integer' ? Number.isInteger(v) : t === 'number' ? Number.isFinite(v) : typeof v === t;
  if (![schema.type].flat().some(is)) throw new Error(`${at} must be ${[schema.type].flat().join(' or ')}`);
  if (schema.enum && !schema.enum.includes(v)) throw new Error(`${at} must be one of ${schema.enum.join(', ')}`);
  if (schema.minimum !== undefined && v < schema.minimum) throw new Error(`${at} must be at least ${schema.minimum}`);
  if (schema.items) { if (v.length < schema.minItems || v.length > schema.maxItems) throw new Error(`${at} must have ${schema.minItems} numbers`); v.forEach((x, i) => check(schema.items, x, `${at}[${i}]`)); }
  if (schema.properties && schema.additionalProperties === false) {
    for (const k of schema.required) if (!Object.hasOwn(v, k)) throw new Error(`${k} is required`);
    for (const [k, x] of Object.entries(v)) { if (!Object.hasOwn(schema.properties, k)) throw new Error(`Unknown argument ${k}`); check(schema.properties[k], x, k); }
  }
}
let queue = Promise.resolve();   // one call at a time, so a screenshot never catches another call half done
export function callTool(name, args = {}) {
  const run = queue.then(() => { const t = TOOLS.find(t => t.name === name); if (!t) throw new Error(`No tool called ${name}`); check(t.inputSchema, args, 'arguments'); return t.run(args); });
  queue = run.catch(() => {}); return run;
}
