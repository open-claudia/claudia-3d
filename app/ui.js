// The studio's controls. Everything here only talks to the character through its public handles.
import { watchUpdates } from './updates.js';
import { claudia as C, renderer, scene, camera, controls, THREE, size, tick, setLight, LIGHTS, SHOTS, compare, comparing, trail } from './studio.js';
import { MOVES, MOODS } from './poses.js';
import * as studio from './tools.js';
import { offerTools } from './webmcp.js';
import { setupLink } from './p2p.js';

const $ = id => document.getElementById(id), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const MUSCLES = { Brows: ['browInnerUp', 'browOuterUp'], Eyelids: ['eyeBlink'], Smile: ['mouthSmile'], Jaw: ['jawOpen'], Pout: ['mouthPucker'] };
const COLOURS = {
  Coat: ['coat', { 'Slate grey': 0x59636b, Black: 0x1d1e21, Oat: 0xb9ab93, 'Deep green': 0x3c5148 }],
  Top: ['top', { White: 0xe2eaf5, Black: 0x1b1c1f, 'Pale blue': 0x9fb6c4 }],
  Shorts: ['pants', { Black: 0x232323, Stone: 0x8f897c, Denim: 0x33465c }],
  Jacket: ['jacket', { Denim: 0x33465c, Black: 0x1d1e21, Olive: 0x4a4d38 }],
  Trousers: ['trousers', { Stone: 0x8f897c, Black: 0x232323, Denim: 0x33465c }],
  'Bra and briefs': ['base', { Grey: 0x8b8d93, White: 0xd9dbe0, Black: 0x26272b }],
};
// one choice per slot, inner to outer
const SLOTS = {
  Top: ['top', { None: false, Tank: true }],
  Bottom: ['bottom', { None: null, Shorts: 'shorts', Trousers: 'trousers' }],
  Socks: ['socks', { None: false, Socks: true }],
  Shoes: ['shoes', { None: false, Sneakers: true }],
  Outer: ['outer', { None: null, Coat: 'coat', Jacket: 'jacket' }],
};
const LAYERS = {
  Hair: ['hair', 'clip'], Face: ['h_skin', 'h_mouth', 'h_sock', 'h_gums', 'h_teeth', 'h_tear', 'h_lash', 'eyeL', 'eyeR'],
  Body: ['body'],
};

const button = (id, text, onClick) => { const b = document.createElement('button'); b.type = 'button'; b.id = id; b.textContent = text; b.onclick = onClick; return b; };
const press = (group, id) => { for (const b of group.querySelectorAll('button:not(#compare)')) b.setAttribute('aria-pressed', b.id === id); };
const slug = s => s.toLowerCase().replace(/\W+/g, '-');
function toggle(id, text, on, change) {
  const l = document.createElement('label'); l.className = 'row'; l.htmlFor = id; l.append(text);
  const i = Object.assign(document.createElement('input'), { type: 'checkbox', className: 'switch', id, checked: on }); i.onchange = () => change(i.checked); l.append(i); return l;
}

// ---- wardrobe
function showOutfit() {
  const now = C.outfit;
  for (const [key, set] of Object.values(SLOTS)) for (const [n, v] of Object.entries(set)) $(`wear-${key}-${slug(n)}`).setAttribute('aria-pressed', now[key] === v);
}

// ---- motion
const home = () => C.after ?? 'idle';
function move(n) { studio.play({ move: n }); }

// ---- timeline: pause, scrub, and the current clip's markers as ticks
let marked = '';
function timeline() {
  const clip = C.clip, length = C.duration(clip), t = C.mot.clips[clip].loop ? C.time % length : Math.min(C.time, length), pose = studio.held;
  if (marked !== clip) {
    marked = clip; $('scrub').max = length; $('marks').replaceChildren();
    let last = -1, low = false;
    for (const [n, at] of Object.entries(C.markers[clip]).sort((a, b) => a[1] - b[1])) {
      low = at / length - last < .2 && !low; last = at / length;   // ticks close together: every other name goes a line down
      const b = button('mark-' + n, n, () => { hush(); studio.setPose({ pose: `${clip}.${n}` }); });
      b.style.setProperty('--at', at / length); b.classList.toggle('low', low); b.title = `${clip}.${n} at ${at.toFixed(2)} s`; $('marks').append(b);
    }
  }
  $('scrub').value = t; $('playPause').textContent = C.paused ? 'Play' : 'Pause';
  const now = pose ? `Holding “${pose}”` : `${MOVES[clip]} · ${t.toFixed(2)} of ${length.toFixed(2)} s`;
  if ($('clockText').textContent !== now) $('clockText').textContent = now;
}
// an action from anywhere (a button, a link, an agent) shows on the controls
function refresh() {
  press($('moves'), studio.held ? '' : 'move-' + C.clip);
  const [mood] = Object.entries(MOODS).find(([, m]) => JSON.stringify(m) === JSON.stringify(C.mood)) ?? [];
  press($('moods'), mood ? 'mood-' + slug(mood) : ''); showOutfit(); timeline();
}
async function copy(text, note) {
  try { await navigator.clipboard.writeText(text); note.textContent = 'Copied.'; } catch { note.textContent = text; }
}

// ---- expressions
const amount = {};
function mood(n) {
  leaveSheet(); C.mood = { ...MOODS[n] }; press($('moods'), 'mood-' + slug(n));
  for (const [k, shapes] of Object.entries(MUSCLES)) { const v = C.mood[shapes[0]] ?? C.mood[shapes[0] + '_L'] ?? 0; amount[k].value = v * 100; }
}
function muscle(k) {
  const set = amount[k].value; leaveSheet(); amount[k].value = set; const v = set / 100; press($('moods'), '');
  for (const s of MUSCLES[k]) for (const n of [s, s + '_L', s + '_R']) if (C.shapes[n]) C.mood[n] = v;
}

// ---- speech: the browser's own voice sets the pace, or she mouths it silently
const synth = window.speechSynthesis;
let turn = 0;
function hush() { turn++; try { synth?.cancel(); } catch { /* no voice here */ } C.speech = null; $('speak').textContent = 'Say it'; if (C.clip === 'talk' && home() !== 'talk' && !C.paused) C.play(home()); }
function speak() {
  if (C.speech || $('speak').textContent === 'Stop') return hush();
  const text = $('line').value.trim(); if (!text) return $('line').focus();
  leaveSheet(); if (C.paused) studio.play(); const me = ++turn; $('speak').textContent = 'Stop'; $('voiceNote').textContent = '';
  if (C.clip === 'idle') C.play('talk', .6);
  C.onSpoken = () => { if (me === turn && !talking) hush(); };
  let talking = false, begun = false;
  const silent = why => { if (me !== turn || begun) return; begun = true; talking = false; $('voiceNote').textContent = why; C.say(text); };
  if (!$('voice').checked || !synth) return silent(synth ? '' : 'This browser has no built-in voice, so she mouths it silently.');
  try {
    const u = new SpeechSynthesisUtterance(text); u.lang = 'en-US'; u.pitch = 1.05;
    u.onstart = () => { if (me !== turn || begun) return; begun = talking = true; C.say(text, Math.max(.8, text.length / 15)); };
    u.onboundary = e => { if (me === turn && talking && e.name !== 'sentence') C.sync(text.slice(0, e.charIndex).split(/[^A-Za-z]+/).filter(Boolean).length); };
    u.onend = () => { if (me === turn) { talking = false; if (begun) hush(); } };
    u.onerror = () => { if (me === turn) { talking = false; silent('The browser blocked its voice here, so she mouths it silently.'); } };
    synth.cancel(); synth.speak(u);
    setTimeout(() => { if (me === turn && !begun) { synth.cancel(); silent('No voice answered, so she mouths it silently.'); } }, 1500);
  } catch { silent('No voice is available here, so she mouths it silently.'); }
}

// ---- camera
let glide = null;
function shot(n) {
  leaveSheet(); press($('view'), 'shot-' + n); const [p, t] = SHOTS[n], k = Math.max(1, (n === 'full' ? .6 : .78) / camera.aspect);
  const to = new THREE.Vector3(...t), at = new THREE.Vector3(...p).sub(to).multiplyScalar(k).add(to);
  glide = { t: calm ? 1 : 0, p0: camera.position.clone().sub(trail), t0: controls.target.clone().sub(trail), p1: at, t1: to };
}
export function travel(dt) {
  if (!glide) return; glide.t = Math.min(1, glide.t + dt / .8); const e = 1 - (1 - glide.t) ** 3;
  camera.position.lerpVectors(glide.p0, glide.p1, e).add(trail); controls.target.lerpVectors(glide.t0, glide.t1, e).add(trail); if (glide.t === 1) glide = null;
}
function sheet(on) {
  if (on === comparing) return; if (on) { hush(); studio.play(); C.play('idle', .01); glide = null; C.dress({ top: true, bottom: 'shorts', socks: true, shoes: true }); for (const k of Object.keys(LAYERS)) { const i = $('layer-' + slug(k)); if (!i.checked) i.click(); } if ($('layer-mesh').checked) $('layer-mesh').click(); if ($('layer-bones').checked) $('layer-bones').click(); }
  compare(on); $('compare').setAttribute('aria-pressed', on); $('compare').textContent = on ? 'Back to the studio' : 'Compare with her sheet'; for (const b of $('slots').querySelectorAll('[id^=wear-outer]')) b.disabled = on; showOutfit(); document.body.classList.toggle('comparing', on);
  if (on) { litBy = lit; light('flash'); for (const n of Object.keys(SHOTS)) $('shot-' + n).setAttribute('aria-pressed', false); } else light(litBy);
  if (on) { press($('moves'), 'move-idle'); C.after = 'idle'; press($('moods'), 'mood-calm'); for (const i of Object.values(amount)) i.value = 0; }
  else mood('Calm');   // the sheet is compared with a neutral face; the studio's own is softer
}
const leaveSheet = () => sheet(false);

// ---- layers
let bones = null;
function skeleton(on) {
  if (on && !bones) { bones = new THREE.SkeletonHelper(C.root); bones.material = new THREE.LineBasicNodeMaterial({ color: 0xd97757, depthTest: false, transparent: true }); bones.renderOrder = 9; scene.add(bones); }
  if (bones) bones.visible = on;
}
function mesh(on) { for (const m of new Set(Object.entries(C.parts).filter(([k]) => k !== 'hair').map(([, p]) => p.material))) { m.wireframe = on; m.needsUpdate = true; } }

function build() {
  for (const [k, n] of Object.entries(MOVES)) $('moves').append(button('move-' + k, n, () => { hush(); move(k); }));
  for (const n of Object.keys(MOODS)) $('moods').append(button('mood-' + slug(n), n, () => mood(n)));
  for (const k of Object.keys(MUSCLES)) {
    const l = document.createElement('label'), i = Object.assign(document.createElement('input'), { type: 'range', min: 0, max: 100, value: 0, id: 'muscle-' + slug(k) });
    l.className = 'row'; l.htmlFor = i.id; l.append(k, i); i.oninput = () => muscle(k); amount[k] = i; $('muscles').append(l);
  }
  for (const [k, L] of Object.entries(LIGHTS)) $('lights').append(button('light-' + k, L.name, () => { leaveSheet(); light(k); }));
  for (const [name, [key, set]] of Object.entries(SLOTS)) {
    const row = document.createElement('div'), group = document.createElement('div'); row.className = 'line'; group.className = 'chips'; row.append(name, group); group.setAttribute('role', 'group'); group.setAttribute('aria-label', name);
    for (const [n, v] of Object.entries(set)) group.append(button(`wear-${key}-${slug(n)}`, n, () => { if (key !== 'outer') leaveSheet(); C.dress({ [key]: v }); showOutfit(); }));
    $('slots').append(row);
  }
  showOutfit();
  for (const [name, [part, set]] of Object.entries(COLOURS)) {
    const row = document.createElement('div'), group = document.createElement('div'); row.className = 'swatch'; row.append(name, group); group.setAttribute('role', 'group'); group.setAttribute('aria-label', name + ' colour');
    for (const [n, c] of Object.entries(set)) {
      const b = button(`${part}-${slug(n)}`, '', () => { leaveSheet(); C.tint[part].value.set(c); press(group, b.id); }), i = document.createElement('i');
      i.style.setProperty('--c', '#' + c.toString(16).padStart(6, '0')); b.append(i); b.setAttribute('aria-label', n); b.title = n; group.append(b);
    }
    press(group, group.firstChild.id); $('swatches').append(row);
  }
  for (const [k, parts] of Object.entries(LAYERS)) $('layers').append(toggle('layer-' + slug(k), k, true, on => {
    for (const p of parts) C.parts[p].visible = on; C.resetSim = true;
  }));
  $('layers').append(toggle('layer-bones', 'Skeleton', false, skeleton), toggle('layer-mesh', 'Wireframe', false, mesh));
  $('eyes').onchange = e => { C.lookAmount = e.target.checked ? 1 : 0; };
  $('wind').oninput = e => { const w = e.target.value / 100; C.uWind.value.set(-.0042 * w, .0003 * w, -.0016 * w); };
  $('talk').onsubmit = e => { e.preventDefault(); speak(); };
  $('voice').onchange = () => { $('voiceNote').textContent = ''; };
  for (const n of Object.keys(SHOTS)) $('shot-' + n).onclick = () => shot(n);
  $('compare').onclick = () => { const on = !comparing; sheet(on); if (!on) shot('face'); };
  $('wipeAt').oninput = e => $('sheet').style.setProperty('--at', e.target.value + '%');
  controls.addEventListener('start', () => { glide = null; press($('view'), ''); });
  $('playPause').onclick = () => { if (C.paused) { studio.play(); synth?.resume(); } else { studio.pause(); synth?.pause(); } };
  $('scrub').oninput = e => { const t = +e.target.value, move = C.clip; hush(); studio.setPose({ move, t }); };   // hush() may leave the talk clip
  $('copyLink').onclick = () => copy(studio.frameLink(), $('linkNote'));
  studio.hooks.leaveSheet = leaveSheet;
  studio.hooks.viewed = n => { glide = null; press($('view'), n ? 'shot-' + n : ''); };
  studio.events.addEventListener('change', refresh);

  const cards = [...document.querySelectorAll('#cards section')];
  const open = c => { for (const s of cards) { s.classList.toggle('open', s === c); $('tab-' + s.id).setAttribute('aria-selected', s === c); } $('cards').scrollTop = 0; };
  for (const c of cards) { const b = button('tab-' + c.id, c.dataset.tab, () => open(c)); b.setAttribute('role', 'tab'); b.setAttribute('aria-controls', c.id); $('tabs').append(b); }
  open(cards[0]);
}
let lit = 'flash', litBy = 'flash';
function light(n) { lit = n; setLight(n); document.body.classList.toggle('night', n === 'stage'); press($('lights'), 'light-' + n); }

// Store the actual blend shapes too. A slider can modify an asymmetric preset.
function snapshot() {
  const selected = selector => document.querySelector(selector)?.id;
  return {
    position: (comparing ? camera.userData.keep[0] : camera.position).toArray(),
    target: controls.target.toArray(), trail: trail.toArray(), comparing,
    shot: selected('#view button[aria-pressed=true]:not(#compare)'),
    tab: selected('#tabs [aria-selected=true]'), scroll: $('cards').scrollTop,
    clip: C.speech ? home() : C.clip, time: C.time, clock: C.clock, paused: C.paused, pose: studio.held,
    mood: C.mood, preset: selected('#moods [aria-pressed=true]'),
    amounts: Object.fromEntries(Object.entries(amount).map(([k, i]) => [k, i.value])),
    light: comparing ? litBy : lit,
    colours: [...document.querySelectorAll('#swatches [aria-pressed=true]')].map(b => b.id),
    switches: Object.fromEntries([...document.querySelectorAll('#panel input[type=checkbox]')].map(i => [i.id, i.checked])),
    wind: $('wind').value, wipe: $('wipeAt').value, line: $('line').value
  };
}

function restore(s) {
  const vector = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (![s.position, s.target, s.trail].every(vector)) return;
  for (const i of document.querySelectorAll('#panel input[type=checkbox]')) {
    if (typeof s.switches[i.id] === 'boolean' && i.checked !== s.switches[i.id]) i.click();
  }
  for (const b of document.querySelectorAll('#swatches button')) if (s.colours.includes(b.id)) b.click();
  for (const b of $('tabs').children) if (b.id === s.tab) b.click();
  $('cards').scrollTop = s.scroll;
  $('line').value = s.line;
  $('wind').value = s.wind; $('wind').dispatchEvent(new Event('input'));
  $('wipeAt').value = s.wipe; $('wipeAt').dispatchEvent(new Event('input'));
  if (Object.hasOwn(LIGHTS, s.light)) light(s.light);
  if (Object.hasOwn(MOVES, s.clip)) {
    move(s.clip);
    C.time = s.time; C.clock = s.clock; C.fade = 1; C.resetSim = true;
  }
  C.mood = s.mood; press($('moods'), s.preset);
  if (s.paused) { studio.setPose(s.pose ? { pose: s.pose } : { move: s.clip, t: s.time }); press($('moods'), s.preset); }
  for (const [k, i] of Object.entries(amount)) i.value = s.amounts[k] ?? 0;
  glide = null; press($('view'), s.shot);
  trail.fromArray(s.trail); controls.target.fromArray(s.target); camera.position.fromArray(s.position);
  controls.update();
  if (s.comparing) sheet(true);
}

// ---- the loop, which eases the resolution down if the machine is struggling
export function start(loop = true) {
  build(); setupLink({ copy }); light('flash'); press($('moves'), 'move-idle'); mood('Calm'); press($('view'), 'shot-face');
  shot('bust'); glide.t = 1;
  $('counts').textContent = `${C.strands.toLocaleString('en')} hair strands and ${Math.round(C.triangles / 1000).toLocaleString('en')} thousand triangles.`;
  let restored = false;   // after "Update now" the view comes back as it was, not as the address first asked
  watchUpdates(snapshot, s => { restored = true; restore(s); });
  offerTools(studio.TOOLS, studio.callTool);
  try { if (!restored) studio.openLink(new URLSearchParams(location.search)); } catch (e) { $('linkNote').textContent = e.message; }
  timeline();
  new ResizeObserver(() => size()).observe($('stage'));
  let last = performance.now(), n = 0, since = last, slow = 0, quick = 0, dropped = false, shown = false;
  const engine = C.gpu ? 'WebGPU, hair simulated on the graphics card' : 'WebGL 2 fallback, hair styled but not simulated';
  $('status').textContent = engine;
  if (!C.gpu && $('line').value === $('line').defaultValue) $('line').value = "Hi, I'm Claudia. My hair is styled here, but it isn't being simulated.";
  // a hidden tab draws nothing, so time the next reading from when it comes back
  document.addEventListener('visibilitychange', () => { since = performance.now(); n = slow = quick = 0; });
  if (loop) renderer.setAnimationLoop(now => {
    const dt = Math.min(.1, (now - last) / 1000); last = now; travel(dt); tick(dt); renderer.render(scene, camera); timeline();
    if (!shown) { shown = true; $('wait').classList.add('gone'); setTimeout(() => $('wait').remove(), 600); since = now; n = 0; return; }   // the first frame only starts the clock
    if (++n && now - since > 1000) {
      const fps = n * 1000 / (now - since); $('status').textContent = fps < 1 ? engine : `${engine}, ${Math.round(fps)} frames a second`; n = 0; since = now;
if (document.hidden || C.paused) return;   // a held frame keeps the size it opened at
      // draw as finely as this machine can keep up with: more pixels than the screen has, if there is room
      slow = fps < 40 ? slow + 1 : 0; quick = fps > 55 ? quick + 1 : 0;
      if (slow > 2 && size.level > 0) { size.level--; dropped = true; slow = 0; size(); } else if (quick > 2 && !dropped && size.level < size.steps.length - 1) { size.level++; quick = 0; size(); }
    }
  });
}
