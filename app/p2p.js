// The P2P link: the page hosts a Trystero room, and an agent's bridge (mcp/claudia-3d-mcp) calls the studio's tools
// over an encrypted WebRTC data channel. Off unless asked for with ?link=1 or the switch.
import { TOOLS, callTool } from './tools.js';

const APP = 'claudia-3d-v1', STORE = 'claudia-link';
const STUN = ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'];
const LARGEST = 16e3, BURST = 20, PER_SECOND = 5;
const $ = id => document.getElementById(id);
const secret = () => btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(18)))).replace(/\+/g, '-').replace(/\//g, '_');

// one message: the length of the JSON part, the JSON part, then raw bytes (a picture)
export function pack(head, body = new Uint8Array()) {
  const a = new TextEncoder().encode(JSON.stringify(head)), all = new Uint8Array(4 + a.length + body.length);
  new DataView(all.buffer).setUint32(0, a.length); all.set(a, 4); all.set(body, 4 + a.length); return all;
}
export function unpack(data) {
  const all = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const n = new DataView(all.buffer, all.byteOffset).getUint32(0);
  return { head: JSON.parse(new TextDecoder().decode(all.subarray(4, 4 + n))), body: all.slice(4 + n) };
}

let trystero, room = null, notify = null, peer = null, writes = false, on = false, self = '', busy = Promise.resolve();
const buckets = new Map();

function pairing(fresh) {
  if (!fresh) try { const p = JSON.parse(localStorage.getItem(STORE)); if (p?.room && p?.password) return p; } catch { /* nothing saved */ }
  const p = { room: secret(), password: secret() };
  try { localStorage.setItem(STORE, JSON.stringify(p)); } catch { /* private window: the pairing lasts until reload */ }
  return p;
}
let pair = null;
const say = text => { $('linkStatus').textContent = text; };
const waiting = () => say('On. Waiting for an agent.');

function allowed(peerId) {
  const now = Date.now(), b = buckets.get(peerId) ?? { left: BURST, at: now };
  b.left = Math.min(BURST, b.left + (now - b.at) / 1000 * PER_SECOND); b.at = now; buckets.set(peerId, b);
  return b.left >= 1 && !!b.left--;
}

// the MCP methods the bridge passes on; anything else is refused
async function answer(data) {
  if (!ArrayBuffer.isView(data) && !(data instanceof ArrayBuffer)) throw new Error('Bad message');
  if (data.byteLength > LARGEST) throw new Error('Message too large');
  const { head: m } = unpack(data);
  if (m?.jsonrpc !== '2.0' || typeof m.method !== 'string' || !['string', 'number'].includes(typeof m.id)) throw new Error('Not a request');
  const reply = (result, body) => pack({ jsonrpc: '2.0', id: m.id, result }, body);
  const open = TOOLS.filter(t => writes || t.readOnly);
  if (m.method === 'server/discover') return reply({ serverInfo: { name: 'claudia-3d', version: '1' }, writes });
  if (m.method === 'tools/list') return reply({ tools: open.map(t => ({ name: t.name, description: t.description, inputSchema: t.inputSchema, annotations: { readOnlyHint: t.readOnly } })) });
  if (m.method !== 'tools/call') return pack({ jsonrpc: '2.0', id: m.id, error: { code: -32601, message: 'Unknown method' } });
  const { name, arguments: args = {} } = m.params ?? {};
  const failed = text => reply({ isError: true, content: [{ type: 'text', text }] });
  if (!open.some(t => t.name === name)) return failed(TOOLS.some(t => t.name === name) ? 'The studio is read-only. Switch on "Let it change her" there.' : `No tool called ${name}`);
  try {
    const result = await callTool(name, args);
    if (!result.dataUrl) return reply({ content: [{ type: 'text', text: JSON.stringify(result) }], structuredContent: result });
    const { dataUrl, ...size } = result, bytes = Uint8Array.from(atob(dataUrl.slice(dataUrl.indexOf(',') + 1)), c => c.charCodeAt(0));
    return reply({ content: [{ type: 'text', text: JSON.stringify(size) }], image: 'image/jpeg' }, bytes);
  } catch (e) { return failed(e.message); }
}

async function join() {
  trystero ??= await import('./vendor/trystero.js');
  const mine = room = trystero.joinRoom({ appId: APP, password: pair.password, maxReceiveBytes: LARGEST, rtcConfig: { iceServers: STUN.map(urls => ({ urls })) }, relayConfig: { warnOnRelayFailure: false } }, pair.room);
  // our key's fingerprint, which the bridge is told so it talks to nobody else
  self = (await mine.getSelf()).userId;
  if (room !== mine) return;
  notify = mine.makeAction('changed');
  const hello = mine.makeAction('hello', { kind: 'request' }), mcp = mine.makeAction('mcp', { kind: 'request' });
  // one agent at a time: the first to say hello holds the link until it leaves
  hello.onRequest((data, { peerId }) => {
    if (room !== mine || data?.v !== 1 || (peer && peer !== peerId) || !allowed(peerId)) return { ok: false };
    peer = peerId; say('An agent is connected.'); return { ok: true, writes };
  });
  mcp.onRequest((data, { peerId }) => {
    if (room !== mine || peerId !== peer) throw new Error('Not connected');
    if (!allowed(peerId)) throw new Error('Too many requests');
    return answer(data);
  });
  mine.onPeerLeave(({ peerId }) => { buckets.delete(peerId); if (room === mine && peerId === peer) { peer = null; restart(); } });
  mine.onError?.(() => {});
  waiting();
}
async function leave() {
  const old = room; room = null; peer = null; buckets.clear();
  try { await old?.leave(); } catch { /* already gone */ }
}
// one change at a time: join, leave, or join afresh after a drop
function restart() {
  busy = busy.then(async () => {
    await leave();
    if (!on) return say('Off.');
    try { await join(); } catch (e) { say('Could not connect: ' + e.message); }
  });
  return busy;
}

export function setupLink({ copy }) {
  const turn = v => { on = v; $('linkOn').checked = v; $('linkMore').hidden = !v; if (v) { pair ??= pairing(); say('Connecting…'); } restart(); };
  $('linkOn').onchange = e => turn(e.target.checked);
  $('linkWrites').onchange = e => { writes = e.target.checked; if (peer) notify.send({ writes }, { target: peer }).catch(() => {}); };
  $('linkCopy').onclick = () => { if (self) copy(`claude mcp add claudia-3d -- node mcp/claudia-3d-mcp/bin.js --room ${pair.room} --password ${pair.password} --host ${self}`, $('linkStatus')); };
  $('linkRotate').onclick = () => { pair = pairing(true); say('New secret. Copy it to the agent again.'); restart(); };
  addEventListener('online', () => { if (on && !peer) restart(); });
  document.addEventListener('visibilitychange', () => { if (on && !peer && !document.hidden) restart(); });
  if (new URLSearchParams(location.search).get('link') === '1') { turn(true); $('tab-card-link')?.click(); }
}
