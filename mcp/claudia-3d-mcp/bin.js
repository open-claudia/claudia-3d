#!/usr/bin/env node
// Stdio MCP on one side, the studio's Trystero room on the other (app/p2p.js). stdout carries only JSON-RPC.
import readline from 'node:readline';
import { joinRoom } from 'trystero';
import { RTCPeerConnection } from 'werift';

const args = process.argv.slice(2), option = n => { const i = args.indexOf('--' + n); return i < 0 ? process.env['CLAUDIA_' + n.toUpperCase()] : args[i + 1]; };
const room = option('room'), password = option('password'), host = option('host');
if (!room || !password || !host) {
  console.error('Usage: claudia-3d-mcp --room R --password P --host H (the studio\'s "Copy for another machine")');
  process.exit(1);
}
const log = text => console.error('[claudia-3d] ' + text);
const out = message => process.stdout.write(JSON.stringify(message) + '\n');
const WAIT_MS = 45_000, CALL_MS = 90_000, LARGEST_REPLY = 16e6;
const STUN = ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'];

function pack(head) {
  const a = new TextEncoder().encode(JSON.stringify(head)), all = new Uint8Array(4 + a.length);
  new DataView(all.buffer).setUint32(0, a.length); all.set(a, 4); return all;
}
function unpack(data) {
  const all = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const n = new DataView(all.buffer, all.byteOffset).getUint32(0);
  return { head: JSON.parse(new TextDecoder().decode(all.subarray(4, 4 + n))), body: all.slice(4 + n) };
}

let link, peer = null, joinedAt = 0, changing = false, over = false;
const waiting = new Set();
async function greet(id) {
  const mine = link;
  for (let tries = 0; tries < 5 && link === mine && !peer && !over; tries++) {
    try {
      const answer = await mine.hello.request({ v: 1 }, { target: id, timeoutMs: 10_000 });
      if (link === mine && answer?.ok) { peer = id; log('connected to the studio' + (answer.writes ? '' : ' (read-only)')); for (const go of [...waiting]) go(); return; }
    } catch { /* not ready yet */ }
    await new Promise(r => setTimeout(r, 2000));
  }
}
// a fresh room object at the start and after every drop
async function join() {
  if (changing || over) return;
  changing = true;
  const old = link; link = undefined; peer = null;
  try { await Promise.race([old?.room.leave(), new Promise(r => setTimeout(r, 1000))]); } catch { /* already gone */ }
  joinedAt = Date.now();
  const r = joinRoom({ appId: 'claudia-3d-v1', password, rtcPolyfill: RTCPeerConnection, maxReceiveBytes: LARGEST_REPLY, rtcConfig: { iceServers: STUN.map(urls => ({ urls })) }, relayConfig: { warnOnRelayFailure: false } }, room);
  const mine = link = { room: r, hello: r.makeAction('hello', { kind: 'request' }), mcp: r.makeAction('mcp', { kind: 'request' }) };
  r.makeAction('changed').onMessage((_, { peerId }) => { if (link === mine && peerId === peer) out({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' }); });
  // whoever knows the room still isn't the studio: its user ID is the fingerprint of its key
  r.onPeerJoin(({ peerId, userId }) => { if (link === mine && userId === host) greet(peerId); });
  r.onPeerLeave(({ peerId }) => { if (link === mine && peerId === peer) { log('the studio left'); join(); } });
  changing = false;
}
const connected = () => new Promise((done, fail) => {
  if (peer) return done();
  const go = () => { clearTimeout(timer); waiting.delete(go); done(); };
  const timer = setTimeout(() => { waiting.delete(go); fail(new Error('The studio is not reachable: is it open with the link on, and is this its latest secret?')); }, WAIT_MS);
  waiting.add(go);
});

// the request to the studio; Trystero rejects it if the studio leaves meanwhile
async function ask(message) {
  await connected();
  const { head, body } = unpack(await link.mcp.request(pack(message), { target: peer, timeoutMs: CALL_MS }));
  if (head.result?.image) {
    head.result.content.push({ type: 'image', mimeType: head.result.image, data: Buffer.from(body).toString('base64') });
    delete head.result.image;
  }
  return head;
}

async function handle(m) {
  if (m?.id === undefined || typeof m.method !== 'string') return;   // notifications need no answer
  const reply = result => out({ jsonrpc: '2.0', id: m.id, result });
  if (m.method === 'ping') return reply({});
  if (m.method === 'initialize') {
    const asked = m.params?.protocolVersion;
    return reply({ protocolVersion: ['2025-06-18', '2025-03-26', '2024-11-05'].includes(asked) ? asked : '2025-06-18', capabilities: { tools: { listChanged: true } }, serverInfo: { name: 'claudia-3d', version: '0.1.0' }, instructions: 'The Claudia 3D studio, open in a browser elsewhere. Call list_poses first, then set_pose, set_view and capture_screenshot. The first call may take a few seconds while the link comes up.' });
  }
  if (m.method !== 'tools/list' && m.method !== 'tools/call') return out({ jsonrpc: '2.0', id: m.id, error: { code: -32601, message: 'Unknown method' } });
  try { out(await ask({ jsonrpc: '2.0', id: m.id, method: m.method, params: m.params })); }
  catch (e) { out({ jsonrpc: '2.0', id: m.id, error: { code: -32000, message: e.message } }); }
}

await join();
// not found yet: start the room again, relays drop announcements now and then
const retry = setInterval(() => { if (!peer && Date.now() - joinedAt > 25_000) join(); }, 1000);
let chain = Promise.resolve();   // in order: a screenshot must follow the pose it was asked after
const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
lines.on('line', line => { let m; try { m = JSON.parse(line); } catch { return; } chain = chain.then(() => handle(m)).catch(e => log(e.message)); });
lines.on('close', async () => { await chain; over = true; clearInterval(retry); try { await Promise.race([link?.room.leave(), new Promise(r => setTimeout(r, 1000))]); } catch { /* gone */ } process.exit(0); });
