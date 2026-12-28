// Serves app/ on this computer only. Usage: node serve.mjs [port]
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.css': 'text/css', '.json': 'application/json', '.jpg': 'image/jpeg', '.png': 'image/png', '.ico': 'image/x-icon', '.bin': 'application/octet-stream' };
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), 'app');
export function serve(port = 0) {
  return new Promise((done, fail) => {
    const server = http.createServer((q, r) => {
      const name = decodeURIComponent(new URL(q.url, 'http://x').pathname), file = path.join(root, name === '/' ? 'index.html' : name);
      if (!file.startsWith(root + path.sep)) { r.writeHead(403); return r.end(); }
      fs.stat(file, (e, s) => {
        if (e || !s.isFile()) { r.writeHead(404); return r.end('not found'); }
        // the last two headers let the speech fallback use more than one CPU core
        r.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'content-length': s.size, 'cache-control': 'no-store', 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' });
        if (q.method === 'HEAD') r.end(); else fs.createReadStream(file).on('error', () => r.destroy()).pipe(r);
      });
    });
    server.on('error', fail); server.listen(port, '127.0.0.1', () => done(server));
  });
}
if (process.argv[1] && fs.realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const server = await serve(+(process.argv[2] ?? 8173)).catch(e => { console.error(e.code === 'EADDRINUSE' ? 'That port is busy. Try: node serve.mjs 8174' : e.message); process.exit(1); });
  console.log(`Claudia is at http://localhost:${server.address().port}  (Ctrl+C stops her)`);
}
