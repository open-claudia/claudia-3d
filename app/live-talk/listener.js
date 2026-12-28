// Sound in, mouth out, as it arrives. A small recurrent network hears 10 ms at a time and names the mouth shape
// that belongs to the sound 80 ms earlier; pitch and loudness give the brows and nods. Nothing is worked out ahead.
const sig = x => 1 / (1 + Math.exp(-x)), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export class Listener {
  static async load(base) {
    const [man, bin] = await Promise.all([fetch(base + 'net.json').then(r => r.json()), fetch(base + 'net.bin').then(r => r.arrayBuffer())]); return new Listener(man, new Float32Array(bin));
  }
  constructor(man, bin) {
    this.man = man; this.look = .0125 + man.ahead * .01;   // its answer is about the sound this long before the newest sample
    this.ch = man.channels; this.p = {}; for (const [k, [at, shape]] of Object.entries(man.parts)) this.p[k] = bin.subarray(at, at + shape.reduce((a, b) => a * b, 1));
    this.win = Float32Array.from({ length: 400 }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / 400));
    const n = man.bands, mel = f => 2595 * Math.log10(1 + f / 700), hz = Array.from({ length: n + 2 }, (_, i) => 700 * (10 ** ((mel(60) + (mel(7600) - mel(60)) * i / (n + 1)) / 2595) - 1));
    this.bank = Array.from({ length: n }, (_, b) => { const w = []; for (let i = 0; i < 257; i++) { const f = i * 31.25, v = Math.max(0, Math.min((f - hz[b]) / (hz[b + 1] - hz[b]), (hz[b + 2] - f) / (hz[b + 2] - hz[b + 1]))); if (v) w.push([i, v]); } return w; });
    this.re = new Float32Array(512); this.im = new Float32Array(512); this.reset();
  }
  reset() {
    const h = this.man.hidden; this.h = [new Float32Array(h), new Float32Array(h)]; this.sound = new Float32Array(800); this.level = -2; this.events = []; this.count = 0;
    this.fast = -9; this.slow = -9; this.f0 = 0; this.mid = 0; this.semi = 0; this.brow = 0; this.nod = 0; this.quiet = 99; this.db = -90; this.speaking = false; this.awake = 0;
  }
  fft(re, im) {
    const n = 512; for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
    for (let l = 2; l <= n; l <<= 1) for (let i = 0, a = -2 * Math.PI / l; i < n; i += l) for (let k = 0; k < l / 2; k++) {
      const c = Math.cos(a * k), s = Math.sin(a * k), u = i + k, v = u + l / 2, x = re[v] * c - im[v] * s, y = re[v] * s + im[v] * c; re[v] = re[u] - x; im[v] = im[u] - y; re[u] += x; im[u] += y;
    }
  }
  gru(layer, x) {
    const n = this.man.hidden, h = this.h[layer], P = this.p, W = P[`g.weight_ih_l${layer}`], U = P[`g.weight_hh_l${layer}`], a = P[`g.bias_ih_l${layer}`], b = P[`g.bias_hh_l${layer}`], m = x.length, out = new Float32Array(n);
    const dot = (M, row, v, len) => { let s = 0, o = row * len; for (let i = 0; i < len; i++) s += M[o + i] * v[i]; return s; };
    for (let i = 0; i < n; i++) {
      const r = sig(dot(W, i, x, m) + a[i] + dot(U, i, h, n) + b[i]), z = sig(dot(W, n + i, x, m) + a[n + i] + dot(U, n + i, h, n) + b[n + i]), c = Math.tanh(dot(W, 2 * n + i, x, m) + a[2 * n + i] + r * (dot(U, 2 * n + i, h, n) + b[2 * n + i]));
      out[i] = (1 - z) * c + z * h[i];
    }
    return this.h[layer] = out;
  }
  hear(piece, t) {
    const S = this.sound; S.copyWithin(0, 160); S.set(piece, 640);
    const { re, im } = this; re.fill(0); im.fill(0); let pow = 0; for (let i = 0; i < 400; i++) { const v = S[400 + i]; re[i] = v * this.win[i]; pow += v * v; } this.fft(re, im);
    const f = Float32Array.from(this.bank, w => { let s = 1e-7; for (const [i, v] of w) s += v * (re[i] * re[i] + im[i] * im[i]); return Math.log(s); });
    let e = -99; for (const v of f) e = Math.max(e, v); this.level = Math.max(-2, this.level - .003, this.level + .3 * (e > this.level ? e - this.level : -30));
    const x = f.map(v => clamp((v - this.level) / 4 + 1, -2, 1.5)), P = this.p, u = new Float32Array(64);
    for (let i = 0; i < 64; i++) { let s = P['i.bias'][i]; for (let j = 0; j < x.length; j++) s += P['i.weight'][i * x.length + j] * x[j]; u[i] = Math.max(0, s); }
    const y = this.gru(1, this.gru(0, u)), m = {}; this.ch.forEach((c, k) => { let s = P['o.bias'][k]; for (let j = 0; j < y.length; j++) s += P['o.weight'][k * y.length + j] * y[j]; m[c] = this.man.logits.includes(c) ? sig(s) : Math.max(0, s); });
    // a sure closure closes all the way, a doubtful one not at all
    for (const c of ['seal', 'tuck']) { const v = clamp((m[c] - .28) / .42, 0, 1); m[c] = v * v * (3 - 2 * v); }
    this.db = 10 * Math.log10(pow / 400 + 1e-9); this.voice(S, e);
    // lips meet again 0.3 s into a pause, longer than the hush inside a word, and part as soon as there is a voice
    this.awake += this.quiet < 30 ? .3 * (1 - this.awake) : -.2 * this.awake; for (const c of this.ch) m[c] *= this.awake;
    this.events.push({ t: t - this.look, m, brow: this.brow, nod: this.nod, speaking: this.speaking }); if (this.events.length > 60) this.events.shift();
  }
  voice(S, e) {
    const loud = e > this.level - 5 && this.db > -52; this.quiet = loud ? 0 : this.quiet + 1; this.speaking = this.quiet < 18;
    if (this.count++ % 2 === 0) {          // pitch, by autocorrelation at 8 kHz, 70 to 400 Hz
      const n = 320, y = new Float32Array(n); let mean = 0; for (let i = 0; i < n; i++) mean += y[i] = (S[160 + 2 * i] + S[161 + 2 * i]) / 2; mean /= n; let z = 0; for (let i = 0; i < n; i++) { y[i] -= mean; z += y[i] * y[i]; }
      let best = 0, lag = 0; if (loud) for (let l = 20; l < 115; l++) { let s = 0; for (let i = l; i < n; i++) s += y[i] * y[i - l]; s *= n / (n - l) / (z + 1e-9); if (s > best) { best = s; lag = l; } }
      if (best > .6) { const p = Math.log2(8000 / lag); this.mid = this.mid ? this.mid + .012 * (p - this.mid) : p; const s = clamp(12 * (p - this.mid), -7, 7); this.semi += .25 * (s - this.semi); } else this.semi *= .96;
    }
    const v = this.speaking ? Math.max(e, this.level - 6) : this.level - 6; this.fast += .16 * (v - this.fast); this.slow += .025 * (v - this.slow);
    this.nod = this.speaking ? clamp((this.fast - this.slow) / 3, -1, 1) : this.nod * .95;
    this.brow += .06 * ((this.speaking ? clamp(this.semi / 5, 0, 1) * .36 + Math.max(0, this.nod) * .10 : 0) - this.brow);
  }
  // the mouth for the sound at clock time t, between the two nearest answers
  at(t) {
    const E = this.events; if (!E.length) return null; let i = E.length - 1; while (i > 0 && E[i].t > t) i--; const a = E[i], b = E[i + 1] ?? a, k = b === a ? 0 : clamp((t - a.t) / (b.t - a.t), 0, 1), m = {};
    for (const c of this.ch) m[c] = a.m[c] + (b.m[c] - a.m[c]) * k; return { m, brow: a.brow, nod: a.nod, speaking: a.speaking, late: t - E[E.length - 1].t };
  }
}
