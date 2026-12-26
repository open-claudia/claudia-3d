// Hands the page 16 kHz mono sound in 10 ms pieces, each stamped with the clock time it ended at.
const TAPS = 63, H = new Float32Array(TAPS);
{ let sum = 0; for (let i = 0; i < TAPS; i++) { const x = i - (TAPS - 1) / 2, c = 2 * 7700 / 48000; H[i] = (x ? Math.sin(Math.PI * c * x) / (Math.PI * x) : c) * (.54 - .46 * Math.cos(2 * Math.PI * i / (TAPS - 1))); sum += H[i]; } for (let i = 0; i < TAPS; i++) H[i] /= sum; }
registerProcessor('ear', class extends AudioWorkletProcessor {
  constructor() { super(); this.past = new Float32Array(TAPS); this.at = 0; this.phase = 0; this.out = new Float32Array(160); this.n = 0; }
  process([input]) {
    const len = input[0]?.length ?? 128, k = input.length;
    for (let i = 0; i < len; i++) {
      let v = 0; for (let c = 0; c < k; c++) v += input[c][i]; this.past[this.at] = k ? v / k : 0; this.at = (this.at + 1) % TAPS;
      if (++this.phase < 3) continue; this.phase = 0;
      let s = 0; for (let j = 0; j < TAPS; j++) s += H[j] * this.past[(this.at + j) % TAPS]; this.out[this.n++] = s;
      if (this.n === 160) { this.port.postMessage({ sound: this.out.slice(), t: (currentFrame + i) / sampleRate }); this.n = 0; }
    }
    return true;
  }
});
