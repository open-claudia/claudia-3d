# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scipy", "torch", "transformers", "mlx-whisper"]
# ///
"""Teaches a small network to do live what audio_talk.py does with the whole recording in hand.

  uv run pipeline/live_talk_train.py pipeline/t/talk/speech/LibriSpeech app/live-talk [--warm app/live-talk] [--steps 4000] [--lead 0]

--warm starts from weights already trained. --lead N asks for the mouth N x 10 ms sooner, with that much less to hear.

Teacher: audio_talk.py's phone alignment and mouth shapes over read speech with transcripts (Mini LibriSpeech,
CC BY 4.0, openslr.org/31). Student: log-mel frames every 10 ms, through two GRU layers, to the same mouth channels,
seeing only AHEAD frames past the moment it draws. No picture and no part of the demo clip is used."""
import argparse, json, os, pathlib, sys, time
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import audio_talk as A
AHEAD, BANDS, HID = 8, 40, 128

def mel_bank():
    m = np.linspace(2595 * np.log10(1 + 60 / 700), 2595 * np.log10(1 + 7600 / 700), BANDS + 2); hz = 700 * (10 ** (m / 2595) - 1); f = np.arange(257) * A.SR / 512
    return np.maximum(0, np.minimum((f - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None], (hz[2:, None] - f) / (hz[2:] - hz[1:-1])[:, None])).astype(np.float32)
BANK = mel_bank(); WIN = np.hanning(401)[:400].astype(np.float32)
def features(x):      # the browser computes exactly this; frame i covers samples i*160 .. i*160+400
    n = (len(x) - 400) // 160 + 1; s = x[np.arange(400)[None] + 160 * np.arange(n)[:, None]] * WIN; p = np.abs(np.fft.rfft(s, 512)) ** 2
    return np.log(p @ BANK.T + 1e-7).astype(np.float32)
def level(f):         # speech level so far: jumps up with the voice, sinks slowly
    e = f.max(1); r, out = -2., np.empty(len(e), np.float32)
    for i, v in enumerate(e): r = max(-2., r - .003, r + .3 * (v - r) if v > r else -9); out[i] = r
    return out
def scale(f): return np.clip((f - level(f)[:, None]) / 4 + 1, -2, 1.5)

class Student(torch.nn.Module):
    def __init__(s): super().__init__(); s.i = torch.nn.Linear(BANDS, 64); s.g = torch.nn.GRU(64, HID, 2, batch_first=True, dropout=.35); s.o = torch.nn.Linear(HID, len(A.CH))
    def forward(s, x): return s.o(s.g(torch.relu(s.i(x)))[0])

def lesson(job):
    path, text = job
    try:
        x = A.load(path); words = A.phones_of(text.lower()); peaks, sure = A.align(x, words)
        if sure < .7: return None
        db, flux, *_ = A.listen(x); segs = A.segments(peaks, db, flux); t, c = A.mouth(segs, db, len(x) / A.SR); n = (len(x) - 400) // 160 + 1; at = (np.arange(n) * 160 + 200) / A.SR
        return path.parts[-3], x, np.stack([np.interp(at, t, c[k]) for k in A.CH], 1).astype(np.float32), [(s['p'], s['a'], s['b']) for s in segs]
    except Exception as e: print('skipped', path.name, repr(e)[:90]); return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('speech', type=pathlib.Path); ap.add_argument('out', type=pathlib.Path); ap.add_argument('--warm', type=pathlib.Path); ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--lead', type=int, default=0)
    ap.add_argument('--closure', type=float, default=2., help='how much more a missed lip closure costs than a false one'); arg = ap.parse_args()
    if not 0 <= arg.lead <= AHEAD: ap.error(f'--lead must be from 0 to {AHEAD}')
    src, out = arg.speech, arg.out; torch.manual_seed(3); jobs = []; t0 = time.time()
    for tr in sorted(src.rglob('*.trans.txt')):
        for l in tr.read_text().splitlines(): k, _, s = l.partition(' '); jobs.append((tr.parent / f'{k}.flac', s))
    cache = src.parent / 'lessons.pt'
    if cache.exists(): L = torch.load(cache, weights_only=False)
    else:
        A.align(np.random.randn(16000).astype(np.float32) * .01, A.phones_of('warm up'))
        with ThreadPoolExecutor(4) as ex: L = [l for l in ex.map(lesson, jobs) if l]
        torch.save(L, cache)
    who = sorted({t.parts[-3] for t in src.rglob('*.trans.txt')}); test = set(who[::9]);   # by the folders, so a partly prepared set holds out the same people
    print(len(L), 'of', len(jobs), 'lines,', len(who), 'speakers,', round(sum(len(l[1]) for l in L) / A.SR / 60), 'minutes, prepared in', round(time.time() - t0), 's', flush=True)
    rng = np.random.default_rng(3); tail = np.zeros(8000, np.float32); raw = []
    for sp, x, y, *_ in L:    # quiet on both ends, so she learns to rest; some lines louder, noisier
        for take in range(1 if sp in test else 2):
            z = np.concatenate([tail, x, tail]); g = 10 ** (rng.uniform(-14, 8) / 20) if take else 1.; z = z * g + rng.standard_normal(len(z)).astype(np.float32) * 10 ** (rng.uniform(-75, -42) / 20)
            f = features(z.astype(np.float32)); q = np.zeros((len(f), y.shape[1]), np.float32); q[50:50 + len(y)] = y[:len(f) - 50]
            raw.append((sp in test, scale(f), q))
    size = np.concatenate([q for _, _, q in raw]).std(0) + .02; dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; net = Student().to(dev); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.03); N, T, B = arg.steps, 300, 48; torch.set_num_threads(min(torch.get_num_threads(), int(os.environ.get('OMP_NUM_THREADS', 8)))); delay = AHEAD - arg.lead
    if arg.warm:
        man = json.loads((arg.warm / 'net.json').read_text()); w = np.fromfile(arg.warm / 'net.bin', '<f4')
        net.load_state_dict({k: torch.from_numpy(w[a:a + int(np.prod(s))].reshape(s).copy()) for k, (a, s) in man['parts'].items()})
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3 if arg.warm else 4e-3, max(N, 100)); train = [r for r in raw if not r[0] and len(r[1]) > T + 1]; S = torch.tensor(size, device=dev); hard = torch.tensor([c in ('seal', 'tuck') for c in A.CH], device=dev)
    p = np.array([len(r[1]) for r in train], float); p /= p.sum()
    for step in range(N):
        X, Y = [], []
        for i in rng.choice(len(train), B, p=p):
            _, f, q = train[i]; a = rng.integers(len(f) - T); tilt = np.interp(np.arange(BANDS), np.linspace(0, BANDS - 1, 5), rng.normal(0, .13, 5)); v = f[a:a + T] + tilt; at = np.clip(np.arange(BANDS) * rng.uniform(.9, 1.1) + rng.uniform(-1, 1), 0, BANDS - 1); lo = np.floor(at).astype(int); hi = np.minimum(lo + 1, BANDS - 1); v = v[:, lo] * (1 - at + lo) + v[:, hi] * (at - lo)   # a longer or shorter throat
            if rng.random() < .5: m = rng.integers(BANDS - 6); v[:, m:m + rng.integers(1, 7)] = v.mean()
            X.append(v); q = q[a:a + T]; Y.append(np.concatenate([np.repeat(q[:1], delay, 0), q[:len(q) - delay]]))
        X = torch.tensor(np.array(X), dtype=torch.float32, device=dev); Y = torch.tensor(np.array(Y), device=dev); o = net(X)[:, 25:]; Y = Y[:, 25:]
        d = (o - Y) / S; soft = (d ** 2 * .5 + d.abs() * .5)[..., ~hard].mean(); bce = torch.nn.functional.binary_cross_entropy_with_logits(o[..., hard], Y[..., hard], pos_weight=torch.tensor(arg.closure, device=dev)); loss = soft + 1.5 * bce
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if step % 100 == 99: print(step + 1, round(loss.item(), 3), round(time.time() - t0), 's', flush=True)
    net = net.cpu().eval(); P, Q = [], []
    with torch.no_grad():
        for te, f, q in raw:
            if te: y = net(torch.tensor(f, dtype=torch.float32)[None])[0]; y[:, hard.cpu()] = torch.sigmoid(y[:, hard.cpu()]); P.append(y.numpy()[delay:]); Q.append(q[:len(q) - delay])
    P, Q = np.concatenate(P), np.concatenate(Q); score = {c: round(float(np.corrcoef(P[:, i], Q[:, i])[0, 1]), 3) for i, c in enumerate(A.CH) if Q[:, i].std() > 1e-4}; print('unseen speakers, correlation with the teacher', score)
    out.mkdir(parents=True, exist_ok=True); parts, blob, at = {}, [], 0
    for k, v in net.state_dict().items(): a = v.numpy().astype('<f4'); parts[k] = [at, list(a.shape)]; at += a.size; blob.append(a.tobytes())
    (out / 'net.bin').write_bytes(b''.join(blob)); (out / 'net.json').write_text(json.dumps(dict(channels=A.CH, bands=BANDS, hidden=HID, ahead=AHEAD, lead=arg.lead, closure=arg.closure, logits=['seal', 'tuck'], parts=parts, unseenSpeakers=score)))
    print('saved', at, 'weights')
if __name__ == '__main__': main()
