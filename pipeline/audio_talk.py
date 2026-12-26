# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scipy", "torch", "transformers", "mlx-whisper"]
# ///
"""Speech audio in, a 24 fps face track out. It hears the sound and nothing else: no picture is read.

  uv run pipeline/audio_talk.py speech.(wav|mp4|...) [--text "what is said"] [--out pipeline/t/talk/track.json]

words     Whisper (skipped with --text)              phones   espeak-ng, US English
timing    a phoneme CTC network, forced to the known phones; edges snap to the largest spectral change
loudness  sets how far each vowel opens              pitch    drives brows and nods; pauses place the blinks
"""
import argparse, functools, json, pathlib, re, subprocess, tempfile
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt

SR, HOP, HZ = 16000, 160, 240          # samples, analysis hop (10 ms), control rate
LEAD = .045                            # lips get there before the sound does
ASR, CTC = 'mlx-community/whisper-large-v3-turbo', 'bookbot/wav2vec2-ljspeech-gruut'

# ---- mouth shapes. Each phone asks for channel values, and a pull (0..1) says how hard it insists.
# Channels are one value for both sides; 'seal' shuts the lips over whatever the jaw does.
V = {
  'open':  dict(jaw=.34, lower=.26, upper=.14, stretch=.10),             # ɑ aʊ aɪ
  'aa':    dict(jaw=.29, lower=.30, upper=.18, stretch=.24, smile=.06),  # æ
  'eh':    dict(jaw=.22, lower=.28, upper=.14, stretch=.22, smile=.06),  # ɛ eɪ
  'uh':    dict(jaw=.20, lower=.20, upper=.10, stretch=.06),             # ʌ
  'schwa': dict(jaw=.13, lower=.18, upper=.08, stretch=.05),
  'ih':    dict(jaw=.13, lower=.28, upper=.13, stretch=.24, smile=.10),
  'ee':    dict(jaw=.09, lower=.32, upper=.14, stretch=.32, smile=.20),
  'aw':    dict(jaw=.30, lower=.16, upper=.06, funnel=.42, pucker=.12),  # ɔ
  'oh':    dict(jaw=.21, lower=.10, upper=.04, funnel=.46, pucker=.34),
  'oo':    dict(jaw=.10, lower=.06, funnel=.30, pucker=.66),             # u
  'uu':    dict(jaw=.12, lower=.12, upper=.04, funnel=.32, pucker=.34),  # ʊ
  'er':    dict(jaw=.12, lower=.18, upper=.06, funnel=.34, pucker=.22),
  'w':     dict(jaw=.07, funnel=.22, pucker=.72),
  'r':     dict(jaw=.10, lower=.16, upper=.04, funnel=.36, pucker=.24),
  'mbp':   dict(jaw=.05, seal=1, press=.16, roll=.10),
  'fv':    dict(jaw=.05, lower=0, upper=.26, tuck=.52),
  'th':    dict(jaw=.12, lower=.26, upper=.12, stretch=.10),
  's':     dict(jaw=.05, lower=.34, upper=.14, stretch=.24, smile=.05),
  'sh':    dict(jaw=.07, lower=.26, upper=.14, funnel=.52, pucker=.20),
  'tdn':   dict(jaw=.09, lower=.24, upper=.09, stretch=.10),
  'l':     dict(jaw=.15, lower=.24, upper=.08, stretch=.06),
  'kg':    dict(jaw=.13, lower=.20, upper=.08),
  'h':     dict(jaw=.16, lower=.18, upper=.08),
  'rest':  dict(jaw=0),
  'parted': dict(jaw=.055, lower=.16, upper=.07),                        # a breath inside a sentence
}
CH = ['jaw', 'lower', 'upper', 'stretch', 'smile', 'funnel', 'pucker', 'seal', 'press', 'roll', 'tuck']
# phone: shapes in order with their share of the phone, how strongly jaw and lips insist
P = {}
def phone(names, parts, jaw, lips):
    for n in names.split(): P[n] = (parts, jaw, lips)
phone('ɑ', [('open', 1)], .9, .7); phone('æ', [('aa', 1)], .9, .8); phone('ʌ', [('uh', 1)], .7, .6); phone('ə', [('schwa', 1)], .4, .35)
phone('ɛ', [('eh', 1)], .8, .7); phone('ɪ', [('ih', 1)], .6, .55); phone('i', [('ee', 1)], .8, .85); phone('ɔ', [('aw', 1)], .9, .85)
phone('u', [('oo', 1)], .8, .95); phone('ʊ', [('uu', 1)], .6, .7); phone('ɚ', [('er', 1)], .6, .7)
phone('aɪ', [('open', .6), ('ih', .4)], .9, .75); phone('aʊ', [('open', .55), ('oo', .45)], .9, .85); phone('eɪ', [('eh', .55), ('ee', .45)], .85, .75)
phone('oʊ', [('oh', .55), ('oo', .45)], .85, .95); phone('ɔɪ', [('aw', .55), ('ih', .45)], .9, .85)
phone('m b p', [('mbp', 1)], .8, 1.0); phone('f v', [('fv', 1)], .8, 1.0); phone('θ ð', [('th', 1)], .55, .45); phone('s z', [('s', 1)], .95, .5)
phone('ʃ ʒ t͡ʃ d͡ʒ', [('sh', 1)], .9, .85); phone('t d n', [('tdn', 1)], .6, .28); phone('l', [('l', 1)], .5, .28)
phone('k ɡ ŋ', [('kg', 1)], .35, .12); phone('h', [('h', 1)], .15, .08); phone('j', [('ee', 1)], .55, .45); phone('w', [('w', 1)], .8, .95); phone('ɹ', [('r', 1)], .55, .65)
VOWELS = set('ɑ æ ʌ ə ɛ ɪ i ɔ u ʊ ɚ aɪ aʊ eɪ oʊ ɔɪ'.split())

def load(path):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-vn', '-ac', '1', '-ar', str(SR), f'{d}/a.wav'], check=True)
        return wavfile.read(f'{d}/a.wav')[1].astype(np.float32) / 32768

def hear_words(x):
    import mlx_whisper
    return mlx_whisper.transcribe(x, path_or_hf_repo=ASR, language='en')['text'].strip()

def phones_of(text):
    """[(word, [(phone, stressed), ...]), ...]"""
    words = re.findall(r"[\w'’]+", text)
    ask = lambda s: subprocess.run(['espeak-ng', '-v', 'en-us', '--ipa', '-q', s], capture_output=True, text=True, check=True).stdout.split()
    said = ask(' '.join(words))
    if len(said) != len(words): said = [''.join(ask(w)) for w in words]   # espeak ran some words together
    known, out = sorted([*P, 'ᵻ', 'ɐ', 'ɜ', 'ɾ', 'ʔ', 'e', 'o', 'a', 'ɫ', 'n̩', 'tʃ', 'dʒ', 'ɒ'], key=len, reverse=True), []
    same = {'ᵻ': 'ɪ', 'ɐ': 'ə', 'ɜ': 'ɚ', 'ɾ': 'd', 'ʔ': 't', 'e': 'eɪ', 'o': 'oʊ', 'a': 'ɑ', 'ɫ': 'l', 'n̩': 'n', 'tʃ': 't͡ʃ', 'dʒ': 'd͡ʒ', 'ɒ': 'ɑ'}
    for w, s in zip(words, said):
        s = s.replace('ː', '').replace('ˌ', ''); i, st, ph = 0, False, []
        while i < len(s):
            if s[i] == 'ˈ': st = True; i += 1; continue
            k = next((k for k in known if s.startswith(k, i)), None)
            if not k: i += 1; continue
            p = same.get(k, k); ph.append((p, st and p in VOWELS)); st = st and p not in VOWELS; i += len(k)
        ph = [p for j, p in enumerate(ph) if not (p[0] == 'ɹ' and j and ph[j - 1][0] == 'ɚ')]
        if ph: out.append((w, ph))
    return out

@functools.cache
def phone_network():
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC
    return json.loads(pathlib.Path(hf_hub_download(CTC, 'vocab.json')).read_text()), Wav2Vec2ForCTC.from_pretrained(CTC).eval()

def align(x, words):
    """Peak time of every phone: the best path through the CTC network that says exactly these phones."""
    import torch
    vocab, net = phone_network(); blank = vocab['[PAD]']; y = (x - x.mean()) / (x.std() + 1e-6)
    with torch.no_grad(): lp = torch.log_softmax(net(torch.from_numpy(y)[None]).logits[0], -1).numpy()
    lp[:, blank] = np.logaddexp(lp[:, blank], lp[:, vocab['|']])     # this network says 'word gap' between sounds too
    step = len(x) / SR / len(lp); toks, who = [], []
    for wi, (_, ph) in enumerate(words):
        for p, st in ph: toks.append(vocab[p]); who.append((wi, p, st))
    S = [blank]; [S.extend((t, blank)) for t in toks]; S = np.array(S); T, N = len(lp), len(S)
    D = np.full(N, -np.inf); D[:2] = lp[0, S[:2]]; back = np.zeros((T, N), np.int8)
    skip = np.zeros(N, bool); skip[3::2] = S[3::2] != S[1:-2:2]
    for t in range(1, T):
        o = np.stack([D, np.r_[-np.inf, D[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, D[:-2]], -np.inf)]); back[t] = o.argmax(0); D = o.max(0) + lp[t, S]
    s = N - 1 if D[-1] > D[-2] else N - 2; path = [s]
    for t in range(T - 1, 0, -1): s -= int(back[t, s]); path.append(s)
    path = np.array(path[::-1]); out, score = [], []
    for k, w in enumerate(who):
        f = np.where(path == 2 * k + 1)[0]
        e = np.exp(lp[f, toks[k]]); out.append([*w, float((f * e).sum() / e.sum() + .5) * step]); score.append(e.max())
    return out, float(np.mean(score))

def listen(x):
    """Per 10 ms: loudness in dB, spectral change, pitch in semitones around the speaker's own middle."""
    n = 1 + len(x) // HOP; pad = np.pad(x, (400, 800)); W = np.hanning(400); seg = np.stack([pad[i * HOP + 200:i * HOP + 600] for i in range(n)]) * W
    db = 20 * np.log10(np.sqrt((seg ** 2).mean(1)) + 1e-6); mag = np.abs(np.fft.rfft(seg, 512)); mel = np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 42)
    hz = 700 * (10 ** (mel / 2595) - 1); f = np.fft.rfftfreq(512, 1 / SR); B = np.maximum(0, np.minimum((f - hz[:-2, None]) / np.diff(hz)[:-1, None], (hz[2:, None] - f) / np.diff(hz)[1:, None]))
    logm = gaussian_filter1d(np.log(mag @ B.T + 1e-4), 1, axis=0); flux = np.r_[0, np.linalg.norm(np.diff(logm, axis=0), axis=1)]
    lo = sosfiltfilt(butter(3, 900, 'low', fs=SR, output='sos'), pad); f0 = np.full(n, np.nan)
    for i in range(n):
        s = lo[i * HOP:i * HOP + 800]; s = s - s.mean(); a = np.correlate(s, s, 'full')[799:]
        if a[0] < 1e-4: continue
        a = a / a[0] / (1 - np.arange(800) / 800 + 1e-3); k = 40 + int(np.argmax(a[40:230]))   # 70 to 400 Hz
        if a[k] > .55: f0[i] = SR / k
    ok = np.isfinite(f0); semi = np.zeros(n)
    if ok.sum() > 5: f0 = np.interp(np.arange(n), np.where(ok)[0], f0[ok]); semi = 12 * np.log2(median_filter(f0, 9) / np.median(f0[ok]))
    return db, flux, semi, ok

def segments(peaks, db, flux):
    """Phone edges between peaks, and real silences wherever the sound drops out."""
    floor, top = np.percentile(db, 5), np.percentile(db, 95); quiet = db < max(floor + 6, top - 34); t = lambda i: i * HOP / SR; idx = lambda s: int(round(s * SR / HOP)); out = []
    def silence(a, b):
        best = (0, 0); i = a
        while i < b:
            if not quiet[i]: i += 1; continue
            j = i
            while j < b and quiet[j]: j += 1
            if j - i > best[1] - best[0]: best = (i, j)
            i = j
        return best
    n = len(db); a, b = silence(0, max(1, idx(peaks[0][3]))); start = t(b) if b > a else max(0, peaks[0][3] - .08); out.append(dict(p='sil', a=0., b=start, w=-1, st=False))
    for k, (w, p, st, pk) in enumerate(peaks):
        if k + 1 < len(peaks):
            i, j = idx(pk), max(idx(pk) + 1, idx(peaks[k + 1][3])); a, b = silence(i, j)
            if b - a >= 14 and w != peaks[k + 1][0]: out.append(dict(p=p, a=start, b=t(a), w=w, st=st)); out.append(dict(p='sil', a=t(a), b=t(b), w=-1, st=False)); start = t(b); continue
            m = i + 1 + int(np.argmax(flux[i + 1:j])) if j - i > 2 else (i + j) / 2; end = t(m)
        else:
            i = idx(pk); q = np.where(quiet[i:])[0]; end = min(t(i + q[0]) if len(q) else t(n), pk + .35)
        end = max(end, start + .02); out.append(dict(p=p, a=start, b=end, w=w, st=st)); start = end
    out.append(dict(p='sil', a=start, b=max(start + .02, t(n)), w=-1, st=False)); return out

def mouth(segs, db, dur):
    """Coarticulation: each shape's pull rises before its sound and fades after it, and the pulls are averaged."""
    t = np.arange(int(np.ceil(dur * HZ)) + 1) / HZ; num, den = np.zeros((len(CH), len(t))), np.full((len(CH), len(t)), .02); speech = [s for s in segs if s['p'] in VOWELS]
    loud = {id(s): db[int(s['a'] * 100):max(int(s['a'] * 100) + 1, int(s['b'] * 100))].max() for s in speech}; mean, sd = np.mean(list(loud.values())), np.std(list(loud.values())) + 2
    seal = np.zeros(len(t)); tuck = np.zeros(len(t))
    for s in segs:
        a, b, p = s['a'], s['b'], s['p']
        if p == 'sil':
            parts, pj, pl = [('parted' if b - a < .9 and a > 0 and b < dur - .05 else 'rest', 1)], .9, .8; rise, fall = .05, .07
            if b - a > .3: a += .09; b -= .09           # lips linger after a word and part before the next
        else: parts, pj, pl = P[p]; rise, fall = (.055, .06) if p in VOWELS else (.04, .045)
        gain = 1.
        if p in VOWELS: gain = np.clip(1 + .16 * (loud[id(s)] - mean) / sd + (.12 if s['st'] else -.08), .65, 1.35); pj *= .8 + .2 * min(1, (b - a) / .1); rise += .02 if s['st'] else 0
        at = a
        for name, share in parts:
            e = at + (b - a) * share; shape = V[name]; c, half = (at + e) / 2, (e - at) / 2
            d = np.where(t < c, np.maximum(0, c - half * .5 - t) / (rise + half * .3), np.maximum(0, t - c - half * .5) / (fall + half * .3)); pull = np.exp(-d ** 1.6)
            for i, ch in enumerate(CH):
                if ch in ('seal', 'press', 'roll', 'tuck'): continue
                k = (pj if ch == 'jaw' else pl) * pull; k = k ** 1.0 * (.35 if ch in ('funnel', 'pucker') and not shape.get(ch) else 1); v = shape.get(ch, 0) * (gain if ch in ('jaw', 'lower', 'upper') else 1); num[i] += k * v; den[i] += k
            at = e
        if p in ('m', 'b', 'p', 'f', 'v'):
            # the shut or tucked lip is a hard target: fully there for long enough to land on a frame
            c, half = (a + b) / 2, max((b - a) / 2, .034); env = np.clip(1 - np.maximum(0, np.abs(t - c) - half) / .055, 0, 1); env = env * env * (3 - 2 * env)
            if p in 'mbp': seal = np.maximum(seal, env)
            else: tuck = np.maximum(tuck, env)
    c = {ch: gaussian_filter1d(num[i] / den[i], .010 * HZ) for i, ch in enumerate(CH)}; c['seal'], c['tuck'] = seal, tuck
    return t, c

def shapes(c, seal, tuck, L):
    """Channels to her ICT-FaceKit shapes for one moment. L is a slight, fixed left/right difference."""
    o = 1 - seal; f = 1 - tuck; jaw = c['jaw'] * (1 - .45 * seal) * (1 - .5 * tuck); w = dict(jawOpen=jaw, mouthClose=jaw * seal * .96, mouthFunnel=c['funnel'] * (1 - .7 * seal) * f, mouthPucker=c['pucker'] * (1 - .4 * seal) * (1 - .6 * tuck),
        mouthRollLower=.10 * seal + .52 * tuck, mouthRollUpper=.08 * seal, mouthShrugUpper=0.)
    for s, g in (('_L', 1 + L), ('_R', 1 - L)):
        w |= {'mouthLowerDown' + s: c['lower'] * o * f * g, 'mouthUpperUp' + s: (c['upper'] * o * f + .24 * tuck) * g, 'mouthStretch' + s: c['stretch'] * (1 - .5 * seal) * g, 'mouthSmile' + s: c['smile'] * g + .02, 'mouthPress' + s: .20 * seal * g}
    return w

def prosody(segs, words, db, semi, voiced, dur, t, seed=7):
    """Nods and brows from loudness and pitch, blinks in the pauses, small drifts so she is never a statue."""
    rng = np.random.default_rng(seed); T = np.arange(len(db)) / 100; speaking = np.zeros(len(db)); at = lambda v: np.interp(t, T, v); deg = np.pi / 180
    for s in segs:
        if s['p'] != 'sil': speaking[int(s['a'] * 100):int(s['b'] * 100)] = 1
    rel = np.clip((db - np.percentile(db[speaking > 0], 50)) / 10, -1.5, 1.5) * speaking; pitch = gaussian_filter1d(np.clip(semi, -7, 7) * speaking, 9)
    head = np.zeros((3, len(t))); brow = np.clip(at(pitch) / 5, 0, 1) * .30; hits = []
    for s in segs:       # beats: loud or high stressed vowels
        if not s['st']: continue
        i = slice(int(s['a'] * 100), int(s['b'] * 100) + 1); hits.append((s, rel[i].max() + max(0, pitch[i].max()) / 4))
    for s, k in hits:
        if k < np.median([h[1] for h in hits]): continue
        c = (s['a'] + s['b']) / 2; k = np.clip(k, .3, 1.6); d = t - c; head[0] += k * deg * (1.5 * np.exp(-(d / .13) ** 2) - .6 * np.exp(-((d + .24) / .13) ** 2)); brow += .12 * k * np.exp(-(d / .16) ** 2)
    starts = [s['b'] for s in segs if s['p'] == 'sil' and s['b'] < dur - .2]
    for s in starts: brow += .16 * np.exp(-((t - s - .12) / .22) ** 2); head[0] -= 1.0 * deg * np.exp(-((t - s) / .22) ** 2)      # a small lift into each sentence
    head[0] += deg * .5 * gaussian_filter1d(at(rel), .12 * HZ) - deg * .25 * at(gaussian_filter1d(pitch, 12))
    for ax, amp, sig in ((0, .5, .7), (1, 1.7, .75), (2, 1.0, .85)):
        n = gaussian_filter1d(rng.standard_normal(len(t) + 4 * HZ), sig * HZ)[2 * HZ:2 * HZ + len(t)]; head[ax] += amp * deg * n / (n.std() + 1e-9)
    # blinks: into each pause, and at a word edge if it has been too long
    edges = [s['a'] for i, s in enumerate(segs) if s['p'] != 'sil' and i and segs[i - 1]['w'] != s['w']]; pauses = [s['a'] + .05 for s in segs if s['p'] == 'sil' and s['a'] > .4 and s['b'] - s['a'] > .25]; blinks, last = [], -1.2
    for p in [*pauses, dur + 9]:
        while min(p, dur) - last > 4.2:
            e = [x for x in edges if last + 2.2 < x < min(last + 4.2, p - 1)]
            if not e: break
            last = float(e[rng.integers(len(e))]); blinks.append(last)
        if p < dur - .25 and p - last > 1: blinks.append(p); last = p
    blink = np.zeros(len(t))
    for b in blinks: d = t - b; blink = np.maximum(blink, np.where(d < .085, np.clip(d / .085, 0, 1), np.clip(1 - (d - .125) / .17, 0, 1)) ** 1.0 * (d >= 0))
    blink = blink * blink * (3 - 2 * blink); eye = np.zeros((2, len(t))); now = 0.
    while now < dur:       # tiny glances
        end = now + rng.uniform(.6, 1.7); i = (t >= now) & (t < end); eye[0][i], eye[1][i] = rng.normal(0, .010), rng.normal(0, .006); now = end
    eye = gaussian_filter1d(eye, .012 * HZ, axis=1); breath = .006 * np.sin(2 * np.pi * t / 3.9)
    return gaussian_filter1d(head, .03 * HZ, axis=1), np.clip(gaussian_filter1d(brow, .04 * HZ), 0, .6), blink, eye, breath, blinks

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('audio'); ap.add_argument('--text'); ap.add_argument('--out', default='pipeline/t/talk/track.json'); ap.add_argument('--fps', type=float, default=24); ap.add_argument('--strength', type=float, default=1., help='how far the mouth moves'); o = ap.parse_args()
    x = load(o.audio); dur = len(x) / SR; text = o.text or hear_words(x); words = phones_of(text)
    if not words: raise SystemExit('No speech found.')
    peaks, sure = align(x, words); db, flux, semi, voiced = listen(x); segs = segments(peaks, db, flux); t, c = mouth(segs, db, dur); head, brow, blink, eye, breath, blinks = prosody(segs, words, db, semi, voiced, dur, t)
    frames = []
    for i in range(int(round(dur * o.fps))):
        k = min(len(t) - 1, int(round((i + .5) / o.fps * HZ))); l = min(len(t) - 1, k + int(LEAD * HZ)); m = {ch: v[l] * (o.strength if ch in ('jaw', 'lower', 'upper') else 1) for ch, v in c.items()}
        w = shapes(m, c['seal'][l], c['tuck'][l], .05); b = float(brow[k])
        for s, g in (('_L', 1.1), ('_R', .9)): w |= {'eyeBlink' + s: float(blink[k]), 'browInnerUp' + s: b * .8 * g, 'browOuterUp' + s: b * .7 * g, 'cheekSquint' + s: .25 * float(c['smile'][k])}
        frames.append(dict(w={n: round(float(v), 4) for n, v in w.items() if abs(v) > 5e-4}, head=[round(float(v), 5) for v in head[:, k]], eye=[round(float(v), 5) for v in eye[:, k]], chest=round(float(breath[k]), 5)))
    out = pathlib.Path(o.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(fps=o.fps, duration=dur, text=text, alignment=sure, blinks=blinks, words=[w for w, _ in words], phones=segs, frames=frames), ensure_ascii=False))
    print(text); print(' '.join(f"{s['p']}@{s['a']:.2f}" for s in segs)); print(json.dumps(dict(out=str(out), frames=len(frames), phones=len(peaks), alignment=round(sure, 3), blinks=[round(b, 2) for b in blinks])))

if __name__ == '__main__': main()
