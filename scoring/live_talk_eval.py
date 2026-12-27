"""Scores the live mouth on speakers it never trained on, against audio_talk.py's mouth for the same words.
The sound goes through the page's own listener.js, with a stretch of room noise between lines.

  .venv/bin/python scoring/live_talk_eval.py lessons.pt [app/live-talk] [--out score.json]

lessons.pt is what pipeline/live_talk_train.py saves beside the speech."""
import argparse, json, pathlib, subprocess, tempfile
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]

def held_out(L, speakers=None):
    who = sorted({l[0] for l in L}); test = set(speakers.split(',') if speakers else who[::9]); return [l for l in L if l[0] in test], len(test)

def stream(lines, seed=11, gap=1.2):
    """One long recording: noise, a line, noise, a line ... Rooms alternate between quiet and noisy."""
    rng = np.random.default_rng(seed); sound, spans, at = [], [], 0
    noise = lambda n, db: (rng.standard_normal(n) * 10 ** (db / 20)).astype(np.float32)
    for i, (_, x, y, segs) in enumerate(lines):
        db = -65 if i % 2 == 0 else -48; g = int(gap * 16000) // 160 * 160; n = (len(x) + 159) // 160 * 160
        sound += [noise(g, db), np.pad(x, (0, n - len(x))) + noise(n, db)]; at += g; spans.append((at / 16000, n / 16000, y, segs)); at += n
    return np.concatenate(sound + [noise(16000, -65)]), spans

def score(net, lines):
    sound, spans = stream(lines)
    with tempfile.TemporaryDirectory() as d:
        sound.tofile(f'{d}/x'); info = json.loads(subprocess.run(['node', str(ROOT / 'scoring/live_talk_run.mjs'), str(net), f'{d}/x', f'{d}/y'], check=True, capture_output=True, text=True).stdout)
        ch = json.loads((pathlib.Path(net) / 'net.json').read_text())['channels']; m = np.fromfile(f'{d}/y', np.float32).reshape(-1, len(ch))
    heard = (np.arange(len(m)) + 1) * .01 - info['look']                    # the sound each answer is about
    T = np.arange(len(sound) // 160) * .01 + .0125; ours = {c: np.interp(T, heard, m[:, i]) for i, c in enumerate(ch)}
    want = {c: np.zeros(len(T), np.float32) for c in ch}; speech = np.zeros(len(T), bool); quiet = np.ones(len(T), bool); lips, teeth = [], []
    for start, dur, y, segs in spans:
        i = (T >= start) & (T < start + dur); speech |= i
        for k, c in enumerate(ch): want[c][i] = np.interp(T[i] - start, (np.arange(len(y)) * 160 + 200) / 16000, y[:, k])
        for p, a, b in segs:
            if p != 'sil': quiet[(T >= start + a - .1) & (T < start + b + .3)] = False      # rest starts 0.3 s after the voice
            if p in ('m', 'b', 'p'): lips.append((start + a, start + b))
            if p in ('f', 'v'): teeth.append((start + a, start + b))
    def gap(c):          # how far the lips are apart, from the same mix as shapes() in live-talk.js
        o = 1 - c['seal']; f = 1 - c['tuck']; jaw = c['jaw'] * (1 - .45 * c['seal']) * (1 - .5 * c['tuck'])
        return jaw * (1 - .96 * c['seal']) + .5 * (c['lower'] + c['upper']) * o * f
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    def lag(a, b):       # ms by which ours trails the teacher, at the best match
        s = range(-15, 16); c = [corr(a[speech], np.roll(b, k)[speech]) for k in s]; j = int(np.argmax(c))
        d = .5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1]) if 0 < j < len(c) - 1 else 0
        return round((s[j] + d) * 10, 1), round(c[j], 3)
    near = lambda a, b: (T >= a - .02) & (T < b + .02)
    def closures(spans_, c):
        hit = np.array([ours[c][near(a, b)].max() for a, b in spans_]); away = np.ones(len(T), bool)
        for a, b in spans_: away[(T >= a - .1) & (T < b + .1)] = False
        on = (ours[c] > .5) & away; false = int(np.sum(on[1:] & ~on[:-1]))
        return dict(n=len(spans_), hit=round(float((hit > .5).mean()), 3), meanPeak=round(float(hit.mean()), 3), falsePerMinute=round(false / (len(T) / 6000), 2))
    g = gap(ours); at_lips = np.array([g[near(a, b)].min() for a, b in lips])
    return dict(lines=len(lines), minutes=round(len(sound) / 960000, 1),
        corr={c: round(corr(ours[c][speech], want[c][speech]), 3) for c in ch if want[c][speech].std() > 1e-4},
        gapCorr=round(corr(g[speech], gap(want)[speech]), 3), lagMsAndBestCorr=dict(jaw=lag(ours['jaw'], want['jaw']), gap=lag(g, gap(want))),
        mbp=dict(**closures(lips, 'seal'), meanLipGap=round(float(at_lips.mean()), 4), shutShare=round(float((at_lips < .03).mean()), 3)), fv=closures(teeth, 'tuck'),
        silence=dict(seconds=round(float(quiet.sum()) * .01), meanLipGap=round(float(g[quiet].mean()), 4), meanJaw=round(float(ours['jaw'][quiet].mean()), 4), openShare=round(float((g[quiet] > .03).mean()), 3)))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('lessons'); ap.add_argument('net', nargs='?', default=str(ROOT / 'app/live-talk')); ap.add_argument('--out'); ap.add_argument('--speakers', help='held-out speaker ids, if lessons.pt lacks some speakers'); o = ap.parse_args()
    lines, n = held_out(torch.load(o.lessons, weights_only=False), o.speakers)
    if any(len(l) < 4 for l in lines): raise SystemExit('This lessons.pt is from before phone timings were saved. Delete it and run pipeline/live_talk_train.py again.')
    res = dict(speakers=n, **score(o.net, lines))
    if o.out: pathlib.Path(o.out).write_text(json.dumps(res))
    print(json.dumps(res))
