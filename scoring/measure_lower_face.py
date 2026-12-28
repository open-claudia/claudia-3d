"""Measure the front view of her jaw, chin and mouth, mouth closed, against the sheet portrait and video frame 0.

Usage: .venv/bin/python scoring/measure_lower_face.py [picture.png]

Compares the page as it is ("after") with LOWER_FACE_DEFAULTS zeroed ("before"), and prints how far each is
from each reference, in percent (chin bottom in pixels, positive is lower). The jaw edge of both references
was traced by eye (scoring/lower_face_trace.json); hers is read off the posed mesh. All are aligned by the
eyes, in pixels of pipeline/crop_front.png at 900 wide (about 3 per mm). Mouth width comes from MediaPipe."""
import json, pathlib, subprocess, sys, tempfile
import cv2, numpy as np
import score as S

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
ROWS = {'mouth level': 657, 'upper jaw': 680, 'lower jaw': 715, 'chin': 734, 'chin tip': 748}
ZERO = {'chin': 0, 'jaw': 0, 'mouth': 0}


def image(path):
    m = cv2.imread(str(path)); m = cv2.resize(m, None, fx=900 / m.shape[1], fy=900 / m.shape[1], interpolation=cv2.INTER_CUBIC)
    return m, S.landmarks(m)

SHEET, RL = image(ROOT / 'pipeline' / 'crop_front.png'); IRIS = np.float32([RL[468], RL[473]]); EYES = np.linalg.norm(IRIS[0] - IRIS[1])

def aligned(path):
    m, L = image(path); M = cv2.estimateAffinePartial2D(np.float32([L[468], L[473]]), IRIS)[0]
    return cv2.warpAffine(m, M, (SHEET.shape[1], SHEET.shape[0]), flags=cv2.INTER_CUBIC), L @ M[:, :2].T + M[:, 2], M

def measure(L, line):
    line = np.asarray(line)
    def width(y):                  # between the two places the outline crosses this row
        below = np.flatnonzero(line[:, 1] >= y); ends = []
        for i, j in ((below[0], below[0] - 1), (below[-1], below[-1] + 1)):
            a, b = line[i], line[j]; ends.append(a[0] + (b[0] - a[0]) * (a[1] - y) / (a[1] - b[1]))
        return float(ends[1] - ends[0])
    return {**{n: width(y) for n, y in ROWS.items()}, 'chin bottom': float(line[:, 1].max()), 'mouth': float(np.linalg.norm(L[61] - L[291]))}


class Worker:
    def __init__(self, plain=False):
        self.p = subprocess.Popen(['node', str(HERE / 'lower_face_worker.mjs'), *(['--plain'] if plain else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
        assert self.p.stdout.readline()
    def __call__(self, out, params=None, mood=None):
        self.p.stdin.write(json.dumps({'cmd': 'shot', 'out': str(out), 'params': params, 'mood': mood}) + '\n'); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if not r['ok']: raise RuntimeError(r['error'])
        return r['outline']
    def close(self):
        self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); return self.p.wait()


def picture(path, trace, images):
    mid = IRIS.mean(0); x0, x1 = int(mid[0] - 1.05 * EYES), int(mid[0] + 1.05 * EYES); y0, y1 = int(mid[1] + .2 * EYES), int(mid[1] + 1.9 * EYES)
    def panel(m, label, lines=()):
        big = cv2.resize(m[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); c = big.copy()
        for x in range(0, c.shape[1], 40): cv2.line(c, (x, 0), (x, c.shape[0]), (140, 140, 140), 1)
        for y in range(0, c.shape[0], 40): cv2.line(c, (0, y), (c.shape[1], y), (140, 140, 140), 1)
        c = cv2.addWeighted(c, .35, big, .65, 0)
        for points, colour in lines: cv2.polylines(c, [np.rint((np.array(points) - [x0, y0]) * 32).astype(np.int32)], False, colour, 2, cv2.LINE_AA, 4)
        cv2.rectangle(c, (0, 0), (c.shape[1], 34), (24, 24, 24), -1); cv2.putText(c, label, (10, 24), 0, .65, (255, 255, 255), 1, cv2.LINE_AA); return c
    lines = [(trace['sheet'], (0, 255, 0)), (trace['frame0'], (0, 255, 255))]
    names = ['Sheet', 'Video frame 0', 'Before', 'After']
    traced = [('Sheet, traced (green)', lines[:1]), ('Frame 0, traced (yellow)', lines[1:]), ('Before + both traces', lines), ('After + both traces', lines)]
    cv2.imwrite(str(path), np.vstack([np.hstack([panel(m, n) for m, n in zip(images, names)]), np.hstack([panel(m, *t) for m, t in zip(images, traced)])]))


def main():
    trace = json.loads((HERE / 'lower_face_trace.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp); video = tmp / 'frame0.png'
        ok, f = cv2.VideoCapture(str(ROOT / 'space-are-all-the-stars-in-our-galaxy.mp4')).read(); assert ok; cv2.imwrite(str(video), f)
        refs = {'sheet': measure(RL, trace['sheet']), 'frame0': measure(aligned(video)[1], trace['frame0'])}
        w, got, shots = Worker(), {}, {}
        for name, params in (('after', None), ('before', ZERO)):
            shots[name] = w(tmp / f'{name}.jpg', params)
        # one alignment for both: the camera does not move, and MediaPipe's irises wander by a pixel or two
        M = aligned(tmp / 'before.jpg')[2]
        for name, line in shots.items():
            got[name] = measure(image(tmp / f'{name}.jpg')[1] @ M[:, :2].T + M[:, 2], np.array(line) @ M[:, :2].T + M[:, 2])
        status = w.close()
        for r, ref in refs.items():
            print(f'against {r}:')
            for k in ref:
                gap = {n: m[k] - ref[k] if k == 'chin bottom' else (m[k] / ref[k] - 1) * 100 for n, m in got.items()}
                print(f"  {k:12s} before {gap['before']:+5.1f}   after {gap['after']:+5.1f}")
        if len(sys.argv) > 1: picture(sys.argv[1], trace, [SHEET, aligned(video)[0], *(cv2.warpAffine(image(tmp / f'{n}.jpg')[0], M, SHEET.shape[1::-1], flags=cv2.INTER_CUBIC) for n in ('before', 'after'))])
    return status


if __name__ == '__main__':
    sys.exit(main())
