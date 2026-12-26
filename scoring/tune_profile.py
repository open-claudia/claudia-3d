"""Fit Claudia's side view in photoFace mode to the profile portrait on her sheet.

Usage: .venv/bin/python scoring/tune_profile.py [--apply] [--refit-camera]

Traces the portrait's face outline to a fraction of a pixel, draws the live model from the
same camera (scoring/profile_render_worker.mjs), and fits two sets of weights:
  1. face: depth along the outline from forehead to chin, the underside of the chin, the
     corners of the mouth. Points slide along the front portrait's sight lines, so the front stays put.
  2. bob: hem height, the curve of the front locks, volume behind the crown.
Smoothness and size penalties keep the changes small and the skin free of ripples.
--apply writes the weights into PHOTO_PROFILE_DEFAULTS in app/claudia.js. Results go to
scoring/tuned_profile.json, pictures to renders/profile-*. One sheet pixel is about 1 mm."""
import argparse, json, pathlib, re, subprocess, sys
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = HERE / 'tuned_profile.json'; JS = ROOT / 'app' / 'claudia.js'
X0, Y0, X1, Y1 = 2040, 36, 2304, 560          # the profile portrait on the sheet
IRIS, CORNER = np.array([57.5, 196.4]), 51.6  # her near iris and lip corner, read off the portrait
KNOTS, UNDER = 20, 5
HAIR = ['hemFront', 'hemBack', 'lockBack', 'lockTip', 'backVolume', 'crownBack', 'fringeLift']
# millimetres per unit step, pull towards zero, and the largest value allowed. The fringe stays as
# the front portrait has it: the two portraits disagree, and lifting it cost front likeness.
HAIR_SCALE = np.array([10, 10, 5, 10, 10, 10, 8.]); HAIR_PULL = np.array([.4, .4, .6, .6, 2.4, .6, 20]); HAIR_MAX = np.array([12, 12, 8, 28, 32, 12, 2.])
KEEP = np.r_[4, 4, 4, .7, .2, np.full(KNOTS - 5, .05)]   # the fringe covers the brow line, and reshaping it cost front likeness
CORNER_MAX = 1.6    # recessing the lip corners further changed the mouth from the front
SKIN_BUMP = .24
REGIONS = {'forehead': (0, 187), 'nose bridge': (187, 225), 'nose tip and base': (225, 247), 'lips': (247, 284), 'chin': (284, 310.5)}
ROWS, COLS = list(range(160, 313)), list(range(34, 92))


class Worker:
    def __init__(self, *args):
        self.p = subprocess.Popen(['node', str(HERE / 'profile_render_worker.mjs'), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
        self.hello = json.loads(self.p.stdout.readline())
    def __call__(self, cmd, **k):
        self.p.stdin.write(json.dumps({'cmd': cmd, **k}) + '\n'); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        if not r['ok']: raise RuntimeError(r['error'])
        return r.get('value')
    def close(self):
        self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); return self.p.wait()


# ---- the portrait
def crossing(line):
    """Where a scan line leaves the backdrop for skin, to a fraction of a pixel."""
    d = np.linalg.norm((line - np.median(line[:8], 0)) * [.6, 1.6, 1.6], axis=1)
    i = np.argmax(d > 16); half = np.median(d[i + 4:i + 10]) * .5; j = np.argmax(d > half)
    return j - (d[j] - half) / (d[j] - d[j - 1] + 1e-6)

sheet = cv2.imread(str(ROOT / 'reference' / 'claudia-reference-sheet.png'))[Y0:Y1, X0:X1]
lab = cv2.cvtColor(sheet.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
side = [(crossing(lab[y, 3:]) + 3, y) for y in range(173, 310) if not 185 < y < 192]   # the far lashes cross rows 186 to 191
base = [(x, 344 - crossing(lab[250:345, x][::-1])) for x in range(39, 85)]
ref = np.array(side + base); under = np.arange(len(ref)) >= len(side)
t = cv2.GaussianBlur(np.gradient(ref, axis=0).astype(np.float32), (1, 5), 1.2)
normal = np.stack([t[:, 1], -t[:, 0]], 1); normal /= np.linalg.norm(normal, axis=1, keepdims=True)

grey = cv2.GaussianBlur(cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY).astype(float), (0, 0), 1)
HC, HR = list(range(30, 262, 6)), list(range(172, 308, 6))
bob = {'top': {x: int(np.argmax(grey[5:, x] < 75)) + 5 for x in HC},
       'hem': {x: 344 - int(np.argmax(grey[200:345, x][::-1] < 62)) if x < 202 else 312 for x in HC if 91 < x < 240},   # past 202 the hem meets her shadow
       'edge': {y: int(np.argmax(grey[y, 85:] < 62)) + 85 for y in HR if y != 220 and y < 305},
       'fringe': {x: 164 for x in HC if 59 < x < 106}}


# ---- measuring the model
def outlines(o):
    a = [(x, y) for y, x in zip(ROWS, o['rows']) if x is not None and y < 311]
    b = [(x, y) for x, y in zip(COLS, o['cols']) if y is not None and x > 36]
    return [np.array(q) for q in (a, b) if len(q) > 1]

def signed(o):
    """Distance from each portrait outline point to the model's outline, in sheet pixels."""
    lines = outlines(o); p0 = np.concatenate([q[:-1] for q in lines]); d = np.concatenate([q[1:] for q in lines]) - p0; n2 = (d ** 2).sum(1); out = []
    for p, m in zip(ref, normal):
        u = np.clip(((p - p0) * d).sum(1) / n2, 0, 1); c = p0 + d * u[:, None] - p; k = np.argmin((c ** 2).sum(1)); out.append(np.copysign(np.hypot(*c[k]), c[k] @ m))
    return np.array(out)

def regions(e):
    r = {n: float(np.abs(e[(ref[:, 1] >= lo) & (ref[:, 1] < hi) & ~under]).mean()) for n, (lo, hi) in REGIONS.items()}
    r['under chin'] = float(np.abs(e[under]).mean()); r['all'] = float(np.abs(e).mean()); r['worst'] = float(np.abs(e).max()); return {k: round(v, 2) for k, v in r.items()}

def bob_errors(h):
    at = {'top': HC, 'hem': HC, 'edge': HR, 'fringe': HC}
    return {k: np.array([8. if h[k][at[k].index(a)] is None else h[k][at[k].index(a)] - b for a, b in v.items()]) for k, v in bob.items()}

def solve(f, x, step, **k):
    eye = np.eye(len(x)); lo, hi = k.get('bounds', (-np.inf, np.inf))
    def jac(v):
        cols = []
        for e in eye:
            a, b = np.clip(v + step * e, lo, hi), np.clip(v - step * e, lo, hi); cols.append((f(a) - f(b)) / max((a - b).sum(), 1e-9))
        return np.stack(cols, 1)
    return least_squares(f, x, jac=jac, loss='soft_l1', **k).x

def fit_camera(w):
    """The portrait's camera, from the untuned model's outline and her iris."""
    mesh = w('mesh'); eye, target = np.array(mesh['eyes'][0]), np.array(mesh['target'])
    def cam(v): return dict(zip(('yaw', 'pitch', 'roll', 'scale', 'x', 'y'), (np.array([-90, 0, 0, 960, 125, 265]) + v * [3, 3, 3, 60, 5, 5]).tolist()))
    def f(v):
        c = cam(v); q = Rotation.from_euler('ZXY', [c['roll'], c['pitch'], c['yaw']], degrees=True).apply(eye - target); k = c['scale'] * 2 / (2 - q[2])
        return np.r_[signed(w('outline', cam=c, rows=ROWS, cols=COLS)) / len(ref) ** .5 * 4, ([c['x'] + q[0] * k, c['y'] - q[1] * k] - IRIS) * .35, v[:2] * .12]
    return cam(solve(f, np.array([0, 0, 0, 0, -1, 0.]), .02, f_scale=.4, max_nfev=30))


# ---- pictures
def picture(before, after, e0, e1, o0, o1, path):
    big = cv2.resize(sheet, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC); font = cv2.FONT_HERSHEY_SIMPLEX
    def label(m, s): cv2.rectangle(m, (0, 0), (m.shape[1], 46), (24, 24, 24), -1); cv2.putText(m, s, (14, 32), font, .85, (255, 255, 255), 2, cv2.LINE_AA); return m
    def trace(m, z, off, line, c):
        for q in line: cv2.polylines(m, [np.rint(((q - off) + .5) * z * 16).astype(np.int32)], False, c, 2, cv2.LINE_AA, 4)
    rows = []
    rows.append(np.hstack([label(m[60:1500].copy(), s) for m, s in ((big, 'Reference'), (before, 'Before'), (after, 'After'))]))
    def close(m): return cv2.resize(m[640:1310, 20:548], (1056, 1340), interpolation=cv2.INTER_AREA if m.shape[0] > 3000 else cv2.INTER_CUBIC)
    rows.append(np.hstack([label(close(m), s) for m, s in ((big, 'Reference, close'), (before, 'Before, close'), (after, 'After, close'))]))
    pane = lambda m: cv2.resize(m[165:325, 0:126], (1056, 1341), interpolation=cv2.INTER_CUBIC); z = 1056 / 126; parts = []
    line = [ref[:13], ref[13:len(side)], ref[len(side):]]
    for o, e, s in ((o0, e0, 'Before'), (o1, e1, 'After')):
        m = pane(sheet); trace(m, z, [0, 165], line, (255, 255, 0)); trace(m, z, [0, 165], outlines(o), (70, 40, 255)); parts.append(label(m, f'{s}: {np.abs(e).mean():.2f} px mean, {np.abs(e).max():.1f} px worst'))
    chart = np.full((1341, 1056, 3), 250, np.uint8); label(chart, 'Outline error by part (sheet px, about 1 mm)'); a, b = regions(e0), regions(e1)
    for k, n in enumerate([*REGIONS, 'under chin', 'all']):
        y = 130 + k * 165; cv2.putText(chart, n, (40, y), font, .95, (30, 30, 30), 2, cv2.LINE_AA)
        for j, (v, c) in enumerate(((a[n], (70, 40, 255)), (b[n], (150, 150, 0)))):
            cv2.rectangle(chart, (40, y + 18 + j * 44), (42 + int(v * 780), y + 52 + j * 44), c, -1); cv2.putText(chart, f"{('before', 'after')[j]} {v:.2f}", (54 + int(v * 780), y + 45 + j * 44), font, .7, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(chart, 'Cyan: portrait   Red: model', (40, 1310), font, .85, (30, 30, 30), 2, cv2.LINE_AA)
    rows.append(np.hstack([*parts, chart])); cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true'); ap.add_argument('--refit-camera', action='store_true'); args = ap.parse_args()
    w = Worker(); zero = {'depth': [0] * KNOTS, 'under': [0] * UNDER, 'mouthCorner': 0, **{k: 0 for k in HAIR}, 'skinBump': .34}
    w('set', params=zero); saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    cam = saved['camera'] if saved and not args.refit_camera else fit_camera(w)
    look = lambda: w('outline', cam=cam, rows=ROWS, cols=COLS); hair = lambda: w('hair', cam=cam, cols=HC, rows=HR, step=6)
    o0, h0 = look(), bob_errors(hair()); e0 = signed(o0)
    before = ROOT / 'renders' / 'profile-before.jpg'
    if not before.exists(): w('settle', seconds=1.5); w('render', cam=cam, out=str(before))

    pack = lambda v: {'depth': np.round(v[:KNOTS], 2).tolist(), 'under': np.round(v[KNOTS:-1], 2).tolist(), 'mouthCorner': round(float(v[-1]), 2)}
    bend = np.diff(np.eye(KNOTS), 2, axis=0)
    def face(v):
        w('set', params={'depth': v[:KNOTS].tolist(), 'under': v[KNOTS:-1].tolist(), 'mouthCorner': float(v[-1])}); o = look()
        return np.r_[signed(o) * .35, (o['corner'][0] - CORNER) * .25, bend @ v[:KNOTS] * .12, v[:KNOTS] * KEEP, np.diff(v[KNOTS:-1], 2) * .30, v[KNOTS:-1] * .10, v[-1] * .1]
    n = KNOTS + UNDER + 1; hi = np.full(n, 4.); hi[-1] = CORNER_MAX; lo = np.full(n, -4.); lo[-1] = 0
    v = solve(face, np.r_[np.zeros(n - 1), .1], .3, f_scale=.5, max_nfev=10, bounds=(lo, hi)); params = pack(v); w('set', params=params)

    def locks(v):
        w('set', params=dict(zip(HAIR, (v * HAIR_SCALE).tolist()))); e = bob_errors(hair())
        return np.r_[e['top'] * .10, e['hem'] * .20, e['edge'] * .25, e['fringe'] * .12, v * HAIR_PULL]
    top = HAIR_MAX / HAIR_SCALE
    params.update(dict(zip(HAIR, np.round(solve(locks, np.zeros(len(HAIR)), .15, max_nfev=8, bounds=(-top, top)) * HAIR_SCALE, 1).tolist()))); params['skinBump'] = SKIN_BUMP
    w('set', params=params); w('settle', seconds=1.5); o1, h1 = look(), bob_errors(hair()); e1 = signed(o1); after = ROOT / 'renders' / 'profile-after.jpg'
    w('render', cam=cam, out=str(after)); status = w.close()

    mean = lambda h: {k: round(float(np.abs(v).mean()), 1) for k, v in h.items()}
    result = {'camera': cam, 'params': params, 'outline_px': {'before': regions(e0), 'after': regions(e1)}, 'bob_px': {'before': mean(h0), 'after': mean(h1)}}
    OUT.write_text(json.dumps(result, indent=1)); picture(cv2.imread(str(before)), cv2.imread(str(after)), e0, e1, o0, o1, ROOT / 'renders' / 'profile-side-by-side.png')
    print(json.dumps(result, indent=1))
    if args.apply:
        row = lambda x: '[' + ', '.join(f'{a:g}' for a in x) + ']'
        block = f"export const PHOTO_PROFILE_DEFAULTS = {{\n  depth: {row(params['depth'])},\n  under: {row(params['under'])},\n  mouthCorner: {params['mouthCorner']:g},\n  " + ', '.join(f'{k}: {params[k]:g}' for k in HAIR) + f",\n  skinBump: {params['skinBump']:g},\n}};"
        src, n = re.subn(r'export const PHOTO_PROFILE_DEFAULTS = \{.*?\n\};', lambda _: block, JS.read_text(), count=1, flags=re.S)
        if n != 1: raise RuntimeError('PHOTO_PROFILE_DEFAULTS not found in app/claudia.js')
        JS.write_text(src); print('applied to', JS.relative_to(ROOT))
    return status


if __name__ == '__main__':
    sys.exit(main())

