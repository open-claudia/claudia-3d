"""Wrap Claudia's outer eye sockets and temples back round her head, from three photos at once (issue #1).

Usage: .venv/bin/python scoring/tune_midface.py [--measure]

Fits the two fields in pipeline/midface.py so that, with the photos' own cameras and in photoFace mode:
  three-quarter  no strip of skin shows beside the far eye: the face edge is as far from the eye opening as in the photo
  side           the eye runs as deep and the lids and brow slope as in the profile portrait
  front          the brow tails sit where the front portrait has them, and the eye corners stay put
The second three-quarter photo is never fitted and only checks the result. Points slide along the front portrait's
sight lines. Eyeballs, nose, lips, chin, hair and clothes are not touched.

Lines on the photos were traced by hand on enlarged crops (TRACE). The same places on the model are picked once on the
unwrapped head, then followed as they move, so before and after are measured on the same skin.
Results go to scoring/tuned_midface.json, which ./build.sh reads, and pictures to renders/midface-wrap-*.
--measure only measures and draws the saved result. Needs pipeline/stage1.npz from a build."""
import argparse, json, pathlib, sys
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; TMP = ROOT / 'pipeline' / 't' / 'midface'
sys.path[:0] = [str(HERE), str(ROOT / 'pipeline')]
import midface as mf
import tune_profile as tp
import tune_skin as ts

NECK = .020                       # assets.py lifts the head by this after its own coordinates
CORNER = {'three_quarter': (34.6, 197.), 'check': (36.2, 193.5)}     # outer end of the far eye's opening on the unwrapped model
# Photo pixels, on the crops tune_skin.photos() returns.
TRACE = {
    'side': {'upper': [(50, 192), (53.6, 193), (56.8, 194.3), (61.3, 195.3), (66.3, 197)], 'lower': [(52.1, 201), (55, 200.9), (59.5, 199.7), (63.1, 198.4), (66.3, 197)],
             'brow': [(44, 173), (50, 172.9), (55, 172.8), (60, 173), (65, 173.8)]},
    # face edge, and the outer end of the far eye's opening
    'three_quarter': {'edge': [(188, 30), (190, 31), (192, 33.6), (196, 34.5), (200, 35), (204, 34.3), (208, 33.3), (212, 32.7)], 'corner': 37.3},
    'check': {'edge': [(192, 34.5), (196, 34), (200, 33.7), (204, 33.3)], 'corner': 38.7}}
# The same lines on the unwrapped model.
MODEL = {'upper': [(51.9, 194), (55, 195.2), (57.5, 196.6), (60.8, 198.6), (66.1, 201.8)], 'lower': [(52.4, 205), (55, 204.8), (58.5, 204.4), (62, 203.7), (66.1, 201.8)],
         'brow': [(44, 181), (52.2, 179.8), (60.2, 183), (65.9, 186.4), (69.8, 188.7)]}
# Front portrait, in the 900 px wide view: a brow or eye point on the model, and how far the photo has it from there.
FRONT_BROW = {(290, 421): -13, (300, 418): -12, (310, 414): -7, (320, 411): -4, (340, 408): 0, (615, 417): -14, (600, 412): -9, (588, 408): -5, (568, 404): 0}
FRONT_EYE = {(319, 459): -1, (593, 458): -2}
CORNER_SLACK = [1.2, .5]          # px an eye corner may drift in the front view, across and down: raising it more costs likeness
BAND = (194, 203)                 # rows of the strip beside the far eye
# Share of the fitted wrap to keep at each distance from the middle of the face. The outermost knot moves the edge of her
# face behind the hair in the front view, which costs likeness; the one inside it closes most of the strip for less.
# Picked by scoring the finished page (tests/render.mjs --photo-face): all 1 gives front SFace 0.722, this 0.734.
EASE = [1, 1, 1, 1.15, .6]
WRAP_MAX, LIFT_MAX = 10., 5.       # millimetres


def slope(p): p = np.asarray(p, float); return float(np.degrees(np.arctan(np.polyfit(p[:, 0], p[:, 1], 1)[0])))

def project(p, c):
    """As profile_render_worker.mjs and skin_render_worker.mjs place it."""
    q = Rotation.from_euler('ZXY', [c['roll'], c['pitch'], c['yaw']], degrees=True).apply(p - [0, 1.6, .03]); k = c['scale'] * 2 / (2 - q[:, 2]); return np.c_[c['x'] + q[:, 0] * k, c['y'] - q[:, 1] * k, 2 - q[:, 2]]

def extreme(s, edges, at, axis):
    """Where the drawn mesh ends along each scan line: axis 1 rows, smallest x; axis 0 columns, largest y."""
    a, b = s[edges[:, 0]], s[edges[:, 1]]; out = []
    for v in at:
        m = (np.minimum(a[:, axis], b[:, axis]) <= v) & (np.maximum(a[:, axis], b[:, axis]) > v); p, q = a[m], b[m]
        if not len(p): out.append(None); continue
        o = p[:, 1 - axis] + (q[:, 1 - axis] - p[:, 1 - axis]) * (v - p[:, axis]) / (q[:, axis] - p[:, axis]); out.append(float(o.min() if axis else o.max()))
    return out


class Head:
    """The live head, with the sculpt as a parameter."""
    def __init__(self):
        self.w = ts.Worker(); self.cams = json.loads((HERE / 'tuned_skin.json').read_text())['cameras']
        man = json.loads((ROOT / 'app/assets/claudia.json').read_text()); blob = (ROOT / 'app/assets/claudia.bin').read_bytes()
        arr = lambda k: np.frombuffer(blob, man['arrays'][k][2], man['arrays'][k][1], man['arrays'][k][0])
        self.eye = np.array(man['cam']['pos']); self.src = arr('h_skin.src'); self.tri = arr('h_skin.i').reshape(-1, 3); T = self.tri
        self.edges = np.unique(np.sort(np.concatenate([T[:, :2], T[:, 1:], T[:, [0, 2]]]), axis=1), axis=0)
        full = np.load(ROOT / 'pipeline' / 'stage1.npz')['full'] + [0, NECK, 0]; parts = mf.basis(full); lo, hi = mf.EYEBALLS
        moved = (parts[0].any(1) | parts[1].any(1)); moved[lo:hi] = False; self.ids = np.where(moved)[0]; self.rest = full[self.ids]; self.parts = [p[self.ids] for p in parts]; self.n = parts[0].shape[1], parts[1].shape[1]
        self.set(np.zeros(sum(self.n))); self.start = self.posed(); v = self.w('view', cam='front', zoom=1)['h_skin']; px, X = np.array(v['pts']), np.c_[self.start, np.ones(len(self.start))]
        self.front = np.linalg.lstsq(X, np.c_[px[:, :2] * px[:, 2:], px[:, 2]], rcond=None)[0]     # her front camera as a 3 x 4 matrix
        self.lines = {k: [self.pick('side', p) for p in v] for k, v in MODEL.items()}; self.corner = {k: self.pick(k, p) for k, p in CORNER.items()}
        self.brow, self.lid = [[self.pick('front', p) for p in q] for q in (FRONT_BROW, FRONT_EYE)]
    def set(self, v): P = mf.move(self.rest, v[:self.n[0]], v[self.n[0]:], self.eye, self.parts); self.w('head', ids=self.ids.tolist(), xyz=np.round(P, 7).ravel().tolist())
    def posed(self): return np.array(self.w('posed')).reshape(-1, 3)
    def seen(self, p, view):
        if view != 'front': return project(p, self.cams[view])
        q = np.c_[p, np.ones(len(p))] @ self.front; return np.c_[q[:, :2] / q[:, 2:], q[:, 2]]
    def pick(self, view, at):
        """The spot of skin nearest the camera at that pixel: three vertices and their shares."""
        s = self.seen(self.start, view); a, b, c = (s[self.tri[:, k], :2] for k in range(3)); d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); d = np.where(np.abs(d) < 1e-9, np.nan, d); q = np.asarray(at, float) - c
        u = ((b[:, 1] - c[:, 1]) * q[:, 0] + (c[:, 0] - b[:, 0]) * q[:, 1]) / d; v = ((c[:, 1] - a[:, 1]) * q[:, 0] + (a[:, 0] - c[:, 0]) * q[:, 1]) / d; k = np.stack([u, v, 1 - u - v], 1); hit = np.where((k >= 0).all(1))[0]
        if not len(hit): raise RuntimeError(f'no skin at {at} in the {view} view')
        z = (s[self.tri[hit], 2] * k[hit]).sum(1); j = hit[np.argmin(z)]; return self.tri[j], k[j]
    def spot(self, p, view, picked): return self.seen(np.array([k @ p[t] for t, k in picked]), view)[:, :2]

    def look(self):
        p = self.posed(); out = {k: self.spot(p, 'side', v) for k, v in self.lines.items()}
        far = (self.start[self.edges, 0] < 0).all(1) & (self.start[self.edges, 2] > .02).all(1)
        for n, t in self.corner.items():
            s, x = self.seen(p, n), self.spot(p, n, [t])[0]; rows = [y for y, _ in TRACE[n]['edge']] ; out[n] = {'corner': x, 'edge': np.array(extreme(s, self.edges[far], rows, 1)), 'band': np.array(extreme(s, self.edges[far], range(BAND[0], BAND[1] + 1), 1))}
        out['brow_front'], out['lid_front'] = self.spot(p, 'front', self.brow), self.spot(p, 'front', self.lid); out['p'] = p; return out

def photo_strip(n): y, x = np.array(TRACE[n]['edge'], float).T; return float(TRACE[n]['corner'] - np.interp(range(BAND[0], BAND[1] + 1), y, x).mean())

def shape(l):
    """Lid and brow slopes in degrees (down towards the ear is positive), and the eye's depth and height in half sheet pixels, about 0.5 mm."""
    u, d, b = (np.asarray(l[k], float) for k in ('upper', 'lower', 'brow')); deep, high = 2 * (u[-1, 0] - u[0, 0]), 2 * (d[0, 1] - u[0, 1])
    return {'upper_lid_deg': slope(u), 'lower_lid_deg': slope(d), 'outer_brow_deg': slope(b), 'eye_depth': deep, 'eye_height': high, 'eye_height_over_depth': high / deep}

def likeness(path):
    """SFace wobbles by about 0.01 when the picture shifts by half a pixel, so also give the mean over seven small shifts and zooms."""
    m, r = cv2.imread(str(path)), []
    for k, d in ((1, 0), (1, .5), (1, -.5), (1.015, 0), (.985, 0), (1.03, 0), (.97, 0)):
        A = np.float32([[k, 0, 450 * (1 - k) + d], [0, k, 560 * (1 - k) + d]]); f = str(TMP / 'shift.png'); cv2.imwrite(f, cv2.warpAffine(m, A, (900, 1123), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)); r.append(ts.identity(f))
    return {**r[0], 'sface_mean': float(np.mean([x['sface'] for x in r])), 'landmark_error_mean_pct': float(np.mean([x['landmark_error_pct'] for x in r]))}

def measure(h, tag):
    l = h.look(); p = l['p']; out = {'side': shape(l), 'far_eye_strip_px': {n: float(l[n]['corner'][0] - l[n]['band'].mean()) for n in h.corner}}
    cam = json.loads(tp.OUT.read_text())['camera']; s = project(p, cam); out['profile_outline_px'] = tp.regions(tp.signed({'rows': extreme(s, h.edges, tp.ROWS, 1), 'cols': extreme(s, h.edges, tp.COLS, 0)}))
    out['front_brow_off_px'] = float(np.abs(l['brow_front'][:, 1] - h.brow_goal).mean()); out['front_eye_corner_moved_px'] = float(np.linalg.norm(l['lid_front'] - h.lid_start, axis=1).max())
    h.w('render', cam='front', zoom=1, out=str(TMP / f'{tag}-front.jpg')); out['front'] = likeness(TMP / f'{tag}-front.jpg'); return ts.rounded(out)


def residuals(h, l, v):
    """Everything in units of how far off is worth caring about."""
    n = 'three_quarter'; want = TRACE[n]['corner'] - np.array([x for _, x in TRACE[n]['edge']]); strip = (l[n]['corner'][0] - l[n]['edge'] - want) / .7
    u, g = l['upper'], np.array(TRACE['side']['upper'], float); eye = ((u[-1] - u[0]) - (g[-1] - g[0])) / 1.2
    turn = [(slope(l[k]) - slope(TRACE['side'][k])) / 5 for k in ('upper', 'lower', 'brow')]
    brow = (l['brow_front'][:, 1] - h.brow_goal) / 4; keep = (l['lid_front'] - h.lid_goal) / CORNER_SLACK
    wrap, lift = v[:h.n[0]].reshape(mf.SHAPE[0]), v[h.n[0]:].reshape(mf.SHAPE[1]); calm = []
    for f, k in ((wrap, .22), (lift, .4)):
        q = np.pad(f, 1); q[-1] = q[-2]; q = q[:, :] if f is lift else q; calm += [k * (q[:-2, 1:-1] - 2 * q[1:-1, 1:-1] + q[2:, 1:-1]).ravel(), k * (q[1:-1, :-2] - 2 * q[1:-1, 1:-1] + q[1:-1, 2:]).ravel(), .06 * f.ravel()]
    return np.r_[strip, eye, turn, brow, keep.ravel(), np.concatenate(calm)]

def fit(h, rounds):
    lo, hi = np.r_[np.zeros(h.n[0]), np.full(h.n[1], -1.)], np.r_[np.full(h.n[0], WRAP_MAX), np.full(h.n[1], LIFT_MAX)]; count = [0]
    def f(v): h.set(v); return residuals(h, h.look(), v)
    def jac(v):
        base, cols = f(v), []
        for i in range(len(v)): q = v.copy(); d = .4 if v[i] + .4 <= hi[i] else -.4; q[i] += d; cols.append((f(q) - base) / d)
        count[0] += 1; print(f'round {count[0]}: cost {(base ** 2).sum():.2f}', flush=True); return np.stack(cols, 1)
    return np.round(least_squares(f, np.full(len(lo), .5), jac=jac, bounds=(lo, hi), loss='soft_l1', max_nfev=rounds).x, 2)


# ---- pictures
def label(m, s): m = m.copy(); cv2.rectangle(m, (0, 0), (m.shape[1], 40), (24, 24, 24), -1); cv2.putText(m, s, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA); return m

def shoot(h, photo, tag):
    """Whole views and enlarged eyes, straight from the page."""
    out = {}
    for n, z in (('three_quarter', 2), ('side', 2)): h.w('render', cam=h.cams[n], zoom=z, out=str(TMP / 'x.jpg')); a, b = photo[n].shape[:2]; out[n] = cv2.imread(str(TMP / 'x.jpg'))[:a * z, :b * z]
    h.w('render', cam='front', zoom=1, out=str(TMP / 'x.jpg')); out['front'] = cv2.imread(str(TMP / 'x.jpg'))
    for k, (n, x0, y0, x1, y1, z) in CLOSE.items():
        c = dict(h.cams[n]); c['x'] -= x0; c['y'] -= y0; h.w('render', cam=c, zoom=z, out=str(TMP / 'x.jpg')); out[k] = cv2.imread(str(TMP / 'x.jpg'))[:(y1 - y0) * z, :(x1 - x0) * z]
    return out
CLOSE = {'far eye': ('three_quarter', 18, 172, 68, 222, 14), 'side eye': ('side', 30, 162, 90, 216, 14)}

def row(cells, H, W=2700):
    m = np.hstack([label(cv2.resize(c, (round(c.shape[1] * H / c.shape[0]), H), interpolation=cv2.INTER_CUBIC), s) for s, c in cells]); pad = max(W - m.shape[1], 0); return cv2.copyMakeBorder(m, 0, 14, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(244, 246, 247))

def pictures(photo, shots, lines):
    ref = {**photo, **{k: photo[n][y0:y1, x0:x1] for k, (n, x0, y0, x1, y1, z) in CLOSE.items()}}; trio = lambda k, t: [(f'{t}: {s}', m[k]) for s, m in (('photo', ref), ('before', shots[0]), ('after', shots[1]))]
    cv2.imwrite(str(ROOT / 'renders' / 'midface-wrap-3view.png'), np.vstack([row(trio('front', 'Front'), 1060), row(trio('three_quarter', '3/4'), 1100), row(trio('far eye', '3/4, far eye'), 880), row(trio('side', 'Side'), 1100)]))
    n, x0, y0, x1, y1, z = CLOSE['side eye']; plain, drawn = trio('side eye', 'Side eye'), []
    for (s, m), l, c in zip(plain, (TRACE['side'], *lines), ((90, 230, 60), (70, 60, 255), (255, 200, 40))):
        m = cv2.resize(m, ((x1 - x0) * z, (y1 - y0) * z), interpolation=cv2.INTER_CUBIC); a = shape(l)
        for k in ('upper', 'lower', 'brow'): cv2.polylines(m, [np.rint((np.asarray(l[k], float) - [x0, y0] + .5) * z).astype(np.int32)], False, c, 2, cv2.LINE_AA)
        cv2.putText(m, f"upper {a['upper_lid_deg']:+.1f}  lower {a['lower_lid_deg']:+.1f}  brow {a['outer_brow_deg']:+.1f} deg  H/W {a['eye_height_over_depth']:.2f}", (12, m.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA); drawn.append((s + ', traced', m))
    cv2.imwrite(str(ROOT / 'renders' / 'midface-wrap-side-eye.png'), np.vstack([row(plain, 756, 2520), row(drawn, 756, 2520)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--measure', action='store_true'); ap.add_argument('--rounds', type=int, default=8); args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True); photo = ts.photos(); h = Head(); zero = np.zeros(sum(h.n)); l = h.look()
    h.brow_goal = l['brow_front'][:, 1] + list(FRONT_BROW.values()); h.lid_start = l['lid_front']; h.lid_goal = h.lid_start + np.c_[[0, 0], list(FRONT_EYE.values())]
    first = l; m0 = measure(h, 'before'); s0 = shoot(h, photo, 'before')
    if args.measure: s = json.loads(mf.JSON.read_text()); v = np.r_[np.ravel(s['wrap']), np.ravel(s['lift'])]
    else: v = fit(h, args.rounds); v[:h.n[0]] = np.round((v[:h.n[0]].reshape(mf.SHAPE[0]) * np.array(EASE)[:, None]).ravel(), 2)
    h.set(v); last = h.look(); m1 = measure(h, 'after'); s1 = shoot(h, photo, 'after'); status = h.w.close(); goal = {'side': shape(TRACE['side']), 'far_eye_strip_px': {n: photo_strip(n) for n in CORNER}}
    if not args.measure:
        text = json.dumps({'wrap': v[:h.n[0]].reshape(mf.SHAPE[0]).tolist(), 'lift': v[h.n[0]:].reshape(mf.SHAPE[1]).tolist(), 'photo': ts.rounded(goal), 'before': m0, 'after': m1}, indent=1)
        import re; mf.JSON.write_text(re.sub(r'\[\s+([-\d.e,\s]+?)\s+\]', lambda m: '[' + re.sub(r'\s+', ' ', m[1]) + ']', text) + '\n')
    pictures(photo, (s0, s1), (first, last)); print(json.dumps({'photo': ts.rounded(goal), 'before': m0, 'after': m1}, indent=1)); print(np.round(v[:h.n[0]].reshape(mf.SHAPE[0]), 1)); print(np.round(v[h.n[0]:].reshape(mf.SHAPE[1]), 1)); return status


if __name__ == '__main__':
    sys.exit(main())
