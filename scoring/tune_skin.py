"""Match Claudia's skin tone in photoFace mode to her photos from the front, three-quarters and side at once.

Usage: .venv/bin/python scoring/tune_skin.py [--apply] [--refit-camera] [--rounds N]

Draws the live model from each photo's own camera (scoring/skin_render_worker.mjs), compares broad skin
colour at the same points of the head, and fits one smooth, left-right symmetric tone over the whole head plus one
gain for the body skin, and how much skin darkens as it turns away from the camera's flash. Each view has the same say, so shade that only belongs to the front portrait can't win.
A second three-quarter photo is never fitted and only checks the result. Geometry and eyes are not touched.

Run it after pipeline/photo_face.py's inputs exist (see README.md). --apply writes the texture and the
PHOTO_SKIN_DEFAULTS block in app/claudia.js. Results go to scoring/tuned_skin.json, pictures to renders/skin-*.
'Before' is app/assets/photo-face.png as committed in BEFORE."""
import argparse, json, pathlib, re, subprocess, sys
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = HERE / 'tuned_skin.json'; JS = ROOT / 'app' / 'claudia.js'; TMP = ROOT / 'pipeline' / 't' / 'skin'
sys.path[:0] = [str(HERE), str(ROOT / 'pipeline')]
import photo_face as pf
import score

BEFORE = 'b202f64'
VIEWS = {'front': 1., 'three_quarter': 1., 'side': 1., 'check': 0.}      # how much say each photo has; 'check' is held out
SCALE = {'front': 1 / 3, 'three_quarter': .5, 'side': .5, 'check': .5}   # render pixels to compared pixels, about 1 mm each
WIDTH, SPACING = .011, .014      # metres: reach and spacing of the tone's control points
RIDGE, SMOOTH, STEP, FALLOFF_MAX = .15, 1.2, .8, 1.6
HOLD = .6                       # keeps the tone level across the front plane, where uneven light changes who she looks like
LIKENESS, LIKENESS_COST = .73, 20    # a round that falls short of this front SFace pays for it when the best one is picked
def smooth(lo, hi, v): u = np.clip((v - lo) / (hi - lo), 0, 1); return u * u * (3 - 2 * u)
def outer(rest): return np.maximum(smooth(.028, .055, np.abs(rest[:, 0])), 1 - smooth(1.54, 1.565, rest[:, 1]))   # where app/claudia.js lets the falloff act on the head

HUE = 4.                        # how much more evenly the tint is held than the brightness, so skin few photos show can't drift green or yellow
LIGHT_TINT = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]]).T / np.sqrt([3, 2, 6])   # log RGB to brightness and two tints
NECK_TOP, FACE_TOP = 1.4, 1.85     # most the texture may brighten: past about 2 its red clips at 255 and the skin turns yellow
CAMERA = ('yaw', 'pitch', 'roll', 'scale', 'x', 'y')


class Worker:
    def __init__(self):
        self.p = subprocess.Popen(['node', str(HERE / 'skin_render_worker.mjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT); json.loads(self.p.stdout.readline())
    def __call__(self, cmd, **k):
        self.p.stdin.write(json.dumps({'cmd': cmd, **k}) + '\n'); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        if not r['ok']: raise RuntimeError(r['error'])
        return r.get('value')
    def close(self): self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); return self.p.wait()


def photos():
    sheet = cv2.imread(str(ROOT / 'reference' / 'claudia-reference-sheet.png')); crop = lambda n: cv2.imread(str(ROOT / 'pipeline' / f'crop_{n}.png'))
    return {'front': cv2.resize(crop('front'), (900, 1123)), 'three_quarter': crop('q1'), 'side': sheet[36:560, 2040:2304], 'check': crop('q2')}

def fit_camera(w, photo, yaw):
    """A three-quarter photo's camera, from face landmarks away from the outline."""
    h, wide = photo.shape[:2]; keep = np.array([i for i in range(468) if i not in pf.OVAL])
    goal = score.landmarks(cv2.resize(photo, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))[:468] / 3; c = np.array([yaw, 10, 5, 1150, *goal[4] + [30, 0]])
    def project(q, p): p = Rotation.from_euler('ZXY', [q[2], q[1], q[0]], degrees=True).apply(p - [0, 1.6, .03]); k = q[3] * 2 / (2 - p[:, 2]); return np.c_[q[4] + p[:, 0] * k, q[5] - p[:, 1] * k]
    for _ in range(5):
        cam = dict(zip(CAMERA, c.tolist())); w('render', cam=cam, zoom=2, out=str(TMP / 'fit.jpg')); seen = score.landmarks(cv2.imread(str(TMP / 'fit.jpg'))[:2 * h, :2 * wide])
        if seen is None: raise RuntimeError('no face found while fitting a three-quarter camera')
        seen = seen[:468] / 2; v = w('view', cam=cam, zoom=2)['h_skin']; px = np.array(v['pts']) / [2, 2, 1]; world = np.array(v['world']).reshape(-1, 3); ok = np.where(np.array(v['facing']) > .15)[0]; pairs = []
        for i in keep:
            j = ok[np.linalg.norm(px[ok, :2] - seen[i], axis=1) < 3]
            if len(j): pairs.append((i, j[np.argmin(px[j, 2])]))
        i, j = np.array(pairs).T; off = seen[i] - project(c, world[j])
        c = least_squares(lambda q: (project(q, world[j]) + off - goal[i]).ravel(), c, x_scale=[5, 5, 5, 50, 5, 5], loss='soft_l1').x
    return dict(zip(CAMERA, np.round(c, 3).tolist()))


# ---- measuring
def lab(rgb_linear): return cv2.cvtColor(np.float32(pf.to_srgb(rgb_linear) / 255).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]

def broad(bgr):
    """Skin only, blurred to about 3 mm so freckles and pores don't count, in linear RGB."""
    m = cv2.cvtColor(np.float32(bgr) / 255, cv2.COLOR_BGR2LAB); m = cv2.GaussianBlur(m, (0, 0), 1); L, a, b = cv2.split(m)
    chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    skin = ((L > 24) & (chroma > 9) & (chroma < 46) & (hue > 30) & (hue < 80) & (a < 27)).astype(np.uint8)
    skin = cv2.erode(cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8)).astype(np.float32)
    lin = pf.to_linear(bgr[..., ::-1]); total = cv2.GaussianBlur(skin, (0, 0), 2.5)
    return np.float32(cv2.GaussianBlur(np.float32(lin * skin[..., None]), (0, 0), 2.5) / np.maximum(total, 1e-3)[..., None]), skin

class View:
    """One photo, and the points of her skin that both it and the model show."""
    def __init__(self, w, name, photo, cam, rest):
        self.name, self.cam, self.k, self.photo = name, cam, SCALE[name], photo; self.zoom = 1 if name == 'front' else 2
        small = cv2.resize(photo, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA) if name == 'front' else photo
        self.size = small.shape[1::-1]; self.ref, self.ref_skin = broad(small); v = w('view', cam=cam, zoom=self.zoom)
        px = np.concatenate([np.array(v[n]['pts']) for n in ('h_skin', 'body')]); self.facing = np.concatenate([v[n]['facing'] for n in ('h_skin', 'body')])
        self.xy = np.float32((px[:, :2] + .5) * self.k - .5); cell = np.floor(self.xy / 4).astype(int); self.cell = cell[:, 0] + 1000 * cell[:, 1]
        near = {}
        for c, d in zip(self.cell, px[:, 2]): near[c] = min(near.get(c, 9), d)
        front = px[:, 2] < np.array([near[c] for c in self.cell]) + .012; inside = np.all((self.xy > 1) & (self.xy < np.array(self.size) - 2), axis=1)
        self.ok = front & inside & (self.facing > .22)
    def at(self, m): return np.concatenate([cv2.remap(m, p[:, :1].copy(), p[:, 1:].copy(), cv2.INTER_LINEAR).reshape(len(p), -1) for p in np.array_split(self.xy, len(self.xy) // 30000 + 1)])   # OpenCV takes at most 32767 at a time
    def look(self, w, out):
        w('render', cam=self.cam, zoom=self.zoom, out=str(out)); m = cv2.imread(str(out)); k = self.k; tile = m[:round(self.size[1] / k), :round(self.size[0] / k)]
        self.now, skin = broad(cv2.resize(tile, self.size, interpolation=cv2.INTER_AREA)); ok = self.ok & (self.at(self.ref_skin)[:, 0] > .99) & (self.at(skin)[:, 0] > .99); i = np.where(ok)[0]
        _, inverse, count = np.unique(self.cell[i], return_inverse=True, return_counts=True)   # equal say per patch of picture, however fine the mesh
        self.i, self.w = i, self.facing[i] / count[inverse]; self.a, self.b = self.at(self.ref)[i], self.at(self.now)[i]; return m

def regions(rest, head):
    x, y, z = np.abs(rest[:, 0]), rest[:, 1], rest[:, 2]
    r = {'forehead': head & (y > 1.70), 'inner cheek': head & (x > .018) & (x < .045) & (y > 1.61) & (y < 1.66), 'outer cheek': head & (x >= .045) & (y > 1.61) & (y < 1.67) & (z > .01),
         'jaw': head & (x > .025) & (y > 1.556) & (y <= 1.61) & (z > .01), 'chin': head & (x <= .025) & (y > 1.55) & (y < 1.585) & (z > .07), 'neck': (y > 1.47) & (y < 1.535), 'chest and shoulders': ~head & (y > 1.30) & (y <= 1.47)}
    r['cheek and jaw'] = r['inner cheek'] | r['outer cheek'] | r['jaw']; r['face'] = head & (y > 1.55); return r

def delta_e(p, q):
    """CIEDE2000."""
    (L1, a1, b1), (L2, a2, b2) = p.T, q.T; c = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2; g = .5 * (1 - np.sqrt(c ** 7 / (c ** 7 + 25. ** 7))); a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2); h1, h2 = np.arctan2(b1, a1) % (2 * np.pi), np.arctan2(b2, a2) % (2 * np.pi); dh = (h2 - h1 + np.pi) % (2 * np.pi) - np.pi; h = h1 + dh / 2; L, C = (L1 + L2) / 2, (c1 + c2) / 2
    T = 1 - .17 * np.cos(h - np.pi / 6) + .24 * np.cos(2 * h) + .32 * np.cos(3 * h + np.radians(6)) - .2 * np.cos(4 * h - np.radians(63))
    sl, sc, sh = 1 + .015 * (L - 50) ** 2 / np.sqrt(20 + (L - 50) ** 2), 1 + .045 * C, 1 + .015 * C * T; rt = -2 * np.sqrt(C ** 7 / (C ** 7 + 25. ** 7)) * np.sin(np.radians(60) * np.exp(-((np.degrees(h) - 275) / 25) ** 2))
    l, k, f = (L2 - L1) / sl, (c2 - c1) / sc, 2 * np.sqrt(c1 * c2) * np.sin(dh / 2) / sh; return np.sqrt(np.maximum(l * l + k * k + f * f + rt * k * f, 0))

def measure(view, areas, rest):
    ref, now = lab(view.a), lab(view.b); d = now - ref; e = delta_e(ref, now); out = {}
    for n, area in areas.items():
        m = area[view.i]
        if m.sum() < 12: continue
        k = view.w[m] / view.w[m].sum(); mean = lambda v: float((v[m] * k).sum())
        out[n] = {'delta_e': mean(e), 'dL': mean(d[:, 0]), 'da_red': mean(d[:, 1]), 'db_warm': mean(d[:, 2]), 'L_photo': mean(ref[:, 0]), 'L_model': mean(now[:, 0]), 'patchiness': float(np.sqrt((k * (d[m, 0] - mean(d[:, 0])) ** 2).sum()))}
    # Along the edge of the old photo layer: how much steeper the model's skin changes than the photo's, in L per cm.
    m = np.where(areas['cheek and jaw'][view.i])[0]; p = rest[view.i][m]; steps = []
    for j in range(len(m)):
        g = np.linalg.norm(p - p[j], axis=1); near = m[(g > .008) & (g < .012)]
        if len(near): steps.append((view.w[m[j]], np.abs(d[near, 0] - d[m[j], 0]).mean()))
    s = np.array(steps); out['seam_L_per_cm'] = float((s[:, 0] * s[:, 1]).sum() / s[:, 0].sum())
    if 'jaw' in out and 'neck' in out: out['jaw_to_neck_L'] = {'photo': out['jaw']['L_photo'] - out['neck']['L_photo'], 'model': out['jaw']['L_model'] - out['neck']['L_model']}
    return rounded(out)

def rounded(v): return {k: rounded(x) for k, x in v.items()} if isinstance(v, dict) else [rounded(x) for x in v] if isinstance(v, list) else round(float(v), 4) if isinstance(v, (float, np.floating)) else v

def identity(path):
    m = score.read(path, score.WIDTH); f, k = score.identity(m), score.landmarks(m); err = np.linalg.norm(score.fitted(k, score.marks) - score.marks, axis=1) / score.eyes * 100
    return {'sface': score.reader.match(score.face, f, cv2.FaceRecognizerSF_FR_COSINE), 'landmark_error_pct': float(err[:468].mean())}


# ---- fitting
def control_points(rest):
    """Evenly spaced over one half of the head."""
    p = rest.copy(); p[:, 0] = np.abs(p[:, 0]); p = p[p[:, 1] > 1.51]; picked = [int(np.argmax(p[:, 2]))]; d = np.linalg.norm(p - p[picked[0]], axis=1)
    while d.max() > SPACING: picked.append(int(np.argmax(d))); d = np.minimum(d, np.linalg.norm(p - p[picked[-1]], axis=1))
    return np.round(p[picked], 4)

def solve(views, tone, body, falloff, rest, head, centers, links):
    """One damped step: the tone change that best explains what is left in all views."""
    n = len(centers); rows, goals = [], []
    for v in views:
        if not VIEWS[v.name]: continue
        for part in (head, ~head):                      # the face and the body each get the view's full say
            s = part[v.i]
            if s.sum() < 12: continue
            i, k = v.i[s], np.sqrt(VIEWS[v.name] * v.w[s] / v.w[s].sum() * n); share = np.where(head[i], smooth(1.492, 1.535, rest[i, 1]), 0)   # the page fades to the body colour here
            left = np.log(np.maximum(v.a[s], 1e-3)) - np.log(np.maximum(v.b[s], 1e-3)); k = k * np.where(np.abs(left).max(1) > .7, .15, 1)
            rows.append(np.c_[pf.spread(rest[i], centers, WIDTH) * share[:, None], 1 - share, (v.facing[i] - 1) * np.where(head[i], outer(rest[i]), 1)] * k[:, None]); goals.append(np.clip(left, -.7, .7) * k[:, None])
    L = np.zeros((len(links), n + 2)); L[np.arange(len(links)), links[:, 0]] = SMOOTH; L[np.arange(len(links)), links[:, 1]] = -SMOOTH
    mean = np.c_[np.eye(n) - 1 / n, np.zeros((n, 2))] * RIDGE; now = np.r_[tone, body[None], falloff[None]]
    front = (1 - outer(centers)) * smooth(.05, .075, centers[:, 2]); hold = np.c_[np.diag(front) - np.outer(front, front) / front.sum(), np.zeros((n, 2))] * HOLD
    rows += [L, mean, hold]; goals += [-L @ now, -mean @ now, -hold @ now]; data = len(rows) - 3; d = np.zeros((n + 2, 3))
    for c in range(3):
        k = [1. if i < data or c == 0 else HUE for i in range(len(rows))]
        d[:, c] = np.linalg.lstsq(np.concatenate([a * b for a, b in zip(rows, k)]), np.concatenate([g @ LIGHT_TINT[:, c] * b for g, b in zip(goals, k)]), rcond=None)[0]
    d = d @ LIGHT_TINT.T
    tone = tone + STEP * d[:-2]; top = np.log(NECK_TOP + (FACE_TOP - NECK_TOP) * smooth(1.53, 1.57, centers[:, 1]))
    tone = tone - np.maximum(tone.max(axis=1) - top, 0)[:, None]      # all three channels together, which keeps the tint
    return tone, body + STEP * d[-2], np.clip(falloff + STEP * d[-1], 0, FALLOFF_MAX)


def label(m, s): m = m.copy(); cv2.rectangle(m, (0, 0), (m.shape[1], 40), (24, 24, 24), -1); cv2.putText(m, s, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2, cv2.LINE_AA); return m

def picture(photo, before, after, path):
    rows = []
    for n, title in (('front', 'Front'), ('three_quarter', '3/4'), ('side', 'Side')):
        h, w = photo[n].shape[:2]; z = 1 if n == 'front' else 2; tile = lambda m: m[:h * z, :w * z]; H = 1100
        cells = [label(cv2.resize(m, (round(w * H / h), H), interpolation=cv2.INTER_CUBIC), f'{title}: {s}') for s, m in (('photo', photo[n]), ('before', tile(before[n])), ('after', tile(after[n])))]
        row = np.hstack(cells); pad = 2700 - row.shape[1]; rows.append(cv2.copyMakeBorder(row, 0, 14, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(244, 246, 247)))
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--apply', action='store_true'); ap.add_argument('--refit-camera', action='store_true'); ap.add_argument('--rounds', type=int, default=7)
    args = ap.parse_args(); TMP.mkdir(parents=True, exist_ok=True); saved = json.loads(OUT.read_text()) if OUT.exists() else {}; photo = photos(); w = Worker()
    old = TMP / 'before.png'
    if not old.exists(): old.write_bytes(subprocess.run(['git', 'show', f'{BEFORE}:app/assets/photo-face.png'], cwd=ROOT, capture_output=True, check=True).stdout)
    one = [1, 1, 1]; w('face', file=str(old)); w('tone', body=one, lid=one, falloff=[0, 0, 0])
    if 'cameras' in saved and not args.refit_camera: cams = saved['cameras']
    else: cams = {'front': 'front', 'three_quarter': fit_camera(w, photo['three_quarter'], -31), 'side': json.loads((HERE / 'tuned_profile.json').read_text())['camera'], 'check': fit_camera(w, photo['check'], -27)}
    mesh = w('mesh'); parts = [np.array(mesh[n]['rest'], np.float32).reshape(-1, 3) for n in ('h_skin', 'body')]; rest = np.concatenate(parts); head = np.arange(len(rest)) < len(parts[0]); areas = regions(rest, head)
    views = [View(w, n, photo[n], cams[n], rest) for n in VIEWS]
    def look(tag): return {v.name: v.look(w, TMP / f'{tag}-{v.name}.jpg') for v in views}
    before = look('before'); m0 = {v.name: measure(v, areas, rest) for v in views}; id0 = identity(TMP / 'before-front.jpg')

    base = pf.bake(ROOT / 'renders' / 'photo-face-baseline.jpg', ROOT / 'pipeline' / 't' / 'photo-face-projection.json', None); atlas = pf.rest_atlas(); centers = control_points(parts[0])
    gap = np.linalg.norm(centers[:, None] - centers[None], axis=2); links = np.array([(i, j) for i in range(len(centers)) for j in range(i) if gap[i, j] < SPACING * 1.8]); tone, body, falloff = np.zeros((len(centers), 3)), np.zeros(3), np.zeros(3)
    def tuned(): return {'width': WIDTH, 'centers': centers.tolist(), 'gain': np.round(tone, 4).tolist()}
    lids = lambda: np.exp(pf.spread(np.array([[.036, 1.674, .112]]), centers, WIDTH) @ tone)[0]
    def show(): pf.save(pf.balance(base, atlas, tuned()), TMP / 'try.png'); w('face', file=str(TMP / 'try.png')); w('tone', body=np.exp(body).tolist(), lid=lids().tolist(), falloff=falloff.tolist())
    best = None
    for r in range(args.rounds + 1):
        show(); after = look('after'); m1 = {v.name: measure(v, areas, rest) for v in views}; cost = float(np.mean([m1[n]['face']['delta_e'] + .3 * m1[n]['neck']['delta_e'] for n, k in VIEWS.items() if k])); who = identity(TMP / 'after-front.jpg'); cost += LIKENESS_COST * max(0, LIKENESS - who['sface'])
        print(f'round {r}: cost {cost:.2f}', {n: (m1[n]['face']['delta_e'], m1[n]['cheek and jaw']['dL']) for n in m1}, who, flush=True)
        if best is None or cost < best[0]: best = (cost, tone.copy(), body.copy(), falloff.copy())
        if r < args.rounds: tone, body, falloff = solve(views, tone, body, falloff, rest, head, centers, links)
    _, tone, body, falloff = best; show(); after = look('after'); m1 = {v.name: measure(v, areas, rest) for v in views}; id1 = identity(TMP / 'after-front.jpg'); status = w.close()
    result = {'cameras': cams, 'material': {'body': np.round(np.exp(body), 4).tolist(), 'lid': np.round(lids(), 4).tolist(), 'falloff': np.round(falloff, 4).tolist()}, 'front_likeness': {'before': rounded(id0), 'after': rounded(id1)}, 'views': {n: {'fitted': bool(k), 'before': m0[n], 'after': m1[n]} for n, k in VIEWS.items()}, **tuned()}
    text = json.dumps(result, indent=1); OUT.write_text(re.sub(r'\[\s+([-\d.e,\s]+?)\s+\]', lambda m: '[' + re.sub(r'\s+', ' ', m[1]) + ']', text) + '\n'); picture(photo, before, after, ROOT / 'renders' / 'skin-side-by-side.png')
    for n in VIEWS:
        print(n)
        for a in m1[n]: print(f'  {a}: {m0[n].get(a)}\n      -> {m1[n][a]}')
    print('likeness', id0, id1, 'body', np.exp(body), 'lids', lids())
    if args.apply:
        pf.save(pf.balance(base, atlas, tuned()), pf.ASSETS / 'photo-face.png'); row = lambda v: '[' + ', '.join(f'{x:g}' for x in v) + ']'
        src, n = re.subn(r'export const PHOTO_SKIN_DEFAULTS = \{.*?\n\};', lambda _: 'export const PHOTO_SKIN_DEFAULTS = {\n' + ''.join(f'  {k}: {row(v)},\n' for k, v in result['material'].items()) + '};', JS.read_text(), count=1, flags=re.S)
        if n != 1: raise RuntimeError('PHOTO_SKIN_DEFAULTS not found in app/claudia.js')
        JS.write_text(src); print('applied')
    return status


if __name__ == '__main__':
    sys.exit(main())
