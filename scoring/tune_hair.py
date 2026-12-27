"""Fit Claudia's hair in photoFace mode to three portraits on her sheet: front, three-quarter and profile.

Usage: .venv/bin/python scoring/tune_hair.py [--shape] [--look] [--apply] [--refit-camera]

Draws the live model from each portrait's own camera (scoring/hair_render_worker.mjs), cuts the hair out of
photo and render, and lays them over each other by the eyes and compares the outlines in millimetres: crown, outer edge,
hem, fringe, face edge, streak and clip. The talking clip's first frame is a fourth, front-on check.
  --shape  refit the geometry weights (bob, crown, lock, hem, fringe, clip) from the saved ones
  --look   refit the shading weights to the brightness, contrast and strand texture of the photographed hair
  --apply  write the weights into PHOTO_HAIR_DEFAULTS in app/claudia.js
With neither --shape nor --look it only measures. What an outline can't show (tufts, streak, clip,
gloss) is set by eye in STYLE, and the fringe there was picked for front likeness (scoring/score.py); --look prints and uses a numerical fit instead, which matches the photos'
tones but looks flatter. Results go to scoring/tuned_hair.json, pictures to renders/hair-*."""
import argparse, json, pathlib, re, subprocess, sys, tempfile
import cv2, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = HERE / 'tuned_hair.json'; JS = ROOT / 'app' / 'claudia.js'
TMP = pathlib.Path(tempfile.mkdtemp(prefix='claudia-hair-'))
SHEET = cv2.imread(str(ROOT / 'reference' / 'claudia-reference-sheet.png'))
PHOTO = {'front': cv2.imread(str(ROOT / 'pipeline' / 'crop_front.png')), 'three-quarter': SHEET[39:558, 1232:1492], 'side': SHEET[36:560, 2040:2304]}
_, PHOTO['video'] = cv2.VideoCapture(str(ROOT / 'space-are-all-the-stars-in-our-galaxy.mp4')).read()   # the talking clip's first frame
MM = {'video': .96, 'front': .40, 'three-quarter': .85, 'side': 1.0}      # millimetres per photo pixel at her hair
WEIGHT = {'video': .5, 'front': 1., 'three-quarter': .45, 'side': 1.}    # the three-quarter portrait has a smaller head of hair than the other two
ZOOM = {'video': 1, 'front': 1, 'three-quarter': 2, 'side': 2}
PARTS = {}    # the outlines in the photos, filled in by main
ALIGN = {}    # moves each render so her eyes land on the photo's, filled in by align
SHAPES = {}   # photo masks: hair, streak, clip
CLIP = {}     # the star in each photo, filled in by photo_hair

# set by eye against the photos, because an outline can't show them
STYLE = {'hemSoft': 6, 'hemClump': .35, 'bangLeft': -1, 'bangRight': -4, 'bangOut': -3.6, 'bangSoft': 5, 'bangClump': .4, 'bangPoint': 5, 'streakFrom': .3, 'streakTo': 6.6, 'streakLayer': .3, 'streakLong': 7, 'streakGather': .65, 'fill': .6, 'streakLift': 2.5, 'clipTurn': 12, 'clipSeat': 1,
         'glint': .05, 'glintPower': 110, 'sheen': .27, 'sheenPower': 12, 'sparkle': .6, 'streaky': .55, 'soft': .22, 'warm': .4, 'body': .36, 'shade': .6, 'width': .145, 'streakTone': .4, 'streakRed': .55}
PLAIN = {'bob': [[0] * 7] * 4, 'crown': [0] * 3, 'crownSide': 0, 'lock': [0] * 3, 'hem': [0] * 4, 'bangLeft': 0, 'bangRight': 0, 'bangOut': 0, 'hemSoft': 0, 'hemClump': 0, 'bangSoft': 0, 'bangClump': 0, 'bangPoint': 0,
         'streakLong': 0, 'streakGather': 0, 'streakLift': 0, 'streakTurn': [0] * 3, 'fill': 0, 'clip': [0] * 3, 'clipTurn': 0, 'clipSeat': 0, 'streakFrom': 0, 'streakTo': 4.6, 'streakLayer': .46}   # the hair as pipeline/hair.py grew it
ROWS, COLS = 4, 7                                            # the bob grid
SHAPE = [('bob', ROWS * COLS, 10, (-34, 34)), ('crown', 3, 8, (-26, 12)), ('crownSide', 1, 8, (-16, 3)), ('lock', 3, 8, (-20, 24)), ('hem', 4, 8, (-14, 26)), ('streakTurn', 3, 8, (-22, 14)), ('clip', 3, 8, (-24, 20))]
LOOK = {'glint': (.02, 0, .09), 'sheen': (.08, .02, .6), 'glintPower': (30, 30, 240), 'sheenPower': (8, 8, 60), 'sparkle': (.25, .15, 1), 'streaky': (.25, .2, 1), 'body': (.1, .1, .6), 'shade': (.12, .25, 1)}


class Worker:
    def __init__(self):
        self.p = subprocess.Popen(['node', str(HERE / 'hair_render_worker.mjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
        self.hello = json.loads(self.p.stdout.readline())
    def __call__(self, cmd, **k):
        self.p.stdin.write(json.dumps({'cmd': cmd, **k}) + '\n'); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        if not r['ok']: raise RuntimeError(r['error'])
        return r.get('value')
    def close(self):
        self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); self.end = json.loads(self.p.stdout.readline()); return self.p.wait()
    def shot(self, name, view, zoom=None, mask=False, out=None):
        out = str(out or TMP / f'{name}{int(mask)}.jpg'); self('shot', view=view, zoom=zoom or ZOOM[name], mask=mask, out=out); return cv2.imread(out)


# ---- hair in the photos
def orange(im):
    b = cv2.GaussianBlur(im, (0, 0), .8).astype(float); return (b[..., 2] - b[..., 0] > 70) & (b[..., 2] > 110) & (b[..., 1] < b[..., 2] * .68)

def photo_hair(name):
    """Dark pixels joined to the bob, less the shadow it throws on the wall, plus the streak and the clip."""
    if name == 'video': return video_hair()
    im = PHOTO[name]; h, w = im.shape[:2]; L = cv2.GaussianBlur(im, (0, 0), .8).astype(float) @ [.114, .587, .299]; b = im.astype(float); y, x = np.mgrid[:h, :w]
    limit = {'front': np.where(y > 640, 56, 72), 'three-quarter': np.full((h, w), 62), 'side': np.where((x > 185) & (y > 285), 42, 58)}[name]
    dark = (L < limit) & (b[..., 2] - b[..., 0] < 45); _, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8)); hair = lab == 1 + np.argmax(st[1:, 4])
    box = {'front': (y < 470) & (x > 400), 'three-quarter': y < 190, 'side': y < 178}[name]; warm = orange(im) & box
    _, lab, st, mid = cv2.connectedComponentsWithStats(warm.astype(np.uint8)); clip = max((k for k in range(1, len(st)) if st[k, 4] > 40), key=lambda k: mid[k][0]); CLIP[name] = mid[clip].tolist()
    streak = close(warm & (lab != clip), 9 if name == 'front' else 5); hair = close(hair | warm, 5)
    if name == 'side': streak &= x < 80
    gaps, lab2, st2, _ = cv2.connectedComponentsWithStats((~hair).astype(np.uint8), connectivity=4); hair |= np.isin(lab2, [k for k in range(1, gaps) if st2[k, 4] < h * w * .004])   # highlights inside the hair
    SHAPES[name] = (hair, streak, lab == clip); return hair, streak

def close(m, n): return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((n, n), np.uint8)) > 0

def video_hair():
    """Black hair against a dark cabin: start from the front portrait's outline laid over it by the eyes, and let grabCut move the edge."""
    im = PHOTO['video']; h, w = im.shape[:2]; hair, streak = photo_hair('front'); a = similarity(iris(PHOTO['front']), iris(im)); disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    start = (cv2.warpAffine(hair.astype(np.uint8) * 255, a, (w, h)) > 127).astype(np.uint8); L = im.astype(float) @ [.114, .587, .299]; light = np.clip((im / 255.) ** .45 * 255, 0, 255).astype(np.uint8)
    g = np.where(start > 0, 3, 2).astype(np.uint8); g[cv2.erode(start, disc(15)) > 0] = 1; g[(cv2.dilate(start, disc(15)) == 0) | (L > 75)] = 0
    cv2.grabCut(light, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK); y, x = np.mgrid[:h, :w]
    b = im.astype(float); warm = (b[..., 2] - b[..., 0] > 45) & (b[..., 1] < b[..., 2] * .68) & (y < 185) & (x > 230); _, lab, st, mid = cv2.connectedComponentsWithStats(warm.astype(np.uint8))
    clip = max((k for k in range(1, len(st)) if st[k, 4] > 40), key=lambda k: mid[k][0]); CLIP['video'] = mid[clip].tolist(); near = cv2.dilate(cv2.warpAffine(streak.astype(np.uint8) * 255, a, (w, h)), disc(13)) > 127
    streak = close(warm & (lab != clip) & near, 5); hair = close((g == 1) | (g == 3) | (lab == clip) | streak, 3); SHAPES['video'] = (hair, streak, lab == clip); return hair, streak

# ---- eye alignment
def iris(im):
    """Centres of her two irises, in pixels."""
    sys.path.insert(0, str(HERE)); import score; k = 3 if im.shape[1] < 400 else 2 if im.shape[1] < 800 else 1
    return (score.landmarks(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))[[468, 473]] + .5) / k - .5

def base(n): return 900 if n in ('front', 'video') else PHOTO[n].shape[1]     # width the render cameras count in

def similarity(a, b):
    """Shift, turn and scale that carry one pair of eyes onto the other."""
    z = complex(*(b[1] - b[0])) / complex(*(a[1] - a[0])); m = np.array([[z.real, -z.imag, 0], [z.imag, z.real, 0]]); m[:, 2] = b[0] - m[:, :2] @ a[0]; return m

def align(w, views):
    """Two eyes fix position, turn and scale. The profile shows one, so there the fitted camera gives the scale."""
    for n, v in views.items():
        if n == 'side': ALIGN[n] = np.array([[1, 0, 0], [0, 1, 0]], float); ALIGN[n][:, 2] = np.array(IRIS) - w('eyes', view=v)[0]
        else: ALIGN[n] = similarity((lambda m: (iris(m) + .5) * base(n) / m.shape[1] - .5)(w.shot(n, v)), iris(PHOTO[n]))   # the frame shares the portrait's pose, so also its camera
IRIS = [57.5, 196.4]    # read off the profile, as in tune_profile.py

def onto(m, name, zoom=1):
    """A render moved onto its photo by the eyes, zoom times the photo's size."""
    h, w = PHOTO[name].shape[:2]; k = m.shape[1] / base(name); a = ALIGN[name].copy(); a[:, 2] += a[:, :2].sum(1) * (.5 / k - .5); a[:, :2] *= zoom / k; a[:, 2] = (a[:, 2] + .5) * zoom - .5
    s = np.hypot(*a[:, 0])
    if s < .8: m = cv2.GaussianBlur(m, (0, 0), .35 / s)
    return cv2.warpAffine(m, a, (round(w * zoom), round(h * zoom)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=[float(c) for c in np.median(m[:12, :40].reshape(-1, 3), 0)])

def model_hair(m, name, zoom=1):
    m = onto(m, name, zoom).astype(float)
    any_ = np.clip(m.max(-1) / 180, 0, 1); streak = (m[..., 0] > 60) & (m[..., 0] > m[..., 1] * .8) & (m[..., 2] < m[..., 0]); return any_, streak

# ---- outlines
def crossings(soft, lines, axis, lo, hi, last=False, falling=False):
    """Where each scan line enters (or leaves) the hair, to a fraction of a pixel; nan if it doesn't."""
    out = np.full(len(lines), np.nan)
    for k, at in enumerate(lines):
        v = soft[lo:hi, at] if axis == 'col' else soft[at, lo:hi]
        if last: v = v[::-1]
        a, b = v[:-1], v[1:]; hit = np.flatnonzero((a >= .5) & (b < .5) if falling else (a < .5) & (b >= .5))
        if len(hit) and not (v[0] >= .5 and not falling): i = hit[0]; p = i + (a[i] - .5) / (a[i] - b[i]); out[k] = hi - 1 - p if last else lo + p
    return out

def outline(mask, name):
    s = {'video': 1.4, 'front': 3.2, 'three-quarter': 1.5, 'side': 1.3}[name]; m = cv2.GaussianBlur(np.asarray(mask, np.float32), (0, 0), s); h, w = m.shape; r = np.arange
    if name == 'front':
        return {'crown': crossings(m, r(260, 660, 16), 'col', 0, 500), 'outer edge': np.r_[crossings(m, r(110, 700, 16), 'row', 0, 440), crossings(m, r(110, 700, 16), 'row', 460, w, last=True)],
                'hem': np.r_[crossings(m, r(165, 330, 12), 'col', 420, 1000, last=True), crossings(m, r(605, 775, 12), 'col', 420, 1000, last=True)],
                'fringe': np.r_[crossings(m, r(310, 408, 8), 'col', 260, 470, falling=True), crossings(m, r(560, 672, 8), 'col', 260, 480, last=True)],
                'face edge': np.r_[crossings(m, r(480, 690, 14), 'row', 180, 450, last=True), crossings(m, r(480, 690, 14), 'row', 460, 740)]}
    if name == 'video':    # the crown is black on black there, so it isn't measured
        return {'outer edge': np.r_[crossings(m, r(60, 298, 7), 'row', 20, 245), crossings(m, r(60, 298, 7), 'row', 262, 420, last=True)], 'hem': np.r_[crossings(m, r(137, 200, 5), 'col', 190, 330, last=True), crossings(m, r(322, 388, 5), 'col', 190, 330, last=True)],
                'fringe': np.r_[crossings(m, r(198, 236, 4), 'col', 118, 205, falling=True)], 'face edge': np.r_[crossings(m, r(212, 292, 6), 'row', 145, 250, last=True), crossings(m, r(212, 292, 6), 'row', 262, 372)]}
    if name == 'side':
        return {'crown': crossings(m, r(36, 258, 9), 'col', 0, 160), 'outer edge': crossings(m, r(90, 162, 7), 'row', 0, 200), 'hem': crossings(m, r(108, 256, 8), 'col', 200, 380, last=True),
                'fringe': crossings(m, r(38, 100, 5), 'col', 100, 215, falling=True), 'face edge': crossings(m, r(178, 306, 7), 'row', 70, 200)}
    return {'crown': crossings(m, r(60, 250, 9), 'col', 0, 160), 'outer edge': crossings(m, r(60, 318, 9), 'row', 0, 120), 'hem': np.r_[crossings(m, r(24, 62, 7), 'col', 220, 420, last=True), crossings(m, r(190, 256, 8), 'col', 220, 420, last=True)],
            'fringe': crossings(m, r(112, 180, 6), 'col', 95, 235, last=True), 'face edge': crossings(m, r(235, 315, 8), 'row', 120, 258)}

STREAK = {'front': range(235, 440, 14), 'video': range(108, 192, 6), 'three-quarter': range(80, 178, 7), 'side': range(108, 160, 5)}
def ribbon(streak, name):
    """The streak row by row: where its middle is and how wide it is."""
    mid, wide = [], []
    for y in STREAK[name]:
        x = np.flatnonzero(streak[y]); ok = len(x) > 2; a, b = np.percentile(x, [6, 94]) if ok else (np.nan, np.nan); mid.append((a + b) / 2); wide.append(b - a)
    return {'streak place': np.array(mid), 'streak width': np.array(wide)}

def trace(masks, name): return {**outline(masks[0], name), **ribbon(masks[1], name), 'clip': np.array(CLIP[name])}

def errors(name, found):
    """Model minus photo along each part, in millimetres. A line only one of them crosses counts 12 mm."""
    e = {}
    for part, want in PARTS[name].items():
        d = (found[part] - want) * MM[name]; d[np.isnan(found[part]) & ~np.isnan(want)] = 12; d[np.isnan(want)] = 0; e[part] = np.clip(d, -40, 40)
    return e


def fit_camera(w, name, dist=.86):
    """The camera of a portrait or video frame: landmarks seen from five known cameras give their depth, and the portrait's own fix the pose. The distance
    is the front portrait's: from further away the hair behind her face would look too big."""
    sys.path.insert(0, str(HERE)); import score
    target = np.array([0, 1.6, .03]); names = ['yaw', 'pitch', 'roll', 'scale', 'x', 'y']
    def project(p, c):
        q = Rotation.from_euler('ZXY', [c['roll'], c['pitch'], c['yaw']], degrees=True).apply(p - target); k = c['scale'] * c['dist'] / (c['dist'] - q[:, 2]); return np.stack([c['x'] + q[:, 0] * k, c['y'] - q[:, 1] * k], 1)
    marks = lambda m: (score.landmarks(m) + .5) / 3 - .5
    cams = [dict(yaw=a, pitch=b, roll=0, scale=950, x=130, y=240, dist=2) for a, b in ((-22, 4), (-30, 8), (-36, 4), (-30, 0), (-12, 4))]
    seen = [marks(w.shot('camera', {'w': 300, 'h': 524, 'cam': c}, 3)) for c in cams]
    steady = [33, 133, 362, 263, 168, 1, 2, 61, 291, 152, 10, 70, 300, 105, 334, 159, 145, 386, 374, 6, 197, 195, 4, 98, 327, 199]
    solid = np.array([least_squares(lambda p: np.concatenate([project(p[None], c)[0] - l[j] for c, l in zip(cams, seen)]), [0, 1.62, .1]).x for j in steady])
    want = marks(cv2.resize(PHOTO[name], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))[steady]
    r = least_squares(lambda v: (project(solid, {**dict(zip(names, v)), 'dist': dist}) - want).ravel(), [-30, 5, 0, 950, 130, 240], x_scale=[5, 5, 5, 50, 10, 10], loss='soft_l1')
    print(name, 'camera, mean landmark error', round(float(np.linalg.norm(r.fun.reshape(-1, 2), axis=1).mean()), 2), 'px'); return {**{k: round(float(v), 3) for k, v in zip(names, r.x)}, 'dist': dist}


# ---- weights
def pack(v):
    p, i = {}, 0
    for name, n, unit, (lo, hi) in SHAPE:
        x = np.round(np.clip(v[i:i + n] * unit, lo, hi), 1); i += n; p[name] = x.reshape(ROWS, COLS).tolist() if name == 'bob' else x.tolist() if n > 1 else float(x[0])
    return p

def unpack(p): return np.concatenate([np.ravel(p[name]).astype(float) / unit for name, n, unit, _ in SHAPE])

def restraint(v):
    """Keeps the bob smooth: neighbouring weights bend together and stay small where no portrait sees them."""
    g = v[:ROWS * COLS].reshape(ROWS, COLS); rest = v[ROWS * COLS:]
    return np.r_[np.diff(g, 2, axis=1).ravel() * 6, np.diff(g, axis=0).ravel() * 1.0, np.diff(g, axis=1).ravel() * .4, g.ravel() * .35, np.diff(rest[:3]) * .7, np.diff(rest[4:7]) * 1.5, np.diff(rest[7:11]) * .9, np.diff(rest[11:14]) * .4, rest[:14] * .35, rest[14:17] @ OUTWARD]
OUTWARD = np.array([.70, .18, .69])    # app/claudia.js seats the clip on the hair, so moving it this way does nothing

# the portraits disagree here: the profile's fringe is 30 mm shorter than the front's, and the three-quarter
# portrait's crown is lower than both of the others allow. The front decides.
TRUST = {('side', 'streak place'): .2, ('side', 'streak width'): .3, ('three-quarter', 'streak place'): .5, ('side', 'fringe'): .12, ('side', 'face edge'): .75, ('three-quarter', 'face edge'): 1.6, ('three-quarter', 'crown'): .6}

def draw(w, params, views):
    w('set', params=params); w('settle', seconds=.5); return {n: {**trace(model_hair(m := w.shot(n, v, mask=True), n), n), 'clip': (ALIGN[n] @ [*at, 1])} for (n, v), at in zip(views.items(), w('clip', views=list(views.values())))}

def fit_shape(w, start, views):
    lo, hi = (np.concatenate([np.full(n, b[k] / unit) for _, n, unit, b in SHAPE]) for k in (0, 1)); v = np.clip(unpack(start), lo + 1e-3, hi - 1e-3)
    def cost(x):
        found = draw(w, pack_exact(x), views); return np.r_[np.concatenate([np.concatenate([d * WEIGHT[n] / np.sqrt(len(d)) * 2.2 for d in [e * TRUST.get((n, part), 1) for part, e in errors(n, found[n]).items()]]) for n in views]), restraint(x)]
    def pack_exact(x):
        p, i = {}, 0
        for name, n, unit, _ in SHAPE: y = x[i:i + n] * unit; i += n; p[name] = y.reshape(ROWS, COLS).tolist() if name == 'bob' else y.tolist() if n > 1 else float(y[0])
        return p
    def jac(x):
        base = cost(x); return np.stack([(cost(x + d) - base) / d.sum() for d in np.eye(len(x)) * np.where(x + .3 > hi, -.3, .3)[:, None]], 1)
    r = least_squares(cost, v, jac=jac, bounds=(lo, hi), loss='soft_l1', f_scale=2., max_nfev=7, x_scale=1., verbose=2); return pack(r.x)

# ---- shading
PATCH = {'front': [(150, 250, 300, 560), (560, 90, 760, 330), (650, 420, 770, 640)], 'three-quarter': [(60, 40, 130, 100), (150, 60, 190, 110), (205, 170, 255, 290)], 'side': [(90, 60, 250, 130), (130, 160, 255, 290)]}

def fit_look(w, start, views):
    want = {n: tones(PHOTO[n], n) for n in views}; names = list(LOOK); unit, lo, hi = (np.array([LOOK[k][i] for k in names], float) for i in range(3))
    def cost(x):
        w('set', params=dict(zip(names, (x * unit).tolist()))); return np.r_[np.concatenate([(tones(onto(w.shot(n, v), n), n) - want[n]) * np.tile([.5, 1, 1, .5, 1.6, .5], len(PATCH[n])) / 10 for n, v in views.items()]), (x - x0) * .08]
    x0 = np.clip(np.array([start[k] for k in names]) / unit, lo / unit + 1e-3, hi / unit - 1e-3)
    r = least_squares(cost, x0, bounds=(lo / unit, hi / unit), diff_step=.08, loss='soft_l1', max_nfev=9, verbose=2); return dict(zip(names, np.round(r.x * unit, 3).tolist()))

def tones(im, name):
    """Brightness spread, strand-to-strand texture and colour cast in patches well inside the hair."""
    if im.shape[:2] != PHOTO[name].shape[:2]: im = cv2.resize(im, PHOTO[name].shape[1::-1], interpolation=cv2.INTER_AREA)
    out = []
    for x0, y0, x1, y1 in PATCH[name]:
        p = im[y0:y1, x0:x1].astype(np.float32); keep = ~orange(im)[y0:y1, x0:x1]; L = p @ np.float32([.114, .587, .299]); fine = np.abs(L - cv2.GaussianBlur(L, (0, 0), 3))
        out += [*np.percentile(L[keep], [10, 50, 90, 98]), fine[keep].mean() * 2.5, (p[..., 2] - p[..., 0])[keep].mean()]
    return np.array(out)

def measure(w, params, views):
    found = draw(w, params, views)
    out = {n: {k: round(float(np.hypot(*e) if k == 'clip' else np.abs(e).mean()), 1) for k, e in errors(n, found[n]).items()} for n in views}
    return out

def overlay(before, after, path):
    """Photo, renders and outlines with the eyes laid on each other, on a 1 cm grid. Green is the photo, red the model."""
    H, font = 1000, cv2.FONT_HERSHEY_DUPLEX; rows = []
    for n, title in (('front', 'Front'), ('video', 'Video frame 0'), ('three-quarter', '3/4 view'), ('side', 'Side (profile)')):
        z = H / PHOTO[n].shape[0]; ph = cv2.resize(PHOTO[n], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); h, w = ph.shape[:2]; cells = []
        if n == 'video': ph = np.clip((ph / 255.) ** .6 * 255, 0, 255).astype(np.uint8)
        def lines(im, masks, c, wide=2):
            for m in masks:
                m = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 1.6 * z / (H / 500)) > .5; found, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, [q for q in found if cv2.contourArea(q) > 260], -1, c, wide, cv2.LINE_AA)
        def grid(im):
            e = np.array(IRIS if n == 'side' else iris(PHOTO[n]).mean(0)) * z; s = 10 / MM[n] * z; o = im.copy()
            for x in np.arange(e[0] % s, w, s): cv2.line(o, (round(x), 0), (round(x), h), (170, 170, 170), 1)
            for y in np.arange(e[1] % s, h, s): cv2.line(o, (0, round(y)), (w, round(y)), (170, 170, 170), 1)
            return cv2.addWeighted(o, .45, im, .55, 0)
        photo = SHAPES[n]; g, r = (60, 230, 60), (40, 40, 255)
        a = grid(ph); lines(a, photo, g); cells.append((a, f'{title}: photo'))
        for (im, masks), s in ((before, 'before'), (after, 'after')):
            m = grid(onto(im[n], n, z)); lines(m, masks[n], r); cells.append((m, f'3D {s}')) if s == 'after' else None
            m = grid(cv2.addWeighted(ph, .6, onto(im[n], n, z), .4, 0)); lines(m, photo, g); lines(m, masks[n], r); cells.append((m, f'Overlay {s}'))
        row = []
        for im, s in [cells[0], cells[2], cells[1], cells[3]]:
            c = np.full((H + 60, 1000 if w < 900 else w, 3), (242, 245, 246), np.uint8)[:, :max(w, 620)]; x = (c.shape[1] - w) // 2; c[50:50 + H, x:x + w] = im; cv2.putText(c, s, (x + 4, 36), font, 1, (30, 28, 28), 2, cv2.LINE_AA); row += [c, np.full((H + 60, 16, 3), (242, 245, 246), np.uint8)]
        rows.append(np.hstack(row[:-1]))
    full = max(r.shape[1] for r in rows); pad = lambda r: np.hstack([np.full((r.shape[0], (full - r.shape[1]) // 2, 3), (242, 245, 246), np.uint8), r, np.full((r.shape[0], full - r.shape[1] - (full - r.shape[1]) // 2, 3), (242, 245, 246), np.uint8)])
    cv2.imwrite(str(path), np.vstack([pad(r) for r in rows]))

def comparison(before, after, path):
    """Photo, before and after, one row per view."""
    H, font, ink = 1100, cv2.FONT_HERSHEY_DUPLEX, (30, 28, 28); rows = []
    fit = lambda m: cv2.resize(m, (round(m.shape[1] * H / m.shape[0]), H), interpolation=cv2.INTER_AREA if m.shape[0] > H else cv2.INTER_CUBIC)
    wide = max(fit(m).shape[1] for m in PHOTO.values()) + 40
    for n, title in (('front', 'Front'), ('three-quarter', '3/4 view'), ('side', 'Side (profile)')):
        cells = []
        for m, s in ((PHOTO[n], 'Photo reference'), (before[n], '3D before'), (after[n], '3D after')):
            m = fit(m); c = np.full((H + 90, wide, 3), (242, 245, 246), np.uint8); x = (wide - m.shape[1]) // 2; c[70:70 + H, x:x + m.shape[1]] = m
            cv2.putText(c, f'{title}: {s}' if s.startswith('Photo') else s, (x, 48), font, 1.1, ink, 2, cv2.LINE_AA); cells.append(c)
        rows.append(np.hstack(cells))
    cv2.imwrite(str(path), np.vstack(rows))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ('--shape', '--look', '--apply', '--refit-camera'): ap.add_argument(a, action='store_true')
    args = ap.parse_args(); saved = json.loads(OUT.read_text()) if OUT.exists() else {}; w = Worker()
    fresh = args.refit_camera or 'cameras' not in saved; cams = {'three-quarter': fit_camera(w, 'three-quarter')} if fresh else saved['cameras']; side = json.loads((HERE / 'tuned_profile.json').read_text())['camera']
    views = {'front': 'front', 'three-quarter': {'w': 260, 'h': 519, 'cam': cams['three-quarter']}, 'video': 'front', 'side': {'w': 264, 'h': 524, 'cam': side}}
    for n in views: PARTS[n] = trace(photo_hair(n), n)
    align(w, views)
    params = {**PLAIN, **saved.get('params', {}), **STYLE}
    if args.shape: w('set', params=params); params.update(fit_shape(w, params, views))
    if args.look: w('set', params=params); params.update(fit_look(w, params, views))
    e0 = measure(w, {**params, **PLAIN}, views); e1 = measure(w, params, views); after = {}
    for n, v in views.items(): after[n] = w.shot(n, v, 1 if v == 'front' else 4, out=ROOT / 'renders' / f'hair-after-{n}.jpg')
    masks = lambda: {n: (lambda m, k: [*(q > .5 for q in model_hair(m, n, k)), onto(m, n, k)[..., 2] > 150])(w.shot(n, v, 1 if v == 'front' else 4, True), 1 if n == 'front' else 3) for n, v in views.items()}
    new = masks(); w('set', params={**params, **PLAIN}); w('settle', seconds=.5); old_masks = masks()
    status = w.close(); OUT.write_text(json.dumps({'cameras': cams, 'eye_align': {n: np.round(a, 4).tolist() for n, a in ALIGN.items()}, 'params': params, 'outline_mm': {'before': e0, 'after': e1}}, indent=1)); print(json.dumps({'before': e0, 'after': e1, 'page': w.end}, indent=1))
    old = {n: cv2.imread(str(ROOT / 'renders' / f'hair-before-{n}.jpg')) for n in views}
    if all(m is not None for m in old.values()): overlay((old, old_masks), (after, new), ROOT / 'renders' / 'hair-outline-overlay.png'); comparison(old, after, ROOT / 'renders' / 'hair-after-3view.png')
    if args.apply:
        text = lambda v: '[' + ', '.join(map(text, v)) + ']' if isinstance(v, list) else f'{v:g}'
        groups = [['bob'], ['crown', 'crownSide', 'lock', 'hem', 'hemSoft', 'hemClump', 'fill'], ['bangLeft', 'bangRight', 'bangOut', 'bangSoft', 'bangClump', 'bangPoint'], ['streakFrom', 'streakTo', 'streakLayer', 'streakLong', 'streakGather', 'streakLift', 'streakTurn', 'clip', 'clipTurn', 'clipSeat'],
                  ['glint', 'glintPower', 'sheen', 'sheenPower', 'sparkle', 'streaky', 'soft', 'warm', 'body', 'shade', 'width', 'streakTone', 'streakRed']]
        block = 'export const PHOTO_HAIR_DEFAULTS = {\n' + ''.join('  ' + ', '.join(f'{k}: {text(params[k])}' for k in g) + ',\n' for g in groups) + '};'
        src, n = re.subn(r'export const PHOTO_HAIR_DEFAULTS = \{.*?\n\};', lambda _: block, JS.read_text(), count=1, flags=re.S)
        if n != 1: raise RuntimeError('PHOTO_HAIR_DEFAULTS not found in app/claudia.js')
        JS.write_text(src); print('applied to', JS.relative_to(ROOT))
    return status


if __name__ == '__main__':
    sys.exit(main())
