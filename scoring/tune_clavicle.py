"""Trace Claudia's clavicle outline on the reference photos and on the 3D model, on an eye-aligned pixel grid.

Usage: .venv/bin/python scoring/tune_clavicle.py [--no-render]

Renders the live model from the front portrait camera and the three-quarter portrait camera (scoring/tuned_skin.json),
in photoFace and standard shading, through scoring/clavicle_worker_*.mjs (the skin render worker). Each render is laid
onto its photo by the eyes. Green is the photo trace, red the model trace.
Front: the collarbone highlight ridge on each side (a smooth path through the local lightness ridge above the tank),
the suprasternal notch (darkest point on the midline above the ridge) and the ridge contrast.
Three-quarter: the crease under the near collarbone, traced over skin only. Also where the sculpted groove projects (yellow).
Before is the same page with CLAVICLE off.
Pictures: renders/clavicle-after-comparison.png and renders/clavicle-outline-overlay.png. Numbers: scoring/tuned_clavicle_metrics.json.
The clavicle itself is shaped in app/claudia.js (CLAVICLE), after fitNeck, because the collar fit flattens
anything the pipeline puts on the clavicle band. scoring/tuned_clavicle.json keeps the pipeline pass off.
"""
import argparse, json, os, pathlib, re, subprocess, sys
import cv2, numpy as np
from scipy.ndimage import gaussian_filter, median_filter

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
CACHE = pathlib.Path(os.environ.get('CLAVICLE_CACHE', pathlib.Path.home() / '.cache/claudia-clavicle'))
sys.path.insert(0, str(HERE)); import score
PHOTO = {'front': cv2.imread(str(ROOT / 'pipeline/crop_front.png')), 'three_quarter': cv2.imread(str(ROOT / 'pipeline/crop_q1.png'))}
MM = {'front': .40, 'three_quarter': .85}   # millimetres per photo pixel, as in tune_hair.py
QX = (86, 105)   # photo columns of the near collarbone in crop_q1: right of the strap, left of the neck muscle
CAMS = json.load(open(HERE / 'tuned_skin.json'))['cameras']
GREEN, RED, INK, PAPER = (60, 200, 60), (40, 40, 235), (30, 28, 28), (242, 245, 246)

class Worker:
    def __init__(self, mode, values=None):
        src = (HERE / 'skin_render_worker.mjs').read_text()
        # values override CLAVICLE in the served app/claudia.js, without editing the file
        src = src.replace("await page.goto(", """if (process.env.CLAVICLE_SET) await page.route('**/claudia.js', async r => {
  const js = await (await r.fetch()).text(), set = 'Object.assign(CLAVICLE, ' + process.env.CLAVICLE_SET + ');\\nfunction shapeClavicle(';
  if (!js.includes('function shapeClavicle(')) throw new Error('shapeClavicle not found');
  await r.fulfill({ contentType: 'text/javascript', body: js.replace('function shapeClavicle(', set) });
});
await page.goto(""", 1)
        if mode == 'normal': src = src.replace('index.html?test=1&photoFace', 'index.html?test=1&photoFace=0')   # photoFace is on unless it is 0
        self.path = HERE / f'clavicle_worker_{mode}.mjs'; self.path.write_text(src)
        self.p = subprocess.Popen(['node', str(self.path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT,
                                  env={**os.environ, **({'CLAVICLE_SET': json.dumps(values)} if values else {})})
        self.ready = json.loads(self.p.stdout.readline())
    def __call__(self, cmd, **k):
        self.p.stdin.write(json.dumps({'cmd': cmd, **k}) + '\n'); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        if not r['ok']: raise RuntimeError(r['error'])
        return r.get('value')
    def close(self):
        self.p.stdin.write('{"cmd":"quit"}\n'); self.p.stdin.flush(); self.p.wait()

def render(mode, out, values=None):
    out.mkdir(parents=True, exist_ok=True); w = Worker(mode, values)
    for n in ('front', 'three_quarter', 'side'):
        w('render', cam=CAMS[n], zoom=1, out=str(out / f'{n}.jpg'))
        json.dump(w('view', cam=CAMS[n], zoom=1), open(out / f'{n}_view.json', 'w'))
    json.dump(w('mesh')['body']['rest'], open(out / 'rest.json', 'w'))
    ready = w.ready; w.close(); return ready

def iris(im):
    k = 3 if im.shape[1] < 400 else 2 if im.shape[1] < 800 else 1
    return (score.landmarks(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))[[468, 473]] + .5) / k - .5

def similarity(a, b):
    z = complex(*(b[1] - b[0])) / complex(*(a[1] - a[0])); m = np.array([[z.real, -z.imag, 0], [z.imag, z.real, 0]]); m[:, 2] = b[0] - m[:, :2] @ a[0]; return m

def align(render_, photo):
    A = similarity(iris(render_), iris(photo))
    return cv2.warpAffine(render_, A, (photo.shape[1], photo.shape[0]), borderValue=(200, 200, 200)), A

def detail(im, sig, s):
    L = gaussian_filter(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float), sig)
    return L - gaussian_filter(L, s)

def dp(cost, maxstep=2, smooth=1.2):
    H, W = cost.shape; acc = cost[:, 0].copy(); back = np.zeros((H, W), int)
    for x in range(1, W):
        best = np.full(H, np.inf); arg = np.zeros(H, int)
        for s in range(-maxstep, maxstep + 1):
            src = np.arange(H) - s; ok = (src >= 0) & (src < H); prev = np.full(H, np.inf)
            prev[ok] = acc[src[ok]] + smooth * abs(s)
            upd = prev < best; best[upd] = prev[upd]; arg[upd] = src[upd]
        acc = best + cost[:, x]; back[:, x] = arg
    y = int(np.argmin(acc)); path = [y]
    for x in range(W - 1, 0, -1): y = back[y, x]; path.append(y)
    return np.array(path[::-1])

def front_trace(im):
    """Highlight ridge of each collarbone, and the notch on the midline."""
    D = detail(im, 3, 16); cx = im.shape[1] / 2; out = {}
    for side, (a, b) in (('L', (cx - 80, cx - 26)), ('R', (cx + 26, cx + 80))):
        xs = np.arange(int(a), int(b)); y0, y1 = 846, 922
        p = dp(np.stack([-D[y0:y1, x] for x in xs], 1), maxstep=2, smooth=1.2)
        ys = median_filter(y0 + p, size=9)
        out[side] = np.c_[xs, ys]
        out[side + '_contrast'] = float(np.mean([D[int(y), x] for x, y in zip(xs, ys)]))
    ry = np.mean([out['L'][:, 1].mean(), out['R'][:, 1].mean()])
    y0, y1 = int(ry - 50), int(ry - 8)
    win = D[y0:y1, int(cx - 16):int(cx + 16)]
    j = np.unravel_index(np.argmin(gaussian_filter(win, 2)), win.shape)
    out['notch'] = np.array([int(cx - 16) + j[1], y0 + j[0]], float); out['notch_depth'] = float(-win[j])
    return out

def skin_detail(im, sig, s):
    """detail() over skin only, NaN elsewhere. Without the mask the blur of the white tank darkens the skin beside it,
    and the darkest path follows the neckline instead of the collarbone."""
    m = cv2.erode((cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1] > 50).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(float)
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].astype(float)
    blur = lambda r: gaussian_filter(L * m, r) / np.maximum(gaussian_filter(m, r), 1e-6)
    return np.where(m > 0, blur(sig) - blur(s), np.nan)

def quarter_trace(im):
    """Crease under the near collarbone in the three-quarter portrait, between the tank strap and the neck muscle."""
    y0, y1 = 386, 420; xs = np.arange(*QX)
    D = skin_detail(im, 1.6, 8)[y0:y1, xs]
    p = dp(np.nan_to_num(D, nan=50.), maxstep=2, smooth=1.0)
    on = D[p, np.arange(len(xs))]   # NaN where the path had to cross the tank
    return {'line': np.c_[xs, median_filter(y0 + p, size=7)], 'contrast': float(-np.nanmean(on))}

def groove_line(out):
    """Where the groove under the sculpted near collarbone lands in the aligned three-quarter render. Geometry only, no shading."""
    K = dict(re.findall(r'(\w+): (-?[\d.]+)', re.search(r'const CLAVICLE = \{(.*?)\}', (ROOT / 'app/claudia.js').read_text()).group(1)))
    x, y, z = np.array(json.load(open(out / 'rest.json'))).reshape(-1, 3).T
    view = json.load(open(out / 'three_quarter_view.json'))['body']
    A = align(cv2.imread(str(out / 'three_quarter.jpg')), PHOTO['three_quarter'])[1]
    P = np.array(view['pts'])[:, :2] @ A[:, :2].T + A[:, 2]
    u = np.maximum(-x - .016, 0); yc = float(K['yc']) + float(K['slope']) * u + float(K['curve']) * u * u
    sel = (x < -.016) & (x > -.075) & (z > .01) & (np.abs(y - yc + .010) < .0025) & (np.array(view['facing']) > .1)
    xs = np.arange(*QX)
    return np.c_[xs, np.polyval(np.polyfit(*P[sel].T, 2), xs)]

def slope_deg(line):
    (x0, y0), (x1, y1) = line[0], line[-1]
    return float(np.degrees(np.arctan2(y1 - y0, abs(x1 - x0))))

def front_metrics(photo, model):
    err = np.concatenate([np.abs(model[s][:, 1] - photo[s][:, 1]) for s in 'LR'])
    sym = lambda t: float(np.mean(np.abs(t['L'][:, 1] - t['R'][::-1, 1])))
    return {'ridge_error_px': round(float(err.mean()), 2), 'ridge_error_mm': round(float(err.mean()) * MM['front'], 2),
            'ridge_angle_left_deg': round(slope_deg(model['L']), 1), 'ridge_angle_right_deg': round(slope_deg(model['R']), 1),
            'photo_ridge_angle_left_deg': round(slope_deg(photo['L']), 1), 'photo_ridge_angle_right_deg': round(slope_deg(photo['R']), 1),
            'ridge_contrast': round((model['L_contrast'] + model['R_contrast']) / 2, 2), 'photo_ridge_contrast': round((photo['L_contrast'] + photo['R_contrast']) / 2, 2),
            'notch_offset_px': [round(float(v), 1) for v in (model['notch'] - photo['notch'])],
            'notch_error_mm': round(float(np.linalg.norm(model['notch'] - photo['notch'])) * MM['front'], 2),
            'notch_depth': round(model['notch_depth'], 2), 'photo_notch_depth': round(photo['notch_depth'], 2),
            'symmetry_px': round(sym(model), 2), 'photo_symmetry_px': round(sym(photo), 2)}

def quarter_metrics(photo, model, groove=None):
    """The crease counts as found when the model's has at least half the photo's contrast. A fainter path is noise, so it gets no error."""
    found = model['contrast'] >= photo['contrast'] / 2
    err = float(np.abs(model['line'][:, 1] - photo['line'][:, 1]).mean())
    return {'shadow_found': bool(found), 'shadow_error_px': round(err, 2) if found else None,
            'shadow_error_mm': round(err * MM['three_quarter'], 2) if found else None,
            'shadow_contrast': round(model['contrast'], 2), 'photo_shadow_contrast': round(photo['contrast'], 2),
            'groove_offset_mm': None if groove is None else round(float((groove[:, 1] - photo['line'][:, 1]).mean()) * MM['three_quarter'], 2)}

def grid(im, step_mm, view, zoom):
    o = im.copy(); h, w = o.shape[:2]; s = step_mm / MM[view] * zoom
    e = iris(PHOTO[view]).mean(0) * zoom
    for x in np.arange(e[0] % s, w, s): cv2.line(o, (round(x), 0), (round(x), h), (170, 170, 170), 1)
    for y in np.arange(e[1] % s, h, s): cv2.line(o, (0, round(y)), (w, round(y)), (170, 170, 170), 1)
    return cv2.addWeighted(o, .45, im, .55, 0)

def label(im, text):
    c = np.full((im.shape[0] + 44, im.shape[1], 3), PAPER, np.uint8); c[44:] = im
    cv2.putText(c, text, (8, 31), cv2.FONT_HERSHEY_DUPLEX, .8, INK, 1, cv2.LINE_AA); return c

def crop(im, box, zoom):
    y0, y1, x0, x1 = box; return cv2.resize(im[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

def draw_front(im, t, col):
    for s in 'LR': cv2.polylines(im, [t[s].astype(int)], False, col, 2, cv2.LINE_AA)
    cv2.circle(im, tuple(t['notch'].astype(int)), 6, col, 2, cv2.LINE_AA)

def draw_quarter(im, t, col):
    cv2.polylines(im, [t['line'].astype(int)], False, col, 2, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--no-render', action='store_true'); a = ap.parse_args()
    after = CACHE / 'after'; before = CACHE / 'before'
    status = {}
    if not a.no_render:   # before = the same page with CLAVICLE switched off
        for mode in ('photoFace', 'normal'):
            status[mode] = render(mode, after / mode)
            render(mode, before / mode, {'on': 0})
    R = {}
    for view in ('front', 'three_quarter'):
        ph = PHOTO[view]
        R[view] = {'photo': ph,
                   'before': align(cv2.imread(str(before / 'photoFace' / f'{view}.jpg')), ph)[0],
                   'after': align(cv2.imread(str(after / 'photoFace' / f'{view}.jpg')), ph)[0],
                   'before_normal': align(cv2.imread(str(before / 'normal' / f'{view}.jpg')), ph)[0],
                   'after_normal': align(cv2.imread(str(after / 'normal' / f'{view}.jpg')), ph)[0]}
    T = {'front': {k: front_trace(v) for k, v in R['front'].items()}, 'three_quarter': {k: quarter_trace(v) for k, v in R['three_quarter'].items()}}
    G = {'after': groove_line(after / 'photoFace'), 'after_normal': groove_line(after / 'normal')}   # no sculpt, so none before
    metrics = {}
    for mode in ('', '_normal'):
        tag = 'photoFace' if mode == '' else 'normal'
        metrics[tag] = {'front': {s: front_metrics(T['front']['photo'], T['front'][s + mode]) for s in ('before', 'after')},
                        'three_quarter': {s: quarter_metrics(T['three_quarter']['photo'], T['three_quarter'][s + mode], G.get(s + mode)) for s in ('before', 'after')}}
    if status: metrics['render_status'] = {m: {'errors': s.get('errors'), 'outside': s.get('outside')} for m, s in status.items()}
    json.dump(metrics, open(HERE / 'tuned_clavicle_metrics.json', 'w'), indent=2)
    print(json.dumps(metrics, indent=1))

    # comparison: photo | before | after, photoFace and standard shading, front and three-quarter
    boxes = {'front': (780, 1030, 230, 670), 'three_quarter': (330, 490, 0, 230)}
    zooms = {'front': 1.7, 'three_quarter': 3.2}
    rows = []
    for view, title in (('front', 'Front'), ('three_quarter', '3/4')):
        for mode, mname in (('', 'photoFace'), ('_normal', 'standard')):
            cells = [label(crop(R[view]['photo'], boxes[view], zooms[view]), f'{title}: reference photo')]
            for s in ('before', 'after'):
                cells.append(label(crop(R[view][s + mode], boxes[view], zooms[view]), f'3D {s} ({mname})'))
            h = max(c.shape[0] for c in cells)
            rows.append(np.hstack([np.pad(c, ((0, h - c.shape[0]), (0, 12), (0, 0)), constant_values=242) for c in cells]))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 12), (0, w - r.shape[1]), (0, 0)), constant_values=242) for r in rows]
    cv2.imwrite(str(ROOT / 'renders/clavicle-after-comparison.png'), np.vstack(rows))

    # outline overlay on a 1 cm grid: photo trace green, model trace red
    rows = []
    for view, title, mode in ((v, n, m) for m in ('', '_normal') for v, n in (('front', 'Front'), ('three_quarter', '3/4'))):
        z = zooms[view]; box = boxes[view]; cells = []
        p = grid(R[view]['photo'].copy(), 10, view, 1)
        (draw_front if view == 'front' else draw_quarter)(p, T[view]['photo'], GREEN)
        cells.append(label(crop(p, box, z), f'{title}: photo trace ({"standard" if mode else "photoFace"})'))
        for s in ('before', 'after'):
            k = s + mode; found = view == 'front' or metrics['normal' if mode else 'photoFace'][view][s]['shadow_found']
            m = grid(R[view][k].copy(), 10, view, 1)
            if found: (draw_front if view == 'front' else draw_quarter)(m, T[view][k], RED)
            cells.append(label(crop(m, box, z), f'3D {s} trace' if found else f'3D {s}: no crease'))
            o = grid(cv2.addWeighted(R[view]['photo'], .55, R[view][k], .45, 0), 10, view, 1)
            (draw_front if view == 'front' else draw_quarter)(o, T[view]['photo'], GREEN)
            if found: (draw_front if view == 'front' else draw_quarter)(o, T[view][k], RED)
            if view == 'three_quarter' and k in G: cv2.polylines(o, [G[k].astype(int)], False, (0, 210, 240), 1, cv2.LINE_AA)
            cells.append(label(crop(o, box, z), f'Overlay {s}: green photo, red 3D' + (', yellow groove' if view == 'three_quarter' else '')))
        order = [cells[0], cells[1], cells[3], cells[2], cells[4]]
        h = max(c.shape[0] for c in order)
        rows.append(np.hstack([np.pad(c, ((0, h - c.shape[0]), (0, 12), (0, 0)), constant_values=242) for c in order]))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 12), (0, w - r.shape[1]), (0, 0)), constant_values=242) for r in rows]
    cv2.imwrite(str(ROOT / 'renders/clavicle-outline-overlay.png'), np.vstack(rows))

if __name__ == '__main__':
    main()
