"""Micro-fit the face to the front portrait.  Usage: tune_face.py [--apply] [--depth]

Each round draws her from the portrait's camera, reads MediaPipe landmarks on both pictures and
moves the face a fraction of the remaining gap, as a few millimetre Gaussian bumps. --depth also
takes depth from two MoGe depth maps (--ref-depth, --model-depth), sliding points along the
camera's sight lines so the front view does not change. --apply writes app/face-fit.js."""
import argparse, json, pathlib, subprocess, sys
import cv2, numpy as np

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import score as S

HEAD = .87                                  # app/claudia.js scales the head by this
WIDTH, LIMIT, DEPTH_LIMIT = .011, 2.0, 1.5  # bump width (m), largest movement (mm)
CAMERA = np.array(json.loads((ROOT / 'app/assets/claudia.json').read_text())['cam']['pos'])
# Landmarks the hair does not cover, and how much each part is trusted. Lids get little:
# they already match and have to keep riding over the eyeballs.
GROUPS = {
    'brows': ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276], .5),
    'eyes': ([33, 133, 362, 263, 159, 145, 386, 374], .35),
    'nose': ([1, 2, 4, 5, 98, 327, 64, 294, 48, 278, 168, 6, 197, 195], 1),
    'mouth': ([61, 291, 0, 17, 37, 267, 84, 314, 13, 14, 40, 270, 91, 321], 1),
    'jaw': ([172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397], 1),
}

def nearest_front(mesh, at):
    """The front-most head vertex under a screen point."""
    p = mesh['points'][:, :2]; d = np.linalg.norm(p - at, axis=1)
    near = np.flatnonzero(d < max(4, d.min() + 1))
    return near[np.argmin(mesh['points'][near, 2])]

def measure(picture):
    m = S.read(picture)
    ref = S.read(ROOT / 'pipeline/crop_front.png', m.shape[1])
    a, b = S.landmarks(ref), S.landmarks(m)
    return a, b, m

def likeness(picture):
    m = S.read(picture, S.WIDTH); f, k = S.identity(m), S.landmarks(m)
    err = np.linalg.norm(S.fitted(k, S.marks) - S.marks, axis=1) / S.eyes * 100
    return float(S.reader.match(S.face, f, S.cv2.FaceRecognizerSF_FR_COSINE)), {n: round(float(err[i].mean()), 2) for n, i in S.PARTS.items()} | {'all': round(float(err[:468].mean()), 2)}

def solve(centres, moves, weights, ridge=.35):
    """Bump sizes whose sum gives each centre its wanted movement, without large opposing bumps."""
    d = ((centres[:, None] - centres[None]) ** 2).sum(-1)
    K = np.exp(-d / (2 * WIDTH ** 2))
    W = np.diag(weights)
    return np.linalg.solve(K.T @ W @ K + ridge * np.eye(len(K)), K.T @ W @ moves)

def apply_bumps(at, centres, bumps):
    d = ((at[:, None] - centres[None]) ** 2).sum(-1)
    return np.exp(-d / (2 * WIDTH ** 2)) @ bumps

class Worker:
    def __init__(self):
        self.p = subprocess.Popen(['node', str(HERE / 'face_worker.mjs')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        json.loads(self.p.stdout.readline())
    def draw(self, fit, out):
        self.p.stdin.write(json.dumps({'fit': fit, 'out': str(out)}) + '\n'); self.p.stdin.flush()
        reply = json.loads(self.p.stdout.readline()); assert not reply['errors'], reply['errors']
        mesh = reply['mesh']; mesh['points'] = np.array(mesh['points']); mesh['rest'] = np.array(mesh['rest'])
        return mesh
    def close(self):
        self.p.stdin.close(); self.p.wait()

def fit_of(centres, bumps):
    return {'width': WIDTH, 'points': [[*np.round(c, 4).tolist(), *np.round(b, 3).tolist()] for c, b in zip(centres, bumps) if np.abs(b).max() > .02]}

def depth_pass(w, best, a, out):
    """Slide the eye sockets, cheeks, nose, lips and chin along the sight lines toward the reference's depth."""
    fit = best[3]
    mesh = w.draw(fit, out / 'best.png')
    if not a.model_depth:
        return best
    ref = cv2.resize(cv2.imread(a.ref_depth, 0), (900, 1123)).astype(float) / 255
    got = cv2.imread(a.model_depth, 0).astype(float) / 255
    _, lm, picture = measure(out / 'best.png')
    oval = np.zeros(got.shape, np.uint8)
    cv2.fillPoly(oval, [lm[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]].astype(np.int32)], 1)
    # bare skin only, well inside the face and below the fringe
    oval = cv2.erode(oval, np.ones((21, 21), np.uint8)).astype(bool)
    oval[:int(lm[[105, 334], 1].mean()) - 4] = False
    x, y = got[oval], ref[oval]; k = np.ones_like(x)
    for _ in range(25):                                   # align the two maps, ignoring the worst places
        scale, shift = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1) * k[:, None], y * k, rcond=None)[0]
        k = 1 / np.sqrt(np.maximum(np.abs(scale * x + shift - y), .005))
    gap = cv2.GaussianBlur(np.where(oval, ref - (scale * got + shift), 0), (0, 0), 6) / np.maximum(cv2.GaussianBlur(oval.astype(float), (0, 0), 6), .05)
    # grey levels per millimetre, from the mesh's own depth under the same pixels
    p = mesh['points']; grid = []
    for gy in range(int(lm[10, 1]), int(lm[152, 1]), 14):
        for gx in range(int(lm[234, 0]), int(lm[454, 0]), 14):
            if oval[gy, gx]:
                v = nearest_front(mesh, np.array([gx, gy], float)); grid.append((gx, gy, v))
    g = np.array([got[y_, x_] for x_, y_, _ in grid]); z = np.array([p[v, 2] for *_, v in grid]) * 1000
    keep = np.ones(len(g), bool)
    for _ in range(5):
        slope, base = np.polyfit(z[keep], g[keep], 1); r = np.abs(g - slope * z - base); keep = r < np.percentile(r, 80)
    assert slope < 0, slope
    push = np.array([gap[y_, x_] for x_, y_, _ in grid]) / (scale * -slope)    # mm toward the camera
    push = np.clip(a.depth_gain * push, -DEPTH_LIMIT, DEPTH_LIMIT) / HEAD
    centres = mesh['rest'][[v for *_, v in grid]]
    ray = centres - CAMERA; ray /= ray[:, 2:]
    moves = ray * push[:, None]                       # +z is toward the camera; front view unchanged
    bumps = solve(centres, moves, np.ones(len(grid)), ridge=3)
    old_c = np.array([p_[:3] for p_ in fit['points']]); old_b = np.array([p_[3:] for p_ in fit['points']])
    both = fit_of(np.vstack([old_c, centres]), np.vstack([old_b, bumps]))
    w.draw(both, out / 'depth.png')
    sim, err = likeness(out / 'depth.png')
    print(f'depth: {len(grid)} samples, {slope:.5f} grey/mm, push {np.percentile(push, 5):+.2f} to {np.percentile(push, 95):+.2f} mm, similarity {sim:.3f}, error {err}')
    return (best[0], sim, err, both, best[4])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--apply', action='store_true'); ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--ref-depth'); ap.add_argument('--model-depth', help='depth map of --out/best.png from an earlier run')
    ap.add_argument('--depth-gain', type=float, default=.6); ap.add_argument('--gain', type=float, default=.5); ap.add_argument('--out', default=str(ROOT / 'renders/t'))
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = Worker()
    mesh = w.draw({'width': WIDTH, 'points': []}, out / 'fit0.png')
    target, start, _ = measure(out / 'fit0.png')
    ids = [i for g, _ in GROUPS.values() for i in g]; weights = np.array([t for g, t in GROUPS.values() for _ in g])
    verts = [nearest_front(mesh, start[i]) for i in ids]
    centres = mesh['rest'][verts]
    total = np.zeros((len(ids), 3))       # wanted movement at each centre, mm
    history = []
    for n in range(a.rounds + 1):
        fit = fit_of(centres, solve(centres, total, weights)) if n else {'width': WIDTH, 'points': []}
        mesh = w.draw(fit, out / f'fit{n}.png')
        _, got, _ = measure(out / f'fit{n}.png')
        gap = target[ids] - got[ids]
        sim, err = likeness(out / f'fit{n}.png')
        miss = float((np.linalg.norm(gap, axis=1) * weights).sum() / weights.sum())
        history.append((miss, sim, err, fit, n))
        print(f'round {n}: gap {miss:.2f} px, similarity {sim:.3f}, error {err}', flush=True)
        if n == a.rounds: break
        depth = mesh['points'][verts, 2]                               # metres from the camera
        mm = gap * (depth / mesh['focal'])[:, None] * 1000 / HEAD      # screen gap as millimetres in rest space
        total[:, 0] += a.gain * mm[:, 0]; total[:, 1] -= a.gain * mm[:, 1]
        size = np.linalg.norm(total, axis=1, keepdims=True)
        total *= np.minimum(1, LIMIT / np.maximum(size, 1e-9))
    best = min(history[1:], key=lambda h: h[0] - 4 * h[1])             # small gap without losing likeness
    print(f'best round {best[4]}: {len(best[3]["points"])} bumps')
    if a.ref_depth:
        best = depth_pass(w, best, a, out)
    w.close()
    (out / 'face-fit.json').write_text(json.dumps(best[3]))
    if a.apply:
        rows = ',\n'.join('  ' + json.dumps(p) for p in best[3]['points'])
        (ROOT / 'app/face-fit.js').write_text(f'// Written by scoring/tune_face.py. Do not edit by hand.\nexport const FACE_FIT = {{ width: {WIDTH}, points: [\n{rows},\n] }};\n')

if __name__ == '__main__':
    main()
