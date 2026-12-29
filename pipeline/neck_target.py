"""Samples the neck and trapezius of a GNM Body mesh into app/neck-target.js (issue #51).
Usage: python pipeline/neck_target.py gnm.json [floor]
gnm.json is {"P": [x,y,z,...], "I": [a,b,c,...]}: GNM Body v4 (github.com/google/GNM, Apache 2.0) at rest, fitted to her height and
torso as in issue #52, neck and shoulders left to GNM. floor is the height of her bare soles in the app's rest pose."""
import json, sys, numpy as np
g = json.load(open(sys.argv[1])); V = np.array(g['P']).reshape(-1, 3); T = np.array(g['I']).reshape(-1, 3)
V[:, 1] += float(sys.argv[2]) if len(sys.argv) > 2 else .037
AXIS, RHO, Y = .015, .15, 1.555          # the neck's axis in z, and a ring round it just outside the skin
TH = np.arange(0, 181, 5); PH = np.arange(-25, 121, 5)
def section(a):
    """the mesh cut by the half plane at azimuth a: segments in (distance from the axis, height)"""
    d = V[:, 0] * np.cos(a) - (V[:, 2] - AXIS) * np.sin(a); r = V[:, 0] * np.sin(a) + (V[:, 2] - AXIS) * np.cos(a)
    near = (V[:, 1] > 1.3) & (V[:, 1] < 1.66) & (r > 0) & (r < .3); out = []
    for t in T[near[T].all(1) & ((d[T] > 0).sum(1) % 3 > 0)]:
        p = [(r[i] + d[i] / (d[i] - d[j]) * (r[j] - r[i]), V[i, 1] + d[i] / (d[i] - d[j]) * (V[j, 1] - V[i, 1]))
             for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (d[i] > 0) != (d[j] > 0)]
        out.append(p)
    return np.array(out)
S = np.full((len(TH), len(PH)), np.nan)
for i, th in enumerate(TH):
    seg = [section(np.radians(th * s + e)) for s, e in ((1, 1e-4), (-1, -1e-4))]   # both sides of her, averaged
    for j, ph in enumerate(PH):
        u = np.array([-np.cos(np.radians(ph)), -np.sin(np.radians(ph))]); hit = []
        for q in seg:
            a = q[:, 0] - [RHO, Y]; e = q[:, 1] - q[:, 0]; den = u[0] * e[:, 1] - u[1] * e[:, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                s = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den; k = (a[:, 0] * u[1] - a[:, 1] * u[0]) / den
            m = (s > 0) & (k >= 0) & (k <= 1)
            if m.any(): hit.append(s[m].min())
        if hit: S[i, j] = np.mean(hit)
    ok = ~np.isnan(S[i]); S[i] = np.interp(PH, PH[ok], S[i][ok])
for _ in range(2):
    for ax in (0, 1):
        P = np.pad(S, 1, mode='reflect'); S = (2 * S + (P[:-2, 1:-1] if ax == 0 else P[1:-1, :-2]) + (P[2:, 1:-1] if ax == 0 else P[1:-1, 2:])) / 4
rows = ',\n'.join('  [' + ','.join(str(v) for v in np.round(r * 10000).astype(int)) + ']' for r in S)
open(__file__.rsplit('/', 2)[0] + '/app/neck-target.js', 'w').write(
    "// Her neck and trapezius, sampled from GNM Body (Google, Apache 2.0) fitted to her. Made by pipeline/neck_target.py; don't edit.\n"
    "// Distance in tenths of a millimetre from a ring round her neck to the skin, by azimuth (0 front, 180 back)\n"
    "// and by the angle of the ray (0 level toward the axis, 90 straight down).\n"
    f"export const NECK_TARGET = {{ axis: {AXIS}, rho: {RHO}, y: {Y}, th: [{TH[0]}, 5], ph: [{PH[0]}, 5], s: [\n{rows}] }};\n")
print(S.shape, S.min(), S.max())
