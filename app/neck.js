// One surface for the neck and trapezius (issue #51). Her head mesh and body mesh overlap at the base of the neck
// with different shapes, normals, shadows and weights, which drew a ridge and a ragged edge there. Both are moved
// onto one target shape here, in the rest pose, and share its normals, so where they overlap they are one surface.
import { NECK_TARGET as T } from './neck-target.js';

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const RAD = Math.PI / 180, NT = T.s.length, NP = T.s[0].length;
const clampAt = (v, n) => { const i = Math.min(n - 2, Math.max(0, Math.floor(v))); return [i, Math.min(1, Math.max(0, v - i))]; };

// the target and its outward normal at each grid point, on her left (x > 0)
const at = (i, j) => {
  const th = (T.th[0] + T.th[1] * i) * RAD, ph = (T.ph[0] + T.ph[1] * j) * RAD, s = T.s[i][j] * 1e-4, r = T.rho - s * Math.cos(ph);
  return [r * Math.sin(th), T.y - s * Math.sin(ph), T.axis + r * Math.cos(th)];
};
const NORMALS = T.s.map((row, i) => row.map((_, j) => {
  // the grid is mirrored across the front and back, so those rows difference against their own reflection
  const flip = p => [-p[0], p[1], p[2]];
  const a = i ? at(i - 1, j) : flip(at(1, j)), b = i < NT - 1 ? at(i + 1, j) : flip(at(NT - 2, j));
  const c = at(i, Math.max(0, j - 1)), d = at(i, Math.min(NP - 1, j + 1));
  const u = b.map((v, k) => v - a[k]), w = d.map((v, k) => v - c[k]);
  const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
  const th = (T.th[0] + T.th[1] * i) * RAD, p = at(i, j), out = [T.rho * Math.sin(th) - p[0], T.y - p[1], T.axis + T.rho * Math.cos(th) - p[2]];
  const l = Math.hypot(...n) * Math.sign(n[0] * out[0] + n[1] * out[1] + n[2] * out[2]) || 1;
  return n.map(v => v / l);
}));

// GNM carries its neck about 4 cm further forward than hers, which is fitted to her side portrait. The neck is slid
// back to her own throat line: [height, how far her skin stands forward], with the photo face; without it the
// throat is 2 cm further out (fitNeck). The front slides at every height, the sides and back only up the neck, so
// the trapezius and shoulders stay GNM's.
const MINE = [[1.41, .096], [1.43, .0867], [1.44, .0798], [1.45, .0706], [1.46, .0608], [1.47, .0537], [1.48, .0488], [1.49, .0465], [1.53, .0452], [1.57, .046]];
const lerp = (list, y) => {
  let k = 1; while (k < list.length - 1 && list[k][0] < y) k++;
  const [a, u] = list[k - 1], [b, v] = list[k]; return u + (v - u) * Math.min(1, Math.max(0, (y - a) / (b - a)));
};
const THEIRS = T.s[0].map((_, j) => at(0, j)).map(p => [p[1], p[2]]).sort((a, b) => a[0] - b[0]);
const slide = (x, y, z, photoFace) => {
  const th = Math.atan2(Math.abs(x), z - T.axis);
  return (lerp(MINE, y) + (photoFace ? 0 : .02 * smooth(1.45, 1.50, y)) - lerp(THEIRS, y)) * Math.max(smooth(.2, 1, Math.cos(th)), smooth(1.43, 1.53, y) * smooth(.13, .06, Math.abs(x)));
};

// Where a rest-pose point goes: { p, n, w }. w is how far it belongs to the shared surface, 0 to 1.
export function neckTarget(x, y, z, photoFace) {
  const ax = Math.abs(x), front = smooth(-.03, .045, z);
  // faded out under the jaw, above the collarbones at the front, and toward the shoulder joints
  const top = 1.530 - .027 * front, low = 1.415 + .032 * front;
  const w = smooth(top + .030, top - .004, y) * smooth(low, low + .045, y) * smooth(.175, .105, ax) * smooth(.155, .115, Math.abs(z - T.axis));
  if (!w) return null;
  const zg = z - slide(x, y, z, photoFace), r = Math.hypot(ax, zg - T.axis), th = Math.atan2(ax, zg - T.axis) / RAD, ph = Math.atan2(T.y - y, T.rho - r);
  const [i, u] = clampAt((th - T.th[0]) / T.th[1], NT), [j, v] = clampAt((ph / RAD - T.ph[0]) / T.ph[1], NP);
  const mix = f => (f(i, j) * (1 - u) + f(i + 1, j) * u) * (1 - v) + (f(i, j + 1) * (1 - u) + f(i + 1, j + 1) * u) * v;
  const s = mix((a, b) => T.s[a][b]) * 1e-4, rr = T.rho - s * Math.cos(ph), sn = Math.sin(th * RAD), cs = Math.cos(th * RAD), side = x < 0 ? -1 : 1;
  const n = [0, 1, 2].map(k => mix((a, b) => NORMALS[a][b][k])), l = Math.hypot(...n) || 1;
  const q = [side * rr * sn, T.y - s * Math.sin(ph), T.axis + rr * cs];
  q[2] += slide(q[0], q[1], q[2], photoFace);
  return { w, p: [x + (q[0] - x) * w, y + (q[1] - y) * w, z + (q[2] - z) * w], n: [side * n[0] / l, n[1] / l, n[2] / l] };
}

// the k points of P nearest to q, as [index, weight] pairs with weights adding to 1; P is bucketed once
export function nearest(P, keep, cell = .012) {
  const grid = new Map(), key = (a, b, c) => `${a},${b},${c}`;
  for (let i = 0; i < P.length; i += 3) {
    if (!keep(P[i], P[i + 1], P[i + 2])) continue;
    const id = key(Math.floor(P[i] / cell), Math.floor(P[i + 1] / cell), Math.floor(P[i + 2] / cell));
    (grid.get(id) ?? grid.set(id, []).get(id)).push(i / 3);
  }
  return (x, y, z, k = 6, reach = 3) => {
    const found = [], a = Math.floor(x / cell), b = Math.floor(y / cell), c = Math.floor(z / cell);
    for (let i = -reach; i <= reach; i++) for (let j = -reach; j <= reach; j++) for (let l = -reach; l <= reach; l++)
      for (const v of grid.get(key(a + i, b + j, c + l)) ?? []) found.push([v, Math.hypot(P[v * 3] - x, P[v * 3 + 1] - y, P[v * 3 + 2] - z)]);
    found.sort((p, q) => p[1] - q[1]); found.length = Math.min(found.length, k);
    const sum = found.reduce((s, [, d]) => s + 1 / (d + 1e-3) ** 2, 0);
    return found.map(([v, d]) => [v, 1 / (d + 1e-3) ** 2 / sum, d]);
  };
}
