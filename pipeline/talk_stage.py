"""Framing and backdrop for a talking shot, taken from a reference video: where her eyes sit in the
frame, and the set behind her with the person painted out and thrown out of focus. Mouth, brows and head
motion are not read from it.   .venv/bin/python pipeline/talk_stage.py reference.mp4 pipeline/t/talk"""
import json, pathlib, sys
import cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scoring'))
from talk_sync import measure
src, out = sys.argv[1], pathlib.Path(sys.argv[2]); m, _ = measure(src); cap = cv2.VideoCapture(src); fr = []
while True:
    ok, f = cap.read()
    if not ok: break
    fr.append(f)
mid = np.median(fr[::6], axis=0).astype(np.uint8); h, w = mid.shape[:2]; E, x, y = (float(np.nanmedian(m[k])) for k in ('eye', 'midX', 'midY'))
g = np.full((h, w), cv2.GC_PR_BGD, np.uint8); g[:, :int(.04 * w)] = g[:int(.02 * h)] = cv2.GC_BGD; g[:int(.6 * h), int(.95 * w):] = cv2.GC_BGD
cv2.ellipse(g, (int(x), int(y + .1 * E)), (int(1.75 * E), int(2.2 * E)), 0, 0, 360, cv2.GC_PR_FGD, -1); cv2.ellipse(g, (int(x), int(y + .1 * E)), (int(1.5 * E), int(1.95 * E)), 0, 0, 360, cv2.GC_FGD, -1)
cv2.fillPoly(g, [np.array([[x - 2.95 * E, h], [x - 2.8 * E, y + 2.5 * E], [x - 1.6 * E, y + 1.8 * E], [x + 1.6 * E, y + 1.8 * E], [x + 2.8 * E, y + 2.5 * E], [x + 2.95 * E, h]], int)], cv2.GC_FGD)
cv2.grabCut(mid, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK); hole = np.isin(g, (1, 3)).astype(np.uint8); hole = cv2.dilate(hole, np.ones((23, 23), np.uint8))
bg = mid.astype(np.float32); keep = (1 - hole).astype(np.float32); fill, have = np.zeros_like(bg), np.zeros((h, w), np.float32)
for s in (3, 6, 12, 24, 48, 96, 200):      # nearest surroundings first, wider ones only where nothing is known yet
    k = cv2.GaussianBlur(keep, (0, 0), s); v = cv2.GaussianBlur(bg * keep[..., None], (0, 0), s) / (k[..., None] + 1e-6); a = np.clip(k / .08, 0, 1) * (1 - have); fill += v * a[..., None]; have += a
fill /= have[..., None] + 1e-6; soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 4)[..., None]; bg = bg * (1 - soft) + fill * soft
bg = cv2.GaussianBlur(cv2.resize(bg, (1024, 1024), interpolation=cv2.INTER_CUBIC), (0, 0), 5); bg += np.random.default_rng(1).normal(0, .7, bg.shape)
cv2.imwrite(str(out / 'plate.png'), np.clip(bg, 0, 255).astype(np.uint8)); st = out / 'stage.json'; old = json.loads(st.read_text()) if st.exists() else {}
st.write_text(json.dumps({**old, 'midX': x / w, 'midY': y / h, 'eye': E / w}, indent=1)); print(st.read_text())
