"""Mouth timing check: MediaPipe lip landmarks of two talking videos, compared over time.
This only measures. Nothing here feeds pipeline/audio_talk.py, which hears the audio and nothing else.

  .venv/bin/python scoring/talk_sync.py reference.mp4 [render.mp4] [--out sync.json]"""
import argparse, json, pathlib
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from scipy.signal import savgol_filter
ROOT = pathlib.Path(__file__).resolve().parents[1]

def measure(path):
    opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT / 'pipeline/face_landmarker.task')), running_mode=vision.RunningMode.VIDEO, num_faces=1)
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); rows = []; i = 0
    with vision.FaceLandmarker.create_from_options(opt) as lm:
        while True:
            ok, f = cap.read()
            if not ok: break
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps)); i += 1
            if not r.face_landmarks: rows.append([np.nan] * 12); continue
            h, w = f.shape[:2]; p = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]]); d = lambda a, b: np.linalg.norm(p[a] - p[b])
            eye = d(468, 473); mid = (p[468] + p[473]) / 2; face = d(10, 152)
            rows.append([np.mean([d(13, 14), d(82, 87), d(312, 317)]) / eye, d(61, 291) / eye, d(152, 1) / eye, (d(159, 145) + d(386, 374)) / 2 / eye,
                         mid[0], mid[1], eye, p[152][0], p[152][1], np.degrees(np.arctan2(p[473][1] - p[468][1], p[473][0] - p[468][0])), (p[1][0] - mid[0]) / eye, (p[1][1] - mid[1]) / eye])
    a = np.array(rows, float); keys = ['open', 'width', 'jaw', 'lids', 'midX', 'midY', 'eye', 'chinX', 'chinY', 'roll', 'noseX', 'noseY']
    return {k: a[:, j] for j, k in enumerate(keys)}, fps

def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
def compare(a, b):
    out = {}
    for k in ('open', 'width', 'jaw'):
        n = min(len(a[k]), len(b[k])); x, y = a[k][:n], b[k][:n]; ok = np.isfinite(x) & np.isfinite(y); x, y = np.interp(np.arange(n), np.where(ok)[0], x[ok]), np.interp(np.arange(n), np.where(ok)[0], y[ok])
        lags = range(-5, 6); c = [corr(x[max(0, -l):n - max(0, l)], y[max(0, l):n - max(0, -l)]) for l in lags]; j = int(np.argmax(c))
        out[k] = {'corr': round(corr(x, y), 3), 'best_corr': round(c[j], 3), 'best_lag_frames': lags[j], 'ref_p5_50_95': np.percentile(x, [5, 50, 95]).round(3).tolist(), 'ours_p5_50_95': np.percentile(y, [5, 50, 95]).round(3).tolist()}
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('reference'); ap.add_argument('render', nargs='?'); ap.add_argument('--out'); o = ap.parse_args()
    a, fps = measure(o.reference); res = {'fps': fps, 'frames': len(a['open']), 'reference': {k: np.round(v, 4).tolist() for k, v in a.items()}, 'median': {k: round(float(np.nanmedian(v)), 3) for k, v in a.items()}}
    if o.render: b, _ = measure(o.render); res['render'] = {k: np.round(v, 4).tolist() for k, v in b.items()}; res['render_median'] = {k: round(float(np.nanmedian(v)), 3) for k, v in b.items()}; res['compare'] = compare(a, b)
    if o.out: pathlib.Path(o.out).write_text(json.dumps(res))
    print(json.dumps({k: res[k] for k in ('frames', 'median', 'render_median', 'compare') if k in res}, indent=1))
