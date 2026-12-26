"""How closely a render matches the reference photo.  Usage: score.py [render.jpg ...]

SFace cosine similarity, the same method as storyflow/scripts/h3/identity_measure.py.
0.363 or more counts as the same person. Landmark error is in % of the distance between her eyes.
Renders must be 900 px wide from the photo's camera (tests/render.mjs makes them)."""
import sys, pathlib, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision
HERE = pathlib.Path(__file__).resolve().parent; PIPE = HERE.parent / 'pipeline'; WIDTH = 450
finder = cv2.FaceDetectorYN.create(str(HERE / 'face_detection_yunet_2023mar.onnx'), '', (320, 320), .6)
reader = cv2.FaceRecognizerSF.create(str(HERE / 'face_recognition_sface_2021dec.onnx'), '')
marker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=tasks.BaseOptions(model_asset_path=str(PIPE / 'face_landmarker.task')), min_face_detection_confidence=.2))
PARTS = {'jaw': [234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454], 'brows': [70,63,105,66,107,46,53,52,65,55,300,293,334,296,336,276,283,282,295,285],
         'eyes': [33,160,159,158,133,153,145,144,263,387,386,385,362,380,374,373], 'nose': [1,2,4,5,98,327,64,294,48,278,168], 'mouth': [61,0,291,17,13,14,37,267,84,314]}

def read(path, width=None):
    m = cv2.imread(str(path))
    if m is None: sys.exit(f'cannot read {path}')
    return cv2.resize(m, (width, int(m.shape[0] * width / m.shape[1])), interpolation=cv2.INTER_AREA) if width else m

def identity(m):
    finder.setInputSize(m.shape[1::-1]); _, faces = finder.detect(m)
    if faces is None: return None
    return reader.feature(reader.alignCrop(m, max(faces, key=lambda f: f[2] * f[3]))).copy()

def landmarks(m):
    found = marker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(m[..., ::-1]))).face_landmarks
    return np.array([[p.x * m.shape[1], p.y * m.shape[0]] for p in found[0]]) if found else None

def fitted(b, a):
    p, q = b - b.mean(0), a - a.mean(0); u, e, v = np.linalg.svd(q.T @ p); g = np.array([1, np.sign(np.linalg.det(u @ v))])
    return (e * g).sum() / (p ** 2).sum() * p @ (u @ np.diag(g) @ v).T + a.mean(0)

photo = read(PIPE / 'crop_front.png', WIDTH); face, marks = identity(photo), landmarks(photo); eyes = np.linalg.norm(marks[468] - marks[473])
if __name__ == '__main__':
    print('other photos of her on the sheet:', *[round(reader.match(face, identity(read(PIPE / f'crop_{n}.png')), cv2.FaceRecognizerSF_FR_COSINE), 2) for n in ('q1', 'q2', 'q3')])
    for path in sys.argv[1:] or sorted((HERE / 'renders').glob('*.jpg')):
        m = read(path, WIDTH); f, k = identity(m), landmarks(m)
        if f is None or k is None: print(path, 'no face found'); continue
        err = np.linalg.norm(fitted(k, marks) - marks, axis=1) / eyes * 100
        print(f'{pathlib.Path(path).name}: similarity {reader.match(face, f, cv2.FaceRecognizerSF_FR_COSINE):.2f}, landmark error {err[:468].mean():.1f}%', {n: round(float(err[i].mean()), 1) for n, i in PARTS.items()})

