"""Bake an optional landmark-aligned photo layer into the animated head's UVs."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt


PIPELINE = Path(__file__).resolve().parent
ASSETS = PIPELINE.parent / "app" / "assets"
ATLAS_SIZE = 1024
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109]
EYES = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317,
         14, 87, 178, 88, 95]


def read_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def landmarks(detector, rgb):
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        raise ValueError("MediaPipe could not find a face")
    return np.array([(p.x, p.y) for p in result.face_landmarks[0][:468]]) * rgb.shape[1::-1]


def triangle_pixels(triangle, shape):
    """Return covered pixels and their barycentric weights."""
    lo = np.maximum(np.ceil(triangle.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.floor(triangle.max(axis=0)).astype(int), np.asarray(shape[::-1]) - 1)
    if np.any(hi < lo):
        return None
    a, b = triangle[1:] - triangle[0]
    determinant = a[0] * b[1] - a[1] * b[0]
    if abs(determinant) < 1e-8:
        return None
    y, x = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    dx, dy = x - triangle[0, 0], y - triangle[0, 1]
    u = (dx * b[1] - dy * b[0]) / determinant
    v = (a[0] * dy - a[1] * dx) / determinant
    weights = np.stack((1 - u - v, u, v), axis=-1)
    inside = np.all(weights >= -1e-6, axis=-1)
    return y[inside], x[inside], weights[inside]


def project_atlas(mesh, frame_shape):
    points = np.asarray(mesh["points"])
    uv = np.asarray(mesh["uv"]).reshape(-1, 2) * [1, -1] + [0, 1]
    uv = uv * ATLAS_SIZE - .5
    faces = np.asarray(mesh["indices"]).reshape(-1, 3)
    screen = points[faces, :2]
    a, b = screen[:, 1] - screen[:, 0], screen[:, 2] - screen[:, 0]
    front = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0
    faces = faces[front]

    # A depth buffer prevents the front photo from reaching hidden skin.
    depth_buffer = np.full(frame_shape, np.inf, np.float32)
    for face in faces:
        xy, depth = points[face, :2], points[face, 2]
        pixels = triangle_pixels(xy, frame_shape)
        if pixels is not None:
            y, x, weights = pixels
            depth_buffer[y, x] = np.minimum(depth_buffer[y, x], 1 / (weights @ (1 / depth)))

    shape = (ATLAS_SIZE, ATLAS_SIZE * 2)
    atlas_xy = np.full((*shape, 2), -1, np.float32)
    for face in faces:
        pixels = triangle_pixels(uv[face], shape)
        if pixels is not None:
            y, x, weights = pixels
            depth = points[face, 2]
            pixel_depth = weights @ depth
            screen_xy = (weights @ (points[face, :2] * depth[:, None])) / pixel_depth[:, None]
            sx, sy = np.rint(screen_xy).astype(int).T
            sx = np.clip(sx, 0, frame_shape[1] - 1)
            sy = np.clip(sy, 0, frame_shape[0] - 1)
            visible = np.abs(pixel_depth - depth_buffer[sy, sx]) < .003
            atlas_xy[y[visible], x[visible]] = screen_xy[visible]
    return atlas_xy


def feathered_mask(rgb, points):
    mask = np.zeros(rgb.shape[:2], np.uint8)
    points = np.rint(points).astype(np.int32)
    cv2.fillPoly(mask, [points[OVAL]], 1)
    # Fade across the outer cheek, but keep detail up to the moving lid and lip edges.
    edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outer = np.clip((edge - 6) / 35, 0, 1)
    outer = outer * outer * (3 - 2 * outer)
    cv2.fillPoly(mask, [points[region] for region in (*EYES, MOUTH)], 0)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    feather = outer * np.clip((distance - 1) / 5, 0, 1)

    # Hair crosses the forehead in both images. Keep it out of the skin layer.
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rows = np.arange(len(mask))[:, None]
    above_brows = rows < points[[105, 334], 1].mean()
    columns = np.arange(mask.shape[1])
    outer_face = (columns < points[33, 0]) | (columns > points[263, 0])
    red_minus_blue = rgb[..., 0].astype(np.float32) - rgb[..., 2]
    edge_hair = outer_face & (grey < 130) & (red_minus_blue < 29)
    streak = (rows < points[[33, 263], 1].mean()) & (red_minus_blue > 90) & (rgb[..., 1] < 125)
    fringe = (above_brows & (grey < 65)) | streak
    hair = cv2.dilate((fringe | edge_hair).astype(np.uint8), np.ones((9, 9), np.uint8))
    return feather * (1 - cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 4))


def sample(image, xy):
    return cv2.remap(image.astype(np.float32), xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)


def bake(render_path, projection_path, output):
    reference = read_rgb(PIPELINE / "crop_front.png")
    render = read_rgb(render_path)
    mesh = json.loads(projection_path.read_text())
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(PIPELINE / "face_landmarker.task")),
        min_face_detection_confidence=.2,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        target_points = landmarks(detector, render)
        source_points = landmarks(detector, reference)

    atlas_xy = project_atlas(mesh, render.shape[:2])
    # Matching landmark triangles give the same surface point a UV in the source photo.
    to_photo = LinearNDInterpolator(target_points, source_points, fill_value=-1)
    photo_xy = to_photo(atlas_xy).astype(np.float32)
    source_mask = sample(feathered_mask(reference, source_points), photo_xy)
    target_mask = sample(feathered_mask(render, target_points), atlas_xy)
    opacity = np.minimum(source_mask, target_mask)

    skin = cv2.resize(read_rgb(ASSETS / "skin.jpg"), (2 * ATLAS_SIZE, ATLAS_SIZE),
                      interpolation=cv2.INTER_AREA).astype(np.float32)
    photo = sample(reference, photo_xy)
    baseline = sample(cv2.GaussianBlur(render, (0, 0), 1), atlas_xy)
    # Use the baseline to estimate the albedo correction under the capture lights.
    # The material still reacts to the scene lighting and follows the animated rig.
    correction = np.clip((photo + 12) / (baseline + 12), .42, 1.5)
    # The source portrait has deep shadows at the outer cheeks. Limit their
    # contribution where the model's own lighting already shades the face.
    face_center = target_points[[33, 263], 0].mean()
    eye_span = abs(target_points[263, 0] - target_points[33, 0])
    cheeks = np.clip((abs(atlas_xy[..., 0] - face_center) / eye_span - .38) / .22, 0, 1)
    correction = np.maximum(correction, .42 + .47 * cheeks[..., None])
    rgb = np.clip(skin * correction ** .9, 0, 255)
    alpha = np.rint(opacity * 255).astype(np.uint8)
    distance, nearest = distance_transform_edt(alpha == 0, return_indices=True)
    padding = (alpha == 0) & (distance <= 8)
    rgb[padding] = rgb[tuple(nearest[:, padding])]
    rgb[distance > 8] = 0
    rgba = np.dstack((np.rint(rgb).astype(np.uint8), alpha))
    if not cv2.imwrite(str(output), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)):
        raise OSError(f"Cannot save {output}")
    print(f"Saved {output} with {np.count_nonzero(alpha):,} photo texels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path, help="Baseline image from tests/render.mjs")
    parser.add_argument("projection", type=Path, help="JSON from --face-projection")
    parser.add_argument("--output", type=Path, default=ASSETS / "photo-face.png")
    args = parser.parse_args()
    bake(args.render, args.projection, args.output)
