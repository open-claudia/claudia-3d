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
TUNED = PIPELINE.parent / "scoring" / "tuned_skin.json"   # written by scoring/tune_skin.py
ATLAS_SIZE = 1024
BROAD_HUE = .5     # 0 keeps the photo's own broad tint, 1 the plain skin tone; always 1 at the outer cheeks
SHADE_FLOOR = .6   # darkest broad shading kept, against the plain skin tone
EVEN = .9          # how much of the portrait's remaining broad light to take out of the plain skin
EVEN_CENTER = 0    # share of that on the front plane of the face, whose modelling carries her likeness
EVEN_WIDTH = 14    # and how broad that is, in texels
CHEEK_FLOOR = .97  # the same at the outer cheeks, which the side view shows in full light
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109]
EYES = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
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


def blurred(image, valid, sigma):
    """Gaussian blur that ignores texels outside the photo layer."""
    weight = valid.astype(np.float32)
    total = cv2.GaussianBlur(weight, (0, 0), sigma)
    smooth = cv2.GaussianBlur(image.astype(np.float32) * weight[..., None], (0, 0), sigma)
    return smooth / np.maximum(total, .01)[..., None], np.clip(total / .3, 0, 1)


def head_mesh():
    """Rest positions, texture coordinates and triangles of the head, from the built model."""
    arrays = json.loads((ASSETS / "claudia.json").read_text())["arrays"]
    data = (ASSETS / "claudia.bin").read_bytes()
    points, uv, faces = (np.frombuffer(data, kind, arrays[name][1], arrays[name][0]) for name, kind in
                         (("h_skin.p", np.float32), ("h_skin.uv", np.float32), ("h_skin.i", np.uint32)))
    return points.reshape(-1, 3), uv.reshape(-1, 2), faces.reshape(-1, 3)


def rest_atlas():
    """The rest-pose position of every head texel. Texels just off the charts take their nearest neighbour's."""
    points, uv, faces = head_mesh()
    uv = (uv * [1, -1] + [0, 1]) * ATLAS_SIZE - .5
    atlas = np.full((ATLAS_SIZE, ATLAS_SIZE * 2, 3), np.nan, np.float32)
    for face in faces:
        pixels = triangle_pixels(uv[face], atlas.shape[:2])
        if pixels is not None:
            y, x, weights = pixels
            atlas[y, x] = weights @ points[face]
    near = distance_transform_edt(np.isnan(atlas[..., 0]), return_distances=False, return_indices=True)
    return atlas[tuple(near)]


def spread(points, centers, width):
    """Smooth weights of the tuner's control points. They lie on one side of the head and mirror to the other,
    and work in 3D, so the tone runs across the texture's seams without a step."""
    folded = np.array(points, np.float32)
    folded[:, 0] = np.abs(folded[:, 0])
    distance = ((folded[:, None] - np.asarray(centers, np.float32)) ** 2).sum(axis=-1)
    distance -= distance.min(axis=1, keepdims=True)
    weights = np.exp(-distance / (2 * width ** 2))
    return weights / weights.sum(axis=1, keepdims=True)


def to_linear(rgb):
    c = np.clip(np.asarray(rgb, np.float32) / 255, 0, 1)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def to_srgb(linear):
    c = np.clip(linear, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055) * 255


def balance(rgb, atlas, tuned):
    """Apply the tone fitted to the front, three-quarter and side photos. It only holds
    broad colour, so freckles, pores, brows and lips keep their contrast."""
    flat, out = atlas.reshape(-1, 3), np.empty((atlas.shape[0] * atlas.shape[1], 3), np.float32)
    gains = np.asarray(tuned["gain"], np.float32)
    for start in range(0, len(flat), 65536):
        part = slice(start, start + 65536)
        out[part] = np.exp(spread(flat[part], tuned["centers"], tuned["width"]) @ gains)
    return to_srgb(to_linear(rgb) * out.reshape(rgb.shape))


def save(rgb, output):
    rgb = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    if not cv2.imwrite(str(output), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot save {output}")


def bake(render_path, projection_path, output, tuned=None):
    """Returns the untuned layer, which the skin tuner starts from."""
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
    # The flash photo is cooler than the painted skin, so its broad shading left
    # grey-green patches beside the nose and on the cheeks in side view. Keep the
    # fine colour (freckles, pores), lips, eyes and brows, and even out the rest.
    features = np.zeros(render.shape[:2], np.uint8)
    for region in (LIPS, *EYES, *BROWS):
        cv2.fillPoly(features, [np.rint(target_points[region]).astype(np.int32)], 1)
    features = cv2.GaussianBlur(cv2.dilate(features, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 5)
    # Skin just out of the front camera's sight takes its nearest visible neighbour's values.
    past, near = distance_transform_edt(atlas_xy[..., 0] < 0, return_indices=True)
    seen = atlas_xy[tuple(near)]
    cheeks = np.where(past > 0, 1, cheeks)
    plain = (1 - np.clip(sample(features, seen) * 1.6, 0, 1)) * np.clip((90 - past) / 50, 0, 1)
    plain *= np.clip((.80 - abs(seen[..., 0] - face_center) / eye_span) / .08, 0, 1)   # leave the ears alone
    layered = skin * correction ** .9
    height = seen[..., 1] / render.shape[0]
    # Stay off the dark scalp and the pale backdrop between the charts, which would bleed over the seams.
    outside = ((skin.min(axis=-1) < 45) | (skin[..., 1] > 165)).astype(np.uint8)
    outside = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    clean = plain * (1 - cv2.GaussianBlur(cv2.dilate(outside, np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 4))
    painted = clean > .9
    tone = np.median(skin[painted & (cheeks > .9)], axis=0)
    def settle(image, weight):
        broad, known = blurred(image, painted, 9)
        weight = weight * known   # no correction where there is no nearby skin to judge by
        light = np.maximum((broad / tone) @ [.30, .59, .11], SHADE_FLOOR + (CHEEK_FLOOR - SHADE_FLOOR) * cheeks)[..., None]
        return image * (tone * light / np.maximum(broad, 1)) ** ((BROAD_HUE + (1 - BROAD_HUE) * cheeks) * weight)[..., None]
    layered = settle(layered, clean)
    # The painted skin carries the same tint past the edge of the photo layer.
    repaired = settle(skin, clean)
    drift = np.abs(repaired - skin).max(axis=-1) * clean
    repair = cv2.GaussianBlur(np.clip(drift / 5, 0, 1).astype(np.float32), (0, 0), 6) * clean
    repair *= np.clip((height - target_points[[33, 263], 1].mean() / render.shape[0]) / .03, 0, 1)
    cover = 1 - (1 - opacity) * (1 - repair)
    share = (opacity / np.maximum(cover, 1e-4))[..., None]
    rgb = np.clip(layered * share + repaired * (1 - share), 0, 255)
    # Cover the whole head rather than fading out to the painted skin in the page: the fade ran down
    # the cheek and jaw, where the two tones met in plain view from three-quarters and the side.
    whole = to_srgb(to_linear(rgb) * cover[..., None] + to_linear(skin) * (1 - cover[..., None]))
    # What is left of the portrait's own light, mostly the shade on its outer cheeks, is broad
    # and belongs to the front view alone. Take it out; the tuner puts back what every view shares.
    broad, known = blurred(whole, painted, EVEN_WIDTH)
    whole *= (tone / np.maximum(broad, 1)) ** (EVEN * (EVEN_CENTER + (1 - EVEN_CENTER) * cheeks) * clean * known)[..., None]
    if tuned:
        save(balance(whole, rest_atlas(), tuned), output)
        print(f"Saved {output}")
    return whole


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path, help="Baseline image from tests/render.mjs")
    parser.add_argument("projection", type=Path, help="JSON from --face-projection")
    parser.add_argument("--output", type=Path, default=ASSETS / "photo-face.png")
    parser.add_argument("--tuned", type=Path, default=TUNED, help="Skin tone from scoring/tune_skin.py")
    args = parser.parse_args()
    bake(args.render, args.projection, args.output, json.loads(args.tuned.read_text()))





