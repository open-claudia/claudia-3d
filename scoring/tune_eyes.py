"""Programmatic eye tuner for Claudia 3D (photoFace mode).

Drives a persistent headless WebGPU Chromium worker (scoring/eye_render_worker.mjs),
evaluates candidate eye parameters directly against pipeline/crop_front.png pixels
across iris, sclera, eyelid rim, lashes and nose-guard regions, and keeps only
verified improvements.

Usage:
    .venv/bin/python scoring/tune_eyes.py
    .venv/bin/python scoring/tune_eyes.py --rounds 3 --out scoring/tuned_eyes.json
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIPE = ROOT / "pipeline"
WORKER = HERE / "eye_render_worker.mjs"

# Crop covering both eyes, brows bottom, lashes and nose bridge (width multiple of 64).
CROP = (256, 384, 384, 144)

EYE_POLYS = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
]
IRIS_IDX = [[468, 469, 470, 471, 472], [473, 474, 475, 476, 477]]
EYE_LM = [33, 160, 159, 158, 133, 153, 145, 144, 263, 387, 386, 385, 362, 380, 374, 373]


# Parameter specs: name -> (lo, hi, initial_step)
PARAM_SPECS: dict[str, tuple[float, float, float]] = {
    # Gaze & alignment
    "gazePitchL": (-0.06, 0.24, 0.025),
    "gazePitchR": (-0.06, 0.24, 0.025),
    "gazeYawL": (-0.18, 0.22, 0.025),
    "gazeYawR": (-0.18, 0.22, 0.025),
    # Eyelid geometry & openness (conservative anatomical bounds so blinking stays clean)
    "openL": (-0.34, 0.08, 0.04),
    "openR": (-0.34, 0.08, 0.04),
    "innerShiftL": (-0.0038, 0.0015, 0.0005),
    "innerShiftR": (-0.0015, 0.0038, 0.0005),
    "outerShiftL": (-0.0005, 0.0040, 0.0005),
    "outerShiftR": (-0.0005, 0.0040, 0.0005),
    "lowerDropL": (-0.0010, 0.0030, 0.0004),
    "lowerDropR": (-0.0010, 0.0030, 0.0004),
    "lowerZ": (-0.0005, 0.0035, 0.0004),
    "upperDropL": (-0.0015, 0.0028, 0.0004),
    "upperDropR": (-0.0015, 0.0028, 0.0004),
    # Iris & pupil (physically grounded bounds so pupil stays dark and iris keeps fiber contrast)
    "irisRadius": (0.39, 0.50, 0.015),
    "irisEdgeOut": (1.00, 1.18, 0.03),
    "irisEdgeIn": (0.82, 0.98, 0.03),
    "irisBaseR": (0.12, 0.42, 0.05),
    "irisBaseG": (0.18, 0.52, 0.05),
    "irisBaseB": (0.24, 0.62, 0.05),
    "irisLightR": (0.28, 0.68, 0.06),
    "irisLightG": (0.38, 0.78, 0.06),
    "irisLightB": (0.48, 0.92, 0.06),
    "irisRingR": (0.04, 0.24, 0.04),
    "irisRingG": (0.08, 0.30, 0.04),
    "irisRingB": (0.12, 0.40, 0.04),
    "irisRingStart": (0.64, 0.92, 0.04),
    "irisFiberLo": (0.18, 0.52, 0.05),
    "irisFiberHi": (0.58, 0.92, 0.05),
    "irisLowerGlow": (-0.15, 0.65, 0.10),
    "pupilR": (0.01, 0.09, 0.02),
    "pupilG": (0.01, 0.09, 0.02),
    "pupilB": (0.01, 0.10, 0.02),
    "pupilOut": (0.36, 0.52, 0.03),
    "pupilIn": (0.24, 0.40, 0.03),
    # Sclera & eyeball shading
    "scleraBaseR": (0.50, 0.95, 0.06),
    "scleraBaseG": (0.50, 0.95, 0.06),
    "scleraBaseB": (0.50, 0.95, 0.06),
    "scleraCornerR": (0.38, 0.88, 0.06),
    "scleraCornerG": (0.26, 0.76, 0.06),
    "scleraCornerB": (0.24, 0.74, 0.06),
    "scleraCornerLo": (0.30, 0.75, 0.06),
    "eyeTintR": (0.65, 1.15, 0.06),
    "eyeTintG": (0.65, 1.15, 0.06),
    "eyeTintB": (0.65, 1.15, 0.06),
    "eyeCornerLo": (0.22, 0.70, 0.06),
    "eyeCornerDark": (0.05, 0.82, 0.08),
    "eyeLidShadowLo": (-0.58, -0.05, 0.06),
    "eyeLidShadowHi": (0.04, 0.40, 0.05),
    "eyeLidShadow": (0.05, 0.72, 0.07),
    "eyeTopShadowLo": (-0.08, 0.18, 0.04),
    "eyeTopShadowHi": (0.10, 0.42, 0.05),
    "eyeTopShadow": (0.00, 0.62, 0.07),
    "eyeClearcoat": (0.22, 0.95, 0.12),
    "eyeSpec": (0.22, 0.85, 0.10),
    "eyeRoughness": (0.08, 0.38, 0.05),
    "tearOpacity": (0.01, 0.16, 0.025),
    # Eyelid skin shading (kept tight to lid margin; no smoky eyeshadow spill)
    "cornerXScale": (1.32, 1.58, 0.03),
    "cornerYOff": (-0.004, 0.005, 0.0012),
    "cornerRadOut": (0.008, 0.017, 0.002),
    "cornerRadIn": (0.001, 0.007, 0.0012),
    "cornerDark": (0.00, 0.46, 0.07),
    "rimYOff": (0.0035, 0.009, 0.0007),
    "rimCurve": (6.0, 28.0, 3.0),
    "rimWidthOut": (0.0016, 0.0045, 0.0005),
    "rimWidthIn": (0.0004, 0.0018, 0.00025),
    "rimStrength": (0.00, 0.65, 0.07),
    "ductX": (0.011, 0.017, 0.001),
    "ductY": (0.000, 0.006, 0.001),
    "ductStrength": (0.00, 0.75, 0.07),
    "rimInwardHi": (0.016, 0.020, 0.0008),
    "rimInwardLo": (0.011, 0.015, 0.0008),
    "rimTintR": (0.48, 1.25, 0.07),
    "rimTintG": (0.42, 1.15, 0.07),
    "rimTintB": (0.42, 1.15, 0.07),
    "upperLinerY": (0.0035, 0.0085, 0.0007),
    "upperLinerCurve": (10.0, 32.0, 3.0),
    "upperLinerWidth": (0.0010, 0.0028, 0.00035),
    "upperLinerDark": (0.00, 0.48, 0.07),
    "upperLinerOuterBias": (0.15, 0.95, 0.12),
    # Lashes (kept crisp, dark, individual strands)
    "lashR": (0.03, 0.12, 0.02),
    "lashG": (0.02, 0.11, 0.02),
    "lashB": (0.02, 0.11, 0.02),
    "lashDensityUpper": (48.0, 105.0, 7.0),
    "lashDensityLower": (32.0, 72.0, 5.0),
    "lashLowerWarp": (0.05, 0.75, 0.09),
    "lashWidthRoot": (0.14, 0.25, 0.02),
    "lashWidthTip": (0.025, 0.08, 0.012),
    "lashLowerWidthScale": (0.45, 0.85, 0.08),
    "lashLowerTipScale": (0.85, 1.95, 0.14),
    "lashLowerAlpha": (0.24, 0.55, 0.06),
    "lashAlpha": (0.48, 0.88, 0.06),
    "lashRndLo": (0.00, 0.35, 0.04),
    "lashRndHi": (0.28, 0.85, 0.06),
    "lashLowerDuctLo": (0.015, 0.028, 0.002),
    "lashLowerDuctHi": (0.025, 0.040, 0.0025),
    "lashLowerCutHi": (0.68, 1.05, 0.06),
    "lashLowerCutLo": (0.18, 0.58, 0.06),
    "lashLowerStrandVar": (0.12, 0.60, 0.06),
    "lashCurlUpper": (0.000, 0.0075, 0.0009),
    "lashCurlLower": (-0.0045, 0.0005, 0.0007),
}


STAGES = [
    (
        "gaze_and_iris_alignment",
        [
            "gazePitchL", "gazePitchR", "gazeYawL", "gazeYawR", "irisRadius",
            "openL", "openR", "upperDropL", "upperDropR", "lowerDropL", "lowerDropR",
            "outerShiftL", "outerShiftR", "innerShiftL", "innerShiftR", "lowerZ",
        ],
    ),
    (
        "iris_pupil_sclera",
        [
            "pupilOut", "pupilIn", "pupilR", "pupilG", "pupilB",
            "irisBaseR", "irisBaseG", "irisBaseB",
            "irisLightR", "irisLightG", "irisLightB",
            "irisRingR", "irisRingG", "irisRingB",
            "irisRingStart", "irisFiberLo", "irisFiberHi", "irisLowerGlow",
            "irisEdgeOut", "irisEdgeIn",
            "scleraBaseR", "scleraBaseG", "scleraBaseB",
            "scleraCornerR", "scleraCornerG", "scleraCornerB", "scleraCornerLo",
            "eyeTintR", "eyeTintG", "eyeTintB",
            "eyeCornerLo", "eyeCornerDark",
            "eyeLidShadowLo", "eyeLidShadowHi", "eyeLidShadow",
            "eyeTopShadowLo", "eyeTopShadowHi", "eyeTopShadow",
            "eyeClearcoat", "eyeSpec", "eyeRoughness", "tearOpacity",
        ],
    ),
    (
        "eyelid_skin_shading",
        [
            "upperLinerDark", "upperLinerY", "upperLinerCurve", "upperLinerWidth", "upperLinerOuterBias",
            "cornerDark", "cornerXScale", "cornerYOff", "cornerRadOut", "cornerRadIn",
            "rimStrength", "ductStrength", "rimTintR", "rimTintG", "rimTintB",
            "rimYOff", "rimCurve", "rimWidthOut", "rimWidthIn",
            "ductX", "ductY", "rimInwardHi", "rimInwardLo",
        ],
    ),
    (
        "lashes",
        [
            "lashAlpha", "lashLowerAlpha", "lashLowerWidthScale", "lashWidthRoot", "lashWidthTip",
            "lashR", "lashG", "lashB",
            "lashDensityUpper", "lashDensityLower", "lashLowerWarp",
            "lashLowerTipScale", "lashLowerCutHi", "lashLowerCutLo", "lashLowerStrandVar",
            "lashLowerDuctLo", "lashLowerDuctHi", "lashRndLo", "lashRndHi",
            "lashCurlUpper", "lashCurlLower",
        ],
    ),
]


COUPLED_GROUPS = [
    ("pupil_color", ["pupilR", "pupilG", "pupilB"]),
    ("iris_base_color", ["irisBaseR", "irisBaseG", "irisBaseB"]),
    ("iris_light_color", ["irisLightR", "irisLightG", "irisLightB"]),
    ("iris_ring_color", ["irisRingR", "irisRingG", "irisRingB"]),
    ("sclera_base_color", ["scleraBaseR", "scleraBaseG", "scleraBaseB"]),
    ("sclera_corner_color", ["scleraCornerR", "scleraCornerG", "scleraCornerB"]),
    ("eye_tint", ["eyeTintR", "eyeTintG", "eyeTintB"]),
    ("rim_tint", ["rimTintR", "rimTintG", "rimTintB"]),
    ("lash_color", ["lashR", "lashG", "lashB"]),
    ("gaze_L", ["gazePitchL", "gazeYawL"]),
    ("gaze_R", ["gazePitchR", "gazeYawR"]),
]


def clamp_params(p: dict[str, float]) -> dict[str, float]:
    out = dict(p)
    for k, (lo, hi, _) in PARAM_SPECS.items():
        if k in out:
            out[k] = float(np.clip(out[k], lo, hi))
    # Enforce ordering invariants so smoothstep ranges never invert.
    pairs = [
        ("irisEdgeIn", "irisEdgeOut", 0.02),
        ("pupilIn", "pupilOut", 0.02),
        ("irisFiberLo", "irisFiberHi", 0.05),
        ("eyeLidShadowLo", "eyeLidShadowHi", 0.05),
        ("eyeTopShadowLo", "eyeTopShadowHi", 0.03),
        ("cornerRadIn", "cornerRadOut", 0.002),
        ("rimWidthIn", "rimWidthOut", 0.0005),
        ("rimInwardLo", "rimInwardHi", 0.002),
        ("lashRndLo", "lashRndHi", 0.05),
        ("lashLowerDuctLo", "lashLowerDuctHi", 0.003),
        ("lashLowerCutLo", "lashLowerCutHi", 0.05),
        ("lashWidthTip", "lashWidthRoot", 0.02),
    ]
    for lo_k, hi_k, gap in pairs:
        if out[lo_k] > out[hi_k] - gap:
            mid = 0.5 * (out[lo_k] + out[hi_k])
            lo_min, lo_max, _ = PARAM_SPECS[lo_k]
            hi_min, hi_max, _ = PARAM_SPECS[hi_k]
            out[lo_k] = float(np.clip(mid - 0.5 * gap, lo_min, lo_max))
            out[hi_k] = float(np.clip(out[lo_k] + gap, hi_min, hi_max))
    return out


class RenderWorker:
    def __init__(self, crop=CROP):
        self.crop = crop
        crop_str = ",".join(map(str, crop))
        self.proc = subprocess.Popen(
            ["node", str(WORKER), f"--crop={crop_str}"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Render worker failed to start:\n{err}")
        hello = json.loads(line)
        if not hello.get("ready"):
            raise RuntimeError(f"Unexpected worker greeting: {hello}")
        if hello.get("errors"):
            raise RuntimeError(f"Page errors in worker: {hello['errors']}")
        self.defaults: dict[str, float] = hello["defaults"]
        self.evals = 0

    def _call(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Render worker exited unexpectedly:\n{err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Worker error: {resp}")
        return resp

    def eval_crop(self, params: dict[str, float]) -> np.ndarray:
        self.evals += 1
        resp = self._call({"cmd": "eval", "params": params})
        raw = base64.b64decode(resp["b64"])
        return np.frombuffer(raw, dtype=np.uint8).reshape(resp["h"], resp["w"], 3)

    def render_full(self, params: dict[str, float], out: Path, blink: float = 0.0) -> Path:
        self._call({"cmd": "full", "params": params, "out": str(out), "blink": blink})
        return out

    def close(self):
        try:
            self._call({"cmd": "quit"})
        except Exception:
            pass
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)


class EyeEvaluator:
    def __init__(self, crop=CROP):
        self.cx, self.cy, self.cw, self.ch = crop
        ref_bgr = cv2.imread(str(PIPE / "crop_front.png"))
        if ref_bgr is None:
            raise FileNotFoundError(PIPE / "crop_front.png")
        ref_bgr = cv2.resize(ref_bgr, (900, 1123), interpolation=cv2.INTER_AREA)
        self.ref_full_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
        self.ref_crop = self.ref_full_rgb[self.cy:self.cy + self.ch, self.cx:self.cx + self.cw].astype(np.float32)

        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(PIPE / "face_landmarker.task")),
            min_face_detection_confidence=0.2,
        )
        self.marker = mp_vision.FaceLandmarker.create_from_options(options)
        self.ref_lm = self._landmarks(self.ref_full_rgb)
        self.ref_lm_crop = self.ref_lm - np.array([self.cx, self.cy], dtype=np.float32)

        # Build masks in crop coordinates.
        h, w = self.ch, self.cw
        eye_open = np.zeros((h, w), np.uint8)
        for poly in EYE_POLYS:
            cv2.fillPoly(eye_open, [np.rint(self.ref_lm_crop[poly]).astype(np.int32)], 1)

        iris = np.zeros((h, w), np.uint8)
        for idx in IRIS_IDX:
            c = self.ref_lm_crop[idx[0]]
            r = np.linalg.norm(self.ref_lm_crop[idx[1:]] - c, axis=1).mean()
            cv2.circle(iris, tuple(np.rint(c).astype(int)), int(round(r)), 1, -1)
        iris = iris & eye_open
        sclera = eye_open & (1 - iris)

        k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 15))
        k_lid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 29))
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 39))
        tight_rim = cv2.dilate(eye_open, k_tight) & (1 - eye_open)
        eyelids = cv2.dilate(eye_open, k_lid) & (1 - eye_open)
        outer_lashes = eyelids & (1 - tight_rim)
        eye_all = cv2.dilate(eye_open, k_lid)

        # Nose-bridge and lower-cheek guard outside the eye region to prevent shading spill.
        nose_guard = np.zeros((h, w), np.uint8)
        nose_guard[20:h - 10, w // 2 - 48:w // 2 + 48] = 1
        nose_guard = nose_guard & (1 - cv2.dilate(eye_open, k_outer))

        self.masks = {
            "eye_open": eye_open > 0,
            "iris": iris > 0,
            "sclera": sclera > 0,
            "tight_rim": tight_rim > 0,
            "outer_lashes": outer_lashes > 0,
            "eyelids_lashes": eyelids > 0,
            "eye_all": eye_all > 0,
            "nose_guard": nose_guard > 0,
        }
        # Precompute reference gradient magnitude on eye_open | tight_rim for crisp edge alignment.
        ref_gray = cv2.cvtColor(self.ref_crop.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        self.ref_gx, self.ref_gy = gx, gy
        self.edge_mask = (eye_open | tight_rim) > 0

        # Precompute per-pixel loss weight map for super-fast objective evaluation.
        wmap = np.zeros((h, w), np.float32)
        wmap[self.masks["iris"]] = 1.60
        wmap[self.masks["sclera"]] = 1.35
        wmap[self.masks["tight_rim"]] = 1.45
        wmap[self.masks["outer_lashes"]] = 0.85
        wmap[self.masks["nose_guard"]] = 0.45
        self.wmap = wmap / wmap.sum()

        # Precompute reference Lab and contrast/detail statistics (prevents L1/L2 blurring of pupils, catchlights & lashes).
        self.ref_lab = cv2.cvtColor(self.ref_crop.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        self.ref_gmag = np.hypot(gx, gy)
        self.ref_stats = {}
        self.quantiles = np.array([5, 15, 35, 50, 75, 92, 98], dtype=np.float32)
        for name in ("iris", "sclera", "eyelids_lashes"):
            m = self.masks[name]
            self.ref_stats[name] = {
                "q": np.percentile(ref_gray[m], self.quantiles),
                "gmean": float(self.ref_gmag[m].mean()),
                "gstd": float(self.ref_gmag[m].std()),
            }

    def _landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        res = self.marker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None
        return np.array([[p.x * rgb.shape[1], p.y * rgb.shape[0]] for p in res.face_landmarks[0]], dtype=np.float32)

    def metrics(self, crop_rgb: np.ndarray) -> dict[str, float]:
        ren = crop_rgb.astype(np.float32)
        abs_diff = np.abs(ren - self.ref_crop).mean(axis=2)

        # Weighted RGB L1 + mild L2
        l1 = float((abs_diff * self.wmap).sum())
        l2 = float(np.sqrt(((abs_diff ** 2) * self.wmap).sum()))

        # Lab delta for hue fidelity
        ren_lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        dlab = np.linalg.norm(ren_lab - self.ref_lab, axis=2)
        lab_err = float((dlab * self.wmap).sum())

        # Gradient alignment + contrast/sharpness distribution matching
        ren_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(ren_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ren_gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        grad_err = float(np.hypot(gx - self.ref_gx, gy - self.ref_gy)[self.edge_mask].mean()) / 8.0

        # Distribution & sharpness matching: preserves dark pupils, bright catchlights, crisp lashes
        dist_err = 0.0
        sharp_err = 0.0
        for name, wt in (("iris", 0.50), ("sclera", 0.20), ("eyelids_lashes", 0.30)):
            m = self.masks[name]
            ref_s = self.ref_stats[name]
            q_diff = float(np.abs(np.percentile(ren_gray[m], self.quantiles) - ref_s["q"]).mean())
            g_diff = (abs(float(gmag[m].mean()) - ref_s["gmean"]) + 0.5 * abs(float(gmag[m].std()) - ref_s["gstd"])) / 6.0
            dist_err += wt * q_diff
            sharp_err += wt * g_diff

        loss = 0.45 * l1 + 0.16 * l2 + 0.11 * lab_err + 0.06 * grad_err + 0.14 * dist_err + 0.08 * sharp_err

        out = {"loss": loss, "weighted_l1": l1, "lab_err": lab_err, "grad_err": grad_err, "dist_err": dist_err, "sharp_err": sharp_err}
        for name in ("eye_open", "iris", "sclera", "tight_rim", "eyelids_lashes", "eye_all", "nose_guard"):
            v = abs_diff[self.masks[name]]
            out[name] = float(v.mean())
            out[f"{name}_w10"] = float((v <= 10.0).mean() * 100.0)
        return out

    def full_score(self, render_path: Path) -> dict[str, float]:
        """Run SFace similarity and MediaPipe landmark scoring on a full 900x1123 render."""
        WIDTH = 450
        finder = cv2.FaceDetectorYN.create(str(HERE / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6)
        reader = cv2.FaceRecognizerSF.create(str(HERE / "face_recognition_sface_2021dec.onnx"), "")

        def read_w(p: Path):
            m = cv2.imread(str(p))
            return cv2.resize(m, (WIDTH, int(m.shape[0] * WIDTH / m.shape[1])), interpolation=cv2.INTER_AREA)

        def feat(m):
            finder.setInputSize(m.shape[1::-1])
            _, faces = finder.detect(m)
            if faces is None:
                return None
            return reader.feature(reader.alignCrop(m, max(faces, key=lambda f: f[2] * f[3]))).copy()

        def fitted(b, a):
            p, q = b - b.mean(0), a - a.mean(0)
            u, e, v = np.linalg.svd(q.T @ p)
            g = np.array([1, np.sign(np.linalg.det(u @ v))])
            return (e * g).sum() / (p ** 2).sum() * p @ (u @ np.diag(g) @ v).T + a.mean(0)

        ref_m = read_w(PIPE / "crop_front.png")
        ren_m = read_w(render_path)
        sim = float(reader.match(feat(ref_m), feat(ren_m), cv2.FaceRecognizerSF_FR_COSINE))

        ref_k = self._landmarks(cv2.cvtColor(ref_m, cv2.COLOR_BGR2RGB))
        ren_k = self._landmarks(cv2.cvtColor(ren_m, cv2.COLOR_BGR2RGB))
        eyes_dist = float(np.linalg.norm(ref_k[468] - ref_k[473]))
        err = np.linalg.norm(fitted(ren_k, ref_k) - ref_k, axis=1) / eyes_dist * 100.0

        # Also check raw unaligned iris & eye corner pixel diffs at full 900x1123 resolution.
        ren_full = cv2.cvtColor(cv2.imread(str(render_path)), cv2.COLOR_BGR2RGB)
        ren_lm = self._landmarks(ren_full)
        iris_px_err = float(0.5 * (
            np.linalg.norm(ren_lm[468] - self.ref_lm[468]) +
            np.linalg.norm(ren_lm[473] - self.ref_lm[473])
        ))
        eye_px_err = float(np.linalg.norm(ren_lm[EYE_LM] - self.ref_lm[EYE_LM], axis=1).mean())
        return {
            "sface": sim,
            "lm_all_pct": float(err[:468].mean()),
            "lm_eyes_pct": float(err[EYE_LM].mean()),
            "iris_center_px": iris_px_err,
            "eye_contour_px": eye_px_err,
        }


def coordinate_pattern_search(
    worker: RenderWorker,
    evaluator: EyeEvaluator,
    params: dict[str, float],
    keys: list[str],
    step_scale: float = 1.0,
    min_scale: float = 0.12,
    max_passes: int = 4,
    coupled_groups: list[tuple[str, list[str]]] | None = None,
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    """Adaptive multi-scale coordinate & group pattern search. Monotonically keeps improvements."""
    best = clamp_params(params)
    best_crop = worker.eval_crop(best)
    best_m = evaluator.metrics(best_crop)
    steps = {k: PARAM_SPECS[k][2] * step_scale for k in keys}
    min_steps = {k: PARAM_SPECS[k][2] * min_scale for k in keys}

    for p_idx in range(max_passes):
        improved_any = False
        prev_best = dict(best)

        # Single-coordinate probes with momentum expansion.
        for k in keys:
            s = steps[k]
            if s < min_steps[k]:
                continue
            improved_k = False
            for direction in (1.0, -1.0):
                cand = dict(best)
                cand[k] = best[k] + direction * s
                cand = clamp_params(cand)
                if abs(cand[k] - best[k]) < 1e-9:
                    continue
                crop = worker.eval_crop(cand)
                m = evaluator.metrics(crop)
                if m["loss"] < best_m["loss"] - 1e-4:
                    best, best_m, best_crop = cand, m, crop
                    improved_k = True
                    improved_any = True
                    # Try one accelerated step in the winning direction.
                    cand2 = dict(best)
                    cand2[k] = best[k] + direction * s * 1.35
                    cand2 = clamp_params(cand2)
                    if abs(cand2[k] - best[k]) > 1e-9:
                        crop2 = worker.eval_crop(cand2)
                        m2 = evaluator.metrics(crop2)
                        if m2["loss"] < best_m["loss"] - 1e-4:
                            best, best_m, best_crop = cand2, m2, crop2
                            steps[k] = min(steps[k] * 1.25, PARAM_SPECS[k][2] * 1.5)
                    break
            if not improved_k:
                steps[k] *= 0.5

        # Coupled group shift (e.g. brightness shift across RGB triplet together).
        if coupled_groups:
            key_set = set(keys)
            for _, grp in coupled_groups:
                if not all(k in key_set for k in grp):
                    continue
                if len(grp) == 3:
                    # Try shared brightness shift along (1,1,1)
                    s = np.mean([steps[k] for k in grp])
                    for direction in (1.0, -1.0):
                        cand = dict(best)
                        for k in grp:
                            cand[k] = best[k] + direction * s
                        cand = clamp_params(cand)
                        crop = worker.eval_crop(cand)
                        m = evaluator.metrics(crop)
                        if m["loss"] < best_m["loss"] - 1e-4:
                            best, best_m, best_crop = cand, m, crop
                            improved_any = True
                            break

        # Pattern extrapolation move along the pass's net displacement vector.
        if improved_any:
            cand = dict(best)
            moved = False
            for k in keys:
                delta = best[k] - prev_best[k]
                if abs(delta) > 1e-9:
                    cand[k] = best[k] + 0.75 * delta
                    moved = True
            if moved:
                cand = clamp_params(cand)
                crop = worker.eval_crop(cand)
                m = evaluator.metrics(crop)
                if m["loss"] < best_m["loss"] - 1e-4:
                    best, best_m, best_crop = cand, m, crop

        if not improved_any and all(steps[k] <= min_steps[k] * 1.05 for k in keys):
            break

    return best, best_m, best_crop


def make_comparison_sheet(
    ref_crop: np.ndarray,
    base_crop: np.ndarray,
    tuned_crop: np.ndarray,
    blink_full_path: Path,
    out_path: Path,
):
    """Save a crisp side-by-side comparison sheet: Portrait, Baseline, Tuned, Error Heatmaps, Blink check."""
    # Tight visual crop inside CROP (exclude outer padding so eyes fill width)
    x0, y0, x1, y1 = 18, 12, 366, 132
    ref = ref_crop[y0:y1, x0:x1].astype(np.uint8)
    base = base_crop[y0:y1, x0:x1].astype(np.uint8)
    tuned = tuned_crop[y0:y1, x0:x1].astype(np.uint8)

    # Upscale 3x with Lanczos for crisp viewing
    scale = 3
    W, H = ref.shape[1] * scale, ref.shape[0] * scale
    up = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)

    def heatmap(im):
        d = np.abs(im.astype(np.float32) - ref.astype(np.float32)).mean(axis=2)
        d_norm = np.clip(d / 60.0 * 255.0, 0, 255).astype(np.uint8)
        hm = cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO)
        return cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)

    blink_bgr = cv2.imread(str(blink_full_path))
    blink_rgb = cv2.cvtColor(blink_bgr, cv2.COLOR_BGR2RGB)
    bx0, by0 = CROP[0] + x0, CROP[1] + y0
    blink_crop = blink_rgb[by0:by0 + (y1 - y0), bx0:bx0 + (x1 - x0)]

    rows = [
        ("Portrait (reference)", up(ref)),
        ("Before tuning", up(base)),
        ("After programmatic eye tuning", up(tuned)),
        ("Pixel error before (left) vs after (right)  [0..60 RGB]", np.hstack([
            cv2.resize(heatmap(base), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST),
            cv2.resize(heatmap(tuned), (W - W // 2, H // 2), interpolation=cv2.INTER_NEAREST),
        ])),
        ("Blink check (tuned eyes closed)", cv2.resize(blink_crop, (W, H // 2), interpolation=cv2.INTER_CUBIC)),
    ]

    pad = 24
    label_h = 30
    total_h = pad + sum(label_h + im.shape[0] + 16 for _, im in rows)
    total_w = W + 2 * pad
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    y = pad
    for title, im in rows:
        cv2.putText(canvas, title, (pad, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 1, cv2.LINE_AA)
        y += label_h
        canvas[y:y + im.shape[0], pad:pad + im.shape[1]] = im
        y += im.shape[0] + 16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def format_metrics(tag: str, m: dict[str, float]) -> str:
    return (
        f"{tag:26s} | loss={m['loss']:6.2f} | eye={m['eye_open']:5.2f} "
        f"(iris={m['iris']:5.2f}, sclera={m['sclera']:5.2f}) | "
        f"rim={m['tight_rim']:5.2f} | lids={m['eyelids_lashes']:5.2f} | "
        f"all={m['eye_all']:5.2f} ({m['eye_all_w10']:4.1f}%<=10) | guard={m['nose_guard']:4.2f}"
    )


def apply_to_claudia_js(params: dict[str, float], js_path: Path = ROOT / "app" / "claudia.js"):
    """Update numeric values inside PHOTO_EYE_DEFAULTS in app/claudia.js in place."""
    src = js_path.read_text()
    m = re.search(r"(export const PHOTO_EYE_DEFAULTS = \{)(.*?)(\n\};)", src, re.S)
    if not m:
        raise RuntimeError(f"Could not find PHOTO_EYE_DEFAULTS block in {js_path}")
    body = m.group(2)
    for k, v in params.items():
        val = f"{round(float(v), 4):g}"
        body = re.sub(rf"(\b{re.escape(k)}\s*:\s*)([^,\n]+)", rf"\g<1>{val}", body)
    js_path.write_text(src[:m.start(2)] + body + src[m.end(2):])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2, help="Number of full multi-stage tuning rounds")
    parser.add_argument("--out", type=Path, default=HERE / "tuned_eyes.json", help="Where to save winning weights")
    parser.add_argument("--start", type=Path, default=None, help="Optional JSON weights to resume from")
    parser.add_argument("--report", type=Path, default=ROOT / "renders" / "eye-comparison.png")
    parser.add_argument("--render-out", type=Path, default=ROOT / "renders" / "photo-face-tuned.jpg")
    parser.add_argument("--apply", action="store_true", help="Write winning weights directly into app/claudia.js")
    args = parser.parse_args()

    t0 = time.time()
    evaluator = EyeEvaluator(CROP)
    worker = RenderWorker(CROP)
    try:
        base_params = dict(worker.defaults)
        if args.start and args.start.exists():
            base_params.update(json.loads(args.start.read_text()))

        base_crop = worker.eval_crop(base_params)
        base_m = evaluator.metrics(base_crop)
        print(format_metrics("baseline", base_m), flush=True)

        # Render full baseline for landmark/SFace comparison
        tmp_base = ROOT / "renders" / "_tuner_base.jpg"
        worker.render_full(base_params, tmp_base)
        base_full = evaluator.full_score(tmp_base)
        print(
            f"baseline full              | SFace={base_full['sface']:.3f} | "
            f"lm_all={base_full['lm_all_pct']:.2f}% | lm_eyes={base_full['lm_eyes_pct']:.2f}% | "
            f"iris_px={base_full['iris_center_px']:.2f} | contour_px={base_full['eye_contour_px']:.2f}",
            flush=True,
        )

        best = dict(base_params)
        best_m = dict(base_m)
        best_crop = base_crop

        for r in range(args.rounds):
            scale = 1.0 if r == 0 else 0.55 ** r
            print(f"\n--- Round {r + 1}/{args.rounds} (step scale {scale:.2f}) ---", flush=True)
            for stage_name, keys in STAGES:
                st = time.time()
                before_evals = worker.evals
                cand, cand_m, cand_crop = coordinate_pattern_search(
                    worker,
                    evaluator,
                    best,
                    keys,
                    step_scale=scale,
                    min_scale=0.08 * scale,
                    max_passes=4 if r == 0 else 3,
                    coupled_groups=COUPLED_GROUPS,
                )
                # Guard geometry stage against regressing eye landmarks noticeably.
                if stage_name == "gaze_and_iris_alignment":
                    tmp_chk = ROOT / "renders" / "_tuner_geo.jpg"
                    worker.render_full(cand, tmp_chk)
                    chk_full = evaluator.full_score(tmp_chk)
                    print(
                        f"  geo landmark check       | SFace={chk_full['sface']:.3f} | "
                        f"lm_eyes={chk_full['lm_eyes_pct']:.2f}% | "
                        f"iris_px={chk_full['iris_center_px']:.2f} | contour_px={chk_full['eye_contour_px']:.2f}",
                        flush=True,
                    )
                    tmp_chk.unlink(missing_ok=True)
                best, best_m, best_crop = cand, cand_m, cand_crop
                dt = time.time() - st
                print(
                    format_metrics(f"r{r + 1}:{stage_name}", best_m)
                    + f"  [{worker.evals - before_evals} evals, {dt:.1f}s]",
                    flush=True,
                )

        # Final joint fine polish over all parameters
        print("\n--- Final joint fine polish ---", flush=True)
        st = time.time()
        before_evals = worker.evals
        all_keys = [k for _, ks in STAGES for k in ks]
        best, best_m, best_crop = coordinate_pattern_search(
            worker,
            evaluator,
            best,
            all_keys,
            step_scale=0.30,
            min_scale=0.04,
            max_passes=3,
            coupled_groups=COUPLED_GROUPS,
        )
        print(
            format_metrics("final_polish", best_m)
            + f"  [{worker.evals - before_evals} evals, {time.time() - st:.1f}s]",
            flush=True,
        )

        # Render final full & blinked views
        worker.render_full(best, args.render_out, blink=0.0)
        blink_path = ROOT / "renders" / "_tuner_blink.jpg"
        worker.render_full(best, blink_path, blink=1.0)
        final_full = evaluator.full_score(args.render_out)
        print(
            f"tuned full                 | SFace={final_full['sface']:.3f} | "
            f"lm_all={final_full['lm_all_pct']:.2f}% | lm_eyes={final_full['lm_eyes_pct']:.2f}% | "
            f"iris_px={final_full['iris_center_px']:.2f} | contour_px={final_full['eye_contour_px']:.2f}",
            flush=True,
        )

        make_comparison_sheet(evaluator.ref_crop, base_crop, best_crop, blink_path, args.report)
        args.out.write_text(json.dumps({
            "params": best,
            "baseline_metrics": base_m,
            "tuned_metrics": best_m,
            "baseline_full": base_full,
            "tuned_full": final_full,
            "evals": worker.evals,
            "elapsed_s": round(time.time() - t0, 1),
        }, indent=2) + "\n")

        if args.apply:
            apply_to_claudia_js(best)
            print("Applied winning weights to app/claudia.js")

        tmp_base.unlink(missing_ok=True)
        blink_path.unlink(missing_ok=True)
        print(f"\nSaved winning weights to {args.out} and visual report to {args.report} ({worker.evals} evals in {time.time() - t0:.1f}s)")
    finally:
        worker.close()


if __name__ == "__main__":
    main()
