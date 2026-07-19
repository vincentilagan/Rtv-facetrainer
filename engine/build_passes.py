# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Materialise layered face passes beside an existing harvested faceset.

The JPG remains as a human preview/source image. Training reads the lossless
``passes_v3_albedo/<crop>.npz`` sidecar when it exists. NPZ is used instead of EXR because
the bundled OpenCV build has no EXR writer, while NPZ preserves named arrays
without baking the passes into one RGB image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import ALIGNMENT_ID
from anatomy import ANATOMY_ID, Anatomy
from colour import COLOUR_ID
from detect import DETECTOR_ID


PASS_FORMAT = "rtv_passes_npz_v3_albedo"
PASS_DIR_NAME = "passes_v3_albedo"


def lighting_neutral_albedo(image_bgr: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
    """Remove broad photographed illumination while retaining real skin texture.

    This is an intrinsic-image approximation, not a beauty filter.  The crop is
    converted to linear light, divided by a heavily blurred luminance field and
    restored around its robust skin median.  Pores, beard, freckles and wrinkles
    remain; the key light, cheek shadow and exposure do not become character data.
    """
    srgb = np.clip(image_bgr.astype(np.float32) / 255.0, 0.0, 1.0)
    linear = np.where(srgb <= 0.04045, srgb / 12.92,
                      ((srgb + 0.055) / 1.055) ** 2.4)
    # BGR linear-light luminance.
    y = (0.0722 * linear[..., 0] + 0.7152 * linear[..., 1] +
         0.2126 * linear[..., 2])
    sigma = max(image_bgr.shape[0] * 0.060, 3.0)
    illumination = cv2.GaussianBlur(y, (0, 0), sigma)
    valid = np.asarray(skin_mask, np.float32) > 0.20
    if int(valid.sum()) < 100:
        valid = np.ones(y.shape, bool)
    anchor = float(np.median(illumination[valid]))
    gain = anchor / (illumination + 1e-4)
    # Remove broad light without amplifying deep nostrils/occlusion into noise.
    gain = cv2.GaussianBlur(np.clip(gain, 0.55, 1.75), (0, 0),
                            max(image_bgr.shape[0] * 0.010, 1.0))
    neutral = np.clip(linear * gain[..., None], 0.0, 1.0)
    neutral = np.where(neutral <= 0.0031308, neutral * 12.92,
                       1.055 * np.power(neutral, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(neutral * 255.0), 0, 255).astype(np.uint8)


def _eye_mask(an: Anatomy, lm: np.ndarray) -> np.ndarray:
    m = np.zeros((an.size, an.size), np.float32)
    for name in ("left_eye", "right_eye"):
        cv2.fillPoly(m, [np.asarray(lm[an.groups[name], :2]).round().astype(np.int32)], 1.0)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return np.clip(cv2.GaussianBlur(m, (0, 0), max(an.size * 0.004, 0.8)), 0, 1)


def _lip_mask(an: Anatomy, lm: np.ndarray) -> np.ndarray:
    rings = an.groups["lips_rings"]
    areas = [cv2.contourArea(lm[r, :2].astype(np.float32)) for r in rings]
    m = np.zeros((an.size, an.size), np.float32)
    cv2.fillPoly(m, [lm[rings[int(np.argmax(areas))], :2].round().astype(np.int32)], 1.0)
    return np.clip(cv2.GaussianBlur(m, (0, 0), max(an.size * 0.006, 1.0)), 0, 1)


def extract_passes(image_bgr: np.ndarray, lm: np.ndarray, an: Anatomy) -> dict[str, np.ndarray]:
    size = an.size
    image = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    face = an.face_mask(lm, feather=0.0)
    depth = an.depth_map(lm)
    normal = an.normal_map(depth)
    eye = _eye_mask(an, lm)
    lips = _lip_mask(an, lm)
    skin = np.clip(face * (1.0 - np.maximum(eye, lips)), 0, 1)

    albedo = lighting_neutral_albedo(image, skin)
    gray = cv2.cvtColor(albedo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    broad = cv2.GaussianBlur(gray, (0, 0), max(size * 0.012, 1.0))
    detail = np.clip((gray - broad) / 32.0, -1.0, 1.0) * skin
    bump = np.clip(cv2.Laplacian(
        cv2.GaussianBlur(gray, (0, 0), max(size * 0.004, 0.8)),
        cv2.CV_32F, ksize=3) / 24.0, -1.0, 1.0) * skin
    eye_rgb = cv2.cvtColor((image.astype(np.float32) * eye[..., None]).clip(0, 255).astype(np.uint8),
                           cv2.COLOR_BGR2RGB)
    return {
        "albedo_rgb": cv2.cvtColor(albedo, cv2.COLOR_BGR2RGB),
        "detail": detail.astype(np.float16),
        "bump": bump.astype(np.float16),
        "normal": normal.astype(np.float16),
        "skin_mask": skin.astype(np.float16),
        "eye_rgb": eye_rgb,
        "eye_mask": eye.astype(np.float16),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build lossless layered passes beside harvested JPG crops")
    ap.add_argument("--dir", required=True, help="Character faceset folder containing JPGs and landmarks.npz")
    ap.add_argument("--size", type=int, default=0, help="Pass size; defaults to harvested crop size")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.dir)
    lm_path = root / "landmarks.npz"
    if not lm_path.exists():
        raise RuntimeError(f"No landmarks.npz in {root}")
    lms = dict(np.load(lm_path).items())
    first = next(iter(sorted(root.glob("*.jpg"))), None)
    if first is None:
        raise RuntimeError(f"No JPG crops in {root}")
    probe = cv2.imread(str(first))
    size = int(a.size or probe.shape[0])
    an = Anatomy(size)
    out = root / PASS_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for p in sorted(root.glob("*.jpg")):
        if p.name.startswith("_") or p.stem not in lms:
            continue
        if a.limit and written >= a.limit:
            break
        img = cv2.imread(str(p))
        if img is None:
            continue
        lm = lms[p.stem].astype(np.float32)
        if img.shape[0] != size:
            scale = size / float(img.shape[0])
            lm = lm * scale
        data = extract_passes(img, lm, an)
        np.savez_compressed(out / f"{p.stem}.npz", **data)
        written += 1
    manifest = {
        "format": PASS_FORMAT, "size": size, "crops": written,
        "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
        "colour": COLOUR_ID, "anatomy": ANATOMY_ID,
        "lighting_neutral": True,
        "channels": ["albedo_rgb", "detail", "bump",
                     "normal", "skin_mask", "eye_rgb", "eye_mask"],
    }
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"ev": "finish", "format": PASS_FORMAT,
                      "out": str(out), "crops": written, "size": size}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
