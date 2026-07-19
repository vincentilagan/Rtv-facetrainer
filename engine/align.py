# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Canonical face alignment. Ours - no InsightFace, no skimage.

Every crop this project ever makes passes through here. Because the transform is
fixed, a given face lands in the SAME place in every crop, of every character,
forever - which is what lets the anatomy map be painted once and be exact for all
of them.

    ALIGNMENT_ID = "rtv_v1"

That string is stamped into every .rtv. A model trained on rtv_v1 crops must only
ever be fed rtv_v1 crops. Mixing alignments is what produced the ghosting - the
doubled brows and smeared eyes - because the model was shown faces framed
differently from the ones it learned. The stamp makes that mismatch a refusal
instead of a silent, expensive mistake.
"""
from __future__ import annotations

import cv2
import numpy as np

ALIGNMENT_ID = "rtv_v1"

# The 5-point template every modern face model is built around, at 112x112:
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
# These are published constants, not a trained model.
_TEMPLATE_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)


def template(size: int) -> np.ndarray:
    """The 5 canonical points at `size`.

    112 divides cleanly at 112/224/448; 128 divides at 256/512/768/1024. The 128
    grid sits 8px narrower per side, so it is shifted back to centre. This keeps
    our crops framed exactly like the rest of the field expects, which matters if
    a face ever has to cross between tools.
    """
    if size % 112 == 0:
        return _TEMPLATE_112 * (size / 112.0)
    if size % 128 == 0:
        ratio = size / 128.0
        dst = _TEMPLATE_112 * ratio
        dst[:, 0] += 8.0 * ratio
        return dst
    raise ValueError(f"face size must divide by 112 or 128, got {size}")


def _umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform: scale + rotation + translation only.

    Similarity, never affine: a face may be turned, moved and resized, but it is
    never squashed or sheared. An affine fit would happily stretch a face to hit
    the template and quietly change the person's proportions - the exact thing
    our identity work depends on preserving.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean

    cov = dst_c.T @ src_c / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[1] = -1                       # never allow a mirror
    R = U @ np.diag(d) @ Vt
    var = src_c.var(axis=0).sum()
    scale = 1.0 if var < 1e-12 else (S * d).sum() / var

    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = R * scale
    M[:, 2] = dst_mean - (R * scale) @ src_mean
    return M


def estimate(kps: np.ndarray, size: int) -> np.ndarray:
    """5 keypoints in frame space -> the 2x3 matrix that maps them to canonical."""
    kps = np.asarray(kps, dtype=np.float64)
    if kps.shape != (5, 2):
        raise ValueError(f"need 5 keypoints, got {kps.shape}")
    return _umeyama(kps, template(size))


# Outside the frame is filled with this grey. NEVER a mirror: cv2.BORDER_REFLECT
# folds the image back on itself and invents a second face joined to the real one,
# which then gets trained on. Grey is honest - it says "nothing was here".
FILL = (114, 114, 114)


def crop(frame: np.ndarray, kps: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Align a face out of a frame. Returns (crop, matrix)."""
    M = estimate(kps, size)
    face = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    return face, M


def outside_ratio(face: np.ndarray) -> float:
    """How much of the crop is fill - i.e. was off the edge of the frame.

    A close-up normally sits around 25%: the template reaches past the chin and
    hairline. Only a genuinely cut-off face goes much past 40%.
    """
    fill = np.all(np.abs(face.astype(np.int16) - np.array(FILL, dtype=np.int16)) <= 1, axis=2)
    return float(fill.mean())


def paste(frame: np.ndarray, face: np.ndarray, M: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Put an aligned face back where it came from, through `mask` (0..1 alpha)."""
    h, w = frame.shape[:2]
    Minv = cv2.invertAffineTransform(M)
    warped = cv2.warpAffine(face, Minv, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    alpha = cv2.warpAffine((mask * 255).astype(np.uint8), Minv, (w, h),
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return (warped.astype(np.float32) * a + frame.astype(np.float32) * (1 - a)).astype(np.uint8)
