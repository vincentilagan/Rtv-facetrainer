# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Face detection. OUR detector: MediaPipe FaceMesh, the same engine that draws
every weight, zone, depth and normal you see in the scan preview.

    DETECTOR_ID = "rtv_mediapipe_v1"

There is no second model here and no YuNet. One thing looks at the frame, finds
every face in it, tells them apart by where they are, and hands each one the five
points that align it. The face you watched track so cleanly in the preview is
this, and nothing else.

What it cannot do, said plainly: a face turned fully away has no face pixels, so
nothing detects it. That is physics, not a weakness to fix here. The tracker
(rtvat) is what carries an identity across those frames from memory; detection
only ever reports what is actually visible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import quiet  # noqa: F401  (silences mediapipe/glog telemetry; must precede cv2)
import cv2
import numpy as np

DETECTOR_ID = "rtv_mediapipe_v1"

# The five points align.py expects, pulled from the 478-point mesh. Eyes are the
# iris CENTRES (the steadiest point on an eye), then nose tip and mouth corners.
# Which iris is "left" flips as the head turns, so the five points are ordered by
# x at the end, never by these indices - that is what keeps alignment from
# mirroring a profile.
_L_IRIS, _R_IRIS = 468, 473
_NOSE_TIP = 1
_MOUTH_L, _MOUTH_R = 61, 291


@dataclass
class Face:
    """What one detected face gives the rest of the engine."""
    bbox: np.ndarray            # (4,)  x1, y1, x2, y2
    kps: np.ndarray             # (5,2) ordered for align: left eye, right eye, nose, l mouth, r mouth
    score: float
    landmarks: np.ndarray = field(default=None)   # (478,3) in FRAME pixels, already measured

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def centre(self) -> tuple[float, float]:
        return (float(self.bbox[0] + self.bbox[2]) / 2, float(self.bbox[1] + self.bbox[3]) / 2)


def _five_points(lm_xy: np.ndarray) -> np.ndarray:
    """478 mesh points (frame pixels) -> the 5 align points, ordered by x.

    Ordering the two eyes and the two mouth corners by x, rather than trusting a
    fixed 'left'/'right' index, means a face turned either way still maps to the
    template the same handed way. Mixing that up is exactly how a profile gets
    flipped into a mirror.
    """
    l_eye, r_eye = lm_xy[_L_IRIS], lm_xy[_R_IRIS]
    m_l, m_r = lm_xy[_MOUTH_L], lm_xy[_MOUTH_R]
    eye_a, eye_b = (l_eye, r_eye) if l_eye[0] <= r_eye[0] else (r_eye, l_eye)
    mou_a, mou_b = (m_l, m_r) if m_l[0] <= m_r[0] else (m_r, m_l)
    return np.array([eye_a, eye_b, lm_xy[_NOSE_TIP], mou_a, mou_b], dtype=np.float32)


class Detector:
    """MediaPipe FaceMesh over a whole frame. Give it a frame, get faces back.

    `landmarker` is the path to face_landmarker.task. `max_faces` is how many
    people it will separate in one frame: 1 for a single-character harvest, more
    for a scene the swap has to keep several faces apart in.
    """

    def __init__(self, landmarker: str | Path, score: float = 0.5,
                 max_faces: int = 1, nms: float = 0.3, top_k: int = 5000,
                 detect_max: int = 1280):
        # MediaPipe's face detector is built for ordinary frames, not 4K. On a 4096
        # wide plate it is slow (a quarter second a frame) and, worse, misses faces
        # it would catch at a normal size. So detection runs on a downscaled copy;
        # its coordinates come back NORMALISED, so they map straight onto the full
        # resolution frame and the crop is still cut from every original pixel.
        self.detect_max = detect_max
        model = Path(landmarker)
        if not model.exists():
            raise RuntimeError(
                f"Face landmarker model not found: {model}\n"
                f"This is MediaPipe's face_landmarker.task. Point --landmarker at it.")
        self.model_path = model
        self.score = score
        self.max_faces = max_faces
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        self._mp = __import__("mediapipe")
        self._det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=score,
            min_face_presence_confidence=score))

    def detect(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        small = frame
        if max(h, w) > self.detect_max:
            s = self.detect_max / max(h, w)
            small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        res = self._det.detect(img)
        # Night/explosion/high-contrast plates can make the first pass lose a
        # face even though its geometry is still visible. Retry once on a
        # lifted-contrast image before the tracker has to take over.
        if not res.face_landmarks:
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[..., 0] = clahe.apply(lab[..., 0])
            boosted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            boosted_img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=cv2.cvtColor(boosted, cv2.COLOR_BGR2RGB))
            res = self._det.detect(boosted_img)
        if not res.face_landmarks:
            return []
        out = []
        for lms in res.face_landmarks:
            # normalised -> frame pixels. z keeps its relative scale (x units).
            lm = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
            xy = lm[:, :2]
            x0, y0 = xy.min(0)
            x1, y1 = xy.max(0)
            out.append(Face(
                bbox=np.array([x0, y0, x1, y1], dtype=np.float32),
                kps=_five_points(xy),
                score=1.0,               # MediaPipe already applied its own confidence gate
                landmarks=lm,
            ))
        # A wide 4K group shot can make a child or a smaller person too small
        # after the normal full-frame downscale. Re-run overlapping regional
        # views with this SAME MediaPipe detector, then merge duplicates. This
        # changes only the observation scale; it never assigns an identity.
        if len(out) < min(self.max_faces, 3) and max(h, w) > self.detect_max * 1.35:
            out = self._regional_detect(frame, out)
        return out

    def _regional_detect(self, frame: np.ndarray, found: list[Face]) -> list[Face]:
        """Recover smaller faces in a wide frame without a second detector."""
        h, w = frame.shape[:2]
        tile_w = min(w, max(int(w * 0.58), int(self.detect_max * 1.15)))
        starts = sorted({0, max(0, (w - tile_w) // 2), max(0, w - tile_w)})
        merged = list(found)
        for x0 in starts:
            x1 = min(w, x0 + tile_w)
            tile = frame[:, x0:x1]
            th, tw = tile.shape[:2]
            small = tile
            if max(th, tw) > self.detect_max:
                s = self.detect_max / max(th, tw)
                small = cv2.resize(tile, (int(tw * s), int(th * s)),
                                   interpolation=cv2.INTER_AREA)
            img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            regional = self._det.detect(img)
            for lms in regional.face_landmarks:
                lm = np.array([[p.x * tw + x0, p.y * th, p.z * tw]
                               for p in lms], dtype=np.float32)
                xy = lm[:, :2]
                x_min, y_min = xy.min(0)
                x_max, y_max = xy.max(0)
                face = Face(
                    bbox=np.array([x_min, y_min, x_max, y_max], dtype=np.float32),
                    kps=_five_points(xy), score=1.0, landmarks=lm)
                centre = np.asarray(face.centre, np.float32)
                duplicate = False
                for old in merged:
                    old_centre = np.asarray(old.centre, np.float32)
                    limit = min(float(face.width), float(old.width)) * 0.45
                    if float(np.linalg.norm(centre - old_centre)) < limit:
                        duplicate = True
                        break
                if not duplicate:
                    merged.append(face)
        return sorted(merged, key=lambda x: float(x.centre[0]))[:self.max_faces]

    def biggest(self, frame: np.ndarray) -> Face | None:
        faces = self.detect(frame)
        return max(faces, key=lambda f: f.width) if faces else None
