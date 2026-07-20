# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Lighting-neutral material character trainer.

The stable trainer learns one RGB face.  This trainer keeps the useful parts
separate in the input instead:

    geometry (depth, normals, anatomy weights)
    reference lighting-neutral albedo
    reference skin detail
    reference bump cue
    learned young-to-old bump delta
    reference eye RGB + eye mask

No target RGB, shadow, highlight or exposure enters the v3 training input.  The
renderer reads those from the live target video after identity reconstruction.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet  # noqa: F401
from align import ALIGNMENT_ID
from anatomy import ANATOMY_ID, Anatomy
from colour import COLOUR_ID
from detect import DETECTOR_ID
from train_char import Down, Up, _detail_loss


PASS_MODEL_ID_V2 = "rtv_char_passes_v2_material"
PASS_MODEL_ID = "rtv_char_albedo_v3"
PASS_INPUT_CHANNELS = 17       # legacy v2 loader contract
ALBEDO_INPUT_CHANNELS = 15     # 5 geometry + 10 identity material channels


def emit(kind, **kw):
    print(json.dumps({"ev": kind, **kw}), flush=True)


def _face_low(image: np.ndarray, size: int) -> np.ndarray:
    """Broad target colour/light; facial identity edges are intentionally removed."""
    return cv2.GaussianBlur(image, (0, 0), max(size * 0.020, 2.0))


def _eye_mask(an: Anatomy, lm: np.ndarray) -> np.ndarray:
    m = np.zeros((an.size, an.size), np.float32)
    for name in ("left_eye", "right_eye"):
        pts = np.asarray(lm[an.groups[name], :2]).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1.0)
    # The eye pass may own the complete lid area, but not a large cheek patch.
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return np.clip(cv2.GaussianBlur(m, (0, 0), max(an.size * 0.004, 0.8)), 0, 1)


def _reference_passes(reference_bgr: np.ndarray, ref_lm: np.ndarray,
                      target_bgr: np.ndarray, target_lm: np.ndarray,
                      an: Anatomy) -> np.ndarray:
    """Build pass channels in the same canonical space used by the trainer.

    This is also imported by the renderer, so training and inference cannot
    silently disagree about what a detail or eye channel means.
    """
    size = an.size
    ref = cv2.resize(reference_bgr, (size, size), interpolation=cv2.INTER_AREA)
    if ref_lm is not None and target_lm is not None:
        # Delayed import avoids a compose -> trainer import cycle at module load.
        from compose import MeshWarpProvider
        try:
            ref = MeshWarpProvider(ref, ref_lm, size).face(target_bgr, target_lm)
        except (ValueError, cv2.error):
            # A few extreme profiles can put one mesh triangle outside the crop.
            # Keep the pass pipeline alive with the stable four-anchor transform;
            # ordinary faces still use the full anatomical mesh above.
            ids = np.asarray([33, 263, 10, 152], dtype=np.int32)
            M, _ = cv2.estimateAffinePartial2D(ref_lm[ids, :2], target_lm[ids, :2],
                                                method=cv2.LMEDS)
            if M is not None:
                ref = cv2.warpAffine(ref, M, (size, size), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101)
    target = cv2.resize(target_bgr, (size, size), interpolation=cv2.INTER_AREA)
    target_low = _face_low(target, size)
    ref_low = _face_low(ref, size)

    # Reference high-frequency identity, with the target's low-frequency field.
    # This is a luminance/colour construction, not a Photoshop blend mode.
    identity = np.clip(ref.astype(np.float32) +
                       (target_low.astype(np.float32) - ref_low.astype(np.float32)),
                       0, 255).astype(np.uint8)
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    broad = cv2.GaussianBlur(gray, (0, 0), max(size * 0.012, 1.0))
    detail = np.clip((gray - broad) / 32.0, -1.0, 1.0)
    # A restrained Laplacian is a bump cue, not a second albedo image.  It is
    # masked by the face at training/render time and cannot carry scene colour.
    bump_src = cv2.GaussianBlur(gray, (0, 0), max(size * 0.004, 0.8))
    bump = np.clip(cv2.Laplacian(bump_src, cv2.CV_32F, ksize=3) / 24.0, -1.0, 1.0)
    eyes = _eye_mask(an, target_lm if target_lm is not None else ref_lm)
    eye_bgr = ref.astype(np.float32) * eyes[..., None]
    eye_rgb = cv2.cvtColor(eye_bgr.clip(0, 255).astype(np.uint8),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0

    # H,W,17: geom is appended by the dataset/renderer before these nine.
    passes = [
        cv2.cvtColor(target_low, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0,
        cv2.cvtColor(identity, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0,
        detail[..., None], bump[..., None],
        eye_rgb,
        eyes[..., None],
    ]
    return np.concatenate(passes, axis=2).astype(np.float32)


def build_pass_input(reference_bgr, reference_lm, target_bgr, target_lm, an):
    """Public renderer helper: create the nine non-geometry channels."""
    return _reference_passes(reference_bgr, reference_lm, target_bgr, target_lm, an)


def _tps_for(reference_lm: np.ndarray, target_lm: np.ndarray, an: Anatomy):
    """Estimate one smooth identity->target deformation for all material maps."""
    names = ("oval", "left_eye", "right_eye", "left_brow", "right_brow", "nose")
    ids = []
    for name in names:
        ids.extend(an.groups.get(name, []))
    for ring in an.groups.get("lips_rings", []):
        ids.extend(ring)
    ids = np.asarray(sorted(set(int(i) for i in ids)), np.int32)
    if len(ids) > 96:
        ids = ids[np.linspace(0, len(ids) - 1, 96).round().astype(np.int32)]
    if len(ids) < 8:
        return None
    src = np.asarray(reference_lm[ids, :2], np.float32)[None]
    dst = np.asarray(target_lm[ids, :2], np.float32)[None]
    matches = [cv2.DMatch(i, i, 0) for i in range(len(ids))]
    tps = cv2.createThinPlateSplineShapeTransformer()
    # OpenCV warpImage uses the inverse map; this order maps source pixels to dst.
    tps.estimateTransformation(dst, src, matches)
    return tps


def _mesh_warp_map(source: np.ndarray, reference_lm: np.ndarray,
                   target_lm: np.ndarray, an: Anatomy, fill=0.0,
                   transformer=None) -> np.ndarray:
    """Project one pose-matched identity material with a stable face transform.

    The material bank supplies a reference already close to the requested yaw.
    A global affine then preserves continuous pores and eyelids without the fold
    and triangle seams produced by extreme-profile tessellation/TPS warps.
    """
    src = np.asarray(source, np.float32)
    scalar = src.ndim == 2
    if scalar:
        src = np.repeat(src[..., None], 3, axis=2)
    ids = np.asarray([33, 263, 10, 152], dtype=np.int32)
    M, _ = cv2.estimateAffinePartial2D(reference_lm[ids, :2], target_lm[ids, :2],
                                        method=cv2.LMEDS)
    if M is None:
        out = np.full(src.shape, float(fill), np.float32)
    else:
        out = cv2.warpAffine(src, M, (an.size, an.size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
    return out[..., 0] if scalar else out


def load_basemesh_age_delta(size: int) -> tuple[np.ndarray, dict]:
    """Build a neutral old-minus-young micro-detail prior from both templates.

    Averaging the Boy/Girl deltas prevents either generic face from becoming the
    identity.  Only the high-frequency bump difference is retained; colour,
    shadow and facial proportions are deliberately discarded.
    """
    root = Path(__file__).resolve().parents[1] / "RTV-Basemesh-models"
    pairs = [
        ("RTV-Boy-model-bump.png", "RTV-Boy-model-bump-old.png"),
        ("RTV-Girl-model-bump.png", "RTV-Girl-model-bump-old.png"),
    ]
    deltas = []
    used = []
    for young_name, old_name in pairs:
        young = cv2.imread(str(root / young_name), cv2.IMREAD_GRAYSCALE)
        old = cv2.imread(str(root / old_name), cv2.IMREAD_GRAYSCALE)
        if young is None or old is None:
            continue
        young = cv2.resize(young, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        old = cv2.resize(old, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        delta = (old - young) / 127.5
        delta -= cv2.GaussianBlur(delta, (0, 0), max(size * 0.025, 2.0))
        deltas.append(delta)
        used.extend([young_name, old_name])
    if not deltas:
        return np.zeros((size, size), np.float32), {"enabled": False, "files": []}
    age = np.mean(deltas, axis=0)
    scale = float(np.percentile(np.abs(age), 99.0) + 1e-6)
    age = np.clip(age / scale, -1.0, 1.0).astype(np.float32)
    return age, {"enabled": True, "files": used, "mode": "universal_bump_delta"}


def _local_eye_projection(eye_rgb: np.ndarray, eye_mask: np.ndarray,
                          reference_lm: np.ndarray, target_lm: np.ndarray,
                          an: Anatomy) -> tuple[np.ndarray, np.ndarray]:
    """Project each reference eye into the target eyelid independently.

    The global face transform preserves skin continuity but cannot close an open
    source eye. A full affine per eye follows both corners plus upper/lower lid;
    its mask is then intersected with the target eyelid, so neither eye can spill
    toward the nose. RGB remains the reference eye—no hard-coded iris colour.
    """
    h = w = int(an.size)
    out = np.zeros((h, w, 3), np.float32)
    out_mask = np.zeros((h, w), np.float32)
    far_eye = None
    far_visibility = 1.0
    target_arr = np.asarray(target_lm, np.float32)
    if target_arr.shape[1] > 2:
        left_z = float(np.mean(target_arr[an.groups["left_eye"], 2]))
        right_z = float(np.mean(target_arr[an.groups["right_eye"], 2]))
        # MediaPipe still returns the hidden eye on a profile. In this aligned
        # contract the larger eye Z is farther from camera. Fade it only when
        # the measured separation is decisively profile-like; no side is fixed.
        separation = abs(left_z - right_z) / max(float(h), 1.0)
        profile = float(np.clip((separation - 0.045) / 0.080, 0.0, 1.0))
        far_visibility = 1.0 - profile
        far_eye = "left_eye" if left_z > right_z else "right_eye"
    for name in ("left_eye", "right_eye"):
        ids = np.asarray(an.groups[name], np.int32)
        src_pts = np.asarray(reference_lm[ids, :2], np.float32)
        dst_pts = np.asarray(target_lm[ids, :2], np.float32)
        M, _ = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is None:
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is None:
            continue
        layer = cv2.warpAffine(eye_rgb, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        source_m = cv2.warpAffine(eye_mask, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        target_m = np.zeros((h, w), np.float32)
        cv2.fillPoly(target_m, [dst_pts.round().astype(np.int32)], 1.0)
        target_m = cv2.dilate(target_m,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        target_m = cv2.GaussianBlur(target_m, (0, 0), max(h * 0.003, 0.8))
        visible = np.clip(source_m * target_m, 0.0, 1.0)
        if name == far_eye:
            visible *= far_visibility
        take = visible > out_mask
        out[take] = layer[take]
        out_mask[take] = visible[take]
    return out, np.clip(out_mask, 0.0, 1.0)


def build_albedo_input(reference_passes: dict, reference_lm: np.ndarray,
                       target_lm: np.ndarray, an: Anatomy,
                       age_detail: np.ndarray | None = None) -> np.ndarray:
    """Create v3 identity channels; target pixels are never an input."""
    albedo_rgb = np.asarray(reference_passes["albedo_rgb"], np.float32) / 127.5 - 1.0
    detail = np.asarray(reference_passes["detail"], np.float32)
    bump = np.asarray(reference_passes["bump"], np.float32)
    eye_rgb = np.asarray(reference_passes["eye_rgb"], np.float32) / 127.5 - 1.0
    eye_mask = np.asarray(reference_passes["eye_mask"], np.float32)
    if age_detail is None:
        age_detail = np.zeros(detail.shape, np.float32)
    # During character training each harvested frame already is the correct
    # identity at the correct pose/expression. Keep that exact real material as
    # the supervision input; the exported multi-view bank is what gets remapped
    # to a different target at runtime. This avoids training an open source eye
    # against a closed target eye and also removes an expensive per-epoch warp.
    same_geometry = (np.asarray(reference_lm).shape == np.asarray(target_lm).shape and
                     float(np.max(np.abs(np.asarray(reference_lm, np.float32)[:, :2] -
                                         np.asarray(target_lm, np.float32)[:, :2]))) < 0.25)
    if same_geometry:
        target_eye = _eye_mask(an, target_lm)
        visible_eye = np.clip(eye_mask * target_eye, 0.0, 1.0)
        eye_rgb *= visible_eye[..., None]
        return np.concatenate([
            albedo_rgb,
            detail[..., None],
            bump[..., None],
            np.asarray(age_detail, np.float32)[..., None],
            eye_rgb,
            visible_eye[..., None],
        ], axis=2).astype(np.float32)
    warped_albedo = _mesh_warp_map(albedo_rgb, reference_lm, target_lm, an,
                                   fill=114.0 / 127.5 - 1.0)
    # Remove the globally transformed source eye before inserting the precise
    # local eyelid projection. Otherwise an open-eye ghost remains underneath a
    # closed target lid even when the sharp eye layer itself is clipped.
    global_eye = np.clip(_mesh_warp_map(eye_mask, reference_lm, target_lm, an),
                         0.0, 1.0)
    erase = (global_eye > 0.08).astype(np.uint8) * 255
    erase = cv2.dilate(erase,
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    albedo_u8 = np.clip((warped_albedo + 1.0) * 127.5, 0, 255).astype(np.uint8)
    if erase.any():
        albedo_u8 = cv2.inpaint(albedo_u8, erase, 5.0, cv2.INPAINT_TELEA)
    warped_albedo = albedo_u8.astype(np.float32) / 127.5 - 1.0
    warped_eye, visible_eye = _local_eye_projection(
        eye_rgb, eye_mask, reference_lm, target_lm, an)
    warped_eye *= visible_eye[..., None]
    warped = [
        warped_albedo,
        _mesh_warp_map(detail, reference_lm, target_lm, an)[..., None],
        _mesh_warp_map(bump, reference_lm, target_lm, an)[..., None],
        _mesh_warp_map(age_detail, reference_lm, target_lm, an)[..., None],
        warped_eye,
        visible_eye[..., None],
    ]
    return np.concatenate(warped, axis=2).astype(np.float32)


class PassSet(Dataset):
    def __init__(self, root, size, limit=0):
        self.root = Path(root)
        self.size = int(size)
        self.an = Anatomy(self.size)
        lm_path = self.root / "landmarks.npz"
        if not lm_path.exists():
            raise RuntimeError(f"No landmarks.npz in {self.root}")
        self.lms = dict(np.load(lm_path).items())
        state_path = self.root / "_harvest.json"
        harvest_size = self.size
        self.colour_id = COLOUR_ID
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.colour_id = str(state.get("colour", COLOUR_ID))
            for key, expected in (("alignment", ALIGNMENT_ID), ("detector", DETECTOR_ID),
                                  ("colour", COLOUR_ID), ("anatomy", ANATOMY_ID)):
                actual = state.get(key)
                # The pass extractor rebuilds colour/detail from the original
                # crop, so it can safely consume the older colour-normalisation
                # contract.  Alignment, detector, and anatomy are still strict.
                if key == "colour" and actual in ("rtv_colour_v1", "rtv_colour_v2",
                                                    "rtv_material_raw_v3"):
                    continue
                if actual is not None and actual != expected:
                    raise RuntimeError(f"Faceset uses {key}={actual}; expected {expected}. Re-harvest.")
            harvest_size = int(state.get("size", self.size))
        else:
            first = next(iter(sorted(self.root.glob("*.jpg"))), None)
            if first is not None:
                probe = cv2.imread(str(first))
                if probe is not None:
                    harvest_size = int(probe.shape[0])
        scale = self.size / float(max(harvest_size, 1))
        if abs(scale - 1.0) > 1e-6:
            self.lms = {k: v.astype(np.float32) * scale for k, v in self.lms.items()}
        self.items = [p for p in sorted(self.root.glob("*.jpg"))
                      if not p.name.startswith("_") and p.stem in self.lms]
        if limit and len(self.items) > int(limit):
            # Evenly sample the full harvest instead of taking only its first pose.
            ids = np.linspace(0, len(self.items) - 1, int(limit)).round().astype(np.int32)
            self.items = [self.items[int(i)] for i in ids]
        if not self.items:
            raise RuntimeError(f"No usable crops in {self.root}")
        from build_passes import PASS_DIR_NAME
        self.pass_dir = self.root / PASS_DIR_NAME
        self.pass_dir.mkdir(parents=True, exist_ok=True)
        self._materialize_missing()
        self.reference_index = self._choose_reference()
        self.reference_bgr = cv2.resize(cv2.imread(str(self.items[self.reference_index])),
                                        (self.size, self.size), interpolation=cv2.INTER_AREA)
        self.reference_lm = self.lms[self.items[self.reference_index].stem]
        base_reference = self._load_passes(self.items[self.reference_index])
        self.reference_passes = self._fuse_reference_material(base_reference)
        if self.reference_passes is None or "albedo_rgb" not in self.reference_passes:
            raise RuntimeError("Lighting-neutral reference albedo was not materialised")
        self.reference_albedo_bgr = cv2.cvtColor(
            self.reference_passes["albedo_rgb"].astype(np.uint8), cv2.COLOR_RGB2BGR)
        self.age_detail, self.age_material = load_basemesh_age_delta(self.size)
        self.material_bank = self._build_material_bank(max_views=18)

    @staticmethod
    def _pose_signature(lm):
        lm = np.asarray(lm, np.float32)
        eye_mid = (lm[33, :2] + lm[263, :2]) * 0.5
        eye_width = float(np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6)
        yaw = float((lm[1, 0] - eye_mid[0]) / eye_width)
        mouth = float(np.linalg.norm(lm[13, :2] - lm[14, :2]) / eye_width)
        eye_open = float((np.linalg.norm(lm[159, :2] - lm[145, :2]) +
                          np.linalg.norm(lm[386, :2] - lm[374, :2])) /
                         (2.0 * eye_width))
        return yaw, mouth, eye_open

    def _build_material_bank(self, max_views=9):
        # Reading every compressed 768px sidecar here made a large character
        # appear frozen at "starting" for tens of minutes. Pose coverage only
        # needs a representative, evenly-spaced pool; the full dataset is still
        # used by the DataLoader for actual training.
        pool_size = min(len(self.items), max(96, max_views * 16))
        if pool_size < len(self.items):
            ids = np.linspace(0, len(self.items) - 1, pool_size).round().astype(np.int32)
            pool = [self.items[int(i)] for i in ids]
        else:
            pool = self.items
        emit("bank_start", candidates=len(pool), total=len(self.items))
        candidates = []
        for i, p in enumerate(pool, 1):
            saved = self._load_passes(p)
            lm = self.lms.get(p.stem)
            img = cv2.imread(str(p))
            if saved is None or lm is None or img is None or "albedo_rgb" not in saved:
                continue
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                        cv2.CV_64F).var())
            yaw, mouth, eye_open = self._pose_signature(lm)
            candidates.append({"path": p, "passes": saved, "lm": lm,
                               "yaw": yaw, "mouth": mouth, "eye": eye_open,
                               "quality": sharp})
            if i % 32 == 0 or i == len(pool):
                emit("bank_progress", done=i, of=len(pool))
        if len(candidates) <= max_views:
            emit("bank_ready", views=len(candidates))
            return candidates
        ordered = sorted(candidates, key=lambda x: x["yaw"])
        centres = np.linspace(ordered[0]["yaw"], ordered[-1]["yaw"], max_views)
        bank, used = [], set()
        neighbourhood = max(3, len(ordered) // max_views)
        for centre in centres:
            nearby = sorted(ordered, key=lambda x: abs(x["yaw"] - centre))[:neighbourhood]
            choice = max(nearby, key=lambda x: x["quality"])
            key = choice["path"].stem
            if key not in used:
                bank.append(choice); used.add(key)
        frontal = max(sorted(candidates, key=lambda x: abs(x["yaw"]))[:neighbourhood],
                      key=lambda x: x["quality"])
        if frontal["path"].stem not in used:
            bank.append(frontal)
            used.add(frontal["path"].stem)
        # Yaw bins can select the same sharp frame repeatedly. Fill remaining
        # slots by farthest-point sampling in yaw + mouth + eye openness so a
        # closed/profile target never receives an open/frontal eye material.
        while len(bank) < max_views:
            remaining = [c for c in candidates if c["path"].stem not in used]
            if not remaining:
                break
            def diversity(c):
                if not bank:
                    return 1e9
                return min(abs(c["yaw"] - b["yaw"]) +
                           0.30 * abs(c["mouth"] - b["mouth"]) +
                           0.65 * abs(c["eye"] - b["eye"])
                           for b in bank)
            choice = max(remaining, key=diversity)
            bank.append(choice)
            used.add(choice["path"].stem)
        bank = sorted(bank, key=lambda x: x["yaw"])
        emit("bank_ready", views=len(bank))
        return bank

    def _material_for(self, lm):
        yaw, mouth, eye_open = self._pose_signature(lm)
        if not self.material_bank:
            return self.reference_passes, self.reference_lm
        item = min(self.material_bank,
                   key=lambda x: abs(x["yaw"] - yaw) +
                   0.30 * abs(x["mouth"] - mouth) +
                   0.65 * abs(x.get("eye", 0.0) - eye_open))
        return item["passes"], item["lm"]

    def _fuse_reference_material(self, base_reference):
        """Median-fuse several sharp frontal albedos into one clean identity atlas.

        Every contributing crop has already had broad illumination removed. The
        median rejects remaining moving highlights and compression dirt. Eyes and
        lips stay from the single sharp reference so they are never averaged into
        a blurry expression.
        """
        if base_reference is None:
            return None
        scored = []
        stride = max(1, len(self.items) // 64)
        fuse_pool = self.items[::stride]
        emit("fuse_start", candidates=len(fuse_pool))
        for i, p in enumerate(fuse_pool, 1):
            img = cv2.imread(str(p))
            saved = self._load_passes(p)
            lm = self.lms.get(p.stem)
            if img is None or saved is None or lm is None or "albedo_rgb" not in saved:
                continue
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mid = (lm[33, :2] + lm[263, :2]) * 0.5
            width = float(np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6)
            yaw = abs(float((lm[1, 0] - mid[0]) / width))
            skin = np.asarray(saved.get("skin_mask", np.ones(gray.shape)), np.float32) > 0.2
            clipped = float(((gray > 247) & skin).sum() / max(int(skin.sum()), 1))
            score = sharp - yaw * 3000.0 - clipped * 50000.0
            scored.append((score, p, saved, lm))
            if i % 16 == 0 or i == len(fuse_pool):
                emit("fuse_progress", done=i, of=len(fuse_pool))
        if not scored:
            return base_reference
        chosen = sorted(scored, key=lambda x: x[0], reverse=True)[:12]
        albedos, details, bumps, masks = [], [], [], []
        for _, _, saved, lm in chosen:
            albedo = np.asarray(saved["albedo_rgb"], np.float32)
            detail = np.asarray(saved["detail"], np.float32)
            bump = np.asarray(saved["bump"], np.float32)
            skin = np.asarray(saved["skin_mask"], np.float32)
            albedos.append(_mesh_warp_map(albedo, lm, self.reference_lm, self.an))
            details.append(_mesh_warp_map(detail, lm, self.reference_lm, self.an))
            bumps.append(_mesh_warp_map(bump, lm, self.reference_lm, self.an))
            masks.append(np.clip(_mesh_warp_map(skin, lm, self.reference_lm, self.an), 0, 1))
        support = np.stack(masks, 0) > 0.20
        a = np.stack(albedos, 0)
        d = np.stack(details, 0)
        b = np.stack(bumps, 0)
        # Pixels outside all warped face supports intentionally contain only
        # NaNs and are replaced by the base material immediately below. Avoid
        # printing misleading All-NaN warnings into the trainer UI.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median_a = np.nanmedian(np.where(support[..., None], a, np.nan), axis=0)
            median_d = np.nanmedian(np.where(support, d, np.nan), axis=0)
            median_b = np.nanmedian(np.where(support, b, np.nan), axis=0)
        base_skin = np.asarray(base_reference["skin_mask"], np.float32)
        base_a = np.asarray(base_reference["albedo_rgb"], np.float32)
        base_d = np.asarray(base_reference["detail"], np.float32)
        base_b = np.asarray(base_reference["bump"], np.float32)
        median_a = np.where(np.isfinite(median_a), median_a, base_a)
        median_d = np.where(np.isfinite(median_d), median_d, base_d)
        median_b = np.where(np.isfinite(median_b), median_b, base_b)
        m = cv2.GaussianBlur(np.clip(base_skin, 0.0, 1.0), (0, 0),
                             max(self.size * 0.025, 2.0))
        fused = dict(base_reference)
        fused["albedo_rgb"] = np.clip(
            median_a * m[..., None] + base_a * (1.0 - m[..., None]), 0, 255).astype(np.uint8)
        fused["detail"] = (median_d * m + base_d * (1.0 - m)).astype(np.float16)
        fused["bump"] = (median_b * m + base_b * (1.0 - m)).astype(np.float16)
        emit("fuse_ready", references=len(chosen))
        return fused

    def _materialize_missing(self):
        """Make persistent pass sidecars before the first training batch.

        This keeps the GUI one-click: an old JPG-only harvest is upgraded once,
        then every later epoch reads the saved layers instead of recomputing or
        silently falling back to the JPG.
        """
        from build_passes import extract_passes
        missing = [p for p in self.items if not (self.pass_dir / f"{p.stem}.npz").exists()]
        if not missing:
            return
        print(json.dumps({"ev": "passes_start", "missing": len(missing),
                          "out": str(self.pass_dir)}), flush=True)
        for i, p in enumerate(missing, 1):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img_size = img.shape[0]
            lm = self.lms[p.stem].astype(np.float32)
            if img_size != self.size:
                lm *= self.size / float(max(img_size, 1))
            data = extract_passes(img, lm, self.an)
            np.savez_compressed(self.pass_dir / f"{p.stem}.npz", **data)
            if i % 100 == 0 or i == len(missing):
                print(json.dumps({"ev": "passes_progress", "done": i,
                                  "of": len(missing)}), flush=True)

    def _load_passes(self, crop_path):
        p = self.pass_dir / f"{crop_path.stem}.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    def _choose_reference(self):
        best_i, best_score = 0, -1e30
        for i, p in enumerate(self.items):
            img = cv2.imread(str(p))
            lm = self.lms.get(p.stem)
            if img is None or lm is None:
                continue
            sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            mid = (lm[33, :2] + lm[263, :2]) * 0.5
            width = np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6
            yaw = abs(float((lm[1, 0] - mid[0]) / width))
            score = sharp - yaw * 3000.0
            if score > best_score:
                best_i, best_score = i, score
        return best_i

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Cannot read {p}")
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        lm = self.lms[p.stem]
        d = self.an.depth_map(lm)
        n = self.an.normal_map(d)
        w = self.an.weight_map(lm) / 5.0
        geom = np.concatenate([d[..., None], n, w[..., None]], axis=2).astype(np.float32)
        target_saved = self._load_passes(p)
        if target_saved is None or "albedo_rgb" not in target_saved:
            raise RuntimeError(f"Missing lighting-neutral pass for {p.name}")
        if "normal" in target_saved:
            geom[..., 1:4] = target_saved["normal"].astype(np.float32)
        # Train from this frame's exact real identity material. Runtime uses the
        # exported pose bank and the depth-aware mesh remap for other faces.
        passes = build_albedo_input(target_saved, lm, lm,
                                    self.an, self.age_detail)
        # The reconstruction target is illumination-neutral albedo, never the
        # photographed crop.  This is the contract that keeps scene highlights
        # and shadows out of the .rtv identity.
        x = target_saved["albedo_rgb"].astype(np.float32) / 127.5 - 1.0
        # Anatomy weights prioritise eyes/nose/mouth in the LOSS; they must not
        # become opacity. Using them as alpha produced the triangular nose and
        # grey skin patches visible in the old training preview.
        face_mask = np.clip(self.an.face_mask(lm, feather=0.0), 0.0, 1.0)[..., None]
        fill = 114.0 / 127.5 - 1.0
        x = x * face_mask + fill * (1.0 - face_mask)
        return {"input": torch.from_numpy(np.concatenate([geom, passes], 2)).permute(2, 0, 1),
                "face": torch.from_numpy(x).permute(2, 0, 1),
                "weight": torch.from_numpy(w).float()[None]}


class PassCharGenerator(nn.Module):
    """Material-aware identity renderer with a zero learned residual.

    The exported reference is not treated as one undifferentiated RGB image:
    the identity canvas supplies albedo/low-frequency structure, while detail
    and bump are injected as restrained material cues.  The network only learns
    pose/expression correction.  This makes a clean harvest remain clean instead
    of asking a GAN-like residual branch to repaint pores and eyelids.
    """
    def __init__(self, base=48, in_channels=PASS_INPUT_CHANNELS):
        super().__init__()
        if in_channels != PASS_INPUT_CHANNELS:
            raise ValueError(f"pass model requires {PASS_INPUT_CHANNELS} channels")
        self.in_channels = in_channels
        self.d1 = nn.Sequential(nn.Conv2d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True))
        self.d2 = Down(base, base * 2); self.d3 = Down(base * 2, base * 4)
        self.d4 = Down(base * 4, base * 8); self.d5 = Down(base * 8, base * 8)
        self.u1 = Up(base * 8, base * 8); self.u2 = Up(base * 16, base * 4)
        self.u3 = Up(base * 8, base * 2); self.u4 = Up(base * 4, base)
        self.u5 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                nn.Conv2d(base * 2, 3, 3, 1, 1))
        nn.init.zeros_(self.u5[1].weight)
        nn.init.zeros_(self.u5[1].bias)

    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(e1); e3 = self.d3(e2); e4 = self.d4(e3); e5 = self.d5(e4)
        y = self.u1(e5); y = self.u2(torch.cat([y, e4], 1)); y = self.u3(torch.cat([y, e3], 1))
        y = self.u4(torch.cat([y, e2], 1)); y = self.u5(torch.cat([y, e1], 1))
        # Input channels 8:11 are the target-lit reference albedo canvas;
        # 11 is skin detail, 12 is bump, 13:16 are reference eyes and 16 is
        # the eye mask. Geometry channel 4 is the anatomical face weight.
        base = x[:, 8:11]
        detail = x[:, 11:12].clamp(-1.0, 1.0)
        bump = x[:, 12:13].clamp(-1.0, 1.0)
        eyes = x[:, 13:16]
        eye_mask = x[:, 16:17].clamp(0.0, 1.0)
        canvas = base * (1.0 - eye_mask) + eyes * eye_mask
        face_weight = x[:, 4:5].clamp(0.0, 1.0)
        material = (0.14 * detail + 0.035 * bump) * (1.0 - eye_mask) * face_weight
        material = material.repeat(1, 3, 1, 1)
        # A small residual is enough for target expression and pose.  Larger
        # values were responsible for black eye borders and bright cheek blocks.
        return torch.clamp(canvas + material + 0.16 * torch.tanh(y), -1.0, 1.0)


class AlbedoCharGenerator(nn.Module):
    """V3 identity geometry/material model with a learned age contribution."""
    def __init__(self, base=48, in_channels=ALBEDO_INPUT_CHANNELS):
        super().__init__()
        if in_channels != ALBEDO_INPUT_CHANNELS:
            raise ValueError(f"albedo v3 model requires {ALBEDO_INPUT_CHANNELS} channels")
        self.in_channels = in_channels
        self.d1 = nn.Sequential(nn.Conv2d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True))
        self.d2 = Down(base, base * 2); self.d3 = Down(base * 2, base * 4)
        self.d4 = Down(base * 4, base * 8); self.d5 = Down(base * 8, base * 8)
        self.u1 = Up(base * 8, base * 8); self.u2 = Up(base * 16, base * 4)
        self.u3 = Up(base * 8, base * 2); self.u4 = Up(base * 4, base)
        self.u5 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                nn.Conv2d(base * 2, 3, 3, 1, 1))
        nn.init.zeros_(self.u5[1].weight)
        nn.init.zeros_(self.u5[1].bias)
        # Character training learns this automatically from the real harvest.
        # sigmoid(-1.1) ~= 0.25: a neutral start, not a hard-coded age result.
        self.age_logit = nn.Parameter(torch.tensor(-1.1, dtype=torch.float32))

    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(e1); e3 = self.d3(e2); e4 = self.d4(e3); e5 = self.d5(e4)
        y = self.u1(e5); y = self.u2(torch.cat([y, e4], 1)); y = self.u3(torch.cat([y, e3], 1))
        y = self.u4(torch.cat([y, e2], 1)); y = self.u5(torch.cat([y, e1], 1))
        # 0:5 geometry, 5:8 albedo, 8 detail, 9 bump, 10 age delta,
        # 11:14 reference eyes, 14 eye mask.
        albedo = x[:, 5:8]
        detail = x[:, 8:9].clamp(-1.0, 1.0)
        bump = x[:, 9:10].clamp(-1.0, 1.0)
        age_delta = x[:, 10:11].clamp(-1.0, 1.0)
        eyes = x[:, 11:14]
        eye_mask = x[:, 14:15].clamp(0.0, 1.0)
        face_weight = x[:, 4:5].clamp(0.0, 1.0)
        age = torch.sigmoid(self.age_logit)
        micro = (0.10 * detail + 0.025 * bump + 0.055 * age * age_delta)
        micro = micro * face_weight * (1.0 - eye_mask)
        canvas = albedo * (1.0 - eye_mask) + eyes * eye_mask
        # The network learns geometry/expression residual only.  A restrained
        # residual cannot repaint the face into a synthetic or scene-lit mask.
        return torch.clamp(canvas + micro.repeat(1, 3, 1, 1) +
                           0.08 * torch.tanh(y), -1.0, 1.0)


def _save(path, G, ds, name, reference_input, *, training_info=None):
    path = Path(path)
    ref = ds.reference_albedo_bgr
    bank = ds.material_bank or [{"passes": ds.reference_passes, "lm": ds.reference_lm,
                                 "yaw": 0.0, "mouth": 0.0, "eye": 0.0}]
    refs = np.stack([cv2.cvtColor(np.asarray(item["passes"]["albedo_rgb"], np.uint8),
                                  cv2.COLOR_RGB2BGR) for item in bank]).astype(np.uint8)
    lms = np.stack([np.asarray(item["lm"], np.float32) for item in bank]).astype(np.float32)
    state = {
        "rtv": 1, "kind": "generator", "char_model": PASS_MODEL_ID,
        "name": name, "character_label": name, "size": ds.size,
        "generator": G.state_dict(),
        "from_crops": len(ds), "input_channels": ALBEDO_INPUT_CHANNELS,
        "reference_conditioned": True, "decoder": "nearest_conv_albedo_v3",
        "references": torch.from_numpy(refs), "reference_landmarks": torch.from_numpy(lms),
        "reference_input": torch.from_numpy(ref),
        "pipeline": {"target_lowpass": False, "lighting_neutral": True,
                      "reference_albedo": True,
                      "skin_detail": True, "bump_cue": True, "eye_pass": True,
                      "basemesh_age": bool(ds.age_material.get("enabled")),
                      "age_weight": float(torch.sigmoid(G.age_logit.detach()).cpu()),
                      "scene_light": True, "edge_feather": True,
                      "renderer": "rtv_render_v2_float_source",
                      "internal_precision": "float32",
                      "source_texture_precision": "float16"},
        "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
        "colour": ds.colour_id, "anatomy": ANATOMY_ID,
    }
    if training_info:
        state["training"] = dict(training_info)
    if ds.reference_passes is not None:
        state["reference_passes"] = {
            k: torch.from_numpy(v.copy()) for k, v in ds.reference_passes.items()
        }
    state["material_bank"] = [{
        "landmarks": torch.from_numpy(np.asarray(item["lm"], np.float32)),
        "yaw": float(item.get("yaw", 0.0)),
        "mouth": float(item.get("mouth", 0.0)),
        "eye": float(item.get("eye", 0.0)),
        "passes": {k: torch.from_numpy(np.asarray(v).copy())
                   for k, v in item["passes"].items()},
    } for item in bank]
    state["basemesh_age"] = {
        **ds.age_material,
        "weight": float(torch.sigmoid(G.age_logit.detach()).cpu()),
        "detail_delta": torch.from_numpy(ds.age_detail.astype(np.float16)),
    }
    source_rgb = ds.reference_albedo_bgr.astype(np.float32) / 255.0
    state["source_texture_f16"] = torch.from_numpy(
        np.ascontiguousarray(source_rgb.astype(np.float16)))
    # Never write directly over a usable model.  A power loss or forced close
    # may leave the temporary file incomplete, while the last valid .rtv stays
    # untouched.  os.replace via Path.replace is atomic on the same drive.
    partial = path.with_suffix(path.suffix + ".partial")
    partial.unlink(missing_ok=True)
    torch.save(state, partial)
    partial.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Material-pass RTV character trainer")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--stop-file", default="",
                    help="When this file appears, export a valid .rtv after the current batch and stop")
    ap.add_argument("--limit", type=int, default=0,
                    help="Evenly sampled crops for a quick validation; 0 uses all")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    name = a.name or Path(a.dir).name
    emit("prepare_start", name=name, directory=str(a.dir))
    ds = PassSet(a.dir, a.size, limit=a.limit)
    batch = a.batch if a.size <= 512 else max(1, a.batch // 2)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=a.workers,
                    drop_last=True, pin_memory=(dev == "cuda"),
                    persistent_workers=a.workers > 0)
    G = AlbedoCharGenerator().to(dev)
    opt = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    rtv = out_dir / f"{name}.rtv"
    stop_file = Path(a.stop_file) if a.stop_file else None
    if stop_file:
        stop_file.unlink(missing_ok=True)
    t0, step = time.time(), 0
    stopped = False
    completed_epochs = 0
    emit("start", name=name, model=PASS_MODEL_ID, passes=True, crops=len(ds),
         size=a.size, batch=batch, device=dev)
    for ep in range(a.epochs):
        for b in dl:
            x = b["input"].to(dev); face = b["face"].to(dev); w = b["weight"].to(dev)
            mask = (w > 0.01).float()
            gen = G(x)
            recon = (torch.abs(gen - face) * w).sum() / (w.sum() * 3.0 + 1e-6)
            detail = _detail_loss(gen, face, mask)
            eye = x[:, 14:15] * mask
            eye_loss = (torch.abs(gen - face) * eye).sum() / (eye.sum() * 3.0 + 1e-6)
            loss = 8.0 * recon + 4.0 * detail + 4.0 * eye_loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 20 == 0:
                emit("step", epoch=ep, step=step, recon=round(recon.item(), 4),
                     detail=round(detail.item(), 4), eye=round(eye_loss.item(), 4),
                     age=round(float(torch.sigmoid(G.age_logit.detach()).cpu()), 4),
                     mins=round((time.time() - t0) / 60, 2))
            if a.preview_every and step % a.preview_every == 0:
                with torch.no_grad():
                    def image(t):
                        y = ((t[0].detach().cpu().permute(1, 2, 0).numpy() + 1) * 127.5)
                        return cv2.cvtColor(y.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    target_preview = image(face); output_preview = image(gen)
                    cv2.putText(target_preview, "LIGHTING-NEUTRAL ALBEDO TARGET", (18, 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(output_preview, "TRAINED IDENTITY MATERIAL", (18, 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
                    pv = cv2.hconcat([target_preview, output_preview])
                    preview = out_dir / f"_{name}_passes_preview.jpg"
                    cv2.imwrite(str(preview), pv, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    emit("preview", path=str(preview))
            step += 1
            if stop_file and stop_file.exists():
                stopped = True
                emit("stop_requested", epoch=ep, step=step,
                     message="Stop received. Exporting a safe .rtv now...")
                break
            if a.max_steps and step >= a.max_steps:
                break
        if stopped:
            break
        completed_epochs = ep + 1
        if a.max_steps and step >= a.max_steps:
            break
    _save(rtv, G, ds, name, ds.reference_albedo_bgr,
          training_info={"requested_epochs": int(a.epochs),
                         "completed_epochs": int(completed_epochs),
                         "steps": int(step), "stopped_early": bool(stopped)})
    if stop_file:
        stop_file.unlink(missing_ok=True)
    if stopped:
        emit("finish", out=str(rtv), stopped=True, steps=step,
             epochs=completed_epochs,
             message=f"{name}.rtv safely exported from current training progress")
    else:
        emit("finish", out=str(rtv), stopped=False, steps=step,
             epochs=completed_epochs,
             message=f"{name}.rtv lighting-neutral material training complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
