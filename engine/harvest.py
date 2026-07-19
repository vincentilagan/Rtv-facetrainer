# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Build a character's faceset from video. YuNet-aligned, gated, colour-normalised.

    py harvest.py --videos "D:/president" --out data/President --name President

Point it at a folder of .mp4 and leave it. It finds the face, aligns it the one
way this project aligns faces, throws away anything that would poison training,
strips the room's lighting, and writes crops.

The gates matter more than the count. 3,000 clean, varied crops beat 30,000 that
include motion blur, burned-in captions and half-faces at the frame edge - the
model cannot un-learn rubbish, it just gets better at reproducing it.

Every crop is stamped with the alignment, detector and colour IDs. A faceset can
therefore never be silently mixed with one built differently - which is exactly
how an earlier build spent weeks producing doubled brows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet  # noqa: F401  (silences mediapipe/glog telemetry; must precede cv2)
from align import ALIGNMENT_ID, crop, outside_ratio
from anatomy import ANATOMY_ID, Anatomy
from colour import COLOUR_ID, normalise
from detect import DETECTOR_ID, Detector

LANDMARKS = "landmarks.npz"
MATERIAL_RAW_COLOUR_ID = "rtv_material_raw_v3"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = "_harvest.json"
DEFAULT_LANDMARKER = ROOT / "models" / "face_landmarker.task"


def parse_args():
    p = argparse.ArgumentParser(description="Build a character faceset from video.")
    p.add_argument("--videos", required=True, help="Folder scanned recursively for .mp4")
    p.add_argument("--out", required=True, help="Where the crops go, e.g. data/President")
    p.add_argument("--name", default="", help="Character name. Defaults to the out folder name.")
    p.add_argument("--size", type=int, default=512,
                   help="Crop size. Harvest at the BIGGEST you may ever train at - "
                        "downscaling later is free, detail thrown away is gone. But do "
                        "not exceed the real face size in the footage: that only upscales blur.")
    p.add_argument("--fps", type=float, default=6.0,
                   help="Faces sampled per SECOND. Frame-rate independent, unlike a stride: "
                        "a 24fps and a 60fps clip give the same coverage.")
    p.add_argument("--min-score", type=float, default=0.5, help="Detector confidence.")
    p.add_argument("--cluster", action="store_true",
                   help="The video holds several different people: recognise and separate "
                        "them into one folder each. Off = everything is one person.")
    p.add_argument("--max-faces", type=int, default=8,
                   help="Most people to separate in one frame (cluster mode).")
    p.add_argument("--cluster-threshold", type=float, default=0.5,
                   help="How close two faces must be to count as the same person.")
    p.add_argument("--min-face", type=int, default=160,
                   help="Minimum face width in the SOURCE, in pixels. Below this the crop is "
                        "upscaled blur pretending to be data.")
    p.add_argument("--min-sharp", type=float, default=20.0, help="Laplacian variance. Rejects motion blur.")
    p.add_argument("--max-text", type=float, default=0.04,
                   help="Reject if this much of the face is near-white: a burned-in caption sitting on it.")
    p.add_argument("--max-outside", type=float, default=0.40,
                   help="Reject if this much ran off the frame. Close-ups sit near 25%%.")
    p.add_argument("--no-colour-norm", action="store_true",
                   help="Keep the original lighting. Only for inspecting what the gates saw.")
    p.add_argument("--raw-material", action="store_true",
                   help="Save untouched aligned RGB for the lighting-neutral v3 material trainer. "
                        "No face-mask colour correction is written into the crop.")
    p.add_argument("--landmarker", default=str(DEFAULT_LANDMARKER),
                   help="MediaPipe face_landmarker.task. Measures only - never in the render.")
    p.add_argument("--preview-every", type=int, default=0,
                   help="Write a diagnostics panel every N kept crops, for the app to show. "
                        "0 = off. This is what lets you watch the scan instead of trusting it.")
    p.add_argument("--resume", action="store_true", help="Skip videos already done.")
    p.add_argument("--max-crops", type=int, default=0,
                   help="Validation cap; 0 harvests the full source")
    return p.parse_args()


def emit(kind, **kw):
    print(json.dumps({"ev": kind, **kw}), flush=True)


def crops_in(folder: Path) -> list[Path]:
    """The character's crops. Never the housekeeping files, which start with _."""
    return sorted(p for p in folder.glob("*.jpg") if not p.name.startswith("_"))


def sharpness(bgr, mask=None) -> float:
    """Focus score, optionally measured only on the anatomical face."""
    lap = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
    if mask is None:
        return float(lap.var())
    sel = mask > 0.25
    return float(lap[sel].var()) if sel.sum() >= 32 else 0.0


_OVAL = {}


def centre_oval(size: int) -> np.ndarray:
    """A rough face oval, for measuring only - not for pasting."""
    m = _OVAL.get(size)
    if m is None:
        m = np.zeros((size, size), np.float32)
        cv2.ellipse(m, (size // 2, int(size * 0.50)), (int(size * 0.40), int(size * 0.50)),
                    0, 0, 360, 1.0, -1)
        _OVAL[size] = m
    return m


def text_ratio(face: np.ndarray) -> float:
    """How much of the central face is near-pure-white.

    Burned-in titles ("with Patrick") are bright white and land across the face.
    Skin, hair and clothing never are. An earlier build trained on hundreds of
    faces with captions printed over them before anyone noticed.
    """
    oval = centre_oval(face.shape[0])
    white = np.all(face >= 238, axis=2)
    inside = white[oval > 0.5]
    return float(inside.mean()) if inside.size else 0.0


def main() -> int:
    a = parse_args()
    videos_root = Path(a.videos)
    if not videos_root.exists():
        raise SystemExit(f"no such folder: {videos_root}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or out.name

    state_file = out / STATE
    requested_colour = (MATERIAL_RAW_COLOUR_ID if a.raw_material else
                        ("none" if a.no_colour_norm else COLOUR_ID))
    done: set[str] = set()
    if a.cluster and a.resume and state_file.exists():
        emit("refused", message="Multi-person harvest cannot safely resume from a mixed folder. "
             "Choose a new output/name so each person starts with a clean folder.")
        return 2
    if state_file.exists():
        prev = json.loads(state_file.read_text(encoding="utf-8"))
        # A faceset built a different way cannot be added to. Say so, do not mix.
        for key, now in (("alignment", ALIGNMENT_ID), ("detector", DETECTOR_ID),
                         ("colour", requested_colour), ("anatomy", ANATOMY_ID), ("size", a.size)):
            was = prev.get(key)
            if was is not None and was != now:
                emit("refused", field=key, was=was, now=now,
                     message=f"This faceset was built with {key}={was}, you are now using {now}. "
                             f"Mixing them is what causes ghosting. Harvest to a new folder.")
                return 2
        if a.resume:
            done = set(prev.get("videos_done", []))

    videos = sorted(p for p in videos_root.rglob("*") if p.suffix.lower() == ".mp4")
    todo = [v for v in videos if str(v) not in done]
    emit("start", character=out.name, videos=len(videos), todo=len(todo), out=str(out),
         size=a.size, alignment=ALIGNMENT_ID, detector=DETECTOR_ID, colour=COLOUR_ID,
         anatomy=ANATOMY_ID)
    if not todo:
        emit("finish", character=out.name, crops=len(crops_in(out)), message="Nothing new to do.")
        return 0

    clusterer = None
    if a.cluster:
        # Online recognition happens while the video is being read. This is the
        # real multi-person path: every accepted crop is assigned immediately to
        # person_1/person_2/... and its landmarks travel with it.
        from cluster import OnlineClusterer
        existing = list(out.parent.glob(f"{out.name}_person_*"))
        if existing:
            emit("refused", message=f"Output already has multi-person folders: {existing[0]}. "
                 "Choose a new name/output folder to avoid mixing facesets.")
            return 2
        clusterer = OnlineClusterer(out.parent, a.size, colour_id=COLOUR_ID,
                                    threshold=a.cluster_threshold,
                                    prefix=f"{out.name}_person")
        det = Detector(a.landmarker, score=a.min_score, max_faces=a.max_faces)
    else:
        # Single-character fast path: keep only the one detected face per frame.
        det = Detector(a.landmarker, score=a.min_score, max_faces=1)

    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=a.landmarker),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))
    an = Anatomy(a.size)
    if a.preview_every:
        import preview as pv

    colour_id = requested_colour
    lm_store: dict[str, np.ndarray] = {}
    lm_file = out / LANDMARKS
    if lm_file.exists():
        lm_store = {k: v for k, v in np.load(lm_file).items()}
    n = len(crops_in(out))
    videos_done = list(done)
    rej = {"score": 0, "small": 0, "blur": 0, "text": 0, "outside": 0,
           "no_landmarks": 0, "bad_tracking": 0}
    bad_reasons: dict[str, int] = {}
    kept = 0

    for vi, video in enumerate(todo):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            emit("skip", path=str(video), reason="cannot open")
            continue
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        stride = max(1, int(round(src_fps / a.fps))) if a.fps > 0 else 1
        emit("video", index=vi + 1, of=len(todo), name=video.name, frames=total,
             fps=round(src_fps, 2), stride=stride)

        vid_kept = 0
        fi = 0
        while True:
            if a.max_crops and kept >= a.max_crops:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if fi % stride == 0:
                for f in det.detect(frame):
                    # --- gates, cheapest first: never pay to align a reject ---
                    if f.score < a.min_score:
                        rej["score"] += 1; continue
                    if f.width < a.min_face:
                        rej["small"] += 1; continue

                    face, _ = crop(frame, f.kps, a.size)

                    if outside_ratio(face) > a.max_outside:
                        rej["outside"] += 1; continue
                    if sharpness(face) < a.min_sharp:
                        rej["blur"] += 1; continue
                    if text_ratio(face) > a.max_text:
                        rej["text"] += 1; continue

                    # Anatomy enters HERE, not later. A crop MediaPipe cannot read
                    # has no weight map and no zones, so it can never be trained on
                    # properly - better to drop it now than to carry it for weeks.
                    lm = an.landmarks(face, landmarker)
                    if lm is None:
                        rej["no_landmarks"] += 1; continue

                    # MediaPipe returning something is not the same as it being
                    # right. On an extreme profile it guesses, and a guess passes
                    # every other gate: the crop looks like a face. But these
                    # landmarks are what the replacement face will be fitted to,
                    # so a wrong one here is a wrong face in the render.
                    ok, why = an.check(lm)
                    if not ok:
                        rej["bad_tracking"] += 1
                        bad_reasons[why.split("=")[0]] = bad_reasons.get(why.split("=")[0], 0) + 1
                        continue

                    # A sharp hairline or background can make the whole-crop
                    # score pass while the actual eyes/nose are motion-blurred.
                    # Identity detail must be judged inside the measured mesh.
                    if sharpness(face, an.face_mask(lm)) < a.min_sharp:
                        rej["blur"] += 1; continue

                    if not a.no_colour_norm and not a.raw_material:
                        # Measure over the face MESH, nose included, nothing else.
                        # The old convex hull spanned the profile's silhouette, so
                        # on a turned head it read the wall behind the face as
                        # skin - visible in the zone preview as colour bands
                        # running off the cheek onto the background.
                        face = normalise(face, an.face_mask(lm))

                    if clusterer is not None:
                        person = clusterer.assign(face)
                        key = clusterer.save(person, face, lm)
                    else:
                        key = f"{n:06d}"
                        cv2.imwrite(str(out / f"{key}.jpg"), face, [cv2.IMWRITE_JPEG_QUALITY, 96])
                        lm_store[key] = lm.astype(np.float32)
                    n += 1; kept += 1; vid_kept += 1
                    if a.max_crops and kept >= a.max_crops:
                        break

                    if kept % 50 == 0:
                        if clusterer is None:
                            np.savez_compressed(lm_file, **lm_store)
                        else:
                            for person in clusterer.people:
                                np.savez_compressed(person["dir"] / LANDMARKS, **person["lm"])
                    if a.preview_every and kept % a.preview_every == 0:
                        d = an.depth_map(lm)
                        panel = pv.panel(face, an.weight_map(lm), an.zone_masks(lm), d,
                                         an.normal_map(d), tile=260)
                        cv2.imwrite(str(out / "_preview.jpg"), panel,
                                    [cv2.IMWRITE_JPEG_QUALITY, 88])
                        emit("preview", path=str(out / "_preview.jpg"), crop=key)
                if fi % (stride * 40) == 0:
                    seen = kept + sum(rej.values())
                    emit("progress", frame=fi, of=total, kept=kept,
                         rejected=sum(rej.values()),
                         bad_tracking=rej["bad_tracking"],
                         tracking_rate=round(rej["bad_tracking"] / max(seen, 1), 3))
            fi += 1
        cap.release()
        videos_done.append(str(video))
        if clusterer is None:
            np.savez_compressed(lm_file, **lm_store)
            state_file.write_text(json.dumps({
                "character": out.name, "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                "colour": colour_id, "anatomy": ANATOMY_ID, "size": a.size,
                "crops": n, "landmarks": len(lm_store), "videos_done": videos_done,
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, indent=2), encoding="utf-8")
        else:
            for person in clusterer.people:
                clusterer.flush(person, {
                    "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                    "anatomy": ANATOMY_ID, "videos_done": videos_done,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
        emit("video_done", name=video.name, kept=vid_kept, total=n)
        if a.max_crops and kept >= a.max_crops:
            break

    if clusterer is not None:
        for person in clusterer.people:
            clusterer.flush(person, {
                "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                "anatomy": ANATOMY_ID, "videos_done": videos_done,
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        breakdown = [{"name": p["name"], "crops": p["n"]} for p in clusterer.people]
        emit("finish", character=out.name, people=len(breakdown), crops=n,
             kept=kept, rejected=sum(rej.values()), breakdown=breakdown,
             message=f"{out.name}: separated {len(breakdown)} people ({n} crops total).")
        return 0

    np.savez_compressed(lm_file, **lm_store)
    seen = kept + sum(rej.values())
    emit("finish", character=out.name, crops=n, landmarks=len(lm_store),
         kept=kept, rejected=sum(rej.values()), breakdown=rej,
         tracking_rate=round(rej["bad_tracking"] / max(seen, 1), 3),
         tracking_reasons=bad_reasons,
         message=f"{out.name}: {n} crops ({kept} new). Rejected {sum(rej.values())} - " +
                 ", ".join(f"{v} {k}" for k, v in rej.items() if v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
