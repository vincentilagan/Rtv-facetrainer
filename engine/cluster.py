# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Separate people. Takes a folder of harvested crops that may hold several faces
mixed together and splits them into one folder per person, by recognising who is
who, exactly like the old cluster did.

    CLUSTER_ID = "rtv_dlib_v1"

MediaPipe finds and measures faces but cannot tell two people apart: its landmarks
describe a face's shape and pose, not its identity. Telling President from the
First Lady needs a face-recognition embedding, which is what the old build got
from insightface. This uses dlib's recognition model instead: its code and model
are under a permissive licence, so it can ship in a commercial product, and it is
used only to sort files, never baked into a .rtv.

No video is re-read. It works on the crops already on disk, so a mixed harvest is
fixed in place without losing a single frame.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet  # noqa: F401

CLUSTER_ID = "rtv_dlib_v1"


def emit(kind, **kw):
    print(json.dumps({"ev": kind, **kw}), flush=True)


def crops_in(folder: Path):
    return sorted(p for p in folder.glob("*.jpg") if not p.name.startswith("_"))


class Recogniser:
    """dlib's 128-d face embedding. Close vectors are the same person."""

    def __init__(self):
        import dlib
        import face_recognition_models as m
        self._sp = dlib.shape_predictor(m.pose_predictor_five_point_model_location())
        self._rec = dlib.face_recognition_model_v1(m.face_recognition_model_location())
        self._rect = dlib.rectangle

    def embed(self, bgr: np.ndarray) -> np.ndarray:
        # The crop is already aligned and the face fills it, so the whole image is
        # the face rectangle: no second detector needed.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        shape = self._sp(rgb, self._rect(0, 0, w, h))
        return np.array(self._rec.compute_face_descriptor(rgb, shape, 1), dtype=np.float32)


class OnlineClusterer:
    """Sorts faces into people AS THEY ARRIVE, so a harvest separates live instead
    of dumping everyone in one folder and splitting afterwards.

    Each person is a running average of their face embeddings. A new face joins the
    nearest person if it is close enough, otherwise it starts a new one. This is
    single-pass and cannot see the future, so it is slightly looser than a batch
    clustering, but it is what lets 'people found: N' climb while the scan runs.
    """

    def __init__(self, root, size, colour_id, threshold=0.5, prefix="person", single=None):
        self.root = Path(root)
        self.threshold = threshold
        self.prefix = prefix
        self.size = size
        self.colour_id = colour_id
        # single: one fixed folder of this name, no recognition. This is the plain
        # harvest for a video that is one person; recognition only runs when the
        # footage actually holds several people.
        self.single = single
        self.rec = None if single else Recogniser()
        self.people: list[dict] = []

    def _new(self, name=None) -> dict:
        name = name or f"{self.prefix}_{len(self.people) + 1}"
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        # Resume: continue numbering after whatever crops are already there.
        existing = [int(p.stem) for p in d.glob("*.jpg")
                    if not p.name.startswith("_") and p.stem.isdigit()]
        p = {"name": name, "dir": d, "centroid": None, "count": 0,
             "n": max(existing) + 1 if existing else 0, "lm": {}}
        self.people.append(p)
        return p

    def assign(self, face_bgr: np.ndarray) -> dict:
        if self.single is not None:
            return self.people[0] if self.people else self._new(self.single)
        emb = self.rec.embed(face_bgr)
        best, bd = None, 1e18
        for p in self.people:
            if p["centroid"] is None:
                continue
            d = float(np.linalg.norm(emb - p["centroid"]))
            if d < bd:
                best, bd = p, d
        if best is None or bd > self.threshold:
            best = self._new()
        c, k = best["centroid"], best["count"]
        best["centroid"] = emb.copy() if c is None else (c * k + emb) / (k + 1)
        best["count"] = k + 1
        return best

    def save(self, person: dict, face_bgr: np.ndarray, lm: np.ndarray) -> str:
        key = f"{person['n']:06d}"
        cv2.imwrite(str(person["dir"] / f"{key}.jpg"), face_bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        person["lm"][key] = lm.astype(np.float32)
        person["n"] += 1
        return key

    def flush(self, person: dict, extra: dict):
        np.savez_compressed(person["dir"] / "landmarks.npz", **person["lm"])
        st = {"character": person["name"], "size": self.size, "colour": self.colour_id,
              "cluster": CLUSTER_ID, "crops": person["n"], "landmarks": len(person["lm"])}
        st.update(extra)
        (person["dir"] / "_harvest.json").write_text(json.dumps(st, indent=2), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Split a mixed crop folder into one folder per person.")
    p.add_argument("--dir", required=True, help="A character/crops folder to separate.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="How close two faces must be to count as the same person. "
                        "Lower splits more, higher merges more. 0.5 is dlib's usual line.")
    p.add_argument("--min-size", type=int, default=15,
                   help="Clusters smaller than this are stray detections, not a person.")
    p.add_argument("--prefix", default="person", help="Folder name prefix: person_1, person_2 ...")
    return p.parse_args()


def main() -> int:
    a = parse_args()
    import dlib

    root = Path(a.dir)
    crops = crops_in(root)
    if not crops:
        emit("error", message=f"No crops in {root}")
        return 1

    lm_file = root / "landmarks.npz"
    lms = dict(np.load(lm_file).items()) if lm_file.exists() else {}
    state = {}
    sf = root / "_harvest.json"
    if sf.exists():
        state = json.loads(sf.read_text(encoding="utf-8"))

    emit("start", folder=str(root), crops=len(crops), cluster=CLUSTER_ID)
    rec = Recogniser()

    descs, keep = [], []
    for i, c in enumerate(crops):
        img = cv2.imread(str(c))
        if img is None:
            continue
        descs.append(dlib.vector(rec.embed(img).astype(np.float64)))
        keep.append(c)
        if i % 100 == 0:
            emit("progress", done=i, of=len(crops))

    emit("clustering", faces=len(descs))
    labels = dlib.chinese_whispers_clustering(descs, a.threshold)
    n_clusters = len(set(labels))

    # Rank clusters biggest first, drop the tiny stray ones.
    from collections import Counter
    counts = Counter(labels)
    ranked = [lab for lab, n in counts.most_common() if n >= a.min_size]
    emit("clusters", found=n_clusters, kept=len(ranked),
         sizes=[counts[l] for l in ranked])

    # Move each kept cluster into its own folder, carrying its landmarks and stamps.
    made = []
    for rank, lab in enumerate(ranked, start=1):
        name = f"{a.prefix}_{rank}"
        dst = root.parent / name
        # If separating IN PLACE inside a single character folder, nest under it.
        if dst.exists() and dst != root:
            name = f"{root.name}_{a.prefix}_{rank}"
            dst = root.parent / name
        dst.mkdir(parents=True, exist_ok=True)
        sub_lms = {}
        n = 0
        for c, l in zip(keep, labels):
            if l != lab:
                continue
            shutil.move(str(c), str(dst / c.name))
            if c.stem in lms:
                sub_lms[c.stem] = lms[c.stem]
            n += 1
        if sub_lms:
            np.savez(dst / "landmarks.npz", **sub_lms)
        st = dict(state)
        st.update({"character": name, "crops": n, "landmarks": len(sub_lms),
                   "cluster": CLUSTER_ID, "clustered_from": root.name})
        st.pop("videos_done", None)
        (dst / "_harvest.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
        made.append({"name": name, "crops": n})
        emit("person", name=name, crops=n)

    emit("finish", people=len(made), breakdown=made)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
