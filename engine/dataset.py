# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Feeds the trainer: a crop, its character, and its anatomy weight map.

The weight map is painted here, from the landmarks the harvest already measured.
MediaPipe is not run again: measuring 2,000 crops on every one of 80 epochs would
cost nine minutes a run to learn nothing new.

Every faceset is checked for the same stamps it was built with. A folder aligned
by a different detector, or normalised to a different colour, cannot join the
others: that mismatch is the ghosting, and it is invisible until the render.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from align import ALIGNMENT_ID
from anatomy import ANATOMY_ID, Anatomy
from colour import COLOUR_ID
from detect import DETECTOR_ID


class Faceset(Dataset):
    """All characters under one folder. One crop at a time, with who it is."""

    def __init__(self, root: str | Path, size: int = 512, augment: bool = True,
                 only: str | None = None):
        """only: load a single character by folder name. Character-mode training
        fits one person onto an already-trained base, so it neither needs nor
        wants the rest of the crops folder."""
        self.root = Path(root)
        self.size = size
        self.augment = augment
        self.an = Anatomy(size)

        self.characters: list[str] = []
        self.items: list[tuple[int, Path, str]] = []      # (character index, jpg, key)
        self.landmarks: dict[str, np.ndarray] = {}

        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            if only is not None and d.name != only:
                continue
            crops = sorted(p for p in d.glob("*.jpg") if not p.name.startswith("_"))
            lm_file = d / "landmarks.npz"
            if not crops or not lm_file.exists():
                continue
            state = d / "_harvest.json"
            harvest_size = size
            if state.exists():
                s = json.loads(state.read_text(encoding="utf-8"))
                for key, want in (("alignment", ALIGNMENT_ID), ("detector", DETECTOR_ID),
                                  ("colour", COLOUR_ID), ("anatomy", ANATOMY_ID)):
                    got = s.get(key)
                    if got is not None and got != want:
                        raise RuntimeError(
                            f"{d.name} was built with {key}={got}, this build uses {want}. "
                            f"Training on both is what causes ghosting. Re-harvest it.")
                harvest_size = int(s.get("size", size))
            lms = np.load(lm_file)
            idx = len(self.characters)
            self.characters.append(d.name)
            # Landmarks are stored in HARVEST pixels. Training may run at another
            # size, and the crop gets resized on load, so the landmarks must move
            # with it. Unscaled, a 768 harvest trained at 512 paints every weight
            # 1.5x too far down-right: the eye weight lands on the cheek, and the
            # mouth falls off the canvas entirely. Measured before this line
            # existed: lips at y=520-578 on a 512 map, mouth weight 0.
            scale = size / float(harvest_size)
            for c in crops:
                if c.stem in lms.files:
                    self.items.append((idx, c, f"{d.name}/{c.stem}"))
                    self.landmarks[f"{d.name}/{c.stem}"] = lms[c.stem] * scale

        if not self.items:
            what = f"character {only}" if only else "usable crops"
            raise RuntimeError(f"No {what} under {self.root}. Harvest it first.")
        if only is None and len(self.characters) < 2:
            # BASE training only. Fitting one character onto a finished base is
            # the normal daily job and needs exactly one folder.
            raise RuntimeError(
                f"Only {len(self.characters)} character in {self.root}. The BASE learns to tell "
                f"people apart, so it needs at least two, and it learns what a FACE is from many. "
                f"Harvest more people, they do not have to be cast.")

    @property
    def n_characters(self) -> int:
        return len(self.characters)

    def __len__(self):
        return len(self.items)

    def _load(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return np.full((self.size, self.size, 3), 114, np.uint8)
        if img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, i):
        char_idx, path, key = self.items[i]
        img = self._load(path)
        lm = self.landmarks[key].copy()

        if self.augment and random.random() < 0.5:
            # Mirroring is the one augmentation that is safe here: a face is
            # roughly symmetric, and the alignment forbids a flip, so the model
            # never sees a mirrored face otherwise. Anything that moved the face
            # would break the fixed geometry the weight map depends on.
            img = np.ascontiguousarray(img[:, ::-1])
            lm[:, 0] = self.size - lm[:, 0]

        weight = self.an.weight_map(lm)

        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).float()
        x = x.permute(2, 0, 1) / 127.5 - 1.0
        return {
            "face": x,
            "id": torch.tensor(char_idx, dtype=torch.long),
            "weight": torch.from_numpy(weight).float()[None],   # 1,H,W
        }
