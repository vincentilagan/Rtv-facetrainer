# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Colour: strip it at harvest, inject the plate's own at swap. The open pipe.

    COLOUR_ID = "rtv_colour_v2"

Identity and lighting are different things and must never be baked together. A
model trained on "President under a warm office lamp" will fight every plate it
lands on - it has learned the lamp as part of his face.

So: normalise on the way in, inject on the way out.

    harvest :  crop -> normalise -> the model learns the FACE, not the room
    swap    :  generated face + the PLATE's colour, zone by zone -> paste

That is why one .rtv serves rain at night and a warm interior. The lighting was
never in it.

What normalise does NOT do: flatten the face. It shifts and scales the whole crop,
so the light-to-shadow gradient across the face survives - that gradient is the
shape of the person's face, and throwing it away would cost us the very thing the
depth and normal maps exist to protect. It removes the exposure, the white
balance, and the grade. Not the modelling.
"""
from __future__ import annotations

import cv2
import numpy as np

# v2 is a dataset boundary: v1 applied the face-derived LAB transform to the
# entire crop. v2 applies it only inside the measured face mesh, so old and new
# crops must never be mixed in one training set.
COLOUR_ID = "rtv_colour_v2"

# Where every harvested crop is normalised to, in LAB.
#
# MEASURED on 15 real unprocessed faces, not chosen. This matters: in OpenCV LAB,
# a=128 b=128 is neutral GREY, and the first version of this file used exactly
# that - which dragged every crop toward grey and turned the whole faceset blue.
# Skin is not grey. It is warm: reddish in a, yellowish in b, roughly 13-15 away
# from neutral. Normalising to grey does not remove the room's lighting, it
# removes the person's skin.
#
#     measured:  L 159.9 +/- 54.0    a 141.1 +/- 8.0    b 143.1 +/- 7.2
#
# Fixed forever. Change these and every crop ever harvested becomes incompatible
# with every model trained on them - the same class of mistake as changing the
# alignment, and just as invisible until the render is ruined.
CANON_MEAN = np.array([160.0, 141.0, 143.0], dtype=np.float32)
CANON_STD = np.array([54.0, 8.0, 7.0], dtype=np.float32)


def _stats(lab: np.ndarray, mask: np.ndarray | None = None):
    """Mean and spread per LAB channel, over `mask` if given."""
    if mask is None:
        flat = lab.reshape(-1, 3)
    else:
        sel = mask > 0.02
        if sel.sum() < 32:
            return None, None
        flat = lab[sel]
    return flat.mean(axis=0), flat.std(axis=0) + 1e-5


def normalise(face_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Strip exposure, white balance and grade. Keep the modelling.

    `mask` should be the face oval when you have it: measuring over the whole crop
    lets the background decide the correction, so a bright window behind someone
    would darken their face.
    """
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean, std = _stats(lab, mask)
    if mean is None:
        return face_bgr.copy()
    corrected = (lab - mean) / std * CANON_STD + CANON_MEAN
    if mask is None:
        out = corrected
    else:
        # Read statistics from the face mesh, but do not colour-grade the room,
        # hair or the grey crop fill with the face's correction. The old code
        # measured the right pixels and then applied the transform to EVERY
        # pixel, which taught the character generator rectangular background
        # gradients that later appeared as bands/grid around the face.
        alpha = np.clip(mask.astype(np.float32), 0.0, 1.0)[..., None]
        out = lab * (1.0 - alpha) + corrected * alpha
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def read_zones(plate_face_bgr: np.ndarray, zones: dict[str, np.ndarray]) -> dict:
    """Measure the REAL face in the shot, zone by zone.

    One number for a whole face is what flattens a swap. Light comes from
    somewhere: the forehead catches it, the sockets sit in shadow, the nose splits
    the two. Five zones keep that.
    """
    lab = cv2.cvtColor(plate_face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = {}
    for name, m in zones.items():
        mean, std = _stats(lab, m)
        if mean is not None:
            out[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return out


def inject(face_bgr: np.ndarray, zone_stats: dict, zones: dict[str, np.ndarray],
           amount: float = 1.0) -> np.ndarray:
    """Push the plate's colour into the generated face, zone by zone.

    Each zone is corrected toward what the plate actually shows there, then the
    corrections are blended with the zone masks - which are soft and overlap at
    their edges, so no zone boundary can print a line across the face.

    This, not the feather, is what makes the paste edge disappear: an edge is only
    visible when the colours disagree. Get this right and there is nothing for the
    boundary to reveal.
    """
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    acc = np.zeros_like(lab)
    wsum = np.zeros(lab.shape[:2], np.float32)

    for name, m in zones.items():
        st = zone_stats.get(name)
        if st is None:
            continue
        src_mean, src_std = _stats(lab, m)
        if src_mean is None:
            continue
        tgt_mean = np.array(st["mean"], np.float32)
        tgt_std = np.array(st["std"], np.float32)
        corrected = (lab - src_mean) / src_std * tgt_std + tgt_mean
        blended = lab * (1 - amount) + corrected * amount
        acc += blended * m[..., None]
        wsum += m

    keep = wsum > 1e-3
    out = lab.copy()
    out[keep] = acc[keep] / wsum[keep][..., None]
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
