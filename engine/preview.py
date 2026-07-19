# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Diagnostics. What the engine sees - for US, never for the output.

Nothing in this file can reach a rendered frame. It exists so that when a scan
goes wrong you SEE it going wrong, on the actual face, instead of finding out
hours later in a bad render.

Every silent failure this project has paid for would have been obvious here:
the mirrored second face, the doubled brows, the model that ignored identity.
They were all invisible until the output was already ruined.
"""
from __future__ import annotations

import cv2
import numpy as np


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def heat(m: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """A 0..N map as a heatmap. Blue = ignored, red = the engine cares most."""
    v = m.astype(np.float32)
    hi = float(vmax if vmax is not None else max(v.max(), 1e-6))
    return cv2.applyColorMap((np.clip(v / hi, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


def over(face: np.ndarray, m: np.ndarray, vmax: float | None = None, a: float = 0.6) -> np.ndarray:
    """Heatmap laid over the face, so you can see WHERE it landed."""
    h = heat(m, vmax)
    return cv2.addWeighted(face, 1 - a, h, a, 0)


def depth_view(d: np.ndarray) -> np.ndarray:
    """Depth as a surface. Bright = closer to camera."""
    return cv2.applyColorMap((np.clip(d, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def normal_view(n: np.ndarray) -> np.ndarray:
    """The normal map as it really is: RGB = XYZ facing."""
    return cv2.cvtColor((np.clip(n, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def relight(face: np.ndarray, n: np.ndarray, direction=(-0.5, -0.6, 0.6)) -> np.ndarray:
    """Light the face from a made-up direction using the normals.

    This is the honest test of whether the normals mean anything. If the map is
    real, a light from the upper-left throws a shadow on the RIGHT of the nose -
    and you can see it move as you move the light. If the normals are noise, this
    looks like static and we know before we ever trust it for colour work.
    """
    v = np.asarray(direction, np.float32)
    v /= np.linalg.norm(v) + 1e-8
    nn = (n * 2.0 - 1.0)
    lam = np.clip((nn * v).sum(axis=2), 0, 1)
    lit = face.astype(np.float32) * (0.35 + 0.85 * lam[..., None])
    return np.clip(lit, 0, 255).astype(np.uint8)


def zones_view(face: np.ndarray, zones: dict) -> np.ndarray:
    """The 5 colour zones, each a colour. They must not overlap or leave gaps."""
    colours = {
        "upper":   (60, 180, 255),   # forehead - catches the key
        "orbital": (200, 80, 200),   # sockets  - always shadow
        "central": (80, 255, 120),   # nose     - divides light and shade
        "mid":     (255, 180, 60),   # cheeks   - truest skin tone
        "lower":   (90, 120, 255),   # jaw      - falls into shadow
    }
    canvas = np.zeros_like(face, np.float32)
    for name, m in zones.items():
        c = np.array(colours.get(name, (255, 255, 255)), np.float32)
        canvas += m[..., None] * c
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    return cv2.addWeighted(face, 0.45, canvas, 0.55, 0)


def panel(face: np.ndarray, weight: np.ndarray, zones: dict,
          depth: np.ndarray, normal: np.ndarray, tile: int = 300) -> np.ndarray:
    """The whole diagnostic, one image. This is what we watch while it scans."""
    r = lambda x: cv2.resize(x, (tile, tile), interpolation=cv2.INTER_AREA)
    f = r(face)
    row1 = cv2.hconcat([
        _label(f, "crop (aligned)"),
        _label(r(over(face, weight, vmax=5.0)), "weights  blue=0  red=x5"),
        _label(r(zones_view(face, zones)), "colour zones"),
    ])
    row2 = cv2.hconcat([
        _label(r(depth_view(depth)), "depth  bright=closer"),
        _label(r(normal_view(normal)), "normals  rgb=xyz"),
        _label(r(relight(face, normal)), "relit from upper-left (normals proof)"),
    ])
    return cv2.vconcat([row1, row2])
