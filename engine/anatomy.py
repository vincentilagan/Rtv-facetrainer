# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Face anatomy in canonical space: weights, colour zones, depth, normals.

Because align.py puts every face in the SAME place, the eye is always where the
eye is - in every crop, of every character, forever. So these maps are computed
against one fixed geometry and are exact for all of them.

Nothing here ever touches an output pixel. It produces:
  - a WEIGHT map   -> how much the trainer cares about each part
  - ZONE masks     -> where colour is read from and injected into
  - a DEPTH map    -> how far each part sticks out (MediaPipe's real z)
  - a NORMAL map   -> which way the skin faces, so we know where light lands

The landmark groups are read from MediaPipe's own published sets. They are not
typed from memory - a wrong index here would be invisible and poison everything
downstream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# v2: true outlines instead of convex hulls, mesh-shaped face mask (the nose tip
# was cut on 84% of full profiles), inward-only feathering, per-region feather,
# and colour normalisation now reads the mesh, not a hull that included the wall.
# v1 crops have hull-read colour baked into their pixels: do not mix.
ANATOMY_ID = "rtv_anatomy_v2"


def _conns(name):
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as C
    return getattr(C, f"FACE_LANDMARKS_{name}")


def _ring(name) -> list[list[int]]:
    """Every closed loop in a group, each IN THE ORDER IT GOES AROUND.

    Measured: the lips are TWO loops of 20, the outer edge and the inner edge of
    the mouth opening. The first version returned one loop and called it the
    lips, and the mouth weight came out 1.5 instead of 3.0 because only a sliver
    got painted. Which loop is the outer one depends on the face in front of us,
    so that choice is made at fill time by area, not here by index.

    sorted({...}) was the bug that started all of this. It returns the points of
    an eye in index order, which is not the order they sit around the eye, so a
    polygon drawn through them is a star. That is why the code fell back on a
    convex hull, and a hull rounds off the exact corners that make an eye an eye
    and spans the exact notch that makes a nose a nose.

    Measured: the eye, iris, lips and face oval are each a single clean cycle.
    """
    nbr: dict[int, list[int]] = {}
    for c in _conns(name):
        nbr.setdefault(c.start, []).append(c.end)
        nbr.setdefault(c.end, []).append(c.start)
    if any(len(v) != 2 for v in nbr.values()):
        raise ValueError(f"{name} is not made of rings")
    rings, seen = [], set()
    for start in sorted(nbr):
        if start in seen:
            continue
        ring, prev, cur = [start], None, start
        seen.add(start)
        while True:
            a, b = nbr[cur]
            nxt = a if a != prev else b
            if nxt == start:
                break
            ring.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        rings.append(ring)
    return rings


def _chains(name) -> list[list[int]]:
    """An open arc, not a closed loop. The eyebrows come as two of these."""
    nbr: dict[int, list[int]] = {}
    for c in _conns(name):
        nbr.setdefault(c.start, []).append(c.end)
        nbr.setdefault(c.end, []).append(c.start)
    ends = [p for p, v in nbr.items() if len(v) == 1]
    out, seen = [], set()
    for e in ends:
        if e in seen:
            continue
        chain, prev, cur = [e], None, e
        seen.add(e)
        while True:
            nxts = [n for n in nbr[cur] if n != prev]
            if not nxts:
                break
            prev, cur = cur, nxts[0]
            chain.append(cur)
            seen.add(cur)
        out.append(chain)
    return out


def _groups():
    """MediaPipe's published landmark sets -> {name: ordered point indices}.

    Groups that are a single loop store that loop. The lips are two loops (outer
    edge, mouth opening), kept separately in "lips_rings"; "lips" stays the flat
    point list for anything that only needs positions.
    """
    g = {}
    for n in ("left_eye", "right_eye", "left_iris", "right_iris"):
        (g[n],) = _ring(n.upper())
    (g["oval"],) = _ring("FACE_OVAL")
    g["lips_rings"] = _ring("LIPS")
    g["lips"] = [p for r in g["lips_rings"] for p in r]
    g["left_brow"] = _chains("LEFT_EYEBROW")[0]
    g["right_brow"] = _chains("RIGHT_EYEBROW")[0]
    # The nose is neither: its connections are a little graph, not an outline. It
    # gets its shape from the mesh triangles instead, which is where a nose tip
    # actually lives.
    g["nose"] = sorted({p for c in _conns("NOSE") for p in (c.start, c.end)})
    return g


@dataclass
class Region:
    """One anatomical part: what it is, how much it matters, where it reads colour."""
    name: str
    anatomy: str
    weight: float
    zone: str
    groups: list[str]
    # Softens the edge INWARD only, so weights never step and never spill, as a
    # fraction of THIS region's own radius. There is deliberately no "grow":
    # every mask ends exactly on its own surface.
    feather: float = 0.20


# The weights. Identity does not live evenly across a face: the eyes carry it,
# the forehead carries almost none. The old build spent as much effort on blank
# forehead skin as on an iris - this is how that stops.
REGIONS: list[Region] = [
    Region("iris",  "iris, pupil",                     5.0, "orbital", ["left_iris", "right_iris"]),
    Region("eyes",  "orbicularis oculi, lids, canthi", 5.0, "orbital", ["left_eye", "right_eye"]),
    Region("brows", "corrugator, frontalis edge",      4.0, "orbital", ["left_brow", "right_brow"]),
    Region("nose",  "nasal dorsum, tip, alae",         4.0, "central", ["nose"]),
    Region("mouth", "orbicularis oris, vermillion",    3.0, "lower",   ["lips"]),
]
REGIONS_BY_NAME = {r.name: r for r in REGIONS}

BASE_WEIGHT = 1.0        # skin the regions do not claim (forehead, cheek)
OUTSIDE_WEIGHT = 0.0     # beyond the face oval: not ours, the plate keeps it

# Colour zones follow the LIGHT, not the muscles. A face is never one colour:
# the forehead catches the key, the sockets sit in shadow, the nose divides them.
# Matching a whole face with one number flattens exactly what makes it look real.
ZONES = ["upper", "orbital", "central", "mid", "lower"]


def _soften(m: np.ndarray, feather_px: float) -> np.ndarray:
    """Feather INWARD. The mask never grows past the surface it belongs to.

    A plain blur pushes the edge outward by roughly its radius, and outward means
    onto the background. That is how a face mask ends up reading a wall as skin
    and a weight map ends up sitting on the forehead and beyond. Blurring and then
    clipping back to the original keeps the falloff entirely inside: soft edge,
    zero spacing.
    """
    if feather_px <= 0:
        return m
    return np.minimum(cv2.GaussianBlur(m, (0, 0), feather_px), m)


def _fill(shape, poly_xy, feather_px=0.0) -> np.ndarray:
    """Fill a contour's TRUE outline. Never a hull.

    An eye, a lip and a face-in-profile are all concave. A convex hull spans every
    notch it finds, which is why the nose tip landed outside the face oval on 906
    of 3,616 crops and got a training weight of zero.
    """
    m = np.zeros(shape, np.float32)
    p = np.asarray(poly_xy, np.float32).round().astype(np.int32)
    if len(p) >= 3:
        cv2.fillPoly(m, [p], 1.0)
    return _soften(m, feather_px)


def _fill_arc(shape, poly_xy, thick_px, feather_px=0.0) -> np.ndarray:
    """An open arc has no inside. An eyebrow is a stroke, so draw it as one."""
    m = np.zeros(shape, np.float32)
    p = np.asarray(poly_xy, np.float32).round().astype(np.int32)
    if len(p) >= 2:
        cv2.polylines(m, [p], False, 1.0, max(1, int(thick_px)), cv2.LINE_AA)
    return _soften(m, feather_px)


def _fill_tris(shape, lm, tri, feather_px=0.0) -> np.ndarray:
    """Fill the mesh itself. This is what shapes to the nose.

    The face oval is a ring around the jaw and forehead. On a profile the nose
    sticks out past it, so anything keyed off the oval cuts the nose off. The
    mesh has nose triangles, so filling the mesh follows the nose by construction.

    The mesh has no triangles across the eye openings or inside the mouth, so a
    raw fill leaves holes exactly where identity lives. Measured: 2,261 px of them
    per frontal crop, and the weight map multiplies by this mask, so an unpatched
    fill silently zeroes the eyes it just weighted at 5x. Anything the face
    encloses is face.
    """
    m = np.zeros(shape, np.float32)
    p = lm[:, :2].round().astype(np.int32)
    cv2.fillPoly(m, [p[t] for t in tri], 1.0)

    solid = (m > 0.5).astype(np.uint8)
    outside = solid.copy()
    h, w = shape
    cv2.floodFill(outside, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    m[(outside == 0) & (solid == 0)] = 1.0        # trapped by the face = face
    return _soften(m, feather_px)


class Anatomy:
    """The maps for one canonical face size."""

    def __init__(self, size: int):
        self.size = size
        self.groups = _groups()

    # ---- landmarks ------------------------------------------------------

    def landmarks(self, face_bgr: np.ndarray, landmarker) -> np.ndarray | None:
        """478 landmarks on an ALIGNED crop. Returns (478,3) in pixels, or None.

        This never sees a video frame - only a sharp crop that already passed the
        quality gates. That is why it does not care about motion blur: it never
        meets any. YuNet does the frame; this only ever measures.
        """
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
        res = landmarker.detect(img)
        if not res.face_landmarks:
            return None
        s = self.size
        lm = res.face_landmarks[0]
        # x,y are normalised to the image; z is in the SAME scale as x, measured
        # from the head centre - negative is toward the camera. It is relative,
        # not millimetres, which is all we need: the nose is in front of the cheek.
        return np.array([[p.x * s, p.y * s, p.z * s] for p in lm], dtype=np.float32)

    # ---- is the tracking trustworthy? -----------------------------------

    # MEASURED across 1,915 real crops of two characters, not chosen. The spread
    # was tight and near-identical between them, so anything outside these bounds
    # is not a rare face, it is bad tracking.
    #
    #   nose-jaw depth     median 0.401   0.5th pct 0.183   (never negative)
    #   nose-eye depth     median 0.218   0.5th pct 0.082
    #   interocular/width  median 0.407   0.5th pct 0.203   (0.20 = full profile)
    #   height/width       median 1.173   0.5th pct 1.013
    #
    # The bounds sit well outside the real spread: they are here to catch
    # landmarks that are WRONG, not faces that are unusual.
    LIMITS = {
        "nose_jaw": (0.10, 0.70),      # nose must sit in front of the jaw
        "nose_eye": (0.03, 0.50),      # and in front of the eyes
        "interocular": (0.15, 0.60),   # eye spacing against face width
        "aspect": (0.85, 1.70),        # face height against width
        # Ratios alone miss one failure: landmarks that collapse toward a point.
        # Everything shrinks together so every ratio stays perfect, while the
        # tracking is really a small blob in the middle of a normal-looking face.
        # Alignment puts the face at a known size in the crop, so a fit that is
        # far off that is wrong no matter how good its proportions are.
        "fill": (0.35, 1.30),          # face width against the crop width
    }

    def measure(self, lm: np.ndarray) -> dict:
        """The four numbers that say whether these landmarks make sense."""
        z = lm[:, 2]
        z = 1.0 - (z - z.min()) / max(float(np.ptp(z)), 1e-6)
        g = self.groups
        oval = lm[g["oval"], :2]
        w = max(float(oval[:, 0].max() - oval[:, 0].min()), 1e-6)
        h = float(oval[:, 1].max() - oval[:, 1].min())
        le = lm[g["left_eye"], :2].mean(0)
        re = lm[g["right_eye"], :2].mean(0)
        return {
            "nose_jaw": float(z[g["nose"]].mean() - z[g["oval"]].mean()),
            "nose_eye": float(z[g["nose"]].mean() - z[g["left_eye"] + g["right_eye"]].mean()),
            "interocular": float(np.linalg.norm(le - re) / w),
            "aspect": float(h / w),
            "fill": float(w / self.size),
        }

    def check(self, lm: np.ndarray) -> tuple[bool, str]:
        """Should this crop be trained on?

        The landmarks are the basis for fitting the replacement face. Bad tracking
        here fits the wrong face there, and it does it silently: the crop looks
        like a face, so nothing complains until the render is already wrong.

        MediaPipe returning SOMETHING is not the same as it being right. On an
        extreme profile it will guess, and its guess passes every other gate.
        """
        m = self.measure(lm)
        for key, (lo, hi) in self.LIMITS.items():
            v = m[key]
            if not (lo <= v <= hi):
                return False, f"{key}={v:.3f} outside {lo}..{hi}"
        return True, ""

    # ---- maps -----------------------------------------------------------

    def face_mask(self, lm: np.ndarray, feather: float = 0.010) -> np.ndarray:
        """Everything the face covers, nose tip included. The mesh, not the oval."""
        return _fill_tris((self.size, self.size), lm, self._tessellation(),
                          feather_px=self.size * feather)

    def _feather_for(self, r: "Region", lm: np.ndarray) -> float:
        """Soften by the size of the PART, not the size of the face.

        An iris is about 20px across. Feathering it by a fraction of a 512px face
        eats the whole thing, and measured, it did: iris weight fell from 5.0 to
        1.01, which is plain skin. The old code hid this by dilating first, which
        is the very spacing we are removing. So the falloff is a fraction of each
        region's own radius, and a small part gets a small feather.
        """
        pts = np.concatenate([lm[self.groups[g], :2] for g in r.groups])
        radius = 0.5 * float(min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        return float(np.clip(radius * r.feather, 0.6, self.size * 0.01))

    def _region_mask(self, r: "Region", lm: np.ndarray) -> np.ndarray:
        s = self.size
        f = self._feather_for(r, lm)
        if r.name == "nose":
            # Not an outline, so take the mesh triangles that ARE the nose.
            # Two of three vertices is the line: demanding all three keeps only
            # triangles strictly inside the point set, and measured, that is ZERO
            # of 854 - the nose mask was empty and the nose trained at weight 1.
            keep = set(self.groups["nose"])
            tri = self._tessellation()
            sel = tri[np.array([sum(v in keep for v in t) >= 2 for t in tri])]
            return _fill_tris((s, s), lm, sel, feather_px=f)
        if r.name == "mouth":
            # The outer of the two lip loops, chosen by area on THIS face. Index
            # order cannot tell outer from inner; the actual polygon can.
            rings = self.groups["lips_rings"]
            areas = [cv2.contourArea(lm[rg, :2].astype(np.float32)) for rg in rings]
            return _fill((s, s), lm[rings[int(np.argmax(areas))], :2], feather_px=f)
        if r.name == "brows":
            m = np.zeros((s, s), np.float32)
            for g in r.groups:
                m = np.maximum(m, _fill_arc((s, s), lm[self.groups[g], :2],
                                            thick_px=s * 0.030, feather_px=f))
            return m
        m = np.zeros((s, s), np.float32)
        for g in r.groups:                 # each contour on its own: two eyes are
            m = np.maximum(m, _fill((s, s), lm[self.groups[g], :2], feather_px=f))
        return m                           # not one polygon spanning the nose

    def weight_map(self, lm: np.ndarray) -> np.ndarray:
        """How much the trainer cares about each pixel. Painted, not guessed.

        This is the IDENTITY weighting: eyes high, forehead low, because that is
        where a person lives. It is NOT the weighting a pose solve wants, which
        needs the rigid bone and specifically avoids the eyes and mouth because
        they move. Two different jobs. Do not feed this one to a solver.
        """
        s = self.size
        face = self.face_mask(lm)
        w = face * BASE_WEIGHT                        # skin we own, but cheaply
        for r in REGIONS:
            w = np.maximum(w, self._region_mask(r, lm) * r.weight)
        w *= (face > 0.01)                            # outside the face: zero
        return w

    def zone_masks(self, lm: np.ndarray) -> dict[str, np.ndarray]:
        """Where each colour zone reads and writes. Follows the light."""
        s = self.size
        face = self.face_mask(lm)
        brow_y = float(np.mean(lm[self.groups["left_brow"] + self.groups["right_brow"], 1]))
        eye_y = float(np.mean(lm[self.groups["left_eye"] + self.groups["right_eye"], 1]))
        nose_y = float(np.max(lm[self.groups["nose"], 1]))
        lip_y = float(np.min(lm[self.groups["lips"], 1]))

        band = lambda y0, y1: ((np.arange(s)[:, None] >= y0) & (np.arange(s)[:, None] < y1)).astype(np.float32) * np.ones((1, s), np.float32)
        out = {
            "upper":   band(0, brow_y),                 # forehead: catches the key light
            "orbital": band(brow_y, eye_y + (nose_y - eye_y) * 0.25),   # sockets: shadow
            "central": self._region_mask(REGIONS_BY_NAME["nose"], lm),
            "mid":     band(eye_y + (nose_y - eye_y) * 0.25, lip_y),    # cheeks: true skin tone
            "lower":   band(lip_y, s),                  # mouth, jaw: falls into shadow
        }
        # the nose is its own zone; take it out of the bands it overlaps
        for k in ("orbital", "mid"):
            out[k] = np.clip(out[k] - out["central"], 0, 1)
        # Every zone is clipped to the FACE, not to a hull around it. This is the
        # line that stops a zone reading the wall behind the head as skin.
        return {k: np.clip(v * face, 0, 1) for k, v in out.items()}

    def _tessellation(self) -> np.ndarray:
        """MediaPipe's 468-point mesh as triangles. Cached - it never changes."""
        if getattr(self, "_tris", None) is not None:
            return self._tris
        from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as C
        edges = {(min(c.start, c.end), max(c.start, c.end))
                 for c in C.FACE_LANDMARKS_TESSELATION}
        nbr: dict[int, set[int]] = {}
        for a, b in edges:
            nbr.setdefault(a, set()).add(b)
            nbr.setdefault(b, set()).add(a)
        tris = set()
        for a, b in edges:
            for c in nbr[a] & nbr[b]:       # a triangle = an edge + a common neighbour
                tris.add(tuple(sorted((a, b, c))))
        self._tris = np.array(sorted(tris), dtype=np.int32)
        return self._tris

    def depth_map(self, lm: np.ndarray) -> np.ndarray:
        """Dense relative depth, interpolated ACROSS THE MESH TRIANGLES.

        MediaPipe's z is relative, not millimetres - which is all we need: the
        nose is in front of the cheek, the socket behind the brow.

        The interpolation matters more than it looks. Scattering 478 points and
        blurring the gaps produces a lumpy surface, and the normal map is the
        GRADIENT of this - so every lump becomes a ridge, and the face lights up
        like a tiger. Filling each mesh triangle from its own three corners gives
        a continuous surface, which is what the mesh is for.
        """
        s = self.size
        # Clip to the mesh's own footprint. The old oval hull cut the nose's
        # depth off on profiles, which then bent the normals at the cut.
        face = self.face_mask(lm, feather=0.0)
        z = lm[:, 2].astype(np.float32)
        z = 1.0 - (z - z.min()) / max(float(np.ptp(z)), 1e-6)   # 1 = closest to camera

        depth = np.zeros((s, s), np.float32)
        xy = lm[:, :2].astype(np.float32)
        for i0, i1, i2 in self._tessellation():
            p = xy[[i0, i1, i2]]
            zz = z[[i0, i1, i2]]
            x0, y0 = np.floor(p.min(0)).astype(int)
            x1, y1 = np.ceil(p.max(0)).astype(int) + 1
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, s), min(y1, s)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            # barycentric: every pixel inside gets a true blend of the 3 corners
            d = ((p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) +
                 (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1]))
            if abs(d) < 1e-8:
                continue
            w0 = ((p[1, 1] - p[2, 1]) * (xx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (yy - p[2, 1])) / d
            w1 = ((p[2, 1] - p[0, 1]) * (xx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (yy - p[2, 1])) / d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            patch = w0 * zz[0] + w1 * zz[1] + w2 * zz[2]
            sub = depth[y0:y1, x0:x1]
            sub[inside] = patch[inside]

        depth = cv2.GaussianBlur(depth, (0, 0), s * 0.004)   # kill the triangle seams only
        return np.clip(depth * (face > 0.01), 0, 1)

    def normal_map(self, depth: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Which way the skin faces, from the depth gradient.

        A face is not flat, so light does not land on it evenly. The normal says
        where a cheek turns away and where the nose catches the key - which is
        what makes a colour match read as lighting instead of a stain.
        Returned as RGB in 0..1: the usual tangent-space normal map.
        """
        d = depth.astype(np.float32) * (self.size * 0.35) * strength
        dzdx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=5)
        dzdy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=5)
        n = np.dstack([-dzdx, -dzdy, np.ones_like(d)])
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-8
        return (n * 0.5 + 0.5).astype(np.float32)
