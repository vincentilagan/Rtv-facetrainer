# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""The composer. Puts a replacement face back into the plate so it looks like it
was filmed, not pasted.

    COMPOSITE_ID = "rtv_compose_v1"

The face pixels come from a PROVIDER, and the provider is pluggable on purpose:

    TextureProvider    the reference photo warped onto the mesh. Instant, no
                       training, but flat and papery. For previews only.
    GeneratorProvider  the trained .rtv generator. Photoreal skin, because it
                       learned real skin. The real answer, once the base is trained.

Everything ELSE in this file is the same either way, which is the point: build the
blending once, swap the face source in later. The blend is what makes a swap sit in
the shot, and it is these layers, in this order:

    colour   match the replacement's colour to the plate's face, per light zone,
             so a face lit warm on one side stays lit warm.
    relight   push the plate's own shading back onto the face using the normals,
             so the light lands where the scene's light is, not the photo's.
    paste     Laplacian-blend through a feathered mesh mask: soft on the big
             shapes, sharp on the detail, no seam, no blur of the face itself.
    motion    blur the face by how fast it is moving this frame, measured from the
             track, so a fast turn smears the same way the plate does.
    grain     borrow the plate's own sensor noise, so a clean render stops looking
             cleaner than the footage around it.

None of it invents identity. The face is the provider's; this only makes it belong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet  # noqa: F401
from anatomy import REGIONS_BY_NAME, ZONES, Anatomy

COMPOSITE_ID = "rtv_compose_v1"


def swap_mask(an: Anatomy, lm: np.ndarray, size: int) -> np.ndarray:
    """The face area to REPLACE with a wide, soft photographic edge.

    The reference mouth is now a provider layer, so the old mouth hole is gone;
    keeping it was cutting away the reference moustache and beard around the lips.
    """
    # Opacity that fades toward every edge like an airbrush, not a cutout. The
    # distance transform gives each pixel its distance from the nearest edge, so
    # the middle of the face is full and it fades to nothing over a wide band at
    # the corners, the hairline and around the eye and mouth holes. This is the
    # painted, faded-corner look, with no line anywhere.
    face = (an.face_mask(lm, feather=0.0) > 0.5).astype(np.uint8)
    region = face
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    # A WIDE soft fade at the outer edge (the sides especially must melt into the
    # plate, no hard silhouette.
    # A tighter fade keeps the reference moustache, beard and sideburn detail
    # opaque near the jaw instead of washing it out as transparent grey hair.
    # A broader alpha ramp lets the reference skin dissolve into hair, cheek
    # shadow and the original plate instead of ending as a paper-like rim.
    outer = np.clip(dist / (size * 0.16), 0, 1)
    outer = np.minimum(outer, cv2.GaussianBlur(outer, (0, 0), size * 0.010))
    return outer.astype(np.float32)


# ---------------------------------------------------------------- colour

def match_colour_zones(face: np.ndarray, target: np.ndarray, zones: dict,
                       strength: float = 1.0) -> np.ndarray:
    """Shift the face's colour toward the plate's, zone by zone, in LAB.

    One correction for the whole face flattens exactly what makes it read as lit: a
    forehead in the key and a jaw in shadow are different colours, and matching them
    together greys both. So each light zone is matched on its own.
    """
    f = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w0 = f.shape[:2]
    shift_field = np.zeros((h, w0, 3), np.float32)
    weight = np.zeros((h, w0, 1), np.float32)
    for name in ZONES:
        m = zones.get(name)
        if m is None or m.sum() < 30:
            continue
        wm = m[..., None]
        fm = (f * wm).sum((0, 1)) / (wm.sum() + 1e-6)
        tm = (t * wm).sum((0, 1)) / (wm.sum() + 1e-6)
        shift_field += wm * (tm - fm)
        weight += wm
    # Blur the accumulated correction and its support together, then divide.
    # Dividing first leaves a hard zero outside each zone; blurring that already
    # divided field creates the straight forehead band seen in the still render.
    # Normalising after the blur makes one continuous illumination field.
    sigma = h * 0.08
    shift_field = cv2.GaussianBlur(shift_field, (0, 0), sigma)
    weight = cv2.GaussianBlur(weight, (0, 0), sigma)
    if weight.ndim == 2:
        weight = weight[..., None]
    support = weight[..., 0]
    shift_field = (shift_field / (weight + 1e-6)) * strength
    shift_field[support < 0.04] = 0.0
    shift_field = np.clip(shift_field,
                          np.array([-22.0, -10.0, -10.0], np.float32),
                          np.array([22.0, 10.0, 10.0], np.float32))
    out = f + shift_field
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- relight

def relight(face: np.ndarray, normals: np.ndarray, target: np.ndarray,
            mask: np.ndarray, strength: float = 0.42) -> np.ndarray:
    """Push the plate's scene light onto the reconstructed face.

    Colour-matching moves the average; it cannot put a shadow on the correct cheek.
    First fit the target's low-frequency luminance against the target normals as a
    diffuse light field, then keep a restrained residual for cast/occlusion shadow.
    The generated identity supplies albedo and detail; the plate supplies the light.
    """
    fg = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = mask > 0.05
    if m.sum() < 30:
        return face
    # Transfer the plate's low-frequency illumination field, not its raw colour.
    # The colour pass already aligns skin tone; using a raw pixel difference here
    # burns warm noses and makes the face look painted. Normals are RGB-encoded in
    # 0..1, so decode them back to tangent-space -1..1 before fitting the light.
    n = normals.astype(np.float32) * 2.0 - 1.0
    sigma = max(face.shape[0] * 0.045, 2.0)
    low_target = cv2.GaussianBlur(tg, (0, 0), sigma)
    sel = m & np.isfinite(low_target) & np.isfinite(n).all(axis=2)
    if sel.sum() < 30:
        return face

    # A first-order Lambert/shadow fit: ambient + light dot normal. This follows
    # the scene light direction instead of stamping a flat dark overlay on the
    # reconstructed identity.
    X = np.concatenate([np.ones((*n.shape[:2], 1), np.float32), n], axis=2)
    coef, _, _, _ = np.linalg.lstsq(X[sel], low_target[sel], rcond=None)
    diffuse = np.maximum((X @ coef), 1.0)
    diffuse /= float(np.median(diffuse[sel]) + 1e-3)

    # Preserve a softened part of the video's cast/occlusion shadow that a single
    # normal vector cannot explain. Keep it restrained so target skin texture and
    # facial features do not become a second pasted face.
    observed = low_target / (float(np.median(low_target[sel])) + 1e-3)
    residual = observed / (diffuse + 1e-3)
    residual = cv2.GaussianBlur(residual, (0, 0), face.shape[0] * 0.018)
    field = diffuse * (1.0 + 0.55 * (residual - 1.0))
    field /= float(np.median(field[sel]) + 1e-3)
    field = np.clip(field, 0.62, 1.38)
    field = cv2.GaussianBlur(field, (0, 0), face.shape[0] * 0.010)
    gain = 1.0 + strength * (field - 1.0)
    relit = np.clip(face.astype(np.float32) * gain[..., None], 0, 255)
    alpha = np.clip(mask, 0.0, 1.0)[..., None]
    out = face.astype(np.float32) * (1.0 - alpha) + relit * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def match_scene_exposure(face: np.ndarray, target: np.ndarray,
                         mask: np.ndarray, strength: float = 0.72) -> np.ndarray:
    """Match broad scene exposure without flattening reference skin detail."""
    fg = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sigma = max(face.shape[0] * 0.055, 3.0)
    low_f = cv2.GaussianBlur(fg, (0, 0), sigma)
    low_t = cv2.GaussianBlur(tg, (0, 0), sigma)
    gain = (low_t + 6.0) / (low_f + 6.0)
    gain = cv2.GaussianBlur(gain, (0, 0), face.shape[0] * 0.025)
    gain = np.clip(1.0 + strength * (gain - 1.0), 0.58, 1.12)
    alpha = np.clip(mask, 0.0, 1.0)[..., None]
    out = face.astype(np.float32) * gain[..., None]
    return np.clip(face.astype(np.float32) * (1.0 - alpha) + out * alpha,
                   0, 255).astype(np.uint8)


def match_target_colour_checker(face: np.ndarray, target: np.ndarray,
                                mask: np.ndarray, strength: float = 0.62) -> np.ndarray:
    """Apply a restrained target-skin colour/contrast check without identity swap.

    This is the 2-D equivalent of separating a material's albedo from its light:
    the target supplies a broad, robust colour field while the reference keeps
    the high-frequency identity texture.  No target RGB pixels are pasted into
    the face, so the target nose/eyes cannot reappear as an overlay.
    """
    f = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = (mask > 0.12).astype(np.uint8)
    if int(m.sum()) < 100:
        return face
    # Ignore the silhouette and use robust interior statistics: clipped video
    # highlights must not become a burned reference face.
    inner = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    if int(inner.sum()) < 100:
        inner = m > 0
    sigma = max(face.shape[0] * 0.055, 3.0)
    lf = cv2.GaussianBlur(f, (0, 0), sigma)
    lt = cv2.GaussianBlur(t, (0, 0), sigma)
    f_l = f[..., 0][inner]; t_l = lt[..., 0][inner]
    fm = float(np.median(f_l)); tm = float(np.median(t_l))
    fp = np.percentile(f_l, [10, 90]); tp = np.percentile(t_l, [10, 90])
    fspan = max(float(fp[1] - fp[0]), 4.0)
    tspan = max(float(tp[1] - tp[0]), 4.0)
    # Burned/flat target footage gets a lower contrast transfer, never a wider
    # contrast range than the reference texture already has.
    contrast = float(np.clip(tspan / fspan, 0.55, 1.0))
    target_field = lt.copy()
    target_field[..., 0] = tm + (target_field[..., 0] - tm) * contrast
    # Broad target chroma; the reference's fine chroma/detail remains intact.
    delta = target_field - lf
    delta[..., 0] = np.clip(delta[..., 0], -24.0, 20.0)
    delta[..., 1:] = np.clip(delta[..., 1:], -10.0, 10.0)
    out = f + delta * float(np.clip(strength, 0.0, 1.0))
    # Preserve reference high-frequency skin identity after the low-frequency
    # target colour correction, like a Photoshop base + texture stack.
    out = np.clip(out, 0, 255)
    alpha = np.clip(mask, 0.0, 1.0)[..., None]
    corrected = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    return np.clip(face.astype(np.float32) * (1.0 - alpha) + corrected * alpha,
                   0, 255).astype(np.uint8)


def transfer_target_skin_field(face: np.ndarray, target: np.ndarray,
                               strength: float = 0.68) -> np.ndarray:
    """Transfer only the target's broad skin colour/light field.

    The replacement keeps its high-frequency reference texture.  Only the
    blurred LAB field is moved toward the aligned target, which is the important
    distinction between adopting scene colour and repainting away identity.
    """
    f = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    sigma = max(face.shape[0] * 0.055, 3.0)
    low_f = cv2.GaussianBlur(f, (0, 0), sigma)
    low_t = cv2.GaussianBlur(t, (0, 0), sigma)
    delta = low_t - low_f
    # Keep target colour responsive to exposure changes but stop clipped
    # highlights and chroma spikes from burning the reference skin.
    delta = np.clip(delta,
                    np.array([-28.0, -12.0, -12.0], np.float32),
                    np.array([28.0, 12.0, 12.0], np.float32))
    out = np.clip(f + delta * float(strength), 0, 255)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- paste

def _laplacian_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray, levels: int = 5):
    """Blend b into a through mask, band by band: soft joins on the big shapes,
    the fine detail of each kept where it belongs. This is the 'like Photoshop'
    join that hides the edge without smearing the face."""
    a = a.astype(np.float32); b = b.astype(np.float32)
    m = mask.astype(np.float32)
    if m.ndim == 2:
        m = np.repeat(m[..., None], 3, axis=2)   # 3 channels, or pyrDown drops the axis
    ga, gb, gm = [a], [b], [m]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1])); gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))
    out = gm[-1] * gb[-1] + (1 - gm[-1]) * ga[-1]
    for i in range(levels - 1, -1, -1):
        size = (ga[i].shape[1], ga[i].shape[0])
        up = cv2.pyrUp(out, dstsize=size)
        la = ga[i] - cv2.pyrUp(cv2.pyrDown(ga[i]), dstsize=size)
        lb = gb[i] - cv2.pyrUp(cv2.pyrDown(gb[i]), dstsize=size)
        out = up + gm[i] * lb + (1 - gm[i]) * la
    return np.clip(out, 0, 255).astype(np.uint8)


def paste_back(frame: np.ndarray, face: np.ndarray, M: np.ndarray,
               mask: np.ndarray) -> np.ndarray:
    """Warp the aligned face back to where it came from and blend it in.

    M is the frame->crop transform the alignment produced; its inverse puts the
    crop back on the exact pixels it was cut from, so the face lands where the real
    face was, at the real size and angle.
    """
    h, w = frame.shape[:2]
    Minv = cv2.invertAffineTransform(M)
    warped = cv2.warpAffine(face, Minv, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    wm = cv2.warpAffine(mask, Minv, (w, h), flags=cv2.INTER_LINEAR)
    return _laplacian_blend(frame, warped, wm)


# ---------------------------------------------------------------- motion + grain

def motion_blur(face: np.ndarray, velocity, face_width: float) -> np.ndarray:
    """Smear the face along its own motion, scaled to how far it moved this frame.

    The plate blurs when a head turns fast; a razor-sharp face pasted onto a blurred
    frame is the first thing an eye catches. The track already knows the velocity,
    so the blur is measured, not guessed."""
    vx, vy = float(velocity[0]), float(velocity[1])
    speed = (vx * vx + vy * vy) ** 0.5
    k = int(np.clip(speed / max(face_width, 1) * face.shape[0] * 0.5, 0, 31))
    if k < 3:
        return face
    ang = np.arctan2(vy, vx)
    kern = np.zeros((k, k), np.float32)
    cv2.line(kern, (0, k // 2), (k - 1, k // 2), 1, 1)
    M = cv2.getRotationMatrix2D((k / 2, k / 2), -np.degrees(ang), 1)
    kern = cv2.warpAffine(kern, M, (k, k))
    kern /= kern.sum() + 1e-6
    return cv2.filter2D(face, -1, kern)


def add_grain(face: np.ndarray, plate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Lend the plate's own noise to the face. A generated face is too clean; the
    grain around it is the tell. Measured off the plate near the face, not added
    from a table, so it matches this camera and this ISO."""
    pg = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    noise = pg - cv2.GaussianBlur(pg, (0, 0), 1.0)
    sigma = float(noise[mask < 0.05].std()) if (mask < 0.05).any() else float(noise.std())
    if sigma < 0.5:
        return face
    g = np.random.default_rng(0).normal(0, sigma, face.shape[:2]).astype(np.float32)
    return np.clip(face.astype(np.float32) + g[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- providers

class FaceProvider:
    """Gives the composer a replacement face for one aligned crop. Swappable: the
    same composer runs on a papery preview or the real generator."""
    def face(self, target_crop: np.ndarray, lm: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class TextureProvider(FaceProvider):
    """Placeholder: returns the reference photo as-is. Flat and papery on purpose,
    it exists only to prove the compositing before the generator is trained."""
    def __init__(self, reference_crop: np.ndarray):
        self.ref = reference_crop

    def face(self, target_crop, lm):
        return cv2.resize(self.ref, (target_crop.shape[1], target_crop.shape[0]))


def _warp_triangle(src, dst, t_src, t_dst):
    """Move one mesh triangle of the reference onto the target's triangle."""
    r1 = cv2.boundingRect(np.float32([t_src]))
    r2 = cv2.boundingRect(np.float32([t_dst]))
    if r2[2] <= 0 or r2[3] <= 0 or r1[2] <= 0 or r1[3] <= 0:
        return

    # Landmarks near the crop boundary can produce a triangle whose bounding
    # rectangle extends outside the image.  Slicing with that rectangle clips
    # the ROI silently, but the warped buffer keeps the old width, causing the
    # broadcast error seen during the new projection-aware training.
    sx0 = max(int(r1[0]), 0); sy0 = max(int(r1[1]), 0)
    sx1 = min(int(r1[0] + r1[2]), src.shape[1])
    sy1 = min(int(r1[1] + r1[3]), src.shape[0])
    dx0 = max(int(r2[0]), 0); dy0 = max(int(r2[1]), 0)
    dx1 = min(int(r2[0] + r2[2]), dst.shape[1])
    dy1 = min(int(r2[1] + r2[3]), dst.shape[0])
    if sx1 <= sx0 or sy1 <= sy0 or dx1 <= dx0 or dy1 <= dy0:
        return

    s = [(p[0] - sx0, p[1] - sy0) for p in t_src]
    d = [(p[0] - dx0, p[1] - dy0) for p in t_dst]
    patch = src[sy0:sy1, sx0:sx1]
    if patch.size == 0:
        return
    try:
        M = cv2.getAffineTransform(np.float32(s), np.float32(d))
    except cv2.error:
        return
    out_w, out_h = dx1 - dx0, dy1 - dy0
    warped = cv2.warpAffine(patch, M, (out_w, out_h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    mask = np.zeros((out_h, out_w, 3), np.float32)
    cv2.fillConvexPoly(mask, np.int32(d), (1, 1, 1), cv2.LINE_AA)
    roi = dst[dy0:dy1, dx0:dx1]
    roi[:] = roi * (1 - mask) + warped * mask


class MeshWarpProvider(FaceProvider):
    """The clean swap, no training. Takes ONE reference face of the character and
    bends it onto the target's mesh, triangle by triangle: the reference's eye
    lands on the target's eye, its nose on the target's nose. The face then wears
    the target's exact pose and expression, because it is warped to the target's
    own landmarks. It is a blood-donor match, same anatomy point to same anatomy
    point, so nothing is generated and nothing is guessed."""

    def __init__(self, reference_crop: np.ndarray, reference_lm: np.ndarray, size: int,
                 mouth_ref: np.ndarray | None = None,
                 mouth_lm: np.ndarray | None = None):
        self.ref = cv2.resize(reference_crop, (size, size))
        s = size / reference_crop.shape[0]
        self.ref_lm = reference_lm[:, :2] * s
        self.mouth_ref = cv2.resize(mouth_ref, (size, size)) if mouth_ref is not None else None
        self.mouth_lm = mouth_lm[:, :2].astype(np.float32) if mouth_lm is not None else None
        self.an = Anatomy(size)
        self.tri = self.an._tessellation()
        self.size = size

    def face(self, target_crop, lm):
        # Start from the reference, never from the plate crop. Starting from
        # target pixels makes uncovered mesh gaps behave like screen/multiply:
        # the original person's skin colour leaks through the replacement.
        # The final feather is the only controlled scene contribution.
        out = self.ref.copy()
        tgt = lm[:, :2]
        for a, b, c in self.tri:
            _warp_triangle(self.ref, out, [self.ref_lm[a], self.ref_lm[b], self.ref_lm[c]],
                           [tgt[a], tgt[b], tgt[c]])
        # The nose is already carried by the anatomical mesh.  Do not place a
        # second affine nose patch on top: that can duplicate the nostrils and
        # create a dark, misregistered layer.  The target fallback above also
        # guarantees that uncovered nose pixels remain opaque and scene-lit.
        # Inpaint the eyes CLEANLY. The fine triangles smear an eye into a dark
        # blob; a single affine per eye, from three eye points, keeps the iris and
        # catchlight intact, so the character's own detailed eyes come through.
        self._eye(out, tgt, (33, 133, 159, 145), "left_eye", target_crop)
        self._eye(out, tgt, (362, 263, 386, 374), "right_eye", target_crop)
        # Brows carry a strong part of identity too.  Restore each reference
        # brow with its own local transform so the mesh cannot smear the hairs
        # into the forehead or let the plate's brow show through.
        self._brow(out, tgt, self.an.groups["left_brow"])
        self._brow(out, tgt, self.an.groups["right_brow"])
        self._mouth(out, tgt)
        return out

    def _face_frame_transform(self, tgt):
        """Map the reference crop by stable face anchors, excluding nose shape."""
        frame_ids = np.array([33, 263, 10, 152], dtype=np.int32)
        M, _ = cv2.estimateAffinePartial2D(
            self.ref_lm[frame_ids], tgt[frame_ids], method=cv2.LMEDS)
        return M

    def _reference_nose(self, out, tgt, target_crop):
        """Gently restore reference-nose detail without making a hard patch.

        The reference supplies the identity texture, while the tracked mesh and
        the plate supply pose, scale and lighting.  Local LAB neutralisation is
        important here: without it, a warm reference nose can burn red after the
        global face colour match.
        """
        M = self._face_frame_transform(tgt)
        if M is None:
            return
        patch = cv2.warpAffine(self.ref, M, (out.shape[1], out.shape[0]),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        nose_ids = np.asarray(self.an.groups["nose"], dtype=np.int32)
        nose_pts = cv2.transform(self.ref_lm[nose_ids][None], M)[0]
        mask = np.zeros(out.shape[:2], np.float32)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(nose_pts)), 1.0)
        # Keep the mask on the anatomical nose surface.  The old large dilation
        # swallowed both cheeks and the moustache, which exposed the seam.
        k = max(3, int(self.size * 0.006) | 1)
        mask = cv2.GaussianBlur(mask, (0, 0), self.size * 0.012)
        mask = np.clip(mask, 0.0, 1.0)

        ys, xs = np.where(mask > 0.05)
        if len(xs) < 20:
            return
        # Match only the local nose illumination.  This preserves the reference
        # texture/shape but makes its colour follow the video rather than the
        # reference photograph.
        patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        target_lab = cv2.cvtColor(target_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        local = mask > 0.15
        pf = patch_lab[local].mean(axis=0)
        tf = target_lab[local].mean(axis=0)
        # Let the plate win on low-frequency colour/exposure.  The reference
        # still contributes the nose's texture and contour, but its bright
        # studio highlight must not survive as a glowing pasted patch.
        p_l = patch_lab[..., 0][local]
        t_l = target_lab[..., 0][local]
        p_std = float(p_l.std()) + 1e-3
        t_std = float(t_l.std()) + 1e-3
        l_scale = float(np.clip(t_std / p_std, 0.45, 1.10))
        patch_lab[..., 0] = tf[0] + (patch_lab[..., 0] - pf[0]) * l_scale
        patch_lab[..., 1:] += (tf[None, None, 1:] - pf[None, None, 1:])
        patch_lab = np.clip(patch_lab, 0, 255)
        patch = cv2.cvtColor(patch_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        # Low alpha prevents a second, differently lit nose from sitting on top
        # of the mesh.  It is still enough to bring back the reference's bridge,
        # tip and alar texture without changing the destination anatomy abruptly.
        mask = (mask * 0.58)[..., None]
        out[:] = (out * (1.0 - mask) + patch * mask).astype(np.uint8)

    def _brow(self, out, tgt, group):
        """Overlay one reference eyebrow with a soft, hair-preserving mask."""
        ids = np.asarray(group, dtype=np.int32)
        src = np.float32(self.ref_lm[ids])
        dst = np.float32(tgt[ids])
        M, _ = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=200, confidence=0.99)
        if M is None:
            mid = len(ids) // 2
            M = cv2.getAffineTransform(src[[0, mid, -1]], dst[[0, mid, -1]])
        brow = cv2.warpAffine(self.ref, M, (out.shape[1], out.shape[0]),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
        mask = np.zeros(out.shape[:2], np.float32)
        cv2.polylines(mask, [np.int32(dst)], False, 1.0,
                      max(3, int(out.shape[0] * 0.030)), cv2.LINE_AA)
        k = max(5, int(out.shape[0] * 0.012) | 1)
        mask = cv2.dilate(mask,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = cv2.GaussianBlur(mask, (0, 0), out.shape[0] * 0.010)[..., None]
        mask = np.clip(mask, 0.0, 1.0)
        out[:] = (out * (1 - mask) + brow * mask).astype(np.uint8)

    def _mouth(self, out, tgt):
        """Blend teeth/tongue/interior from an open-mouth harvest crop only when
        the target actually has an open mouth. Closed mouths keep the reference
        lips and surrounding moustache from the normal mesh.
        """
        if self.mouth_ref is None or self.mouth_lm is None:
            return
        rings = self.an.groups["lips_rings"]
        if len(rings) < 2:
            return

        def area(points, ring):
            return cv2.contourArea(points[ring, :2].astype(np.float32))

        # The smaller contour encloses the mouth opening.
        src_ring = min(rings, key=lambda r: area(self.mouth_lm, r))
        dst_ring = min(rings, key=lambda r: area(tgt, r))
        src_pts = np.float32(self.mouth_lm[src_ring])
        dst_pts = np.float32(tgt[dst_ring])
        mouth_w = max(float(np.ptp(dst_pts[:, 0])), 1.0)
        mouth_h = float(np.ptp(dst_pts[:, 1]))
        if mouth_h / mouth_w < 0.08:
            return
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if M is None:
            return
        patch = cv2.warpAffine(self.mouth_ref, M, (out.shape[1], out.shape[0]),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        mask = np.zeros(out.shape[:2], np.float32)
        cv2.fillPoly(mask, [np.int32(dst_pts)], 1.0)
        k = max(3, int(self.size * 0.008) | 1)
        mask = cv2.dilate(mask,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = cv2.GaussianBlur(mask, (0, 0), self.size * 0.010)[..., None]
        mask = np.clip(mask, 0.0, 1.0)
        out[:] = (out * (1.0 - mask) + patch * mask).astype(np.uint8)

    def _eye(self, out, tgt, idx, group, target_crop):
        a, b, top, bot = idx
        src = np.float32([self.ref_lm[a], self.ref_lm[b], self.ref_lm[top]])
        dst = np.float32([tgt[a], tgt[b], tgt[top]])
        M = cv2.getAffineTransform(src, dst)
        eye = cv2.warpAffine(self.ref, M, (out.shape[1], out.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Use the proven per-eye affine alignment: it keeps the reference iris,
        # pupil and catchlight intact while placing the complete eye on the
        # target landmarks.  The pixels determine the eye colour; there is no
        # blue/green/brown constant here.
        m = np.zeros(out.shape[:2], np.float32)
        pts = np.int32([tgt[i] for i in (a, top, b, bot)])
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1.0)
        # This is the old alignment's small, stable feather.  Larger dilation
        # was swallowing the lower lid and making the eye look cut or geometric.
        m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), out.shape[0] * 0.012)[..., None]
        m = np.clip(m, 0.0, 1.0)
        out[:] = (out * (1 - m) + eye * m).astype(np.uint8)

    def _eye_corners(self, out, tgt, idx, target_crop):
        """Smudge only the tracked lower eye corners, preserving identity."""
        a, b, top, bot = idx
        mask = np.zeros(out.shape[:2], np.float32)
        for corner in (a, b):
            centre = 0.68 * tgt[corner] + 0.32 * tgt[bot]
            axes = (max(5, int(out.shape[0] * 0.034)),
                    max(4, int(out.shape[0] * 0.024)))
            cv2.ellipse(mask, tuple(np.int32(centre)), axes, 0, 0, 360, 1.0, -1,
                        cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), out.shape[0] * 0.014)
        mask = np.clip(mask, 0.0, 1.0)[..., None]
        ref_soft = cv2.GaussianBlur(out, (0, 0), out.shape[0] * 0.004)
        plate_soft = cv2.GaussianBlur(target_crop, (0, 0), out.shape[0] * 0.004)
        layer = ref_soft.astype(np.float32) * 0.72 + plate_soft.astype(np.float32) * 0.28
        strength = mask * 0.72
        out[:] = (out * (1.0 - strength) + layer * strength).astype(np.uint8)


class GeneratorProvider(FaceProvider):
    """The real one: a trained character .rtv. It renders the character onto the
    TARGET's geometry, so the face comes out at the target's angle and expression."""

    def __init__(self, rtv_path, device="cpu"):
        import torch
        from train_char import CharGenerator, LegacyCharGenerator
        s = torch.load(rtv_path, map_location=device)
        if s.get("kind") != "generator":
            raise RuntimeError(f"{rtv_path} is not a generator .rtv (kind={s.get('kind')}).")
        self.size = s["size"]
        self.an = Anatomy(self.size)
        self.device = device
        self.torch = torch
        # Keep v1 pass models loadable while allowing the material-separated
        # v2 exporter to use the same runtime path.
        self.char_model = str(s.get("char_model", ""))
        self.pass_model = self.char_model.startswith("rtv_char_passes_")
        self.albedo_model = self.char_model.startswith("rtv_char_albedo_")
        # v1 .rtv files have no reference input and use five geometry channels;
        # v2 files use geometry plus three real RGB reference channels; the
        # experimental pass model uses geometry + target light + identity passes.
        self.input_channels = int(s.get("input_channels", 5))
        if self.pass_model or self.albedo_model:
            from train_char_passes import AlbedoCharGenerator, PassCharGenerator
            cls = AlbedoCharGenerator if self.albedo_model else PassCharGenerator
            self.G = cls(in_channels=self.input_channels).to(device)
            self.G.load_state_dict(s["generator"])
            self.model_arch = "albedo_v3" if self.albedo_model else "passes"
            if self.albedo_model:
                # V3 contains no scene light or target colour. The live video is
                # therefore the sole authority for both at render time.
                self.scene_light_strength = 0.78
                self.scene_exposure_strength = 0.72
                self.scene_colour_strength = 0.88
            else:
                # Legacy v2 pass models already received target low-frequency RGB.
                self.scene_light_strength = 0.28
                self.scene_exposure_strength = 0.18
                self.scene_colour_strength = 0.32
        else:
            self.G = CharGenerator(in_channels=self.input_channels).to(device)
            try:
                self.G.load_state_dict(s["generator"])
                self.model_arch = "current"
            except RuntimeError:
                if self.input_channels != 5:
                    raise
                # data_2.rtv was trained with the original transpose-convolution
                # decoder.  Load it with the matching graph so its learned weights
                # remain usable; new training still uses the smoother current graph.
                self.G = LegacyCharGenerator().to(device)
                self.G.load_state_dict(s["generator"])
                self.model_arch = "legacy"
        self.reference_bgr = None
        self.reference_float = None
        self.reference_lm = None
        self._reference_tensor = None
        self.reference_passes = s.get("reference_passes") if (self.pass_model or self.albedo_model) else None
        self.basemesh_age = s.get("basemesh_age") if self.albedo_model else None
        self.material_bank = s.get("material_bank") if self.albedo_model else None
        refs = s.get("references")
        ref_lms = s.get("reference_landmarks")
        ref_input = s.get("reference_input")
        source_texture = s.get("source_texture_f16")
        if ref_input is None and refs is not None:
            ref_input = refs[0]
        if ref_lms is not None:
            ref_lms = ref_lms.detach().cpu().numpy() if hasattr(ref_lms, "detach") else np.asarray(ref_lms)
            if len(ref_lms):
                self.reference_lm = ref_lms[0].astype(np.float32)
        if ref_input is not None:
            ref_input = ref_input.detach().cpu().numpy() if hasattr(ref_input, "detach") else np.asarray(ref_input)
            self.set_reference(ref_input, self.reference_lm)
        if source_texture is not None:
            source_texture = source_texture.detach().cpu().numpy() if hasattr(source_texture, "detach") else np.asarray(source_texture)
            self.set_reference_float(source_texture, self.reference_lm)
        self.G.eval()

    def set_reference(self, reference_bgr, lm=None):
        """Set the real RGB texture used by a reference-conditioned generator."""
        ref = np.asarray(reference_bgr)
        if ref.ndim != 3:
            return
        self.reference_bgr = cv2.resize(ref.astype(np.uint8), (self.size, self.size),
                                        interpolation=cv2.INTER_AREA)
        self.reference_lm = None if lm is None else np.asarray(lm, np.float32)
        self._reference_tensor = None

    def set_reference_float(self, reference_bgr_float, lm=None):
        """Set a lossless normalized source texture for the v2 renderer.

        The network still receives the training-compatible 8-bit input, while
        the exported source is retained at float precision for the final
        renderer and metadata inspection.
        """
        ref = np.asarray(reference_bgr_float, np.float32)
        if ref.ndim != 3:
            return
        if ref.max() > 1.0:
            ref = ref / 255.0
        self.reference_float = cv2.resize(np.clip(ref, 0.0, 1.0),
                                          (self.size, self.size),
                                          interpolation=cv2.INTER_AREA)
        self.set_reference((self.reference_float * 255.0).round().clip(0, 255).astype(np.uint8), lm)

    def _reference_input(self, target_lm, target_crop=None):
        """Warp the real reference texture onto THIS frame's face geometry."""
        fill = 114.0
        ref = np.full((self.size, self.size, 3), fill, np.uint8)
        if self.reference_bgr is not None:
            ref = self.reference_bgr.copy()
            if (self.reference_lm is not None and target_lm is not None and
                    target_crop is not None):
                # A four-point affine is not enough for a reference-conditioned
                # input: it carries the reference mouth's smile and can leave a
                # rigid texture patch around the nose.  Use the same tracked
                # face mesh as the non-trained path so every reference pixel
                # follows the target landmarks, including the actual iris
                # texture.  No eye colour is synthesized or hard-coded here.
                ref = MeshWarpProvider(
                    self.reference_bgr, self.reference_lm, self.size
                ).face(target_crop, target_lm)
            if target_lm is not None:
                m = self.an.face_mask(target_lm, feather=0.0)[..., None]
                ref = np.clip(ref.astype(np.float32) * m + fill * (1.0 - m),
                              0, 255).astype(np.uint8)
                if target_crop is not None:
                    # Do not let a smiling reference force a smile onto a
                    # neutral/speaking target. Use target mouth geometry and
                    # opening as an expression guide, while keeping reference
                    # moustache/beard around the lips.
                    rings = self.an.groups["lips_rings"]
                    areas = [cv2.contourArea(target_lm[r, :2].astype(np.float32))
                             for r in rings]
                    outer_i = int(np.argmax(areas))
                    inner_i = int(np.argmin(areas))
                    mouth_outer = np.zeros((self.size, self.size), np.float32)
                    mouth_inner = np.zeros((self.size, self.size), np.float32)
                    cv2.fillPoly(mouth_outer, [target_lm[rings[outer_i], :2].round().astype(np.int32)], 1.0)
                    cv2.fillPoly(mouth_inner, [target_lm[rings[inner_i], :2].round().astype(np.int32)], 1.0)
                    expression = np.clip(mouth_outer * 0.30 + mouth_inner * 0.92, 0.0, 0.95)
                    expression = cv2.GaussianBlur(expression, (0, 0), self.size * 0.004)[..., None]
                    ref = np.clip(ref.astype(np.float32) * (1.0 - expression) +
                                  target_crop.astype(np.float32) * expression,
                                  0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
        x = self.torch.from_numpy(rgb).float().permute(2, 0, 1) / 127.5 - 1.0
        return x[None].to(self.device)

    def _pass_input(self, target_lm, target_crop):
        """Build the pass-aware input using the same code as training."""
        from train_char_passes import build_albedo_input, build_pass_input
        if self.albedo_model:
            stored = self.reference_passes
            material_lm = self.reference_lm
            if self.material_bank:
                eye_mid = (target_lm[33, :2] + target_lm[263, :2]) * 0.5
                eye_width = float(np.linalg.norm(target_lm[263, :2] - target_lm[33, :2]) + 1e-6)
                yaw = float((target_lm[1, 0] - eye_mid[0]) / eye_width)
                mouth = float(np.linalg.norm(target_lm[13, :2] - target_lm[14, :2]) / eye_width)
                eye_open = float((np.linalg.norm(target_lm[159, :2] - target_lm[145, :2]) +
                                  np.linalg.norm(target_lm[386, :2] - target_lm[374, :2])) /
                                 (2.0 * eye_width))
                def distance(item):
                    return abs(float(item.get("yaw", 0.0)) - yaw) + \
                           0.30 * abs(float(item.get("mouth", 0.0)) - mouth) + \
                           0.65 * abs(float(item.get("eye", 0.0)) - eye_open)
                chosen = min(self.material_bank, key=distance)
                stored = chosen.get("passes")
                material_lm = chosen.get("landmarks")
                material_lm = (material_lm.detach().cpu().numpy()
                               if hasattr(material_lm, "detach") else np.asarray(material_lm))
            if not stored:
                raise RuntimeError("Albedo v3 .rtv has no reference material bundle")

            def arr(value):
                return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

            material = {k: arr(v) for k, v in stored.items()}
            age_detail = None
            if self.basemesh_age and self.basemesh_age.get("detail_delta") is not None:
                age_detail = arr(self.basemesh_age["detail_delta"]).astype(np.float32)
            x = build_albedo_input(material, material_lm, target_lm,
                                   self.an, age_detail)
            return self.torch.from_numpy(x).float().permute(2, 0, 1)[None].to(self.device)
        ref = self.reference_bgr
        if ref is None:
            ref = np.full((self.size, self.size, 3), 114, np.uint8)
        x = build_pass_input(ref, self.reference_lm, target_crop, target_lm, self.an)
        # A trained pass-aware .rtv carries the exact reference pass bundle used
        # during training. Use it for identity detail/eyes; target lowpass and
        # target normals remain freshly built for every video frame.
        stored = self.reference_passes
        if stored:
            def arr(key):
                v = stored.get(key)
                return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
            if stored.get("detail") is not None:
                x[..., 6:7] = arr("detail").astype(np.float32)[..., None]
            if stored.get("bump") is not None:
                x[..., 7:8] = arr("bump").astype(np.float32)[..., None]
            if stored.get("eye_rgb") is not None:
                x[..., 8:11] = arr("eye_rgb").astype(np.float32) / 127.5 - 1.0
            if stored.get("eye_mask") is not None:
                x[..., 11:12] = arr("eye_mask").astype(np.float32)[..., None]
        return self.torch.from_numpy(x).float().permute(2, 0, 1)[None].to(self.device)

    def face_float(self, target_crop, lm):
        d = self.an.depth_map(lm)
        n = self.an.normal_map(d)
        w = self.an.weight_map(lm) / 5.0
        g = np.concatenate([d[..., None], n, w[..., None]], axis=2).astype(np.float32)
        t = self.torch.from_numpy(g).permute(2, 0, 1)[None].to(self.device)
        if self.pass_model or self.albedo_model:
            t = self.torch.cat([t, self._pass_input(lm, target_crop)], dim=1)
        elif self.input_channels == 8:
            t = self.torch.cat([t, self._reference_input(lm, target_crop)], dim=1)
        with self.torch.no_grad():
            out = self.G(t)[0].cpu().permute(1, 2, 0).numpy()
        rgb = ((out + 1) * 0.5).clip(0.0, 1.0).astype(np.float32)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.model_arch == "legacy":
            # Existing data_2.rtv files use ConvTranspose2d. Their learned
            # identity is useful, but the decoder leaves a regular pixel grid.
            # Remove only that high-frequency grid at native crop resolution;
            # the later grain pass restores the plate's camera texture.
            bgr = cv2.GaussianBlur(bgr, (0, 0), self.size * 0.0018)
        # The generator owns the face, not the crop background. Neutralise any
        # decoder hallucination outside the anatomical mesh before colour match,
        # relight and compositing can amplify it into a visible border.
        face_mask = self.an.face_mask(lm, feather=0.0)[..., None]
        bgr = np.clip(bgr.astype(np.float32) * face_mask + (114.0 / 255.0) * (1.0 - face_mask),
                      0.0, 1.0)
        return cv2.resize(bgr, (target_crop.shape[1], target_crop.shape[0]),
                          interpolation=cv2.INTER_LINEAR)

    def face(self, target_crop, lm):
        return np.clip(np.rint(self.face_float(target_crop, lm) * 255.0),
                       0, 255).astype(np.uint8)


class Compositor:
    """Runs the blend for one aligned crop, in the fixed order above."""

    def __init__(self, size: int, provider: FaceProvider,
                 do_relight=True, do_motion=True, do_grain=True):
        self.an = Anatomy(size)
        self.size = size
        self.provider = provider
        self.do_relight = do_relight
        self.do_motion = do_motion
        self.do_grain = do_grain

    def compose(self, frame, face_crop, M, lm, velocity=(0.0, 0.0)):
        new = self.provider.face(face_crop, lm)
        zones = self.an.zone_masks(lm)
        # Holes for the eyes and mouth, wide soft feather: skin fades into skin.
        mask = swap_mask(self.an, lm, self.size)
        # Partial colour match: enough to sit in the plate's light, not so much
        # that the character's own skin and features are washed into the target's.
        new = match_colour_zones(new, face_crop, zones, strength=0.55)
        if self.do_relight:
            d = self.an.depth_map(lm)
            new = relight(new, self.an.normal_map(d), face_crop, mask)
        if self.do_motion:
            fw = float(np.ptp(lm[:, 0]))
            new = motion_blur(new, velocity, fw)
        if self.do_grain:
            new = add_grain(new, face_crop, mask)
        return paste_back(frame, new, M, mask)
