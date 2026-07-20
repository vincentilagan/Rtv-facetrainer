# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Train ONE character into a .rtv from a single folder. No base, no other people.

    py train_char.py --dir data/President --out models/Model --name President

The identity is the person's OWN measured anatomy, nothing borrowed. The generator
is conditioned on geometry (depth, surface normals, the anatomy weight map) built
from the stored landmarks, and it learns to paint THIS person's skin onto that
geometry across every pose in their harvest. At swap time the target's geometry is
fed in and the character's face comes out at the target's angle and expression.

The .rtv it writes drops into the Model/ folder, where thousands of them live and
the main app reads the whole library to find and apply a face.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
from compose import MeshWarpProvider
from detect import DETECTOR_ID

# New models keep the actual harvested reference texture in the .rtv and feed
# it to the painter.  The old v1 geometry-only models remain loadable through
# the compatibility path in compose.py.
CHAR_MODEL_ID = "rtv_char_v2_reference"


def emit(kind, **kw):
    print(json.dumps({"ev": kind, **kw}), flush=True)


# ---------------------------------------------------------------- data

class CharSet(Dataset):
    """One person's crops, each paired with the geometry built from its landmarks.

    Input to the generator is geometry only (depth + normals + weight), so the net
    is forced to learn the person's skin as a function of shape and pose, which is
    exactly what lets a DIFFERENT face's geometry drive it at swap time.
    """

    def __init__(self, root, size):
        self.root = Path(root)
        self.size = size
        self.an = Anatomy(size)
        lm = self.root / "landmarks.npz"
        if not lm.exists():
            raise RuntimeError(f"No landmarks.npz in {self.root}")
        self.lms = dict(np.load(lm).items())
        # Harvest coordinates live in harvest pixels.  The crop may be trained
        # smaller than it was harvested; images are resized in __getitem__, so
        # the landmark geometry must be resized by the same factor before the
        # depth/normals/weights are painted.  Without this, a 768->512 run puts
        # the eyes and mouth down on the cheeks and trains the wrong face.
        state = self.root / "_harvest.json"
        harvest_size = size
        if state.exists():
            import json
            state_data = json.loads(state.read_text(encoding="utf-8"))
            for key, expected in (("alignment", ALIGNMENT_ID),
                                  ("detector", DETECTOR_ID),
                                  ("colour", COLOUR_ID),
                                  ("anatomy", ANATOMY_ID)):
                actual = state_data.get(key)
                if actual is not None and actual != expected:
                    raise RuntimeError(
                        f"Faceset {self.root} uses {key}={actual}, but this trainer "
                        f"requires {expected}. Harvest a fresh v2 faceset; do not mix datasets.")
            harvest_size = int(state_data.get("size", size))
        else:
            first = next(iter(sorted(self.root.glob("*.jpg"))), None)
            if first is not None:
                probe = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
                if probe is not None:
                    harvest_size = int(probe.shape[0])
        scale = size / float(max(harvest_size, 1))
        if abs(scale - 1.0) > 1e-6:
            self.lms = {k: v.astype(np.float32) * scale for k, v in self.lms.items()}
        self.items = [p for p in sorted(self.root.glob("*.jpg"))
                      if not p.name.startswith("_") and p.stem in self.lms]
        if not self.items:
            raise RuntimeError(f"No usable crops in {self.root}")
        # The training source is selected once, then projected with the exact
        # same mesh projector used by GeneratorProvider at render time.  The
        # previous trainer fed an unprojected square reference to the network,
        # while inference fed a mesh-warped reference; that train/render gap is
        # a direct cause of soft painted faces and unstable noses.
        self.reference_index = self._select_reference()
        self.reference_bgr = cv2.imread(str(self.items[self.reference_index]))
        self.reference_lm = self.lms[self.items[self.reference_index].stem].astype(np.float32)
        if self.reference_bgr is None:
            raise RuntimeError(f"Could not read reference crop {self.items[self.reference_index]}")

    def _select_reference(self):
        best_i, best_score = 0, -1e30
        for i, p in enumerate(self.items):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            lm = self.lms.get(p.stem)
            if img is None or lm is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mid = (lm[33, :2] + lm[263, :2]) * 0.5
            width = np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6
            turn = abs(float((lm[1, 0] - mid[0]) / width))
            score = sharp - turn * 3000.0
            if score > best_score:
                best_i, best_score = i, score
        return best_i

    def __len__(self):
        return len(self.items)

    def geom(self, lm):
        d = self.an.depth_map(lm)
        n = self.an.normal_map(d)
        w = self.an.weight_map(lm) / 5.0
        g = np.concatenate([d[..., None], n, w[..., None]], axis=2)   # H,W,5
        return g.astype(np.float32)

    def __getitem__(self, i):
        p = self.items[i]
        img = cv2.imread(str(p))
        if img is None or img.shape[0] != self.size:
            img = cv2.resize(np.full((self.size, self.size, 3), 114, np.uint8)
                             if img is None else img, (self.size, self.size))
        lm = self.lms[p.stem]
        g = self.geom(lm)
        wmap = self.an.weight_map(lm)
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 127.5 - 1
        # The generator is an identity painter, not a background synthesiser.
        # Make the supervision/critic target neutral outside the anatomical face
        # so crop borders, hair and room pixels cannot become learned identity.
        face_mask = torch.from_numpy(np.clip(wmap, 0.0, 1.0)).float()[None]
        fill = (114.0 / 127.5) - 1.0
        x = x * face_mask + fill * (1.0 - face_mask)
        projected = MeshWarpProvider(self.reference_bgr, self.reference_lm,
                                     self.size).face(img, lm)
        projected = projected.astype(np.float32) / 127.5 - 1.0
        projected = cv2.cvtColor(projected, cv2.COLOR_BGR2RGB)
        projected = torch.from_numpy(projected).float().permute(2, 0, 1)
        projected = projected * face_mask + fill * (1.0 - face_mask)
        return {"geom": torch.from_numpy(g).permute(2, 0, 1),
                "face": x, "reference": projected,
                "weight": torch.from_numpy(wmap).float()[None]}


# ---------------------------------------------------------------- model

class Down(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.InstanceNorm2d(o, affine=True),
                            nn.LeakyReLU(0.2, True))

    def forward(s, x): return s.n(x)


class Up(nn.Module):
    """Upsample then convolve, never a strided transpose-conv. The transpose-conv
    overlaps its own strides and leaves the checkerboard grid you saw; nearest
    upsample plus a plain conv covers every pixel evenly, so the grid is gone."""
    def __init__(s, i, o):
        super().__init__()
        s.n = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                            nn.Conv2d(i, o, 3, 1, 1), nn.InstanceNorm2d(o, affine=True),
                            nn.ReLU(True))

    def forward(s, x): return s.n(x)


class CharGenerator(nn.Module):
    """Geometry + reference texture -> this person's face.

    The reference-conditioned graph keeps the real pores/beard/nose pixels as an
    input. Geometry controls where those pixels move; it is no longer asked to
    hallucinate a complete identity from normals alone.
    """

    def __init__(s, base=48, in_channels=8):
        super().__init__()
        s.in_channels = in_channels
        s.d1 = nn.Sequential(nn.Conv2d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True))
        s.d2 = Down(base, base * 2); s.d3 = Down(base * 2, base * 4)
        s.d4 = Down(base * 4, base * 8); s.d5 = Down(base * 8, base * 8)
        s.u1 = Up(base * 8, base * 8); s.u2 = Up(base * 16, base * 4)
        s.u3 = Up(base * 8, base * 2); s.u4 = Up(base * 4, base)
        s.u5 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                             nn.Conv2d(base * 2, 3, 3, 1, 1))
        if in_channels == 8:
            # Start from the real reference image, then learn corrections.  A
            # zero residual avoids the random colorful/clay preview at step 0.
            nn.init.zeros_(s.u5[1].weight)
            nn.init.zeros_(s.u5[1].bias)

    def forward(s, g):
        e1 = s.d1(g); e2 = s.d2(e1); e3 = s.d3(e2); e4 = s.d4(e3); e5 = s.d5(e4)
        x = s.u1(e5); x = s.u2(torch.cat([x, e4], 1)); x = s.u3(torch.cat([x, e3], 1))
        x = s.u4(torch.cat([x, e2], 1)); x = s.u5(torch.cat([x, e1], 1))
        if s.in_channels == 8:
            # Preserve the actual harvested texture as the identity base.  The
            # learned branch supplies only a bounded residual for pose,
            # expression and scene adaptation.  Without this skip, the U-Net
            # has to repaint every pore and beard hair and converges to clay.
            reference = g[:, 5:8]
            # Keep the real reference texture in its original linear range.
            # A tanh around the whole sum compresses pores, beard highlights and
            # skin contrast into a soft painted look.  Only the learned pose /
            # expression correction is bounded, then the final range is clipped.
            # Keep the harvested reference texture authoritative.  A larger
            # residual lets the adversarial branch invent high-contrast eye,
            # nose and pore patches; those read as dirt/flicker after the
            # scene-light pass.  Geometry and the mesh-warped reference still
            # provide pose/expression adaptation, but the learned correction
            # must stay subtle enough to preserve real skin texture.
            return torch.clamp(reference + 0.22 * torch.tanh(x), -1.0, 1.0)
        return torch.tanh(x)


class LegacyUp(nn.Module):
    """Decoder block used by generator .rtv files trained before the
    anti-checkerboard upsampler was introduced."""
    def __init__(s, i, o):
        super().__init__()
        s.n = nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1),
                            nn.InstanceNorm2d(o, affine=True),
                            nn.ReLU(True))

    def forward(s, x): return s.n(x)


class LegacyCharGenerator(nn.Module):
    """Loader-compatible version for existing transpose-convolution .rtv files."""
    def __init__(s, base=48):
        super().__init__()
        s.d1 = nn.Sequential(nn.Conv2d(5, base, 4, 2, 1), nn.LeakyReLU(0.2, True))
        s.d2 = Down(base, base * 2); s.d3 = Down(base * 2, base * 4)
        s.d4 = Down(base * 4, base * 8); s.d5 = Down(base * 8, base * 8)
        s.u1 = LegacyUp(base * 8, base * 8); s.u2 = LegacyUp(base * 16, base * 4)
        s.u3 = LegacyUp(base * 8, base * 2); s.u4 = LegacyUp(base * 4, base)
        s.u5 = nn.ConvTranspose2d(base * 2, 3, 4, 2, 1)

    def forward(s, g):
        e1 = s.d1(g); e2 = s.d2(e1); e3 = s.d3(e2); e4 = s.d4(e3); e5 = s.d5(e4)
        x = s.u1(e5); x = s.u2(torch.cat([x, e4], 1)); x = s.u3(torch.cat([x, e3], 1))
        x = s.u4(torch.cat([x, e2], 1)); x = s.u5(torch.cat([x, e1], 1))
        return torch.tanh(x)


class Critic(nn.Module):
    def __init__(s, ndf=64):
        super().__init__()
        s.b = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)),
            nn.Sequential(nn.Conv2d(ndf, ndf * 2, 4, 2, 1), nn.InstanceNorm2d(ndf * 2, affine=True), nn.LeakyReLU(0.2, True)),
            nn.Sequential(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1), nn.InstanceNorm2d(ndf * 4, affine=True), nn.LeakyReLU(0.2, True)),
            nn.Conv2d(ndf * 4, 1, 4, 1, 1)])

    def forward(s, x):
        f = []
        for m in s.b:
            x = m(x); f.append(x)
        return f


def _gray_edges(x):
    """Stable luminance edges used to keep beard, eyelids and nose detail.

    The adversarial loss alone is happy with a smooth average face.  Comparing
    edges inside the anatomical mask gives the painter a direct signal for the
    small identity features that make the result resemble the reference.
    """
    gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
    kx = x.new_tensor([[-1.0, 0.0, 1.0],
                       [-2.0, 0.0, 2.0],
                       [-1.0, 0.0, 1.0]])[None, None] / 8.0
    ky = kx.transpose(2, 3)
    return torch.cat([F.conv2d(gray, kx, padding=1),
                      F.conv2d(gray, ky, padding=1)], dim=1)


def _detail_loss(gen, face, mask):
    """Match fine facial structure without rewarding crop-border noise."""
    # Do not compare gradients right on the silhouette: that would teach the
    # generator to draw a hard cutout edge.  The inner mask still includes the
    # eyes, nose, mouth and beard area.
    inner = F.avg_pool2d(mask, 9, 1, 4).clamp(0.0, 1.0) * mask
    eg = _gray_edges(gen)
    et = _gray_edges(face)
    edge = (torch.abs(eg - et) * inner).sum() / (inner.sum() * 2.0 + 1e-6)

    # A small high-pass term restores texture while the L1 term keeps the
    # result clean.  Use a wider blur so JPEG speckle and compression blocks do
    # not become "skin detail" that the generator repeats as dirt.
    bg = F.avg_pool2d(gen, 9, 1, 4)
    bt = F.avg_pool2d(face, 9, 1, 4)
    high = (torch.abs((gen - bg) - (face - bt)) * inner).sum() / (inner.sum() * 3.0 + 1e-6)
    return edge + 0.18 * high


def _preview_index(ds):
    """Choose one sharp, near-frontal crop for a stable training preview.

    A shuffled batch made the preview change pose and lighting every time, which
    made a good model look bad (or vice versa).  The preview is now a fixed
    validation-like crop, so detail changes are actually comparable between
    checkpoints.
    """
    best_i, best_score = 0, -1e30
    for i, p in enumerate(ds.items):
        img = cv2.imread(str(p))
        lm = ds.lms.get(p.stem)
        if img is None or lm is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mid = (lm[33, :2] + lm[263, :2]) * 0.5
        width = np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6
        turn = abs(float((lm[1, 0] - mid[0]) / width))
        score = sharp - turn * 3000.0
        if score > best_score:
            best_i, best_score = i, score
    return best_i


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True, help="The Model/ library folder.")
    ap.add_argument("--name", default="")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--stop-file", default="",
                    help="When this file appears, export a valid .rtv after the current batch and stop")
    a = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    name = a.name or Path(a.dir).name
    ds = CharSet(a.dir, a.size)
    preview_sample = ds[_preview_index(ds)]
    preview_geom = preview_sample["geom"][None].to(dev)
    preview_face = preview_sample["face"][None].to(dev)
    preview_reference = preview_sample["reference"][None].to(dev)
    preview_weight = preview_sample["weight"][None].to(dev)
    preview_mask = (preview_weight > 0.01).float().clamp(0.0, 1.0)
    batch = a.batch if a.size <= 512 else max(1, a.batch // 2)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=a.workers,
                    drop_last=True, pin_memory=(dev == "cuda"), persistent_workers=a.workers > 0)
    # The reference is a fixed, sharp, near-frontal harvested crop.  It is fed
    # to every batch so the model learns to transform real identity texture,
    # rather than averaging it into a clay-like albedo.
    raw_reference = cv2.cvtColor(ds.reference_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    raw_reference = raw_reference / 127.5 - 1.0
    reference_input = torch.from_numpy(raw_reference).permute(2, 0, 1)
    G = CharGenerator(in_channels=8).to(dev); D = Critic().to(dev)
    optG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    emit("start", name=name, crops=len(ds), size=a.size, batch=batch, device=dev, model=CHAR_MODEL_ID)

    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    rtv = out_dir / f"{name}.rtv"
    stop_file = Path(a.stop_file) if a.stop_file else None
    if stop_file:
        stop_file.unlink(missing_ok=True)
    step, t0 = 0, time.time()
    stopped = False
    completed_epochs = 0
    for ep in range(a.epochs):
        for b in dl:
            g = b["geom"].to(dev); face = b["face"].to(dev); w = b["weight"].to(dev)
            face_mask = (w > 0.01).float().clamp(0.0, 1.0)
            # Every training sample receives the source texture projected onto
            # that sample's own mesh.  This is the same contract used at render.
            ref = b["reference"].to(dev)
            gen = G(torch.cat([g, ref], dim=1))
            # Critic and previews see the same face-only canvas as the target;
            # outside pixels are deliberately neutral and never judged as identity.
            fill = (114.0 / 127.5) - 1.0
            gen_face = gen * face_mask + fill * (1.0 - face_mask)
            # critic
            optD.zero_grad(set_to_none=True)
            fr = D(face); ff = D(gen_face.detach())
            lossD = F.relu(1 - fr[-1]).mean() + F.relu(1 + ff[-1]).mean()
            lossD.backward(); optD.step()
            # generator: rebuild the person, weighted to identity, look like real skin
            optG.zero_grad(set_to_none=True)
            ff = D(gen * face_mask + fill * (1.0 - face_mask))
            # Normalize by the actual anatomical pixels.  The old whole-crop
            # mean diluted identity detail by the neutral border and made the
            # generator settle on a soft average face.
            recon = (torch.abs(gen - face) * w).sum() / (w.sum() * 3.0 + 1e-6)
            detail = _detail_loss(gen, face, face_mask)
            fm = sum(F.l1_loss(a_, b_.detach()) for a_, b_ in zip(ff[:-1], fr[:-1])) / 3
            adv = -ff[-1].mean()
            # Reconstruction keeps the identity clean; feature matching gives
            # stable anatomy; the detail term prevents a blurry, generic face.
            # Keep adversarial pressure small: a strong critic can invent pores,
            # eyelashes and colour speckles that look like dirt rather than the
            # harvested person.
            # Reconstruction/detail are the clean-skin objectives.  Keep only
            # a small adversarial contribution; a stronger critic rewards
            # invented eyelashes, black eye edges and colour speckles instead
            # of the actual harvested texture.
            lossG = 10 * recon + 10 * fm + 3.0 * detail + 0.06 * adv
            lossG.backward(); optG.step()

            if step % 20 == 0:
                emit("step", epoch=ep, step=step, recon=round(recon.item(), 4),
                     detail=round(detail.item(), 4),
                     d=round(lossD.item(), 3), g=round(adv.item(), 3),
                     mins=round((time.time() - t0) / 60, 1))
            if a.preview_every and step % a.preview_every == 0:
                with torch.no_grad():
                    def im(t):
                        x = ((t[0].detach().float().cpu().permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                        return cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
                    preview_gen = G(torch.cat([preview_geom, preview_reference], dim=1))
                    preview_gen = preview_gen * preview_mask + fill * (1.0 - preview_mask)
                    pv = cv2.hconcat([im(preview_face), im(preview_gen)])
                    cv2.imwrite(str(out_dir / f"_{name}_preview.jpg"), pv, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    emit("preview", path=str(out_dir / f"_{name}_preview.jpg"))
            if step % 300 == 0 and step > 0:
                _save(rtv, G, name, a.size, len(ds), ds, reference_input)
                emit("saved", step=step, path=str(rtv))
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
    _save(rtv, G, name, a.size, len(ds), ds, reference_input,
          training_info={"requested_epochs": int(a.epochs),
                         "completed_epochs": int(completed_epochs),
                         "steps": int(step), "stopped_early": bool(stopped)})
    if stop_file:
        stop_file.unlink(missing_ok=True)
    emit("finish", out=str(rtv), stopped=stopped, steps=step,
         epochs=completed_epochs,
         message=(f"{name}.rtv safely exported from current training progress"
                  if stopped else f"{name}.rtv trained ({len(ds)} crops) -> {rtv}"))
    return 0


def _face_signature(imgs):
    """Small lighting-tolerant identity signature for automatic library matching."""
    if imgs is None or len(imgs) == 0:
        return None
    rows = []
    for img in imgs[: min(len(imgs), 8)]:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab = cv2.resize(lab, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        lab[..., 0] = (lab[..., 0] - lab[..., 0].mean()) / (lab[..., 0].std() + 1e-3)
        lab[..., 1:] = (lab[..., 1:] - 128.0) / 64.0
        rows.append(lab.reshape(-1))
    return torch.from_numpy(np.mean(rows, axis=0).astype(np.float32))


def _reference_bundle(ds, limit=8):
    """Package clean harvest references so an exported .rtv is self-contained."""
    scored = []
    for p in ds.items:
        img = cv2.imread(str(p))
        lm = ds.lms.get(p.stem)
        if img is None or lm is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mid = (lm[33, :2] + lm[263, :2]) * 0.5
        width = np.linalg.norm(lm[263, :2] - lm[33, :2]) + 1e-6
        turn = abs(float((lm[1, 0] - mid[0]) / width))
        scored.append((sharp - turn * 3000.0, img, lm))
    scored.sort(key=lambda x: x[0], reverse=True)
    picked = scored[:limit]
    if not picked:
        return None, None, None
    refs = np.stack([x[1] for x in picked]).astype(np.uint8)
    lms = np.stack([x[2] for x in picked]).astype(np.float32)
    return (torch.from_numpy(refs), torch.from_numpy(lms), _face_signature(refs))


def _save(rtv, G, name, size, crops, ds=None, reference_input=None, *, training_info=None):
    rtv = Path(rtv)
    refs, ref_lms, signature = _reference_bundle(ds) if ds is not None else (None, None, None)
    state = {"rtv": 1, "kind": "generator", "char_model": CHAR_MODEL_ID, "name": name,
                "character_label": name,
                "size": size, "generator": G.state_dict(), "from_crops": crops,
                "input_channels": 8, "reference_conditioned": True,
                "decoder": "nearest_conv_v2",
                "pipeline": {"structure": True, "target_colour": True,
                             "beard_nose_detail": True, "target_eyeball": True,
                             "scene_light": True, "edge_feather": True,
                             "auto_library_match": True, "multi_face": True,
                             "reference_texture": True,
                             "renderer": "rtv_render_v2_float_source",
                             "internal_precision": "float32",
                             "source_texture_precision": "float16"},
                "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                "colour": COLOUR_ID, "anatomy": ANATOMY_ID}
    if training_info:
        state["training"] = dict(training_info)
    if refs is not None:
        state["references"] = refs
        state["reference_landmarks"] = ref_lms
        state["signature"] = signature
    if reference_input is not None:
        # Save the exact texture input used in training.  It is RGB-normalised
        # in memory; .rtv stores a compact uint8 BGR crop for OpenCV loaders.
        x = ((reference_input.detach().float().permute(1, 2, 0).numpy() + 1.0) * 127.5)
        x = np.clip(x, 0, 255).astype(np.uint8)
        state["reference_input"] = torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        # Keep a lossless normalized source texture for RTVfaceswap2.  The
        # training tensor is RGB; the renderer consumes BGR float16 without
        # repeated LAB/uint8 quantization.
        source_rgb = ((reference_input.detach().float().permute(1, 2, 0).numpy() + 1.0) * 0.5)
        source_bgr = cv2.cvtColor(np.clip(source_rgb, 0.0, 1.0).astype(np.float32),
                                  cv2.COLOR_RGB2BGR)
        state["source_texture_f16"] = torch.from_numpy(source_bgr.astype(np.float16))
    partial = rtv.with_suffix(rtv.suffix + ".partial")
    partial.unlink(missing_ok=True)
    torch.save(state, partial)
    partial.replace(rtv)


if __name__ == "__main__":
    raise SystemExit(main())
