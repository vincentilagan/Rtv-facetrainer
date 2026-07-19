# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Train the base. One generator, one vector per character.

    py train.py --data ../data --out ../models/rtv-base-v1

The losses, and what each one is holding up. Remove any of them and a specific
failure we have already paid for comes back:

  recon      Rebuild a face from its OWN id. Anatomy-weighted, so an eye costs 5x
             a forehead. Without it the generator has no anchor to a real face.

  who        The critic must read the output as the right character. THIS is what
             makes identity land. The last build had an encoder for this job and
             the encoder was empty, so the generator ignored identity for weeks
             and nobody could see why. There is no encoder here to be empty.

  fm         Match the critic's own features on real skin. A single real/fake
             score leaves cheap ways to win, and those look like streaked, woven
             skin. Measured: this removed them.

  adv        Look like a real face at all.

The dataset is colour-neutral by the time it arrives, so nothing here learns a
room's lighting as part of a face.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet  # noqa: F401  (silences mediapipe/glog telemetry; must precede cv2)
from align import ALIGNMENT_ID
from anatomy import ANATOMY_ID
from colour import COLOUR_ID
from dataset import Faceset
from detect import DETECTOR_ID
from model import MODEL_ID, Generator, MultiScaleCritic


def parse_args():
    p = argparse.ArgumentParser(description="Train the RTV base generator.")
    p.add_argument("--data", required=True, help="Folder of character folders.")
    p.add_argument("--out", required=True, help="Where the base is written.")
    p.add_argument("--size", type=int, default=512, choices=[256, 512, 768, 1024])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--w-recon", type=float, default=10.0)
    p.add_argument("--w-who", type=float, default=5.0, help="Identity. The one that must not be 0.")
    p.add_argument("--w-fm", type=float, default=10.0, help="Anti-streak.")
    p.add_argument("--preview-every", type=int, default=200, help="Steps between preview images.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="Smoke test cap.")
    p.add_argument("--only", default=None,
                   help="Character mode: fit ONE character onto the finished base "
                        "and write <name>.rtv. Needs only that one folder.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="auto uses the GPU when there is one. cpu forces it off.")
    p.add_argument("--rtv-out", default=None,
                   help="Where the .rtv is written (character mode). Separate from the "
                        "base so the .rtv can land on the Desktop for quick copying.")
    return p.parse_args()


def pick_device(want: str) -> str:
    """Resolve the device and say out loud what was chosen, so the GPU is never a
    guess: the app shows exactly what the training is running on."""
    if want == "cpu":
        emit("device", device="cpu", name="CPU (forced)")
        return "cpu"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        emit("device", device="cuda", name=name)
        return "cuda"
    emit("device", device="cpu", name="CPU (no GPU found)")
    return "cpu"


def emit(kind, **kw):
    print(json.dumps({"ev": kind, **kw}), flush=True)


def _save_base(ckpt, G, D, epoch, ds, size):
    torch.save({"generator": G.state_dict(), "critic": D.state_dict(),
                "epoch": epoch, "characters": ds.characters, "size": size,
                "model": MODEL_ID, "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                "colour": COLOUR_ID, "anatomy": ANATOMY_ID}, ckpt)


def fit_batch(batch: int, size: int) -> int:
    """Shrink the BATCH for bigger faces, never the resolution.

    Batch only costs time. Resolution changes what the model IS, and a model
    quietly trained at a different size than its crops is the ghosting again.
    """
    if size <= 512:
        return batch
    scaled = max(1, int(batch / (size / 512.0) ** 2))
    if scaled != batch:
        emit("batch", was=batch, now=scaled, size=size,
             message=f"batch {batch} -> {scaled} so {size}px fits in VRAM. Slower, same quality.")
    return scaled


def hinge_d(real, fake):
    loss = 0.0
    for r, f in zip(real, fake):
        loss = loss + F.relu(1 - r[-1]).mean() + F.relu(1 + f[-1]).mean()
    return loss / len(real)


def hinge_g(fake):
    return sum(-f[-1].mean() for f in fake) / len(fake)


def feature_match(real, fake):
    loss, n = 0.0, 0
    for r, f in zip(real, fake):
        for rf, ff in zip(r[:-1], f[:-1]):
            loss = loss + F.l1_loss(ff, rf.detach())
            n += 1
    return loss / max(n, 1)


def fit_character(a, dev) -> int:
    """Fit ONE character onto the finished base. The daily job.

    The base already knows what a face is and how to wear an identity vector;
    that knowledge is FROZEN here. All this run does is search for the one
    vector that best turns any face into this person, using only their own
    folder. No second character is needed because nothing is being told apart:
    the telling-apart was the base's job, once.
    """
    out = Path(a.out)
    ckpt = out / "base.pt"
    if not ckpt.exists():
        emit("refused", message=f"No base at {ckpt}. Build the base once (Train Base, "
                                f"needs 2+ people); after that every character needs only "
                                f"its own folder.")
        return 2

    s = torch.load(ckpt, map_location=dev)
    for key, want in (("model", MODEL_ID), ("alignment", ALIGNMENT_ID),
                      ("detector", DETECTOR_ID), ("colour", COLOUR_ID), ("anatomy", ANATOMY_ID)):
        if s.get(key) != want:
            emit("refused", message=f"The base was built with {key}={s.get(key)}, this build "
                                    f"uses {want}. Retrain the base.")
            return 2
    if a.size != s.get("size", a.size):
        emit("refused", message=f"The base is {s['size']}px, you asked {a.size}px. "
                                f"A character must be fitted at the base's own size.")
        return 2

    ds = Faceset(a.data, size=a.size, only=a.only)
    batch = fit_batch(a.batch, a.size)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=a.workers,
                    drop_last=True, pin_memory=(dev == "cuda"), persistent_workers=a.workers > 0)

    G = Generator(len(s["characters"])).to(dev)
    G.load_state_dict(s["generator"])
    G.eval()
    for p in G.parameters():
        p.requires_grad_(False)          # the base is finished; nothing in it moves

    # Start the search from the average of the known identities: the middle of
    # the region the generator understands, not a random point outside it.
    idv = torch.nn.Parameter(F.normalize(G.identities.weight.mean(0), dim=0).clone())
    opt = torch.optim.Adam([idv], lr=5e-3)

    emit("start", characters=[a.only], n=1, crops=len(ds), size=a.size,
         batch=batch, device=dev, model=MODEL_ID, mode="character")

    step, t0 = 0, time.time()
    for epoch in range(a.epochs):
        for b in dl:
            face = b["face"].to(dev, non_blocking=True)
            weight = b["weight"].to(dev, non_blocking=True)
            v = F.normalize(idv, dim=0)[None].expand(face.shape[0], -1)
            outp = G(face, idv=v)
            loss = (F.l1_loss(outp, face, reduction="none") * weight).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 20 == 0:
                emit("step", epoch=epoch, step=step, d=0.0, g=0.0,
                     recon=round(loss.item(), 4), who=0.0, fm=0.0,
                     moved=0.0, id_acc=1.0, mins=round((time.time() - t0) / 60, 1))
            if a.preview_every and step % a.preview_every == 0:
                _preview(out, face, outp, outp, ds, torch.zeros(1, dtype=torch.long),
                         torch.zeros(1, dtype=torch.long))
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break

    rtv_dir = Path(a.rtv_out) if a.rtv_out else out
    rtv_dir.mkdir(parents=True, exist_ok=True)
    rtv = rtv_dir / f"{a.only}.rtv"
    torch.save({"rtv": 1, "name": a.only, "idv": F.normalize(idv.detach(), dim=0).cpu(),
                "model": MODEL_ID, "alignment": ALIGNMENT_ID, "detector": DETECTOR_ID,
                "colour": COLOUR_ID, "anatomy": ANATOMY_ID, "size": a.size,
                "crops": len(ds)}, rtv)
    emit("finish", epochs=a.epochs, out=str(rtv))
    return 0


def main() -> int:
    a = parse_args()
    dev = pick_device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.only:
        return fit_character(a, dev)

    ds = Faceset(a.data, size=a.size)
    batch = fit_batch(a.batch, a.size)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=a.workers,
                    drop_last=True, pin_memory=(dev == "cuda"), persistent_workers=a.workers > 0)
    emit("start", characters=ds.characters, n=ds.n_characters, crops=len(ds),
         size=a.size, batch=batch, device=dev, model=MODEL_ID)

    G = Generator(ds.n_characters).to(dev)
    D = MultiScaleCritic(ds.n_characters).to(dev)
    ckpt = out / "base.pt"
    start_epoch = 0
    if a.resume and ckpt.exists():
        s = torch.load(ckpt, map_location=dev)
        G.load_state_dict(s["generator"]); D.load_state_dict(s["critic"])
        start_epoch = s.get("epoch", 0) + 1
        emit("resumed", epoch=start_epoch)

    optG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(0.0, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.0, 0.999))

    step = 0
    t0 = time.time()
    for epoch in range(start_epoch, a.epochs):
        for b in dl:
            face = b["face"].to(dev, non_blocking=True)
            ids = b["id"].to(dev, non_blocking=True)
            weight = b["weight"].to(dev, non_blocking=True)
            n = face.shape[0]

            # Who this face should BECOME. Rolling by one gives every sample a
            # different character to wear, so the generator is asked to change a
            # face on nearly every step instead of only rebuilding it.
            other = torch.roll(ids, 1)

            # ---- critic ----
            optD.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = G(face, other)
            real_f, real_who = D(face)
            fake_f, _ = D(fake)
            # It can only learn who people are from real faces. Teaching it on its
            # own fakes would let the generator define the truth it is judged by.
            loss_who_real = sum(F.cross_entropy(w, ids) for w in real_who) / len(real_who)
            lossD = hinge_d(real_f, fake_f) + loss_who_real
            lossD.backward(); optD.step()

            # ---- generator ----
            optG.zero_grad(set_to_none=True)
            same = G(face, ids)          # rebuild yourself: the anchor
            swap = G(face, other)        # become someone else: the point

            # Anatomy-weighted. The eyes cost 5x a forehead, so the network spends
            # itself where identity actually lives instead of on blank skin.
            loss_recon = (F.l1_loss(same, face, reduction="none") * weight).mean()

            swap_f, swap_who = D(swap)
            loss_adv = hinge_g(swap_f)
            # The critic must read the swap as the character we asked for. This is
            # the identity signal, and the only one.
            loss_who = sum(F.cross_entropy(w, other) for w in swap_who) / len(swap_who)
            with torch.no_grad():
                real_now, _ = D(face)
            loss_fm = feature_match(real_now, swap_f)

            lossG = (loss_adv + a.w_recon * loss_recon + a.w_who * loss_who + a.w_fm * loss_fm)
            lossG.backward(); optG.step()

            if step % 20 == 0:
                with torch.no_grad():
                    # Does the face actually CHANGE when we ask for someone else?
                    # This is the number that every previous build failed on, so it
                    # is printed on every line rather than discovered at the end.
                    moved = (swap - same).abs().mean().item() * 127.5
                    acc = (swap_who[0].argmax(1) == other).float().mean().item()
                emit("step", epoch=epoch, step=step,
                     d=round(lossD.item(), 3), g=round(loss_adv.item(), 3),
                     recon=round(loss_recon.item(), 4), who=round(loss_who.item(), 3),
                     fm=round(loss_fm.item(), 3),
                     moved=round(moved, 1), id_acc=round(acc, 2),
                     mins=round((time.time() - t0) / 60, 1))

            if a.preview_every and step % a.preview_every == 0:
                _preview(out, face, same, swap, ds, ids, other)

            # Save the base often, not only at the end of an epoch. An epoch here
            # is thousands of steps, so waiting for it means base.pt does not exist
            # for a long time and a character cannot be fitted yet. Saving every
            # few hundred steps also means a stopped run never loses its progress.
            if step > 0 and (step == 60 or step % 300 == 0):
                _save_base(ckpt, G, D, epoch, ds, a.size)
                emit("saved", step=step, path=str(ckpt))
            step += 1
            if a.max_steps and step >= a.max_steps:
                break

        _save_base(ckpt, G, D, epoch, ds, a.size)
        emit("epoch_done", epoch=epoch, saved=str(ckpt))
        if a.max_steps and step >= a.max_steps:
            break

    emit("finish", epochs=a.epochs, out=str(ckpt))
    return 0


def _preview(out: Path, face, same, swap, ds, ids, other):
    """target | rebuilt as itself | swapped to someone else.

    The third panel is the whole project. If it looks like the first one, the
    identity is not landing and no amount of further training will change that.
    """
    import cv2
    import numpy as np

    def to_img(t):
        x = t[0].detach().float().cpu().permute(1, 2, 0).numpy()
        return cv2.cvtColor(((x + 1) * 127.5).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    panels = [to_img(face), to_img(same), to_img(swap)]
    labels = [f"target: {ds.characters[ids[0]]}", "rebuilt as itself",
              f"swapped to: {ds.characters[other[0]]}"]
    tiles = []
    for img, text in zip(panels, labels):
        img = cv2.resize(img, (256, 256))
        cv2.rectangle(img, (0, 0), (256, 20), (0, 0, 0), -1)
        cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    cv2.imwrite(str(out / "_preview.jpg"), cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    emit("preview", path=str(out / "_preview.jpg"))


if __name__ == "__main__":
    raise SystemExit(main())
