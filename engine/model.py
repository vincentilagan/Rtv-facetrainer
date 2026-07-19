# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""The generator. This is the only thing that makes a face.

    MODEL_ID = "rtv_base_v1"

Design, and why it is this way:

THE IDENTITY DOES NOT COME FROM AN ENCODER.
The last build asked a network to look at a photo and say who it was. Measured on
the trained result:

    identity_37 vs identity_39 : cosine -0.762     a real face encoder returns ~0
    random identity vector -> moved the output 36-53 /255
    REAL identity vector   ->                16 /255      less than noise

Given 6 folders to separate, the cheapest answer is to pick 6 far-apart spots and
never look at the face. It became a switch, not a face reader, and the generator
learned to ignore it because it carried nothing. ArcFace needs thousands of
identities to learn what a face IS. We have a cast.

So each character owns a vector that is LEARNED during training, tuned until it is
the best possible description of them. Nothing is guessed at any point.

BUT A LEARNED VECTOR ALONE PROVES NOTHING.
The generator could still ignore it, exactly as before. Something has to force the
face to actually change, and without an encoder there is no identity loss to lean
on. So the discriminator does two jobs: real-or-fake, and WHICH CHARACTER IS THIS.
To fool it, the generator has to produce a face that is recognisably President.
That is what makes the identity land, and it needs no pretrained model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "rtv_base_v1"


# ---------------------------------------------------------------- attributes

class Down(nn.Module):
    """One step down the U-Net. InstanceNorm, never BatchNorm.

    Big faces force a small batch: 512px fits about 6, 768px about 2. BatchNorm
    with a batch of 2 estimates its statistics from 2 samples, which is noise, and
    then eval() uses the running average of that noise. InstanceNorm does not care
    how many images are in the batch.
    """

    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
            nn.LeakyReLU(0.1, True))

    def forward(self, x):
        return self.net(x)


class AttrEncoder(nn.Module):
    """Reads the TARGET: pose, expression, lighting, everything except who.

    The generator gets these back at every scale, so the swapped face keeps the
    plate's pose and expression. It is why a cast photo never has to blink for the
    swap to blink: the blink comes from the target, only the identity is replaced.
    """

    def __init__(self, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16, base * 16]
        self.downs = nn.ModuleList([Down(3, c[0])] + [Down(c[i], c[i + 1]) for i in range(5)])
        self.channels = c

    def forward(self, x):
        feats = []
        for d in self.downs:
            x = d(x)
            feats.append(x)
        return feats[::-1]          # smallest first


# ---------------------------------------------------------------- AAD

class AAD(nn.Module):
    """Blend target attributes and character identity, per pixel, per channel.

    The network decides where identity wins and where the target wins. It learns,
    for example, that identity owns the eyes and the target owns the head angle.
    Nothing here is hand-tuned.
    """

    def __init__(self, c_x, c_attr, c_id):
        super().__init__()
        self.norm = nn.InstanceNorm2d(c_x, affine=False)
        self.attr_gamma = nn.Conv2d(c_attr, c_x, 1)
        self.attr_beta = nn.Conv2d(c_attr, c_x, 1)
        self.id_gamma = nn.Linear(c_id, c_x)
        self.id_beta = nn.Linear(c_id, c_x)
        self.mask = nn.Conv2d(c_x, c_x, 1)

    def forward(self, x, attr, idv):
        h = self.norm(x)
        a = self.attr_gamma(attr) * h + self.attr_beta(attr)
        g = self.id_gamma(idv)[:, :, None, None]
        b = self.id_beta(idv)[:, :, None, None]
        i = g * h + b
        m = torch.sigmoid(self.mask(h))
        return (1 - m) * a + m * i


class AADBlock(nn.Module):
    def __init__(self, cin, cout, c_attr, c_id):
        super().__init__()
        self.a1 = AAD(cin, c_attr, c_id)
        self.c1 = nn.Conv2d(cin, cin, 3, 1, 1, bias=False)
        self.a2 = AAD(cin, c_attr, c_id)
        self.c2 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.skip = None
        if cin != cout:
            self.a3 = AAD(cin, c_attr, c_id)
            self.skip = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)

    def forward(self, x, attr, idv):
        h = self.c1(F.leaky_relu(self.a1(x, attr, idv), 0.2, True))
        h = self.c2(F.leaky_relu(self.a2(h, attr, idv), 0.2, True))
        s = x if self.skip is None else self.skip(F.leaky_relu(self.a3(x, attr, idv), 0.2, True))
        return h + s


class Generator(nn.Module):
    """target face + character id -> swapped face.

    The identity arrives as an INDEX, not a photo. The table holds one vector per
    character and both are trained together, so the vector ends up being whatever
    best describes that person to this generator. There is nothing to guess and
    nothing to be wrong about.
    """

    def __init__(self, n_characters: int, id_dim: int = 512, base: int = 32):
        super().__init__()
        self.n_characters = n_characters
        self.id_dim = id_dim
        # One row per character. Learned, not measured.
        self.identities = nn.Embedding(n_characters, id_dim)
        nn.init.normal_(self.identities.weight, std=0.02)

        self.attr = AttrEncoder(base)
        c = self.attr.channels[::-1]        # smallest first, matching attr output
        self.blocks = nn.ModuleList()
        cin = c[0]
        for i in range(len(c)):
            cout = c[i]
            self.blocks.append(AADBlock(cin, cout, c[i], id_dim))
            cin = cout
        self.to_rgb = nn.Conv2d(cin, 3, 3, 1, 1)

    def id_vector(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.identities(ids), dim=1)

    def forward(self, target, ids=None, idv=None):
        """Pass ids (indices) while training; pass idv (a vector) once baked."""
        if idv is None:
            idv = self.id_vector(ids)
        attrs = self.attr(target)
        x = attrs[0]
        for blk, a in zip(self.blocks, attrs):
            if x.shape[-2:] != a.shape[-2:]:
                x = F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(x, a, idv)
        x = F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return torch.tanh(self.to_rgb(x))


# ---------------------------------------------------------------- critic

class Critic(nn.Module):
    """Real or fake, AND which character.

    The second head is what makes identity land. Without an encoder there is no
    identity loss, so nothing else would stop the generator from ignoring the id
    vector and handing the target straight back, which is exactly what the last
    build did. Here it has to produce a face this critic reads as President, or it
    loses.

    Every stage is returned, not just the verdict: the last stage is the score, and
    the ones before it are what feature-matching compares. A single real/fake
    number leaves the generator free to find cheap ways to win, and those cheap
    ways are the streaky, lattice-looking skin we measured.
    """

    def __init__(self, n_characters: int, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        blocks = [nn.Sequential(nn.Conv2d(3, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True))]
        mult = 1
        for i in range(1, n_layers):
            prev, mult = mult, min(2 ** i, 8)
            blocks.append(nn.Sequential(
                nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1),
                nn.InstanceNorm2d(ndf * mult, affine=True), nn.LeakyReLU(0.2, True)))
        prev, mult = mult, min(2 ** n_layers, 8)
        blocks.append(nn.Sequential(
            nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1),
            nn.InstanceNorm2d(ndf * mult, affine=True), nn.LeakyReLU(0.2, True)))
        self.blocks = nn.ModuleList(blocks)
        self.score = nn.Conv2d(ndf * mult, 1, 4, 1, 1)
        self.who = nn.Linear(ndf * mult, n_characters)

    def forward(self, x):
        feats = []
        for b in self.blocks:
            x = b(x)
            feats.append(x)
        feats.append(self.score(x))                       # feats[-1] = real/fake
        who = self.who(x.mean(dim=(2, 3)))                # pooled -> which character
        return feats, who


class MultiScaleCritic(nn.Module):
    """The same critic at full and half size. Big view catches the shape of a
    face, small view catches the texture of skin."""

    def __init__(self, n_characters: int, n: int = 2):
        super().__init__()
        self.critics = nn.ModuleList([Critic(n_characters) for _ in range(n)])
        self.down = nn.AvgPool2d(3, 2, 1, count_include_pad=False)

    def forward(self, x):
        outs, whos = [], []
        for i, c in enumerate(self.critics):
            f, w = c(x)
            outs.append(f); whos.append(w)
            if i != len(self.critics) - 1:
                x = self.down(x)
        return outs, whos
