"""Risk regression, raw observation/candidate features and blind inference."""

import numpy as np
import torch
from torch import nn

from physics import Decision

KEYS = ("E", "D", "F", "C0", "Xdc", "G2", "G3", "G4", "YH", "YM", "R")


def vecnorm(x):
    return np.sqrt(np.sum(x * x, axis=0))


def cosine(x, y):
    return (x * y).sum(0) / np.maximum(vecnorm(x) * vecnorm(y), 1e-16)


def grad(x):
    return np.concatenate(
        [np.diff(x, axis=i, append=np.take(x, [-1], axis=i)) for i in (-2, -1)], axis=0
    )


def features(case):
    """Input field whitelist. Maps G2/G3/G4 can be HR or LR, C0 must be HR."""
    E, D, F, C0, Xdc, g2, g3, g4, yh, ym, R = [
        np.asarray(case[k], dtype=np.float64) for k in KEYS
    ]
    m = Decision(E, D, F, C0, Xdc)
    H, W = C0.shape
    h, w = H // 4, W // 4
    if (
        yh.shape != (len(E), h, w)
        or ym.shape != (len(R), H, W)
        or R.shape != (len(ym), len(yh))
    ):
        raise ValueError("Expected CHW, same spatial factor as M3, R[M,L]")
    mass = np.asarray(m.B.sum(0)).ravel()

    def pool(x):
        if x.shape == (h, w):
            return x
        if x.shape != (H, W):
            raise ValueError("Observation map must be HR or LR, no singleton axes")
        return ((m.B.T @ x.ravel()) / mass).reshape(h, w)

    def lr(x):
        return (m.B @ x.ravel()).reshape(H, W)

    a = (R @ yh.reshape(len(yh), -1)).reshape(len(R), h, w)
    b = m.op.down(ym)
    norm = np.sqrt(np.mean(vecnorm(a) ** 2)) + 1e-10
    den = vecnorm(a) + vecnorm(b) + 1e-8 * norm
    obs = [
        pool(g2),
        pool(g3),
        pool(g4),
        pool(C0),
        pool(C0 * C0),
        vecnorm(a - b) / den,
        cosine(a, b),
        cosine(grad(a), grad(b)),
        (vecnorm(a) - vecnorm(b)) / den,
        vecnorm(grad(a)) / norm,
        vecnorm(grad(b)) / norm,
        vecnorm(a) / norm,
    ]
    # No raw singular vector channels or scene identifiers.
    d, f = m.op.null(D), m.op.null(F)
    scale = np.sqrt(np.mean(vecnorm(D) ** 2 + vecnorm(F) ** 2)) + 1e-10
    ga = lr(vecnorm(grad(a)) / norm)
    gd, gf = vecnorm(grad(d)) / scale, vecnorm(grad(f)) / scale
    detail = [pool(np.log1p(vecnorm(x) / scale)) for x in (D, F, D - F, d, f, d - f)]
    detail += [pool(cosine(x, y)) for x, y in ((D, F), (d, f), (grad(d), grad(f)))]
    detail += [
        pool(v)
        for v in (
            gd,
            gf,
            ga * gd,
            ga * gf,
            (vecnorm(d) - vecnorm(f)) / (vecnorm(d) + vecnorm(f) + 1e-9 * scale),
        )
    ]
    ratio = m.h / m.scale
    cross = m.blocks[:, 0, 1] / np.sqrt(np.prod(m.h + 1e-8 * m.scale, axis=1))
    detail += [
        x.reshape(h, w) for x in (np.log1p(ratio[:, 0]), np.log1p(ratio[:, 1]), cross)
    ]
    x = np.stack(obs + detail).astype("float32")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input features")
    return m, x


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(n, n, 3, padding=1), nn.SiLU(), nn.Conv2d(n, n, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.2 * self.block(x)


class Net(nn.Module):
    def __init__(self, mode="all", width=32):
        super().__init__()
        self.mode = mode
        self.width = width
        inp = {"all": 29, "obs": 12, "detail": 17}[mode]
        self.register_buffer("mean", torch.zeros(1, inp, 1, 1))
        self.register_buffer("std", torch.ones(1, inp, 1, 1))
        self.local = nn.Sequential(
            nn.Conv2d(inp, width, 3, padding=1),
            nn.SiLU(),
            *[Residual(width) for _ in range(3)],
        )
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width, width, 1),
            nn.SiLU(),
            nn.Conv2d(width, width, 1),
        )
        self.head = nn.Sequential(
            nn.Conv2d(2 * width, width, 1), nn.SiLU(), nn.Conv2d(width, 2, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def select(self, x):
        if self.mode == "obs":
            return x[:, :12]
        if self.mode == "detail":
            return x[:, 12:]
        return x

    def forward(self, x):
        u = self.local(((self.select(x) - self.mean) / self.std).clamp(-8, 8))
        return self.head(torch.cat([u, self.context(u).expand_as(u)], 1))


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(ck["mode"], ck["width"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval()


@torch.inference_mode()
def predict(net, case, steps=3, damping=0.0, guard=0.0):
    """Optional scene-level fallback, off by default. GT is never accessed."""
    m, x = features(case)
    device = next(net.parameters()).device
    t = net(torch.from_numpy(x[None]).to(device))[0].cpu().numpy().reshape(2, -1).T
    risk = t * m.units
    a = m.solve(risk, steps, damping)
    if guard > 0 and m.C0.mean() < guard:
        a.fill(0.0)
    X, C = m.reconstruct(a)
    return {
        "X": X,
        "C": C,
        "a": a,
        "b_hat": risk,
        "X0": m.X0,
        "delta_lr_max": np.abs(m.op.down(X - m.X0)).max(),
    }
