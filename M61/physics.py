"""M6.1. All arrays are unbatched CHW. No GT is needed to build a Decision."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.sparse import csr_matrix


class Spatial:
    """4x DIFIV, periodic Gaussian, sampling phase 2,2."""

    def __init__(self, h, w):
        if min(h, w) < 8 or h % 4 or w % 4:
            raise ValueError("Need multiples of four >= 8")
        self.shape = h, w
        t = np.exp(-0.5 * ((np.arange(8) - 3.5) / 4) ** 2)
        k = np.outer(t, t) / t.sum() ** 2
        self.f = fft2(np.roll(np.pad(k, ((0, h - 8), (0, w - 8))), (-4, -4), (0, 1)))
        self.pp = (abs(self.f) ** 2).reshape(4, h // 4, 4, w // 4).mean((0, 2))

    def down(self, x):
        return ifft2(fft2(x) * self.f).real[..., 2::4, 2::4]

    def null(self, x):
        z = np.zeros_like(x, dtype=np.float64)
        z[..., 2::4, 2::4] = ifft2(fft2(self.down(x)) / self.pp).real
        return x - ifft2(fft2(z) * self.f.conj()).real


def grid(h, w):
    y, x = (np.indices((h, w)).reshape(2, -1) - 2.5) / 4
    y, x = y.clip(0, h // 4 - 1), x.clip(0, w // 4 - 1)
    rows, cols, vals = [], [], []
    for i in range(2):
        for j in range(2):
            rows.append(np.arange(h * w))
            cols.append(
                np.minimum(y.astype(int) + i, h // 4 - 1) * (w // 4)
                + np.minimum(x.astype(int) + j, w // 4 - 1)
            )
            vals.append((y % 1 if i else 1 - y % 1) * (x % 1 if j else 1 - x % 1))
    B = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(h * w, h * w // 16),
    )
    B.eliminate_zeros()
    return B


@lru_cache(maxsize=3)
def geometry(h, w):
    """Compute each B_j^T N B_j on its support (B_j here denotes a diagonal map).
    The projector is 4-pixel shift equivariant. Only 16 impulses are needed.
    Identical support geometries share one small dense matrix.
    """
    op = Spatial(h, w)
    B = grid(h, w)
    impulses = np.zeros((16, h, w))
    i = np.arange(16)
    impulses[i, i // 4, i % 4] = 1
    bank = op.null(impulses)
    groups = {}
    for j, col in enumerate(B.T.tocsr()):
        pos = col.indices
        y, x = np.divmod(pos, w)
        key = (
            (y - 4 * (j // (w // 4))).tobytes(),
            (x - 4 * (j % (w // 4))).tobytes(),
            col.data.tobytes(),
        )
        if key not in groups:
            gram = bank[
                (y % 4 * 4 + x % 4)[:, None],
                (y[None, :] - 4 * (y // 4)[:, None]) % h,
                (x[None, :] - 4 * (x // 4)[:, None]) % w,
            ]
            groups[key] = ([], [], gram * np.outer(col.data, col.data))
        groups[key][0].append(j)
        groups[key][1].append(pos)
    return op, B, [(np.asarray(a), np.stack(b), g) for a, b, g in groups.values()]


def triangle(v):
    """Euclidean projection onto nonnegative pairs with sum <= 1."""
    p = np.maximum(v, 0.0)
    x = np.clip((v[:, 0] - v[:, 1] + 1) * 0.5, 0, 1)
    return np.where(p.sum(1, keepdims=True) <= 1, p, np.stack((x, 1 - x), 1))


def block_min(H, b):
    """Exact independent 2x2 PSD QPs, including singular/zero blocks."""
    a, c, d = H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]
    u, v = b.T

    def div(s, t):
        return np.divide(s, t, where=t > 0, out=np.zeros_like(s))

    z = np.zeros_like(a)
    det = a * d - c * c
    x = div(u - v + d - c, a + d - 2 * c).clip(0, 1)
    candidates = np.stack(
        [
            np.stack(pair, 1)
            for pair in [
                (z, z),
                (z + 1, z),
                (z, z + 1),
                (div(u, a).clip(0, 1), z),
                (z, div(v, d).clip(0, 1)),
                (x, 1 - x),
                (div(d * u - c * v, det), div(a * v - c * u, det)),
            ]
        ],
        1,
    )
    p, q = candidates.transpose(2, 0, 1)
    loss = (
        a[:, None] * p * p
        + 2 * c[:, None] * p * q
        + d[:, None] * q * q
        - 2 * (p * u[:, None] + q * v[:, None])
    )
    loss[(p < 0) | (q < 0) | (p + q > 1 + 1e-12)] = np.inf
    return triangle(candidates[np.arange(len(a)), loss.argmin(1)])


def lift(E, x):
    return (E @ x.reshape(len(x), -1)).reshape(len(E), *x.shape[1:])


class Decision:
    def __init__(self, E, D, F, C0, Xdc):
        E, D, F, C0, Xdc = [np.asarray(x, dtype=np.float64) for x in (E, D, F, C0, Xdc)]
        k, h, w = D.shape
        if (
            F.shape != D.shape
            or E.shape != (len(Xdc), k)
            or Xdc.shape[1:] != (h, w)
            or C0.shape != (h, w)
            or C0.min() < -1e-7
            or C0.max() > 1 + 1e-7
        ):
            raise ValueError("E[L,k], D/F[k,H,W], C0[H,W], Xdc[L,H,W] required")
        if not all(np.isfinite(x).all() for x in (E, D, F, C0, Xdc)):
            raise ValueError("Non-finite candidates")
        if np.max(abs(E.T @ E - np.eye(k))) > 1e-5:
            raise ValueError("Expected orthonormal spectral basis")
        self.op, self.B, groups = geometry(h, w)
        self.E, self.D, self.F, self.C0 = E, D, F, C0.clip(0, 1)
        self.z = F - D
        self.mask = np.stack((1 - self.C0, -self.C0))
        self.X0 = Xdc + lift(E, self.op.null(D + self.C0 * self.z))
        self.blocks = np.zeros((self.B.shape[1], 2, 2))
        # Account for the finite precision of E even if exported in float32.
        self.metric = E.T @ E
        whiten = np.linalg.cholesky(self.metric).T
        z = (whiten @ self.z.reshape(k, -1)).T
        atoms = z[:, None, :] * self.mask.reshape(2, -1).T[:, :, None]
        for rows, pos, K in groups:
            A = atoms[pos].reshape(len(rows), pos.shape[1], 2 * k)
            KA = (K @ A).reshape(len(rows), pos.shape[1], 2, k)
            self.blocks[rows] = np.einsum("jpdk,jpek->jde", A.reshape(KA.shape), KA)
        self.h = np.maximum(self.blocks.diagonal(axis1=1, axis2=2), 0)
        self.scale = max(self.h.sum(1).mean(), 1e-18)
        # b/sqrt(h) has no 1/h singularity. The second factor removes scene units.
        self.units = np.sqrt((self.h + 1e-8 * self.scale) * self.scale)
        # Jensen over partition-of-unity grid followed by a projection of norm <=1.
        energy = (z * z).sum(1) * (self.mask**2).sum(0).ravel()
        self.L = max(float((self.B.T @ energy).max()), 1e-18)

    def shift(self, a):
        return ((self.B @ a).T.reshape(self.mask.shape) * self.mask).sum(0)

    def adj(self, x):
        return self.B.T @ (self.mask * (self.z * x).sum(0)).reshape(2, -1).T

    def label(self, gt):
        """Only used in offline training/diagnostics. Sum convention, not MSE."""
        if gt.shape != self.X0.shape or not np.isfinite(gt).all():
            raise ValueError("Invalid GT")
        return self.adj(self.op.null(lift(self.E.T, gt - self.X0)))

    def gram(self, a):
        return self.adj(lift(self.metric, self.op.null(self.z * self.shift(a))))

    def solve(self, b, steps=3, damping=0.0):
        if (
            b.shape != self.h.shape
            or not np.isfinite(b).all()
            or steps < 0
            or damping < 0
        ):
            raise ValueError("Invalid risk estimates or solver options")
        ridge = damping * self.scale
        a = block_min(self.blocks + ridge * np.eye(2), b)
        for _ in range(steps):
            a = triangle(a + (b - self.gram(a) - ridge * a) / (self.L + ridge))
        return a

    def reconstruct(self, a):
        dc = self.shift(a)
        c = self.C0 + dc
        if c.min() < -1e-8 or c.max() > 1 + 1e-8:
            raise ValueError("Invalid gate")
        return self.X0 + lift(self.E, self.op.null(self.z * dc)), c
