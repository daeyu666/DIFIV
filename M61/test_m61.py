"""Run python test_m61.py on CPU. Toy features are NOT scientific results."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import run
from physics import Decision, Spatial, block_min, grid, lift
from risk import load_model, predict


def toy(yh, ym, R):
    # Tiny deterministic integration fixture, never use to report fusion performance.
    k = len(yh)
    h, w = ym.shape[1:]
    op = Spatial(h, w)
    B = grid(h, w)
    xdc = (B @ yh.reshape(k, -1).T).T.reshape(k, h, w)
    d = lift(R.T, ym)
    f = 0.1 * xdc
    g = np.tanh(abs(op.down(ym) - lift(R, yh)).mean(0) * 10)
    c = (B @ g.ravel()).reshape(h, w)
    return {
        "E": np.eye(k),
        "D": d,
        "F": f,
        "C0": c,
        "Xdc": xdc,
        "G2": g,
        "G3": g**2,
        "G4": g,
    }


def algebra():
    rng = np.random.default_rng(52)
    for h, w in [(16, 20), (80, 128), (80, 80), (100, 80)]:
        E = np.linalg.qr(rng.normal(size=(11, 8)))[0]
        d, f = rng.normal(size=(2, 8, h, w))
        C = rng.random((h, w))
        dc, gt = rng.normal(size=(2, 11, h, w))
        m = Decision(E, d, f, C, dc)
        b = m.label(gt)
        for j in [0, 1, len(b) // 2, len(b) - 1]:
            for sign in (0, 1):
                a = np.zeros_like(b)
                a[j, sign] = 1
                v = lift(E, m.op.null(m.z * m.shift(a)))
                np.testing.assert_allclose(
                    b[j, sign], (v * (gt - m.X0)).sum(), atol=1e-10
                )
                np.testing.assert_allclose(
                    m.gram(a)[j], m.blocks[j, :, sign], atol=1e-10
                )
        values = []
        for s in [0, 1, 2, 3, 5]:
            a = m.solve(b, s)
            assert a.min() >= 0 and a.sum(1).max() <= 1 + 1e-12
            X, _gate = m.reconstruct(a)
            assert np.max(abs(m.op.down(X - m.X0))) < 1e-12
            left = ((gt - X) ** 2).sum() - ((gt - m.X0) ** 2).sum()
            right = (a * (m.gram(a) - 2 * b)).sum()
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-8)
            values.append(left)
        assert np.max(np.diff(values)) <= 1e-9
        for anchor in [0.0, 1.0]:
            flat = Decision(E, d, f, np.full_like(C, anchor), dc)
            assert np.isfinite(flat.solve(flat.label(gt))).all()
    # Independent dense simplex check including degenerate blocks.
    H = rng.normal(size=(24, 2, 2))
    H = H.transpose(0, 2, 1) @ H
    H[:3] = 0
    H[3] = [[1, -1], [-1, 1]]
    b = rng.normal(size=(24, 2))
    pts = np.array([(i, j) for i in range(101) for j in range(101 - i)]) / 100
    for M, u, a in zip(H, b, block_min(H, b)):
        assert (
            a @ M @ a - 2 * a @ u
            <= ((pts @ M * pts).sum(1) - 2 * pts @ u).min() + 1e-10
        )
    print("PASS exact blocks, labels, coupled quadratic, simplex and LR consistency")


def pipeline(root):
    rng = np.random.default_rng(2)
    manifest = {}
    R = rng.random((3, 8))
    R /= R.sum(1, keepdims=True)
    for split in ["train", "val"]:
        p = root / (split + ".npz")
        np.savez(p, HSI=rng.random((8, 40, 44)), R=R)
        manifest[split] = [{"group": split, "npz": str(p)}]
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    run.cache(
        SimpleNamespace(
            out=str(root / "cache"),
            manifest=str(path),
            seed=4,
            patch=32,
            adapter=__name__ + ":toy",
            train_count=16,
            val_count=8,
            snr=35,
        )
    )
    for mode in ["obs", "detail", "all"]:
        run.train(
            SimpleNamespace(
                mode=mode,
                cache=str(root / "cache"),
                out=str(root / mode),
                seed=42,
                batch=4,
                steps=3,
                every=2,
                lr=0.001,
                device="cpu",
            )
        )
    weights = root / "all" / "best.pt"
    net = load_model(weights)
    yh, ym = rng.random((8, 8, 8)), rng.random((3, 32, 32))
    inp = dict(toy(yh, ym, R), YH=yh, YM=ym, R=R)
    pred = predict(net, inp)
    assert np.isfinite(pred["X"]).all() and np.max(abs(pred["X"] - pred["X0"])) > 0
    gt = rng.random((8, 32, 32))
    from audit import audit

    assert audit(inp, gt, pred["X0"])["baseline_maxerr"] == 0.0
    for flag in (False, True):
        scene = root / "case.npz"
        np.savez(scene, **inp, X0_check=pred["X0"], **({"GT": gt} if flag else {}))
        run.evaluate(
            SimpleNamespace(
                adapter=None if flag else __name__ + ":toy",
                weights=str(weights),
                device="cpu",
                cases=[str(scene)],
                steps=3,
                guard=0.0,
                damping=0.0,
                out=str(root / str(flag)),
                score=flag,
            )
        )
        with np.load(root / str(flag) / "case.npz") as data:
            for key in pred:
                np.testing.assert_array_equal(pred[key], data[key])
    print("PASS cache, all ablations, training, blind/GT invariance")


if __name__ == "__main__":
    torch.set_num_threads(1)
    algebra()
    with TemporaryDirectory() as tmp:
        pipeline(Path(tmp))
