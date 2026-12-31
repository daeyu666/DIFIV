"""M6.1 risk-only supervision. Run from M61. No external fusion imports in blind inference."""

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as TF

from risk import KEYS, Net, features, load_model, predict
from synthetic import KINDS, pair


def fresh(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    if any(p.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {p}")
    return p


def row(path, fields):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        if new:
            wr.writeheader()
        wr.writerow(fields)


def prepare(case, gt):
    m, x = features(case)
    if "X0_check" in case:
        check(m.X0, case["X0_check"])
    h, w = x.shape[1:]
    b = m.label(gt)

    def shape(q):
        return q.T.reshape(2, h, w).astype("float32")

    # Weight by relative atom length, with a cap to limit leverage of a few edges.
    wgt = np.sqrt(m.h / m.scale).clip(0, 4)
    return x, shape(b / m.units), shape(wgt)


def get_adapter(spec):
    if not spec:
        return None
    mod, name = spec.split(":")
    return getattr(importlib.import_module(mod), name)


def frozen_case(build, yh, ym, R):
    # No filename, GT or corruption metadata are forwarded to the adapter.
    with torch.inference_mode():
        frozen = build(yh.copy(), ym.copy(), R.copy())
    keys = set(KEYS) - {"YH", "YM", "R"}
    case = {k: np.asarray(frozen[k]) for k in keys}
    if "X0_check" in frozen:
        case["X0_check"] = np.asarray(frozen["X0_check"])
    return dict(case, YH=yh, YM=ym, R=R)


def check(m0, reference):
    if reference.shape != m0.shape:
        raise ValueError("Unexpected reference baseline shape")
    err = float(np.max(np.abs(m0 - reference)))
    if not np.isfinite(err) or err > 1e-5:
        raise ValueError(f"Baseline mismatch: {err}. Check orientation, C0 and D/F.")
    return err


def cache(args):
    dst = fresh(args.out)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    for name in ("train", "val"):
        if not manifest.get(name):
            raise ValueError("Both train and val must contain independent scenes")
    src = {}
    for split in ("train", "val"):
        for item in manifest[split]:
            group = item["group"]
            with np.load(item["npz"], allow_pickle=False) as f:
                x, R = (
                    np.ascontiguousarray(f["HSI"], dtype="float32"),
                    f["R"].astype(float),
                )
            if (
                x.ndim != 3
                or R.ndim != 2
                or len(x) != R.shape[1]
                or min(x.shape[1:]) < args.patch
                or not np.isfinite(x).all()
                or not np.isfinite(R).all()
                or (R < 0).any()
                or (R.sum(1) <= 0).any()
            ):
                raise ValueError(f"Invalid CHW scene/SRF: {item}")
            digest = hashlib.sha256(memoryview(x)).hexdigest()
            if any(
                group == g or digest == d
                for g, d, _, _ in src.get("train", [])
                if split == "val"
            ):
                raise ValueError("Validation group or full image overlaps training")
            src.setdefault(split, []).append((group, digest, x, R))
    build = get_adapter(args.adapter)
    for split, total in [("train", args.train_count), ("val", args.val_count)]:
        rng = np.random.default_rng(args.seed + int(split == "val"))
        if total < 1 or args.patch < 16 or args.patch % 4:
            raise ValueError("Counts must be positive, patch >=16 divisible by 4")
        buckets = [[], [], []]
        labels = []
        for i in range(total):
            kind = KINDS[i % len(KINDS)]
            group, digest, x, R = src[split][(i // len(KINDS)) % len(src[split])]

            def crop(x=x, rng=rng):
                p = args.patch
                y, z = [int(rng.integers(n - p + 1)) for n in x.shape[1:]]
                return x[:, y : y + p, z : z + p].astype(float)

            gt, donor = crop(), crop()
            yh, ym = pair(gt, donor, R, kind, rng, args.snr)
            # Adapter cannot see GT, donor, perturbation kind, or any oracle output.
            case = frozen_case(build, yh, ym, R)
            for buf, q in zip(buckets, prepare(case, gt)):
                buf.append(q)
            labels.append(kind)
            if i % 50 == 0:
                print(split, i, group, kind, flush=True)
        np.savez(
            dst / (split + ".npz"),
            x=np.stack(buckets[0]),
            y=np.stack(buckets[1]),
            w=np.stack(buckets[2]),
            kind=labels,
        )
    record = dict(vars(args), sources={k: [v[:2] for v in vs] for k, vs in src.items()})
    (dst / "protocol.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def loss(pred, y, w):
    # Normalized and weighted robust surrogate, not an unbiased MSE estimate.
    reg = TF.smooth_l1_loss(pred, y, beta=0.5, reduction="none")
    return ((w * reg).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(1e-8)).mean()


def train(args):
    if min(args.steps, args.every, args.batch) < 1:
        raise ValueError("Invalid training options")
    dst = fresh(args.out)
    torch.manual_seed(args.seed)

    def read(name):
        with np.load(Path(args.cache) / (name + ".npz"), allow_pickle=False) as inp:
            data = [torch.from_numpy(inp[k]).float() for k in ["x", "y", "w"]]
        if not all(torch.isfinite(v).all() for v in data):
            raise ValueError("Nonfinite cache")
        return data

    x, y, w = read("train")
    val = read("val")
    net = Net(args.mode)
    trainx = net.select(x)
    net.mean.copy_(trainx.mean((0, 2, 3), keepdim=True))
    net.std.copy_(trainx.std((0, 2, 3), keepdim=True, unbiased=False).clamp_min(0.001))
    net.to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=args.lr * 0.05
    )
    best = float("inf")
    print("parameters", sum(p.numel() for p in net.parameters()))
    for step in range(1, args.steps + 1):
        net.train()
        ids = torch.randint(len(x), (args.batch,))
        xx, yy, ww = [u[ids].to(args.device) for u in [x, y, w]]
        error = loss(net(xx), yy, ww)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step == 1 or step % args.every == 0 or step == args.steps:
            net.eval()
            with torch.inference_mode():
                outs = torch.cat(
                    [net(z.to(args.device)).cpu() for z in val[0].split(args.batch)]
                )
                score = float(loss(outs, *val[1:]))
                zero = float(loss(torch.zeros_like(outs), *val[1:]))
            log = {
                "step": step,
                "train": float(error.detach()),
                "val": score,
                "val_zero": zero,
            }
            print(log, flush=True)
            row(dst / "log.csv", log)
            state = {
                "mode": args.mode,
                "width": net.width,
                "model": net.state_dict(),
                "config": vars(args),
                "step": step,
                "validation": score,
            }
            if not np.isfinite(score):
                raise ValueError("Invalid validation loss")
            if score < best:
                torch.save(state, dst / "best.pt")
                best = score
            torch.save(state, dst / "last.pt")


def scores(x, y):
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("Check GT")
    mse = ((x - y) ** 2).mean((1, 2))
    psnr = 10 * np.log10(np.maximum(y.max((1, 2)) ** 2, 1e-24) / mse.clip(min=1e-24))
    cos = (x * y).sum(0) / (np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)).clip(
        min=1e-24
    )
    return {
        "psnr_band": psnr.mean(),
        "mse": mse.mean(),
        "sam": np.degrees(np.arccos(cos.clip(-1, 1))).mean(),
    }


def evaluate(args):
    build = get_adapter(args.adapter)
    net = load_model(args.weights, args.device)
    dst = fresh(args.out)
    if len({Path(z).stem for z in args.cases}) != len(args.cases):
        raise ValueError("Use unique case names")
    for filename in args.cases:
        name = Path(filename).stem
        with np.load(filename, allow_pickle=False) as f:
            case = (
                frozen_case(build, f["YH"], f["YM"], f["R"])
                if build
                else {k: f[k] for k in KEYS}
            )
            result = predict(net, case, args.steps, args.damping, args.guard)
            record = {
                "case": name,
                "delta_lr_max": float(result["delta_lr_max"]),
                "c0_mean": case["C0"].mean(),
                "c_mean": result["C"].mean(),
            }
            ref = f["X0_check"] if "X0_check" in f else case.get("X0_check")
            record["baseline_maxerr"] = (
                check(result["X0"], ref) if ref is not None else "unchecked"
            )
            np.savez(dst / (name + ".npz"), **result)
            if args.score:
                gt = f["GT"].astype(float)
                for key in ("X0", "X"):
                    record.update(
                        {key + "_" + k: v for k, v in scores(result[key], gt).items()}
                    )
                record["gain"] = record["X_psnr_band"] - record["X0_psnr_band"]
        print(record, flush=True)
        row(dst / "metrics.csv", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    c, t, e = [subs.add_parser(k) for k in ("cache", "train", "eval")]
    for p in (c, t, e):
        p.add_argument("--out", required=True)
    for p in (c, t):
        p.add_argument("--seed", type=int, default=42)
    for p in (t, e):
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    c.add_argument("--manifest", required=True)
    c.add_argument(
        "--adapter", required=True, help="module:function for the frozen baseline"
    )
    c.add_argument("--train-count", type=int, default=1024)
    c.add_argument("--val-count", type=int, default=128)
    c.add_argument("--patch", type=int, default=80)
    c.add_argument("--snr", type=float, default=35.0)
    t.add_argument("--cache", required=True)
    t.add_argument("--mode", choices=["all", "obs", "detail"], default="all")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--every", type=int, default=100)
    t.add_argument("--lr", type=float, default=3e-4)
    e.add_argument("--adapter", help="Optional module:function for raw YH/YM/R inputs")
    e.add_argument("--cases", nargs="+", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--steps", type=int, default=3)
    e.add_argument("--damping", type=float, default=0.0)
    e.add_argument("--guard", type=float, default=0.0)
    e.add_argument("--score", action="store_true")
    a = parser.parse_args()
    {"cache": cache, "train": train, "eval": evaluate}[a.action](a)
