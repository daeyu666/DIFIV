"""Offline check of V1 baseline and oracle-label conventions before M6.1 training."""

import argparse
from pathlib import Path

import numpy as np

from risk import KEYS, features
from run import check, fresh, frozen_case, get_adapter, row, scores


def audit(case, gt, baseline):
    m, _ = features(case)
    if baseline is None:
        raise ValueError(
            "Supply X0_check from your existing solver to audit the bridge."
        )
    err = check(m.X0, baseline)
    b = m.label(gt)
    rec = {"baseline_maxerr": err, "G5_psnr": scores(m.X0, gt)["psnr_band"]}
    for j, key in enumerate(["plus", "minus"]):
        rec[key + "_positive_pct"] = 100 * (b[:, j] > 0).mean()
        rec[key + "_energy_pct"] = (
            100 * ((b[:, j] > 0) * m.h[:, j]).sum() / max(1e-30, m.h[:, j].sum())
        )
    for n in (0, 3):
        a = m.solve(b, n)
        X, C = m.reconstruct(a)
        delta = ((X - gt) ** 2 - (m.X0 - gt) ** 2).mean()
        theory = (a * (m.gram(a) - 2 * b)).sum() / gt.size
        np.testing.assert_allclose(delta, theory, atol=1e-11, rtol=1e-7)
        rec[f"oracle_{n}_psnr"] = scores(X, gt)["psnr_band"]
        rec[f"oracle_{n}_mse_gain"] = -delta
        rec[f"oracle_{n}_c"] = C.mean()
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter")
    args = p.parse_args()
    build = get_adapter(args.adapter)
    dst = fresh(args.out)
    for path in args.cases:
        with np.load(path, allow_pickle=False) as f:
            case = (
                frozen_case(build, f["YH"], f["YM"], f["R"])
                if build
                else {k: f[k] for k in KEYS}
            )
            ref = f["X0_check"] if "X0_check" in f else case.get("X0_check")
            report = {
                "case": Path(path).stem,
                **audit(case, f["GT"].astype(float), ref),
            }
        row(dst / "audit.csv", report)
        print(report, flush=True)


if __name__ == "__main__":
    main()
