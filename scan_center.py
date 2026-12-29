#!/usr/bin/env python
"""Scan the MCS image centre (boresight) and find where the fiducial residual is smallest.

    python scan_center.py MCSimage/Home_past/PFSC10808000.fits [more.fits ...]

For each trial centre the spots go through the copied summit transform again, then the same
5 parameters as updateTransform are fitted. The fiducials and their spots are the same for
every trial (good, spot within 0.5 mm, except 94). Local files only.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import diagnose_transform as dt
import match_fiducials as mf
from mcs_local.transform import PfiTransform

SCALE5 = [.1, .1, .01, 1e-3, 1e-8]
SET_PARAMS = PfiTransform.setParams


def to_pfi(t, px, py, dx, dy):
    """mcsToPfi without mcsDistort for a centre moved by (dx, dy) pixels.

    The code only uses pixel - centre, so moving the centre by d is moving the pixels by -d.
    """
    t.applyDistortion = False
    out = t.mcsToPfi(np.ravel(px - dx), np.ravel(py - dy))
    t.applyDistortion = True
    return out


def residual5(t, p, x, y, g):
    a, b = t.mcsDistort.distort(x, y, *p)
    return np.concatenate([a - g.fx, b - g.fy])


def rms(r):
    return np.sqrt((r**2).sum() / (len(r) / 2)) * 1000


def loo_rms(res):
    """Leave-one-fiducial-out rms from the linearised fit (x and y removed together)."""
    J, r = res.jac * 1.0, res.fun
    J = J / np.linalg.norm(J, axis=0)
    C, n = np.linalg.inv(J.T @ J), len(r) // 2
    s = 0
    for i in range(n):
        k = [i, i + n]
        s += ((np.linalg.solve(np.eye(2) - J[k] @ C @ J[k].T, r[k]))**2).sum()
    return np.sqrt(s / n) * 1000


def centre_error(res, ids):
    """1-sigma of the centre; neighbouring fiducials (blocks of ~8 ids) count as one, since
    their residuals are correlated."""
    J, r, n = res.jac, res.fun, len(res.fun) // 2
    norm = np.linalg.norm(J, axis=0)
    J = J / norm
    C = np.linalg.inv(J.T @ J)
    M = np.zeros_like(C)
    for b in np.unique(ids // 8):
        k = np.where(ids // 8 == b)[0]
        k = np.r_[k, k + n]
        v = J[k].T @ r[k]
        M += np.outer(v, v)
    return (np.sqrt(np.diag(C @ M @ C)) / norm)[5:]


def three_pass(path, use_extra2, dx, dy):
    """The complete establishTransform with the centre moved by (dx, dy)."""
    def setParams(self, *a, **k):
        SET_PARAMS(self, *a, **k)
        self.mcs_boresight_x_pix += dx
        self.mcs_boresight_y_pix += dy
    PfiTransform.setParams = setParams
    try:
        return dt.run(path, use_extra2)
    finally:
        PfiTransform.setParams = SET_PARAMS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fits_files", type=Path, nargs="+")
    ap.add_argument("--half", type=float, default=100, help="half-width of the scan [pixel]")
    ap.add_argument("--step", type=float, default=10, help="step of the scan [pixel]")
    args = ap.parse_args()
    grid = np.arange(-args.half, args.half + args.step / 2, args.step)
    DX, DY = np.meshgrid(grid, grid)

    for path in args.fits_files:
        out = Path("output") / path.stem
        out.mkdir(parents=True, exist_ok=True)
        rows, scans = [], []
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout="constrained")
        figr, axr = plt.subplots(2, 2, figsize=(12.5, 12.8), layout="constrained", sharex=True, sharey=True)
        for col, on in enumerate((False, True)):
            t, f = dt.run(path, on)
            g = f[((f.flag.astype(int) & 3) == 0) & (f.dist < 0.5) & (f.id != 94)]
            px, py, n = g.px.to_numpy(), g.py.to_numpy(), len(g)
            cx, cy = t.mcs_boresight_x_pix, t.mcs_boresight_y_pix
            X, Y = to_pfi(t, px[:, None] - DX.ravel(), py[:, None] - DY.ravel(), 0, 0)
            X, Y = X.reshape(n, -1), Y.reshape(n, -1)
            Z = np.array([rms(least_squares(lambda p: residual5(t, p, X[:, k], Y[:, k], g), np.zeros(5),
                                            x_scale=SCALE5).fun) for k in range(DX.size)]).reshape(DX.shape)

            x, y = to_pfi(t, px, py, 0, 0)
            now = least_squares(lambda p: residual5(t, p, x, y, g), np.zeros(5), x_scale=SCALE5)
            k = np.unravel_index(Z.argmin(), Z.shape)
            start = np.r_[np.zeros(5), DX[k], DY[k]]
            best = least_squares(lambda p: residual5(t, p[:5], *to_pfi(t, px, py, *p[5:]), g), start,
                                 x_scale=SCALE5 + [10, 10], diff_step=[1e-4] * 5 + [1e-2] * 2)
            dx, dy = best.x[5:]
            ex, ey = centre_error(best, g.id.to_numpy())
            t2, f2 = three_pass(path, on, dx, dy)
            state = "on" if on else "off"
            for name, r, c, e, ff in (("current", now, (cx, cy), (np.nan, np.nan), f),
                                      ("best", best, (cx + dx, cy + dy), (ex, ey), f2)):
                good = (ff.flag.astype(int) & 3) == 0
                final = (ff["mask"] & 4) > 0
                rows.append(dict(extra2=state, centre=name, x=c[0], y=c[1], err_x=e[0], err_y=e[1],
                                 rms_um=rms(r.fun), loo_um=loo_rms(r), dscale_ppm=r.x[3] * 1e6,
                                 x0_mm=r.x[0], y0_mm=r.x[1], n3pass=final.sum(),
                                 excluded=" ".join(map(str, ff.id[good & ~final]))))
            scans.append(pd.DataFrame(dict(extra2=state, x=cx + DX.ravel(), y=cy + DY.ravel(), rms_um=Z.ravel())))

            ax = axes[col]
            im = ax.contourf(cx + DX, cy + DY, Z, levels=20, cmap="Blues")
            ax.contour(cx + DX, cy + DY, Z, levels=rms(best.fun) + np.array([1, 3, 6]), colors="#52514e", linewidths=0.8)
            fig.colorbar(im, ax=ax, label="residual rms [um]")
            ax.plot(cx, cy, "o", mfc="white", mec="#0b0b0b", ms=9, label=f"current ({cx:.0f}, {cy:.0f}): {rms(now.fun):.0f} um")
            ax.errorbar(cx + dx, cy + dy, xerr=ex, yerr=ey, fmt="*", color="#eb6834", ms=15, capsize=3,
                        label=f"best ({cx+dx:.0f}, {cy+dy:.0f}): {rms(best.fun):.0f} um")
            ax.set(title=f"extra_distortion2 {state}", xlabel="centre x [pixel]", ylabel="centre y [pixel]", aspect="equal")
            ax.legend(loc="upper right")
            for row, (name, r) in enumerate((("current", now), ("best", best))):
                a = axr[row, col]
                q = a.quiver(g.fx, g.fy, r.fun[:n], r.fun[n:], color="#2a78d6", angles="xy",
                             scale_units="xy", scale=1 / 300, width=0.004)
                a.quiverkey(q, 0.86, 0.04, 0.1, "0.1 mm", labelpos="N", color="#52514e")
                a.set(title=f"extra_distortion2 {state}, {name} centre: {rms(r.fun):.0f} um",
                      xlim=(-290, 290), ylim=(-290, 290), aspect="equal")
                a.grid(color="#e1e0d9", lw=0.6)
                a.set_axisbelow(True)
        table = pd.DataFrame(rows)
        print(f"\n{path.name}  ({n} fiducials)\n" + table.round(3).to_string(index=False))
        table.to_csv(out / "center_best.csv", index=False)
        pd.concat(scans).to_csv(out / "center_scan.csv", index=False)
        fig.suptitle(f"{path.name}: residual vs image centre")
        fig.savefig(out / "center_scan.png", dpi=110)
        figr.supxlabel("PFI x [mm]")
        figr.supylabel("PFI y [mm]")
        figr.suptitle(f"{path.name}: transformed spot - fiducial (arrows x300)")
        figr.savefig(out / "center_residuals.png", dpi=110)


if __name__ == "__main__":
    main()
