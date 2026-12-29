#!/usr/bin/env python
"""Find where the residual of updateTransform comes from, using local files only.

    python diagnose_transform.py MCSimage/Home_past/PFSC10808000.fits

Every case is compared on the same fiducials: all good ones with a spot within 0.5 mm,
except 94. "5-param" is the model used by updateTransform; the other models are only
diagnostics and are not used in the matching.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import least_squares

import match_fiducials as mf
from mcs_local.DistortionCoefficients import Coeff

EXTRA2 = Coeff.extra_distortion2


def run(path, use_extra2):
    """Full three-pass procedure; returns the transform, spots and fiducial table."""
    Coeff.extra_distortion2 = EXTRA2 if use_extra2 else (lambda self, x, y: (x, y))
    spots, alt, rot = mf.read_frame(path)
    db = mf.LocalDB(spots)
    mcs = mf.LocalMcsCmd(db)
    mcs.establishTransform(SimpleNamespace(inform=lambda s: None), alt, rot, int(path.stem[4:]))
    f = pd.DataFrame({"id": mcs.fids.fiducialId, "flag": mcs.fids.flag, "fx": mcs.fids.x_mm,
                      "fy": mcs.fids.y_mm, "mask": db.tables["fiducial_fiber_match"].match_mask})
    t = mcs.pfiTrans
    px, py = spots.mcs_center_x_pix, spots.mcs_center_y_pix
    X, Y = t.mcsToPfi(px, py)
    t.applyDistortion = False           # input of the 5-param fit
    x, y = t.mcsToPfi(px, py)
    t.applyDistortion = True
    ok = f.fx.notna()
    j = np.zeros(len(f), int)
    f["dist"] = np.nan
    for i in f.index[ok]:
        d = np.hypot(X - f.fx[i], Y - f.fy[i])
        j[i], f.loc[i, "dist"] = np.nanargmin(d), np.nanmin(d)
    f["x"], f["y"], f["spot"] = x[j], y[j], j
    f["px"], f["py"] = px.to_numpy()[j], py.to_numpy()[j]
    return t, f


def fit_5param(t, g):
    def res(p):
        a, b = t.mcsDistort.distort(g.x.to_numpy(), g.y.to_numpy(), *p)
        return np.array([a - g.fx, b - g.fy])
    p = least_squares(lambda p: res(p).ravel(), np.zeros(5), x_scale=[.1, .1, .01, 1e-3, 1e-8]).x
    return p, res(p)


def fit_poly(g, order):
    """Residual and leave-one-out residual of a full polynomial of this order."""
    u, v = g.x.to_numpy() / 230, g.y.to_numpy() / 230
    M = np.stack([u**i * v**k for i in range(order + 1) for k in range(order + 1 - i)], 1)
    H = M @ np.linalg.pinv(M)
    r = np.array([H @ g.fx - g.fx, H @ g.fy - g.fy])
    return r, r / (1 - np.diag(H))


def rms(r):
    return np.sqrt((r**2).sum(0).mean()) * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fits_file", type=Path)
    path = ap.parse_args().fits_file
    out = Path("output") / path.stem
    out.mkdir(parents=True, exist_ok=True)

    rows, panels = [], []
    for on in (True, False):
        t, f = run(path, on)
        good = (f.flag.astype(int) & 3) == 0
        g = f[good & (f.dist < 0.5) & (f.id != 94)]
        lost = f.id[good & ((f["mask"] & 4) == 0)].tolist()
        name = "extra_distortion2 " + ("on" if on else "off")
        print(f"\n{name}: final pass excludes {lost}")
        p, r = fit_5param(t, g)
        cases = [("5-param", r, None)] + [(f"poly order {n}", *fit_poly(g, n)) for n in (1, 2, 3)]
        for model, r, loo in cases:
            rows.append(dict(extra_distortion2="on" if on else "off", model=model, n=len(g),
                             rms_um=rms(r), leave_one_out_um=np.nan if loo is None else rms(loo),
                             max_um=np.hypot(*r).max() * 1000))
            if model in ("5-param", "poly order 1", "poly order 2"):
                panels.append((f"{name}, {model}: {rms(r):.0f} um", g, r))
        # Linear part: departure from a pure rotation + scale
        M = np.stack([np.ones(len(g)), g.x, g.y], 1)
        a, b = np.linalg.lstsq(M, g.fx, rcond=None)[0], np.linalg.lstsq(M, g.fy, rcond=None)[0]
        print(f"  scale x {a[1]-1:+.6f}  scale y {b[2]-1:+.6f}  difference {(a[1]-b[2])*1e6:+.0f} ppm"
              f"  non-orthogonality {(a[2]+b[1])*1e6:+.0f} urad")
        if on:
            base = f
    table = pd.DataFrame(rows).round(1)
    print("\n" + table.to_string(index=False))
    table.to_csv(out / "diagnose.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12.5), layout="constrained", sharex=True, sharey=True)
    for ax, (title, g, r) in zip(axes.flat, panels):
        q = ax.quiver(g.fx, g.fy, *r, color="#2a78d6", angles="xy", scale_units="xy",
                      scale=1 / 300, width=0.004)
        ax.quiverkey(q, 0.86, 0.04, 0.1, "0.1 mm", labelpos="N", color="#52514e")
        ax.set(title=title, xlim=(-290, 290), ylim=(-290, 290), aspect="equal")
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
    fig.supxlabel("PFI x [mm]")
    fig.supylabel("PFI y [mm]")
    fig.suptitle(f"{path.name}: transformed spot - fiducial, same {len(g)} fiducials (arrows x300)")
    fig.savefig(out / "diagnose.png", dpi=110)

    # Image at 93 (no spot) and 94 (large offset); 95 is a normal one for comparison.
    # Expected pixel: cubic map from PFI mm to pixel, fitted to the matched fiducials.
    m = base[(base["mask"] & 4) > 0]
    basis = lambda q: np.stack([(q.fx / 230)**i * (q.fy / 230)**k
                                for i in range(4) for k in range(4 - i)], 1)
    want = base[base.id.isin([93, 94, 95])]
    ex, ey = (basis(want) @ np.linalg.lstsq(basis(m), m[c], rcond=None)[0] for c in ("px", "py"))
    with fits.open(path) as h:
        img = h["IMAGE"].data.astype(float)
        sx, sy = h["SPOTS"].data["x"], h["SPOTS"].data["y"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    print("\npixel check (background = median of the box):")
    for ax, i, cx, cy in zip(axes, want.id, ex, ey):
        x0, y0 = int(round(cx)) - 20, int(round(cy)) - 20
        box = img[max(y0, 0):y0 + 41, x0:x0 + 41]
        ax.imshow(box, origin="lower", cmap="gray", extent=(x0 - .5, x0 + 40.5, max(y0, 0) - .5, y0 + 40.5))
        ax.plot(cx, cy, "+", color="#eb6834", ms=16, mew=2, label="expected")
        ax.plot(sx, sy, "o", mfc="none", mec="#2a78d6", ms=16, mew=2, ls="", label="SPOTS")
        ax.set(xlim=(x0, x0 + 40), ylim=(max(y0, 0), y0 + 40), title=f"fiducial {i}", xlabel="x [pixel]", ylabel="y [pixel]")
        k = np.argmin(np.hypot(sx - cx, sy - cy))
        print(f"  {i}: expected ({cx:.1f}, {cy:.1f}), nearest SPOTS ({sx[k]:.1f}, {sy[k]:.1f}); "
              f"box median {np.median(box):.0f}, std {box.std():.0f}, max {box.max():.0f}")
    axes[0].legend(loc="upper left")
    fig.savefig(out / "diagnose_93_94.png", dpi=110)
    print(f"\nwrote {out}/diagnose.csv, diagnose.png, diagnose_93_94.png")


if __name__ == "__main__":
    main()
