#!/usr/bin/env python
"""PSF of the MCS images before and after the scale jump (between 2026-07-24 and 2026-09-01).

    python compare_psf.py

Everything is measured from the pixels. SPOTS is used only as a starting position: in ThroughFocus/
all ten files carry the same SPOTS table, so its positions are not those of each image.
Per spot (background = median of the ring 16 < r < 20 pixel):
  centroid   Gaussian window, sigma 3 pixel, iterated
  r50, r80   radius with 50 / 80 % of the flux inside r < 12 pixel
  sxx,syy,sxy  second moments inside r < 12 pixel;  size = sqrt((sxx + syy) / 2)
  peak       highest pixel / flux
Stacks: spots of equal flux weight, placed on a 0.5 pixel grid at their measured centroid.
Output: output/psf/  spots.csv.gz, summary.csv, through_focus_scale.csv, figures.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

OUT = Path("output/psf")
JUMP = "2026-08-15"
H, RAP, OS = 20, 12, 2                      # half cutout, aperture [pixel], oversampling of the stacks
XE, YE = [1700, 3500, 5400, 7300], [50, 1950, 3750, 5700]     # 3 x 3 field zones [pixel]
YY, XX = np.mgrid[-H:H + 1, -H:H + 1].astype(float)
NB = 2 * RAP * OS + 1


def measure(path):
    with fits.open(path) as h:
        a, im = h[0].header, h["IMAGE"].data.astype(float)
        x0, y0 = (h["SPOTS"].data[c].astype(float) for c in "xy")
    near = cKDTree(np.c_[x0, y0]).query(np.c_[x0, y0], k=2)[0][:, 1]
    rows = []
    num, den = np.zeros((9, NB, NB)), np.zeros((9, NB, NB))
    for i, (x, y) in enumerate(zip(x0, y0)):
        if near[i] < 35 or not (H + 6 < x < im.shape[1] - H - 6 and H + 6 < y < im.shape[0] - H - 6):
            continue
        for _ in range(4):                  # move the cutout until the centroid is in its middle pixel
            ix, iy = int(round(x)), int(round(y))
            if not (H <= ix < im.shape[1] - H and H <= iy < im.shape[0] - H):
                break
            c = im[iy - H:iy + H + 1, ix - H:ix + H + 1]
            r = np.hypot(XX, YY)
            ring = c[(r > 16) & (r < 20)]
            c = c - np.median(ring)
            dx, dy = x - ix, y - iy
            for _ in range(10):
                w = c * np.exp(-((XX - dx)**2 + (YY - dy)**2) / 18)
                dx, dy = (w * XX).sum() / w.sum(), (w * YY).sum() / w.sum()
            x, y = ix + dx, iy + dy
            if max(abs(dx), abs(dy)) <= .6:
                break
        else:
            continue
        if not (abs(dx) <= .6 and abs(dy) <= .6) or np.hypot(x - x0[i], y - y0[i]) > 5:
            continue
        u, v = XX - dx, YY - dy
        r = np.hypot(u, v)
        k = r < RAP
        flux = c[k].sum()
        if flux < 50 * np.std(ring):
            continue
        p = c / flux
        o = np.argsort(r[k])
        cum, rs = np.cumsum(p[k][o]), r[k][o]
        mx, my = (p * u)[k].sum(), (p * v)[k].sum()
        rows.append((i, x, y, flux, p.max(), rs[np.argmax(cum > .5)], rs[np.argmax(cum > .8)],
                     (p * (u - mx)**2)[k].sum(), (p * (v - my)**2)[k].sum(), (p * (u - mx) * (v - my))[k].sum()))
        zx, zy = np.searchsorted(XE, x) - 1, np.searchsorted(YE, y) - 1
        if 0 <= zx < 3 and 0 <= zy < 3:
            j, l = np.rint((u + RAP) * OS).astype(int), np.rint((v + RAP) * OS).astype(int)
            q = (j >= 0) & (j < NB) & (l >= 0) & (l < NB)
            np.add.at(num[zy * 3 + zx], (l[q], j[q]), p[q])
            np.add.at(den[zy * 3 + zx], (l[q], j[q]), 1)
    T = pd.DataFrame(rows, columns="i x y flux peak r50 r80 sxx syy sxy".split())
    T["size"] = np.sqrt((T.sxx + T.syy) / 2)
    T["e1"], T["e2"] = (T.sxx - T.syy) / (T.sxx + T.syy), 2 * T.sxy / (T.sxx + T.syy)
    info = dict(file=path.stem, date=f"{a['DATE-OBS']} {a['UT-STR'][:8]}", m2off3=a["W_M2OFF3"],
                temp=a["W_MCM1T"], tf=path.parent.name == "ThroughFocus")
    return info, T.assign(file=path.stem), num / np.maximum(den, 1)


def similarity(a, b):
    """Scale of b relative to a (shift and rotation free), clipped; returns scale - 1, its error and the rms [pixel]."""
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    k = np.ones(len(za), bool)
    for _ in range(5):
        A, B = za - za[k].mean(), zb - zb[k].mean()
        m = (A[k].conj() * B[k]).sum() / (abs(A[k])**2).sum()
        d = abs(B - m * A)
        k = d < 4 * np.median(d) + 1e-9
    s = np.sqrt((d[k]**2).mean())
    return abs(m) - 1, s / np.sqrt(2 * (abs(A[k])**2).sum()), s, int(k.sum())


BLUE, ORANGE, AQUA, INK = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b"
SHOW = [("PFSC11588000", "before"), ("PFSC14774400", "before"), ("PFSC14830100", "after"),
        ("PFSC15066000", "after"), ("PFSC15265100", "after")]


def figures(M, Z):
    """Mirror temperature of the images in SHOW is 6.4 - 7.2 degC, because the PSF size depends on it."""
    ext = [-RAP - .25, RAP + .25] * 2
    zones = [(4, "centre"), (3, "left"), (5, "right"), (1, "bottom"), (7, "top")]
    fig, axes = plt.subplots(len(zones), len(SHOW), figsize=(14, 14.5), layout="constrained", sharex=True, sharey=True)
    for j, (f, g) in enumerate(SHOW):
        m = M[M.file == f].iloc[0]
        for i, (z, name) in enumerate(zones):
            ax, p = axes[i, j], Z[f][z]
            ax.imshow(np.sqrt(np.clip(p, 0, None)), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=.3)
            ax.contour(p, levels=[.002, .005, .01, .02, .04], extent=ext, colors=INK, linewidths=.6)
            ax.set(xlim=(-10, 10), ylim=(-10, 10))
            if j == 0:
                ax.set_ylabel(f"{name}\ny [pixel]")
        axes[0, j].set_title(f"{g.upper()} the jump\n{f}\n{m.date[:10]}, {m.temp:.1f} degC", fontsize=11)
        axes[-1, j].set_xlabel("x [pixel]")
    fig.suptitle("Mean PSF in five field zones, each spot normalised to flux 1 (sqrt colour scale; same contours everywhere)", fontsize=13)
    fig.savefig(OUT / "1_psf_stacks.png", dpi=85)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), layout="constrained")
    for g, c, mk in (("before", BLUE, "o"), ("after", ORANGE, "s"), ("through focus", AQUA, "^")):
        d = M[M.group == g]
        lab = {"through focus": "after: through focus, 2026-11-26"}.get(g, g)
        axes[0].plot(pd.to_datetime(d.date), d.flux / 1e3, mk, color=c, ms=8, mec="w", label=lab)
        axes[1].plot(d.temp, d["size"], mk, color=c, ms=8, mec="w", label=lab)
        axes[2].plot(d.temp, d.r50, mk, color=c, ms=8, mec="w", label=lab)
    for ax, t, xl, yl in zip(axes, ("Spot flux, r < 12 pixel", "PSF size (rms, r < 12 pixel)", "Radius with half of the flux"),
                             ("", "MCS primary mirror temperature [degC]", "MCS primary mirror temperature [degC]"),
                             ("median [1000 counts]", "median [pixel]", "median [pixel]")):
        ax.set_title(t, loc="left", fontsize=11)
        ax.set(xlabel=xl, ylabel=yl)
        ax.grid(color="#e1e0d9", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, None)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig(OUT / "2_psf_trends.png", dpi=90)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(Path("MCSimage/Home_past").glob("*.fits")) + sorted(Path("MCSimage/ThroughFocus").glob("*.fits"))
    with ProcessPoolExecutor(min(10, os.cpu_count())) as pool:
        res = list(pool.map(measure, files))
    S = pd.concat([r[1] for r in res])
    S.to_csv(OUT / "spots.csv.gz", index=False)
    np.savez_compressed(OUT / "stacks.npz", **{r[0]["file"]: r[2] for r in res})
    M = pd.DataFrame([r[0] | dict(n=len(r[1])) | r[1][["flux", "peak", "r50", "r80", "size", "sxx", "syy", "e1", "e2"]].median().to_dict()
                      for r in res])
    M["group"] = np.where(M.tf, "through focus", np.where(M.date < JUMP, "before", "after"))
    M.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 50)
    print(M.drop(columns="tf").round(3).to_string())

    figures(M, {r[0]["file"]: r[2] for r in res})

    ref = S[S.file == "PFSC15733200"].set_index("i")
    rows = []
    for f, m in M[M.tf].set_index("file").iterrows():
        q = S[S.file == f].set_index("i")
        k = q.index.intersection(ref.index)
        s = similarity(ref.loc[k, ["x", "y"]].to_numpy(), q.loc[k, ["x", "y"]].to_numpy())
        rows.append(dict(file=f, date=m.date, m2off3=m.m2off3, scale_ppm=s[0] * 1e6, err_ppm=s[1] * 1e6, rms_pix=s[2], n=s[3]))
    F = pd.DataFrame(rows).sort_values(["m2off3", "date"])
    F.to_csv(OUT / "through_focus_scale.csv", index=False)
    print("\nThrough focus: image scale relative to PFSC15733200\n" + F.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
