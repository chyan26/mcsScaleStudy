#!/usr/bin/env python
"""Scale change measured on the raw pixel positions: no transformation to mm and no distortion model.

    python compare_pixels.py        (after analyze_history.py, which tells which spots are fiducials)

1. The same spot is found in every image by its pixel position. The reference is the median position [pixel] over all images.
   The camera is rotated by 0.3 deg in some images, so shift and rotation (NOT scale) are removed before the median.
2. For each image: position = shift + rotation + (1 + s) * reference, separately for the fiducials and for the cobras.
   s > 0: the image on the detector is larger, so mm per pixel is smaller (opposite sign to dscale).
Output: output/pixels/  results.csv, spots.csv and 2 figures.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import frames
from compare_models import BLUE, INK, ORANGE, mark_events, style

OUT = Path("output/pixels")
REF = "PFSC13206800"        # only the first version of the reference
warnings.filterwarnings("ignore", "All-NaN slice")      # a few spots are absent from all images after the jump
CELL = 700                  # spots in cells of this size count as one for the errors [pixel]


def load(path):
    a = frames.read(path)
    ok = np.isfinite(a["x"]) & np.isfinite(a["y"])      # a few images have a spot without a position
    return dict(file=a["file"], date=a["date"], px=a["x"][ok], py=a["y"][ok])


def similarity(a, b, rigid=False):
    """b = c + m a with complex a, b, m; 4 sigma clipping. Returns c, m, error of |m|, used."""
    ok = np.isfinite(a) & np.isfinite(b)
    k = ok.copy()
    for _ in range(20):
        a0, b0 = a[k].mean(), b[k].mean()
        A, B = a - a0, b - b0
        m = (A[k].conj() * B[k]).sum() / (abs(A[k])**2).sum()
        d = abs(B - m * A)
        new = ok & (d < 4 * np.median(d[k]) / 1.177 + 1e-6)
        if (new == k).all():
            break
        k = new
    e = pd.Series((A[k].conj() * (B - m * A)[k] * abs(m) / m).real)
    cell = np.floor(a[k].real / CELL) * 100 + np.floor(a[k].imag / CELL)
    err = np.sqrt((e.groupby(cell).sum()**2).sum()) / (abs(A[k])**2).sum()
    if rigid:
        m /= abs(m)
    return b0 - m * a0, m, err, k


def match(ref, z):
    """Spot of every reference position: first within 30 pixel as they are, then within 12 pixel after a similarity fit."""
    pts, q, radius = np.c_[z.real, z.imag], ref, 30
    for radius in (30, 12, 12):
        t = np.c_[q.real, q.imag]
        d, j = cKDTree(pts).query(t)
        good = (d < radius) & (cKDTree(t).query(pts)[1][j] == np.arange(len(t)))
        found = np.where(good, z[j], np.nan)
        c, m, *_ = similarity(ref, found)
        q = c + m * ref
    return found


def find(ref, z):
    """match() from several start shifts, because in some images the view is shifted by up to 80 pixel; the one with
    the most spots is kept. A shift by one cobra spacing gives far fewer spots: the fiducials break the regular pattern."""
    pts, t = np.c_[z.real, z.imag], np.c_[ref.real, ref.imag]
    d = np.concatenate([pts[j] - t[i] for i, j in enumerate(cKDTree(pts).query_ball_point(t, 150)) if j])
    H, ex, ey = np.histogram2d(*d.T, bins=np.arange(-150, 151, 6))
    i, j = np.unravel_index(H.argmax(), H.shape)
    mid = lambda v: (v.min(0) + v.max(0)) / 2
    best, n = None, -1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in (0, complex(ex[i] + 3, ey[j] + 3), complex(*(mid(pts) - mid(t))), complex(*(np.median(pts, 0) - np.median(t, 0)))):
            try:
                r = match(ref, z - s) + s
            except ValueError:          # nothing matched from this start
                continue
            if np.isfinite(r).sum() > n:
                best, n = r, np.isfinite(r).sum()
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ims = sorted((load(p) for p in frames.image_files()), key=lambda i: i["date"])
    ref = next(i["px"] + 1j * i["py"] for i in ims if i["file"] == REF)
    Z = np.stack([find(ref, i["px"] + 1j * i["py"]) for i in ims])
    keep = np.isfinite(Z).sum(0) >= len(ims) - 6        # fiducial 96 is absent from 6 images
    Z, ref = Z[:, keep], ref[keep]

    # which spots are fiducials: from the matching of the reference image
    f = pd.read_csv("output/history/fiducials.csv")
    common = [int(i) for i in Path("output/history/common_fiducials.txt").read_text().split()]
    f = f[f.file == REF]
    tree = cKDTree(np.c_[ref.real, ref.imag])
    allf = tree.query(f[["px", "py"]].dropna())[1]
    d, j = tree.query(f[f.id.isin(common)][["px", "py"]])
    assert d.max() < .1, "a fiducial is missing"
    fid = np.isin(np.arange(len(ref)), j)
    cob = ~np.isin(np.arange(len(ref)), allf)

    med = lambda S: np.nanmedian(S.real, 0) + 1j * np.nanmedian(S.imag, 0)
    plain = med(Z)                  # median of the pixel positions as they are
    for _ in range(5):              # median after removing shift and rotation, scale untouched
        S = []
        for z in Z:
            c, m, *_ = similarity(ref, z, rigid=True)
            S.append((z - c) / m)
        S = np.stack(S)
        ref = med(S)

    date = np.array([i["date"] for i in ims])
    early = (date > "2023-04-01") & (date < frames.COLLISION)
    late = date > frames.RETURN
    post = (date > frames.JUMP) & ~late
    pre = (date > frames.COLLISION) & (date < frames.JUMP)             # zero of the ppm values: between the collision and the jump
    T = pd.DataFrame(dict(file=[i["file"] for i in ims], date=[i["date"] for i in ims]))
    scatter = []
    for z in Z:
        c, m, *_ = similarity(ref, z)
        scatter.append(np.nanmedian(abs(z - c - m * ref)))
    T["scatter_pix"] = scatter          # median distance of the spots from a similarity fit
    for name, k in (("fid", fid), ("cob", cob)):
        r = [similarity(ref[k], z[k]) for z in Z]
        s = np.array([abs(v[1]) for v in r])
        T[f"{name}_n"] = [int(v[3].sum()) for v in r]
        T[f"{name}_ppm"], T[f"{name}_err"] = (s / s[pre].mean() - 1) * 1e6, [v[2] * 1e6 for v in r]
        s = np.array([abs(similarity(plain[k], z[k])[1]) for z in Z])
        T[f"{name}_plain_ppm"] = (s / s[pre].mean() - 1) * 1e6
    field = [similarity(ref, z) for z in Z]             # where the middle of the cobra pattern falls on the detector
    middle = np.nanmean(ref[cob])
    T["field_x_pix"], T["field_y_pix"] = np.array([[(v := f[0] + f[1] * middle).real, v.imag] for f in field]).T
    T["rotation_deg"] = [np.degrees(np.angle(similarity(ref, z)[1])) for z in Z]
    T.to_csv(OUT / "results.csv", index=False)

    # movement of every spot across the jump, only shift and rotation removed
    move = med(S[post]) - med(S[pre])
    centre = np.nanmean(ref[cob])
    u = ref - centre
    out = (move * u.conj()).real / abs(u)
    pd.DataFrame(dict(x_pix=ref.real, y_pix=ref.imag, kind=np.where(fid, "fiducial", np.where(cob, "cobra", "other fiducial")), dx_pix=move.real, dy_pix=move.imag,
                      outward_pix=out)).round(4).to_csv(OUT / "spots.csv", index=False)

    when = pd.to_datetime(T.date)
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    gs = fig.add_gridspec(2, 1)
    for i, ti in enumerate(("All images", "Between the collision and the jump (zoom)")):
        ax = fig.add_subplot(gs[i])
        k = pre if i else np.ones(len(T), bool)
        for name, col, mk, lab in (("fid", BLUE, "o", f"{fid.sum()} fiducials"), ("cob", ORANGE, "s", f"{cob.sum()} cobras")):
            ax.errorbar(when[k], T[f"{name}_ppm"][k], yerr=T[f"{name}_err"][k], fmt=mk, color=col, ms=7, mec="w", elinewidth=1, label=lab)
        ax.axhline(0, color=INK, lw=.8)
        style(ax, "image size change [ppm]", ti + ", relative to the mean between the collision and the jump")
        mark_events(ax)
        if not i:
            ax.legend(frameon=False, loc="center")
    fig.suptitle("Size of the image on the detector, from raw pixel positions (positive = larger image = smaller mm per pixel)", fontsize=13)
    fig.savefig(OUT / "1_scale_pixels.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), width_ratios=[1.15, 1], layout="constrained")
    kw = dict(angles="xy", scale_units="xy", scale=1 / 50, width=.0018)
    axes[0].quiver(ref.real[cob], ref.imag[cob], move.real[cob], move.imag[cob], color=ORANGE, label="cobras", **kw)
    axes[0].quiver(ref.real[fid], ref.imag[fid], move.real[fid], move.imag[fid], color=BLUE, label="fiducials", **kw | dict(width=.004))
    axes[0].quiver([6900], [250], [5], [0], color=INK, **kw | dict(width=.004))
    axes[0].text(6900, 330, "5 pixel", color=INK)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set(aspect="equal", xlabel="x [pixel]", xlim=(1200, 7700), ylim=(0, 5778))
    style(axes[0], "y [pixel]", "Movement of every spot across the jump")
    axes[1].plot(abs(u)[cob], out[cob], "s", color=ORANGE, ms=3, label="cobras")
    axes[1].plot(abs(u)[fid], out[fid], "o", color=BLUE, ms=7, mec="w", label="fiducials")
    k = cob & np.isfinite(out)
    slope = T.cob_ppm[post].mean() * 1e-6
    r = np.array([0, abs(u).max()])
    axes[1].plot(r, slope * r, color=INK, lw=1.2, label=f"{slope * 1e6:.0f} ppm x distance")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_ylim(-1, 11)
    axes[1].set_xlabel("distance from the centre of the cobras [pixel]")
    style(axes[1], "outward movement [pixel]", "Outward movement against distance")
    fig.suptitle("Median position after minus before the jump; only shift and rotation removed", fontsize=13)
    fig.savefig(OUT / "2_movement_pixels.png", dpi=100)
    plt.close(fig)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(T.round(2).drop(columns="date").assign(day=T.date.str[:10]).to_string())
    print("mean 2023-04 to 07:", T[early].filter(like="ppm").mean().round(0).to_dict())
    print("mean after the return:", T[late].filter(like="ppm").mean().round(0).to_dict())
    print("mean after the jump:", T[post].filter(like="ppm").mean().round(0).to_dict(), "\nsd between them:", T[pre].filter(like="ppm").std().round(0).to_dict())
    print("fiducials against cobras between them: r =", round(T[pre][["fid_ppm", "cob_ppm"]].corr().iloc[0, 1], 2))


if __name__ == "__main__":
    main()
