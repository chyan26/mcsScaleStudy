#!/usr/bin/env python
"""Home position of every cobra in mm, using only the fiducials for the transformation.

    python cobra_home.py [1 or 2]       (after compare_models.py; default: model 1)

1. The spots of each image are transformed to PFI mm with the fiducial fit of that image (output/model_compare/).
2. The same cobra is found in all images; its home position is the median over the images.
3. Change = position in one image minus home position. Nothing is fitted to the cobras, so an error of the
   fiducial fit appears as a smooth pattern over the whole field.
   "own" change = change minus the median change of the 20 nearest cobras: the part that belongs to one cobra.
Output: output/cobra_home/  positions.csv.gz (every cobra in every image), cobras.csv, images.csv and 4 figures.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import compare_cobras as cc
from compare_models import BLUE, FOLDER, INK, NAMES, ORANGE, style

OUT = Path("output/cobra_home")


def home(xy, fid):
    """Home positions, and the position of every cobra in every image (NaN if absent)."""
    cat = xy[len(xy) // 2]
    cat = cat[cKDTree(fid).query(cat)[0] > 1]
    for _ in range(4):
        P = np.stack([cc.positions(q, cc.match(cat, q)) for q in xy])
        P = P[:, np.isfinite(P[..., 0]).sum(0) >= len(xy) - cc.MISSING]
        cat = np.nanmedian(P, 0)
    return cat, P


def field(ax, v, cat, vmax, title):
    s = ax.scatter(*cat.T, c=v, s=9, cmap="Blues", vmin=0, vmax=vmax, lw=0)
    ax.set(xlim=(-245, 245), ylim=(-245, 245), aspect="equal", xlabel="PFI x [mm]")
    style(ax, "PFI y [mm]", title)
    ax.figure.colorbar(s, ax=ax, shrink=.75, extend="max", label="[um]")


def figures(m, date, cat, D, own):
    n = len(date)
    fig, axes = plt.subplots(4, 7, figsize=(24, 14.5), sharex=True, sharey=True, layout="constrained")
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, d, s in zip(axes.flat, D, date):
        ax.quiver(*cat.T, *d.T, color=BLUE, angles="xy", scale_units="xy", scale=1, width=.0025)
        ax.quiver([130], [-240], [50], [0], color=INK, angles="xy", scale_units="xy", scale=1, width=.006)
        ax.text(130, -228, "50 um", color=INK)
        ax.set(xlim=(-255, 255), ylim=(-255, 255), aspect="equal")
        ax.set_title(f"{s[:10]}   median {np.nanmedian(np.hypot(*d.T)):.0f} um", loc="left", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("PFI x [mm]")
    fig.supylabel("PFI y [mm]")
    fig.suptitle(f"Change of the home position of every cobra (fiducial transformation, model {m}); one arrow per cobra", fontsize=16)
    fig.savefig(OUT / "1_change_maps.png", dpi=90)
    plt.close(fig)

    when = pd.to_datetime(date)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained")
    for ax, v, ti in zip(axes, (D[..., 0], D[..., 1], np.hypot(D[..., 0], D[..., 1])), ("change in x", "change in y", "distance from the home position")):
        lo, a, mid, b, hi = np.nanpercentile(v, [2.5, 16, 50, 84, 97.5], axis=1)
        ax.vlines(when, lo, hi, color=BLUE, lw=1.2, label="95 % of the cobras")
        ax.vlines(when, a, b, color=BLUE, lw=5, alpha=.45, label="68 % of the cobras")
        ax.plot(when, mid, "o", color=ORANGE, ms=8, mec="w", label="median")
        ax.axhline(0, color=INK, lw=.8)
        style(ax, "[um]", ti)
    axes[0].legend(frameon=False, loc="lower right", ncols=3)
    fig.suptitle(f"All {len(cat)} cobras, image by image (fiducial transformation, model {m})", fontsize=13)
    fig.savefig(OUT / "2_change_with_time.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    field(axes[0], np.sqrt(np.nanmean((D**2).sum(2), 0)), cat, 60, "rms change of each cobra")
    field(axes[1], np.sqrt(np.nanmean((own**2).sum(2), 0)), cat, 60, "rms own change (neighbours subtracted)")
    fig.savefig(OUT / "3_rms_map.png", dpi=100)
    plt.close(fig)

    size = np.nanmax(np.hypot(own[..., 0], own[..., 1]), 0)
    rms = np.sqrt(np.nanmean((own**2).sum(2), 0))
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True, layout="constrained")
    for ax, k in zip(axes.flat, np.argsort(-rms)):
        ax.plot(when, own[:, k, 0], "o", color=BLUE, ms=6, mec="w", label="x")
        ax.plot(when, own[:, k, 1], "s", color=ORANGE, ms=6, mec="w", label="y")
        ax.axhline(0, color=INK, lw=.8)
        ax.tick_params(axis="x", rotation=30)
        style(ax, "[um]", f"cobra {k} at ({cat[k, 0]:.1f}, {cat[k, 1]:.1f}) mm")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("The 12 cobras with the largest own change (neighbours subtracted; y scales differ)", fontsize=13)
    fig.savefig(OUT / "4_largest_changes.png", dpi=100)
    plt.close(fig)
    return rms, size


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    F = pd.read_csv("output/model_compare/results.csv")
    F = F[F.state == "ok"].sort_values("date")
    fid = pd.read_csv("output/history/fiducials.csv")[["fx", "fy"]].drop_duplicates()
    ims = [cc.load(FOLDER / f"{f}.fits") for f in F.file]
    par = F[[f"m{m}_{k}" for k in NAMES[:7 if m == 1 else 9]]].to_numpy(float)
    cat, P = home([cc.transform(i, p, i["px"], i["py"]) for i, p in zip(ims, par)], fid)
    D = (P - cat) * 1000
    near = cKDTree(cat).query(cat, k=21)[1][:, 1:]
    own = D - np.nanmedian(D[:, near], axis=2)
    date = F.date.tolist()
    rms, size = figures(m, date, cat, D, own)

    n, c = len(ims), len(cat)
    pd.DataFrame(dict(file=np.repeat(F.file.to_numpy(), c), date=np.repeat(date, c), cobra=np.tile(np.arange(c), n), x_mm=P[..., 0].ravel(),
                      y_mm=P[..., 1].ravel(), dx_um=D[..., 0].ravel(), dy_um=D[..., 1].ravel(), own_dx_um=own[..., 0].ravel(),
                      own_dy_um=own[..., 1].ravel())).round(5).to_csv(OUT / "positions.csv.gz", index=False)
    pd.DataFrame(dict(cobra=np.arange(c), home_x_mm=cat[:, 0], home_y_mm=cat[:, 1], n_images=np.isfinite(D[..., 0]).sum(0),
                      rms_um=np.sqrt(np.nanmean((D**2).sum(2), 0)), own_rms_um=rms, own_max_um=size)).round(4).to_csv(OUT / "cobras.csv", index=False)
    h, o = np.hypot(D[..., 0], D[..., 1]), np.hypot(own[..., 0], own[..., 1])
    T = pd.DataFrame(dict(file=F.file.to_numpy(), date=date, n_cobras=np.isfinite(h).sum(1), median_dx_um=np.nanmedian(D[..., 0], 1),
                          median_dy_um=np.nanmedian(D[..., 1], 1), median_um=np.nanmedian(h, 1), p95_um=np.nanpercentile(h, 95, axis=1),
                          own_median_um=np.nanmedian(o, 1), own_over_100um=(o > 100).sum(1)))
    T.to_csv(OUT / "images.csv", index=False)
    print(f"model {m}: {c} cobras in {n} images")
    print(T.round(1).to_string())
    print("typical change, all cobras and images: median", np.nanmedian(h).round(1), "um; own part", np.nanmedian(o).round(1), "um")
    print("cobras with own rms > 30, 50, 100 um:", *((rms > v).sum() for v in (30, 50, 100)))


if __name__ == "__main__":
    main()
