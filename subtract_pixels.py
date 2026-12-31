#!/usr/bin/env python
"""Scale change from two images only: pixel positions after the jump minus before, nothing removed.

    python subtract_pixels.py       (after analyze_history.py, which tells which spots are fiducials)

BEFORE and AFTER are the last image before the jump and the first one after it. For comparison the same subtraction is
done for CONTROL and BEFORE, two images before the jump. The same spot is found in both images by its pixel position.
If only the scale changes, dx is a straight line against x and dy against y, both with slope = scale change.
COLLISION is the same across the 2023-12-04 collision, RETURN across the return of the scale in 2026-12.
EARLY are image pairs of 2021 and 2022 (spots from opdb): across each of the six changes before the collision, and two pairs
without a change. They are only in early_pairs_fit.csv and 4_early_pairs.png.
A shift moves the lines up or down; it does not change the slope.
Output: output/pixels/  3_two_images.png, two_images.csv (every spot), two_images_fit.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_models import BLUE, INK, ORANGE, style
from compare_pixels import OUT, find, load, similarity
from frames import find_file

CONTROL, BEFORE, AFTER = "PFSC14502400", "PFSC14774400", "PFSC14830100"     # 2026-07-08, 07-24, 09-01
COLLISION = "PFSC09759800", "PFSC10343600"      # 2023-07-23 (spots from opdb), 2023-12-22
RETURN = "PFSC15265100", "PFSC15781300"         # 2026-10-31, 2026-12-18 (spots from opdb)
EARLY = [("PFSC06873700", "PFSC07040900", "large to small"), ("PFSC08029900", "PFSC08194800", "small to large"),
         ("PFSC08194800", "PFSC08218700", "large to small"), ("PFSC08243900", "PFSC08274500", "small to large"),
         ("PFSC08274500", "PFSC08310200", "large to small"), ("PFSC08312100", "PFSC08412700", "small to large"),
         ("PFSC08194800", "PFSC08274500", "both large"), ("PFSC08218700", "PFSC08310200", "both small")]
AMP = 50                    # arrows in the map are this many times longer


def subtract(first, second, fid):
    """Position in the second image minus the first, for every spot found in both [pixel]."""
    a, b = (load(find_file(f)) for f in (first, second))
    za = a["px"] + 1j * a["py"]
    zb = find(za, b["px"] + 1j * b["py"])
    f = fid[(fid.file == first) & (fid.dist < .5)]
    is_fid = np.isin(za, (f.px + 1j * f.py).to_numpy())
    d = zb - za
    T = pd.DataFrame(dict(x_pix=za.real, y_pix=za.imag, kind=np.where(is_fid, "fiducial", "cobra"), dx_pix=d.real, dy_pix=d.imag))
    _, m, err, used = similarity(za, zb)            # spots beyond 4 sigma (moved cobras) are not used in the fits
    T["used"] = used
    k = T[used]
    lx, ly = np.polyfit(k.x_pix, k.dx_pix, 1), np.polyfit(k.y_pix, k.dy_pix, 1)
    days = f"{a['date'][:10]} to {b['date'][:10]}"
    row = dict(first=first, second=second, days=days, n_found=int(d.size - np.isnan(d).sum()), n_used=int(used.sum()),
               mean_dx_pix=k.dx_pix.mean(), mean_dy_pix=k.dy_pix.mean(), slope_x_ppm=lx[0] * 1e6, slope_y_ppm=ly[0] * 1e6,
               scale_ppm=(abs(m) - 1) * 1e6, scale_err_ppm=err * 1e6, rotation_deg=np.degrees(np.angle(m)))
    return T[np.isfinite(d)].assign(first=first, second=second), row, (lx, ly)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fid = pd.read_csv("output/history/fiducials.csv")
    pairs = [subtract(BEFORE, AFTER, fid), subtract(CONTROL, BEFORE, fid), subtract(*COLLISION, fid), subtract(*RETURN, fid)]
    pd.concat([T for T, *_ in pairs]).round(4).to_csv(OUT / "two_images.csv", index=False)
    R = pd.DataFrame([r for _, r, _ in pairs])
    R.round(4).to_csv(OUT / "two_images_fit.csv", index=False)

    fig, axes = plt.subplots(4, 3, figsize=(16.5, 20.5), width_ratios=[1.15, 1, 1], layout="constrained")
    kinds = (("cobra", ORANGE, "s", 2.5), ("fiducial", BLUE, "o", 6))
    for ax, (T, r, lines), what in zip(axes, pairs, ("across the jump", "both before the jump", "across the collision", "across the return")):
        T = T[T.used]
        kw = dict(angles="xy", scale_units="xy", scale=1 / AMP)
        for kind, c, _, size in kinds:
            q = T[T.kind == kind]
            ax[0].quiver(q.x_pix, q.y_pix, q.dx_pix, q.dy_pix, color=c, width=.0008 * size, **kw)
        ax[0].quiver([6700], [-150], [10], [0], color=INK, width=.005, **kw)
        ax[0].text(6700, -40, "10 pixels", color=INK)
        ax[0].set(aspect="equal", xlim=(900, 7800), ylim=(-300, 6300), xlabel="x [pixel]")
        style(ax[0], "y [pixel]", f"{r['days']}, {what}")
        for a, u, line in zip(ax[1:], "xy", lines):
            for kind, c, mk, size in kinds:
                q = T[T.kind == kind]
                a.plot(q[f"{u}_pix"], q[f"d{u}_pix"], mk, color=c, ms=size, mec="w" if size > 5 else c, label=f"{len(q)} {kind}s")
            e = np.array([T[f"{u}_pix"].min(), T[f"{u}_pix"].max()])
            a.plot(e, np.polyval(line, e), color=INK, lw=1.4, label=f"slope {line[0] * 1e6:+.0f} ppm")
            a.axhline(0, color=INK, lw=.6, ls=":")
            a.set_xlabel(f"{u} [pixel]")
            a.set_ylim(-18, 13)                    # the same in all panels
            a.legend(frameon=False, loc="lower right" if line[0] > -1e-3 else "upper right")
            style(a, f"d{u} [pixel]", f"d{u} against {u}")
    fig.suptitle("Pixel position in the second image minus the first; no shift, rotation or scale removed", fontsize=13)
    fig.savefig(OUT / "3_two_images.png", dpi=100)
    plt.close(fig)
    print(R.round(2).T.to_string(header=False))

    early = [subtract(a, b, fid) + (what,) for a, b, what in EARLY]
    E = pd.DataFrame([r | dict(change=what) for _, r, _, what in early])
    E.round(4).to_csv(OUT / "early_pairs_fit.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), layout="constrained", sharex=True, sharey=True)
    for ax, (T, r, _, what) in zip(axes.flat, early):
        T = T[T.used]
        colour = {"large to small": BLUE, "small to large": ORANGE}.get(what, "#7d7c76")
        ax.quiver(T.x_pix, T.y_pix, T.dx_pix - r["mean_dx_pix"], T.dy_pix - r["mean_dy_pix"], color=colour, width=.0015, **kw)
        ax.set(aspect="equal", xlim=(900, 7800), ylim=(-100, 6000))
        style(ax, "y [pixel]", f"{r['days']}, {what}\n{r['scale_ppm']:+.0f} ppm, mean shift ({r['mean_dx_pix']:+.1f}, {r['mean_dy_pix']:+.1f}) pixel")
    fig.suptitle(f"Movement of the spots, mean shift removed, arrows {AMP} times longer", fontsize=13)
    fig.savefig(OUT / "4_early_pairs.png", dpi=90)
    plt.close(fig)
    print(E[["days", "change", "n_used", "mean_dx_pix", "mean_dy_pix", "slope_x_ppm", "slope_y_ppm", "scale_ppm", "scale_err_ppm", "rotation_deg"]].round(2).to_string())


if __name__ == "__main__":
    main()
