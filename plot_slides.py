#!/usr/bin/env python
"""Figures of the PSF, pixel and elevation slides, from the results of compare_psf.py, compare_pixels.py,
subtract_pixels.py and fit_elevation.py.

    python plot_slides.py        -> output/slides/*.png

scale has the sign used in the slides: mm per pixel (dscale). It is minus the image scale in output/elevation/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import compare_psf as cp

OUT = Path("output/slides")
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.titlesize": 13, "axes.titlelocation": "left", "axes.grid": True,
                     "grid.color": "#e1e0d9", "grid.linewidth": .7, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 12, "savefig.dpi": 220})
INK = "#17212b"
P = {"high 1": ("#1b9e77", "D"), "high 2": ("#2a78d6", "o"), "2026 low": ("#eb6834", "s")}


def psf_shape(M):
    Z = np.load("output/psf/stacks.npz")
    e = [-cp.RAP - .25, cp.RAP + .25] * 2
    fig, ax = plt.subplots(5, 5, figsize=(9, 9), sharex=True, sharey=True, layout="constrained")
    for i, (z, name) in enumerate([(4, "center"), (3, "left"), (5, "right"), (7, "top"), (1, "bottom")]):
        for j, (f, g) in enumerate(cp.SHOW):
            a, p, m = ax[i, j], Z[f][z], M.loc[f]
            a.grid(False)
            a.imshow(np.sqrt(np.clip(p, 0, None)), origin="lower", extent=e, cmap="Blues", vmin=0, vmax=.3)
            a.contour(p, levels=[.002, .005, .01, .02, .04], extent=e, colors=INK, linewidths=.7)
            a.set(xlim=(-9, 9), ylim=(-9, 9), xticks=[-5, 0, 5], yticks=[-5, 0, 5])
            if i == 0:
                a.set_title(f"{g.upper()}\n{m.date[:10]}", loc="center", color=P["high 2" if g == "before" else "2026 low"][0], weight="bold")
            if j == 0:
                a.set_ylabel(name)
    fig.supxlabel("x, y from the spot centroid [pixel]", fontsize=13)
    fig.savefig(OUT / "psf_shape.png")


def psf_size(M):
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    for g, c, k, lab in (("before", "#2a78d6", "o", "before"), ("after", "#eb6834", "s", "after"),
                         ("through focus", "#7a5195", "^", "after, through-focus images 2026-11-26")):
        d = M[M.group == g]
        ax[0].plot(pd.to_datetime(d.date), d.flux / 1e3, k, color=c, ms=9, mec="w", label=lab)
        ax[1].plot(d.temp, d["size"], k, color=c, ms=9, mec="w")
    ax[0].set(ylim=(0, None), ylabel="1000 counts", title="Median spot flux, r < 12 pixel")
    ax[1].set(ylabel="pixel", xlabel="MCS primary mirror temperature [°C]", title="Median PSF size (rms, r < 12 pixel)")
    ax[0].legend(loc="lower left")
    fig.savefig(OUT / "psf_flux_size.png")


def binned(ax, T, Q, c, unit):
    d = T[(T.altitude < 75) & (T.rms_pix < 1.5) & (T.n > 50)].copy()
    mid = [31.5, 40, 50, 60, 70]
    d["b"] = pd.cut(d.altitude, [28, 35, 45, 55, 65, 75], labels=mid).astype(float)
    for p, (col, mk) in P.items():
        g = d[(d.period == p) & d.b.notna()]
        g = g[g.groupby("night").altitude.transform(np.ptp) > 10]
        s = Q.loc[(p, c), "slope"]
        x = np.cos(np.radians(g.altitude)) - .5
        y = (g[c] - g.groupby("night")[c].transform("mean") + s * x.groupby(g.night).transform("mean")).groupby(g.b).median()
        h = np.linspace(29, 76)
        ax.plot(h, unit * s * (np.cos(np.radians(h)) - .5), color=col, lw=2)
        ax.plot(y.index, unit * y, mk, color=col, ms=9, mec="w", label=label[p])


def elevation(T, Q):
    J = pd.read_csv("output/elevation/jump_scale.csv")
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    ax[0].errorbar(J.mid, -J.jump / 1e3, yerr=[(J.hi - J.jump) / 1e3, (J.jump - J.lo) / 1e3], fmt="o", color=INK, ms=9, mec="w")
    ax[0].set(ylim=(-3.5, 0), xlim=(27, 86), ylabel="[$10^{-3}$]",
              title=f"Drop in scale: ({label['2026 low']}) minus ({label['high 2']})")
    binned(ax[1], T, Q, "scale", -1e-3)
    ax[1].set(xlim=(27, 86), ylabel="[$10^{-3}$]", xlabel="elevation [deg]", title="Scale relative to elevation 60°, same night (expanded axis)")
    ax[1].legend(loc="lower right")
    fig.savefig(OUT / "elevation_scale.png")

    fig, ax = plt.subplot_mosaic([["x", "path"], ["y", "path"]], figsize=(9.6, 7), layout="constrained", width_ratios=[1.15, 1])
    for c in "xy":
        binned(ax[c], T, Q, "d" + c, 1)
        ax[c].set(ylim=(-23, 15), xlim=(27, 77), ylabel="pixel", title=f"{c} relative to elevation 60°")
    ax["y"].set_xlabel("elevation [deg]")
    a = ax["path"]
    h = np.array([30, 45, 60, 75])
    for p, (col, mk) in P.items():
        q = np.outer([Q.loc[(p, "dx"), "slope"], Q.loc[(p, "dy"), "slope"]], np.cos(np.radians(h)) - .5)
        a.plot(*q, "-", marker=mk, color=col, lw=2, ms=9, mec="w", label=label[p])
        if p != "high 1":
            for t, x, y in zip(h, *q):
                s = 1 if p == "2026 low" and t != 75 else -1
                if t != 60 or s > 0:
                    a.annotate(f"{t}°", (x, y), xytext=(10 * s, -4), textcoords="offset points", ha="left" if s > 0 else "right")
    a.set(aspect="equal", xlim=(-11, 13), ylim=(-21, 14), xlabel="x [pixel]", ylabel="y [pixel]", title="Path of the image center (fit)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.2, handletextpad=.4)
    fig.savefig(OUT / "elevation_xy.png")


def pixel_movement():
    """Needs output/pixels/ from compare_pixels.py."""
    T, R = pd.read_csv("output/pixels/spots.csv"), pd.read_csv("output/pixels/results.csv")
    c, f = T[T.kind == "cobra"], T[T.kind == "fiducial"]
    x0, y0 = c.x_pix.mean(), c.y_pix.mean()
    slope = R.cob_ppm[(R.date > cp.JUMP) & (R.date < "2026-12-10")].mean() * 1e-6
    blue, orange = P["high 2"][0], P["2026 low"][0]
    fig, ax = plt.subplots(1, 2, figsize=(12.1, 4.35), width_ratios=[1, 1.15], layout="constrained")
    kw = dict(angles="xy", scale_units="xy", scale=1 / 50)
    q = c[::3]                                  # every third cobra, to keep the arrows visible
    ax[0].quiver(q.x_pix, q.y_pix, q.dx_pix, q.dy_pix, color=orange, width=.0028, **kw)
    ax[0].quiver(f.x_pix, f.y_pix, f.dx_pix, f.dy_pix, color=blue, width=.0055, **kw)
    ax[0].quiver([6900], [150], [5], [0], color=INK, width=.0055, **kw)
    ax[0].text(6900, 270, "5 pixels", color=INK, fontsize=12)
    ax[0].set(aspect="equal", xlim=(1100, 7800), ylim=(-50, 5900), xlabel="x [pixel]", ylabel="y [pixel]", title="Movement of the spots, after - before")
    for d, col, mk, ms, lab in ((c, orange, "s", 3, "cobras at home (about 2390)"), (f, blue, "o", 8, f"fiducials ({len(f)})")):
        ax[1].plot(np.hypot(d.x_pix - x0, d.y_pix - y0), d.outward_pix, mk, color=col, ms=ms, mec="w" if ms > 5 else col, label=lab)
    r = np.array([0, 2800])
    ax[1].plot(r, slope * r, color=INK, lw=1.4, label=f"{slope * 100:.2f}% of the distance")
    ax[1].set(xlim=(0, 2850), ylim=(-.5, 15.5), xlabel="distance from the center of the field [pixel]", ylabel="outward movement [pixel]",
              title="Outward movement against distance")
    ax[1].legend(loc="upper left")
    fig.savefig(OUT / "pixel_movement.png")


def two_images():
    """Needs output/pixels/ from subtract_pixels.py."""
    T, R = pd.read_csv("output/pixels/two_images.csv"), pd.read_csv("output/pixels/two_images_fit.csv")
    T = T[T.used]
    blue, orange, grey = P["high 2"][0], P["2026 low"][0], "#9a9a94"
    jump, control = (T[T["first"] == f] for f in R["first"][:2])
    c, f = jump[jump.kind == "cobra"], jump[jump.kind == "fiducial"]
    fig, ax = plt.subplots(1, 3, figsize=(12.1, 4.35), width_ratios=[1.12, 1, 1], layout="constrained")
    kw = dict(angles="xy", scale_units="xy", scale=1 / 50)
    q = c[::3]                                  # every third cobra, to keep the arrows visible
    ax[0].quiver(q.x_pix, q.y_pix, q.dx_pix, q.dy_pix, color=orange, width=.0032, **kw)
    ax[0].quiver(f.x_pix, f.y_pix, f.dx_pix, f.dy_pix, color=blue, width=.006, **kw)
    ax[0].quiver([6500], [-150], [10], [0], color=INK, width=.006, **kw)
    ax[0].text(6400, 20, "10 pixels", color=INK, fontsize=12)
    ax[0].set(aspect="equal", xlim=(900, 7900), ylim=(-400, 6200), xlabel="x [pixel]", ylabel="y [pixel]",
              title=R.days[0].replace("to", "→"))
    for a, u in zip(ax[1:], "xy"):
        for d, col, mk, ms, lab in ((control, grey, "s", 2, "07-08 → 07-24 (control)"), (c, orange, "s", 2.5, "cobras"), (f, blue, "o", 7, "fiducials")):
            a.plot(d[f"{u}_pix"], d[f"d{u}_pix"], mk, color=col, ms=ms, mec="w" if ms > 5 else col, label=lab)
        s = np.polyfit(jump[f"{u}_pix"], jump[f"d{u}_pix"], 1)
        e = np.array([jump[f"{u}_pix"].min(), jump[f"{u}_pix"].max()])
        a.plot(e, np.polyval(s, e), color=INK, lw=1.4, label=f"slope {s[0] * 100:.2f}%")
        a.set(ylim=(-22, 13), xlabel=f"{u} [pixel]", ylabel=f"d{u} [pixel]", title=f"d{u} against {u}")
        h, l = a.get_legend_handles_labels()
        a.legend([h[i] for i in (1, 2, 3, 0)], [l[i] for i in (1, 2, 3, 0)], loc="lower right", fontsize=11, ncols=2, columnspacing=1, handletextpad=.4)
    fig.savefig(OUT / "two_images.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv("output/psf/summary.csv").set_index("file")
    T = pd.read_csv("output/elevation/frames.csv", parse_dates=["taken_at"])
    Q = pd.read_csv("output/elevation/slopes.csv").set_index(["period", "par"])
    T = T[(T.rms_pix < 1.5) & (T.n > 50)]
    r = T.groupby("period").taken_at.agg(["min", "max"])
    label = {p: f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for p, a, b in r.itertuples()}
    psf_shape(M)
    psf_size(M)
    pixel_movement()
    two_images()
    elevation(T, Q)
    k = np.cos(np.radians(30)) - np.cos(np.radians(75))
    for p in P:
        x, y, s = (Q.loc[(p, c), "slope"] * k for c in ("dx", "dy", "scale"))
        print(p, f"75 to 30 deg: x {x:+.1f} y {y:+.1f} length {np.hypot(x, y):.1f} pixel; scale {-s / 1e3:+.3f}e-3")
