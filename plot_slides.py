#!/usr/bin/env python
"""Figures of the PSF and elevation slides, from the results of compare_psf.py and fit_elevation.py.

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
    elevation(T, Q)
    k = np.cos(np.radians(30)) - np.cos(np.radians(75))
    for p in P:
        x, y, s = (Q.loc[(p, c), "slope"] * k for c in ("dx", "dy", "scale"))
        print(p, f"75 to 30 deg: x {x:+.1f} y {y:+.1f} length {np.hypot(x, y):.1f} pixel; scale {-s / 1e3:+.3f}e-3")
