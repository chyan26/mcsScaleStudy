#!/usr/bin/env python
"""Model 1 against model 2 for all images listed by frames.py, starting from the spots.

    python compare_models.py

Model 1  the 5 parameters of updateTransform (x0, y0, theta, dscale, scale2), image centre free:
             scale = 1 + dscale + scale2 r^2          the same in x and y
Model 2  model 1 + two terms, e1 and e2:
             x' = x'(model 1) + e1/2 x + e2/2 y       scale_x - scale_y = e1
             y' = y'(model 1) + e2/2 x - e1/2 y       skew = e2
Matching: the copied establishTransform (mcs_local/). Both models use the same fiducials in every image
(output/history/common_fiducials.txt).
Leave-one-block-out error: the fiducials are divided by position angle into three 120 deg sectors, each with one
spoke and its arc. One sector is left out, the model is fitted to the other two and predicts it; repeated for all. Extra parameters do not lower this error by themselves.
Output: output/model_compare/  results.csv, residuals.csv and 5 figures.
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

import analyze_history as ah
import frames
import scan_center as sc

OUT = Path("output/model_compare")
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"
NAMES = ["x0", "y0", "theta", "dscale", "scale2", "cx", "cy", "e1", "e2"]
M2_ZERO = "PFSC10449200"     # 2023-12-30, M2 at zero: the whole picture is shifted by (-37, +71) pixel
SHOW = ["PFSC09759800", "PFSC10343600", "PFSC12130100", "PFSC14774400", "PFSC15265100", "PFSC15849400"]


def residual(t, p, g):
    a, b = ah.model(t, p, *sc.to_pfi(t, g.px.to_numpy(), g.py.to_numpy(), p[5] - t.mcs_boresight_x_pix, p[6] - t.mcs_boresight_y_pix))
    return np.c_[a - g.fx, b - g.fy] * 1000


def sector(g):
    """Sector 0, 1, 2 = position angle 0-120, 120-240, 240-360 deg on the PFI."""
    return (np.degrees(np.arctan2(g.fy, g.fx)).to_numpy() % 360 // 120).astype(int)


def one_image(job):
    path, common = job
    info, t, f, _ = ah.one_image(path)
    row = {k: info[k] for k in ("file", "date")}
    if t is None:
        return row | dict(state=info["state"]), None, None
    # setParams of the shifted centre is undone here: fits use absolute centres
    t = ah.PfiTransform(altitude=info["altitude"], insrot=ah.mf.read_frame(path)[2], nsigma=0, alphaRot=0)
    g = f[f.id.isin(common)].reset_index(drop=True)
    start = (info["iter_x"], info["iter_y"])
    r2 = g.fx**2 + g.fy**2
    r2 = (r2**2).sum() / r2.sum()
    row |= dict(state="ok", n_matched=info["n_matched"], n_used=len(g), r_mm=r2**.5)
    table = g[["id", "px", "py", "fx", "fy"]].assign(file=path.stem)
    for m in (1, 2):
        r = ah.fit(t, g, start, shape=m == 2)
        C, n = ah.covariance(r, g.id.to_numpy()), len(r.x)
        w = np.zeros(n)
        w[3], w[4] = 1, r2
        res = residual(t, r.x, g)
        table[f"m{m}_dx_um"], table[f"m{m}_dy_um"] = res.T
        out = np.full((len(g), 2), np.nan)
        block = sector(g)
        for b in np.unique(block):
            k = block == b
            p = ah.fit(t, g[~k].reset_index(drop=True), start, shape=m == 2).x
            out[k] = residual(t, p, g[k])
        row |= {f"m{m}_{k}": v for k, v in zip(NAMES, r.x)} | {f"m{m}_{k}_err": v for k, v in zip(NAMES, np.sqrt(np.diag(C)))}
        row |= {f"m{m}_scale": 1 + w @ r.x, f"m{m}_scale_err": np.sqrt(w @ C @ w),
                f"m{m}_rms_um": np.sqrt((res**2).sum(1).mean()), f"m{m}_unused_um": np.sqrt((out**2).sum(1).mean())}
    return row, table, f.assign(file=path.stem)


def style(ax, ylabel, title):
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(color="#e1e0d9", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def mark_events(ax):
    """Collision (dashed line) and repair (grey band) in a figure against date."""
    ax.axvline(pd.Timestamp(frames.COLLISION), color=INK, lw=1, ls="--", label=f"collision {frames.COLLISION}")
    ax.axvspan(*map(pd.Timestamp, frames.REPAIR), color=INK, alpha=.25, lw=0, label="repair 2024-01-13 to 18")


def figures(T, R):
    when = pd.to_datetime(T.date)

    def line(ax, y, err, c, lab=None):
        ax.errorbar(when, y, yerr=err, fmt="o", color=c, ms=7, mec="w", ecolor=c, elinewidth=.8, label=lab)

    def finish(fig, axes, name):
        for ax in axes:
            mark_events(ax)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
        fig.savefig(OUT / name, dpi=90)
        plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained")
    for ax, k, f, yl, ti in zip(axes, ("dscale", "scale2", "scale"), (1e3, 1e9, 1), ("[1e-3]", "[1e-9 / mm$^2$]", ""),
                                ("dscale", "scale2", f"scale = 1 + dscale + scale2 r$^2$, at r = {T.r_mm.iloc[0]:.0f} mm")):
        line(ax, T[f"m1_{k}"] * f, T[f"m1_{k}_err"] * f, BLUE)
        style(ax, yl, ti)
    fig.suptitle("Model 1: scale parameters", fontsize=13)
    finish(fig, axes, "1_model1_scale.png")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, layout="constrained")
    for ax, k, ti in zip(axes, ("rms", "unused"), (f"Error on the {T.n_used.iloc[0]:.0f} fiducials used in the fit", "Leave-one-block-out cross-validation error")):
        for m, c in ((1, BLUE), (2, ORANGE)):
            line(ax, T[f"m{m}_{k}_um"], None, c, f"model {m}")
        ax.set_ylim(0, None)
        style(ax, "rms [um]", ti)
    fig.suptitle("Error of model 1 and model 2", fontsize=13)
    finish(fig, axes, "2_error.png")

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, layout="constrained")
    line(axes[0], T.m1_scale, T.m1_scale_err, BLUE, "model 1")
    line(axes[0], T.m2_scale, T.m2_scale_err, ORANGE, "model 2")
    style(axes[0], "", "scale (mean of x and y)")
    for ax, k, ti in zip(axes[1:], ("e1", "e2"), ("e1 = scale_x - scale_y", "e2 = skew")):
        line(ax, T[f"m2_{k}"] * 1e6, T[f"m2_{k}_err"] * 1e6, ORANGE)
        ax.axhline(0, color=INK, lw=.8)
        style(ax, "[ppm]", ti + "  (model 1 assumes 0)")
    fig.suptitle("Model 2: scale and the two added parameters", fontsize=13)
    finish(fig, axes, "3_model2_parameters.png")

    fig, axes = plt.subplots(2, len(SHOW), figsize=(20, 11), sharex=True, sharey=True, layout="constrained")
    for j, f in enumerate(SHOW):
        d = R[R.file == f]
        for m, c in ((1, BLUE), (2, ORANGE)):
            ax = axes[m - 1, j]
            ax.quiver(d.fx, d.fy, d[f"m{m}_dx_um"], d[f"m{m}_dy_um"], color=c, angles="xy", scale_units="xy", scale=1, width=.005)
            ax.quiver([200], [-290], [50], [0], color=INK, angles="xy", scale_units="xy", scale=1, width=.005)
            ax.text(225, -278, "50 um", ha="center")
            a = T[T.file == f].iloc[0]
            ax.set(xlim=(-320, 320), ylim=(-320, 320), aspect="equal")
            ax.set_title(f"{a.date[:10]}  model {m}: {a[f'm{m}_rms_um']:.0f} um rms", fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel("PFI y [mm]")
    for ax in axes[1]:
        ax.set_xlabel("PFI x [mm]")
    fig.suptitle("Spot - fiducial after the fit", fontsize=14)
    fig.savefig(OUT / "4_residuals.png", dpi=75)
    plt.close(fig)


def center_figure(T):
    """The fitted image centre: against date, and as a path on the detector."""
    when = pd.to_datetime(T.date)
    fig, axes = plt.subplot_mosaic([["cx", "xy"], ["cy", "xy"]], figsize=(17, 8.5), width_ratios=[1.6, 1], layout="constrained")
    big = T.m1_scale < 1.0045
    view = T.file != M2_ZERO
    for k, c, lab in ((~big, BLUE, "small image (scale near 1.006)"), (big, ORANGE, "large image (scale near 1.003)")):
        k &= view
        for u in ("cx", "cy"):
            axes[u].errorbar(when[k], T[f"m1_{u}"][k], yerr=T[f"m1_{u}_err"][k], fmt="o", color=c, ms=7, mec="w", elinewidth=.8, label=lab)
        axes["xy"].errorbar(T.m1_cx[k], T.m1_cy[k], xerr=T.m1_cx_err[k], yerr=T.m1_cy_err[k], fmt="o", color=c, ms=7, mec="w", elinewidth=.6)
    for u in ("cx", "cy"):
        style(axes[u], f"{u} [pixel]", f"{u}, model 1")
        mark_events(axes[u])
    style(axes["xy"], "cy [pixel]", "Position on the detector")
    axes["xy"].set(xlabel="cx [pixel]", aspect="equal")
    fig.legend(*axes["cx"].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle(f"Image centre of model 1 ({M2_ZERO}, taken with M2 at zero, is outside the panels)", fontsize=13)
    fig.savefig(OUT / "5_image_center.png", dpi=90)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    common = [int(i) for i in (ah.OUT / "common_fiducials.txt").read_text().split()]
    with ProcessPoolExecutor(min(12, os.cpu_count())) as pool:
        res = list(pool.map(one_image, [(p, common) for p in frames.image_files()]))
    T = pd.DataFrame([r[0] for r in res]).sort_values("date").reset_index(drop=True)
    T.to_csv(OUT / "results.csv", index=False)
    R = pd.concat([r[1] for r in res if r[1] is not None])
    R.to_csv(OUT / "residuals.csv", index=False)
    print("not matched:", *T.file[T.state != "ok"])
    T = T[T.state == "ok"].reset_index(drop=True)
    figures(T, R)
    center_figure(T)

    # Same as the earlier results?
    old = pd.read_csv(ah.OUT / "centers.csv").set_index("file").loc[T.file].reset_index()
    print("largest difference from centers.csv:", {f"m{m}_{k}": float(f"{np.abs(T[f'm{m}_{k}'] - old[f'm{m}_{k}']).max():.1e}")
                                                   for m in (1, 2) for k in ("dscale", "scale2", "cx", "cy", "rms_um")})
    F = pd.concat([r[2] for r in res if r[2] is not None])
    q = F.merge(pd.read_csv(ah.OUT / "fiducials.csv"), on=["file", "id"], suffixes=("", "_old"))
    print("matching: rows", len(F), len(q), "different spots:", int(((q["mask"] & 4) != (q.mask_old & 4)).sum()), "largest pixel difference:", (q[["px", "py"]].to_numpy() - q[["px_old", "py_old"]].to_numpy()).__abs__().max(initial=0, where=q.px.notna().to_numpy()[:, None]))


if __name__ == "__main__":
    main()
