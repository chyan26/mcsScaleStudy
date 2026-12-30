#!/usr/bin/env python
"""Scale of the Home_past images from the cobra home positions, compared with the fiducials.

    python compare_cobras.py        (after analyze_history.py and compare_models.py)

1. Catalogue: the spots of every image that compare_models.py could fit are put on the PFI with its model 1.
   Spots within 1 mm of a fiducial are dropped. The median position of each remaining spot is its home position.
2. Models 1 and 2 of compare_models.py are fitted to the cobras of every image, with the catalogue in place of
   the fiducial positions. The catalogue is then made again from these fits (ROUNDS times).
   Images without a fiducial match start from a coarse search of shift and rotation.
3. The fiducials are transformed with the cobra fit (model 2): do they move relative to the cobras?
The catalogue comes from the images themselves, so only CHANGES of scale, e1 and e2 have a meaning.
Output: output/cobras/  results.csv, cobras.csv, fiducial_shift.csv and 5 figures.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

import analyze_history as ah
import scan_center as sc
from compare_models import BLUE, FOLDER, INK, NAMES, ORANGE, style
from mcs_local.transform import PfiTransform

OUT = Path("output/cobras")
GREEN = "#1b9e77"
JUMP = "2026-08-15"
REF = "PFSC13206800"            # first version of the catalogue; replaced by the median of all images
RADIUS = 1.0                    # largest distance of a spot from its home position [mm]
MISSING = 3                     # a cobra may be absent from this many images
ROUNDS = 2
CELL = 60                       # neighbouring cobras in cells of this size count as one for the errors [mm]
LEFT = -90                      # fiducials with x < LEFT are the "left" group; the other ones hardly move [mm]
NEAR = 30                       # cobras this close to a left fiducial are compared with them [mm]
EPOCH = ("2024-08-01", "2025-06-30")   # shown in the map of figure 4


def load(path):
    with fits.open(path) as h:
        a, s = h[0].header, h["SPOTS"].data
        return dict(file=path.stem, date=f"{a['DATE-OBS']} {a['UT-STR'][:8]}", altitude=a["ALTITUDE"], insrot=a["INSROT"],
                    mirror_temp=a["W_MCM1T"], px=s["x"].astype(float), py=s["y"].astype(float))


def transform(im, p, px, py):
    t = PfiTransform(altitude=im["altitude"], insrot=im["insrot"], nsigma=0, alphaRot=0)
    return np.c_[ah.model(t, p, *sc.to_pfi(t, px, py, p[5] - t.mcs_boresight_x_pix, p[6] - t.mcs_boresight_y_pix))]


def match(cat, xy):
    """Index of the spot of every cobra, -1 if none; only mutual nearest neighbours."""
    d, j = cKDTree(xy).query(cat)
    back = cKDTree(cat).query(xy)[1]
    return np.where((d < RADIUS) & (back[j] == np.arange(len(cat))), j, -1)


def positions(xy, j):
    return np.where((j >= 0)[:, None], xy[j], np.nan)


def search(cat, xy):
    """Shift and rotate xy to where most cobras have a spot within 0.5 mm."""
    tree, best = cKDTree(cat), (0, None)
    for th in np.radians(np.arange(-.5, .51, .1)):
        c, s = np.cos(th), np.sin(th)
        rot = xy @ np.array([[c, s], [-s, c]])
        for dx in np.arange(-3, 3.1, .5):
            for dy in np.arange(-3, 3.1, .5):
                n = np.isfinite(tree.query(rot + [dx, dy], distance_upper_bound=.5)[0]).sum()
                if n > best[0]:
                    best = n, rot + [dx, dy]
    return best[1]


def fit_image(job):
    """Fit model 2, and model 1 if final, to the cobras of one image; cobras beyond 4 sigma are not used."""
    im, cat, p, j, good, final = job
    t = PfiTransform(altitude=im["altitude"], insrot=im["insrot"], nsigma=0, alphaRot=0)
    seen = np.where(j >= 0)[0]
    g = pd.DataFrame(dict(px=im["px"][j[seen]], py=im["py"][j[seen]], fx=cat[seen, 0], fy=cat[seen, 1]))
    cell = (np.floor(g.fx / CELL) * 100 + np.floor(g.fy / CELL)).to_numpy().astype(int)

    def distance(r):
        return np.hypot(*(transform(im, r.x, g.px.to_numpy(), g.py.to_numpy()) - g[["fx", "fy"]].to_numpy()).T)

    use = good[seen]                    # cobras used in the previous round
    fits_ = {2: ah.fit(t, g[use], p[5:7], shape=True)}
    for _ in range(5):
        d = distance(fits_[2])
        new = d < 4 * np.median(d) / 1.177
        if (new == use).all():
            break
        use = new
        fits_[2] = ah.fit(t, g[use], fits_[2].x[5:7], shape=True)
    good = np.ones(len(cat), bool)
    good[seen] = use
    row = dict(n_cobras=len(seen), n_used=int(use.sum()))
    if final:                           # model 1 uses the same cobras as model 2
        fits_[1] = ah.fit(t, g[use], fits_[2].x[5:7])
        for m, r in sorted(fits_.items()):
            C, d = ah.covariance(r, cell[use] * 8), distance(r)     # covariance() makes its blocks from ids // 8
            row |= {f"m{m}_{k}": v for k, v in zip(NAMES, r.x)} | {f"m{m}_{k}_err": v for k, v in zip(NAMES, np.sqrt(np.diag(C)))}
            row |= {f"m{m}_rms_um": np.sqrt((d[use]**2).mean()) * 1000, f"m{m}_median_um": np.median(d) * 1000, f"m{m}_cov": C}
    return row, {m: r.x for m, r in fits_.items()}, good


def median(stack):
    return np.nanmedian(stack, axis=0)


def arrows(ax, xy, d, ruler, mag, title):
    """d [um] at xy [mm]; mag = mm on the plot per um."""
    kw = dict(angles="xy", scale_units="xy", scale=1 / mag, width=.005)
    ax.quiver(*xy.T, *d.T, color=BLUE, **kw)
    ax.quiver([150], [-262], [ruler], [0], color=INK, **kw)
    ax.text(150, -250, f"{ruler} um", color=INK)
    ax.set(xlim=(-270, 270), ylim=(-280, 270), aspect="equal", xlabel="PFI x [mm]")
    style(ax, "PFI y [mm]", title)


def figures(T, cat, res, dev, S, xyf, shift):
    when, pre = pd.to_datetime(T.date), (T.date < JUMP).to_numpy()
    series = (("fid", BLUE, "o", "63 fiducials"), ("cob", ORANGE, "s", "about 2390 cobras"))
    noFid = T.fid_scale_ppm.isna().to_numpy()

    def points(ax, key, k=slice(None)):
        for s, c, mk, lab in series:
            ax.errorbar(when[k], T[f"{s}_{key}"][k], yerr=T[f"{s}_{key}_err"][k], fmt=mk, color=c, ms=7, mec="w", elinewidth=1, label=lab)

    fig = plt.figure(figsize=(13, 9), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1])
    ax = fig.add_subplot(gs[0, :])
    points(ax, "scale_ppm")
    ax.legend(frameon=False, loc="lower left")
    style(ax, "change of scale [ppm]", "All images, relative to the mean before the jump")
    for i, (k, ti) in enumerate(((pre, "Before the jump (zoom)"), (~pre, "After (zoom)"))):
        ax = fig.add_subplot(gs[1, i])
        points(ax, "scale_ppm", k)
        mid = 0 if i == 0 else T.cob_scale_ppm[k].mean()
        ax.set_ylim(mid - 170, mid + 170)
        style(ax, "change of scale [ppm]", ti)
        if i == 0:
            if noFid.any():
                a = np.where(noFid)[0]
                ax.annotate(f"no fiducial match ({len(a)} images)", (when[a].mean(), T.cob_scale_ppm[a].max()), xytext=(0, 14),
                            textcoords="offset points", ha="center", fontsize=9, color=INK)
        else:
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.set_xlim(pd.Timestamp("2026-08-20"), pd.Timestamp("2026-11-12"))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.suptitle("Scale (mm per pixel) from fiducials and from cobra home positions, model 1", fontsize=13)
    fig.savefig(OUT / "1_scale.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, layout="constrained")
    for ax, key, ti in zip(axes, ("e1_ppm", "e2_ppm"), ("e1 = scale_x - scale_y", "e2 = skew")):
        points(ax, key)
        ax.axhline(0, color=INK, lw=.8)
        style(ax, "change [ppm]", ti + ", relative to the mean before the jump")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Model 2: the two added parameters, from fiducials and from cobras", fontsize=13)
    fig.savefig(OUT / "2_e1_e2.png", dpi=100)
    plt.close(fig)

    b = 40
    cell = pd.DataFrame(np.floor(cat / b) * b + b / 2, columns=["x", "y"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.3), layout="constrained")
    for ax, m, ti in zip(axes, (1, 2), ("after fitting model 1 (scale equal in x and y)", "after fitting model 2 (with e1 and e2)")):
        d = (np.nanmean(res[m][~pre], 0) - np.nanmean(res[m][pre], 0)) * 1000
        q = cell.assign(dx=d[:, 0], dy=d[:, 1]).groupby(["x", "y"]).agg(dx=("dx", "median"), dy=("dy", "median"), n=("dx", "size")).reset_index()
        q = q[q.n >= 5]
        arrows(ax, q[["x", "y"]].to_numpy(), q[["dx", "dy"]].to_numpy(), 20, 2, ti)
        print(f"jump, model {m}: rms of the {len(q)} cell medians = {np.sqrt((q.dx**2 + q.dy**2).mean()):.1f} um")
    fig.suptitle(f"What the fit does not explain: cobra positions after minus before the jump, medians in {b} mm cells", fontsize=13)
    fig.savefig(OUT / "3_jump_residual.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), width_ratios=[1.35, 1], layout="constrained")
    w = pd.to_datetime(S.date)
    left = xyf[:, 0] < LEFT
    for key, c, mk, lab in (("left_um", BLUE, "o", f"fiducials with x < {LEFT} mm ({left.sum()})"),
                            ("other_um", ORANGE, "s", f"other fiducials ({(~left).sum()})"),
                            ("cobras_um", GREEN, "D", f"cobras within {NEAR} mm of the left fiducials")):
        axes[0].plot(w, S[key], mk, color=c, ms=8, mec="w", label=lab)
    axes[0].axhline(0, color=INK, lw=.8)
    axes[0].set_ylim(S.left_um.min() - 8, S.left_um.max() + 16)
    axes[0].legend(frameon=False, loc="upper center", fontsize=9, ncols=3, columnspacing=1, handletextpad=.2)
    axes[0].tick_params(axis="x", rotation=30)
    style(axes[0], "mean shift towards -x [um]", "Position relative to the fit of all cobras (zero = median of all images)")
    k = ((S.date > EPOCH[0]) & (S.date < EPOCH[1])).to_numpy()
    arrows(axes[1], xyf, shift[k].mean(0) * 1000, 50, 1, f"Mean shift of the fiducials, {S.date[k].min()[:10]} to {S.date[k].max()[:10]}")
    fig.savefig(OUT / "4_fiducial_shift.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    top = 40
    ax.hist(np.clip(dev, 0, top - .5), bins=np.arange(0, top + 1), color=BLUE, edgecolor="w", lw=1)
    ax.axvline(np.median(dev), color=INK, lw=1.2)
    ax.text(np.median(dev) + .7, ax.get_ylim()[1] * .95, f"median {np.median(dev):.1f} um", color=INK, va="top")
    ax.set_xlabel(f"typical (median) distance of a cobra from its home position [um]; last bin: {top - 1} or more")
    style(ax, "cobras", f"Repeatability of the home position, {len(dev)} cobras, {len(T)} images")
    fig.savefig(OUT / "5_home_repeatability.png", dpi=100)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv("output/model_compare/results.csv").set_index("file")
    fid = pd.read_csv(ah.OUT / "fiducials.csv")
    common = [int(i) for i in (ah.OUT / "common_fiducials.txt").read_text().split()]
    ims = sorted((load(p) for p in FOLDER.glob("*.fits")), key=lambda i: i["date"])
    start = [F.loc[i["file"], [f"m1_{k}" for k in NAMES[:7]]].to_numpy(float) for i in ims]
    has = np.array([np.isfinite(p).all() for p in start])
    typical = np.median([p for p, h in zip(start, has) if h], axis=0)
    xy = [transform(i, p if h else typical, i["px"], i["py"]) for i, p, h in zip(ims, start, has)]

    cat = xy[[i["file"] for i in ims].index(REF)]
    cat = cat[cKDTree(fid[["fx", "fy"]].drop_duplicates()).query(cat)[0] > 1]
    for _ in range(3):
        stack = np.stack([positions(q, match(cat, q)) for q, h in zip(xy, has) if h])
        keep = np.isfinite(stack[..., 0]).sum(0) >= has.sum() - MISSING
        cat = median(stack[:, keep])
    xy = [q if h else search(cat, q) for q, h in zip(xy, has)]
    start = [p if h else typical for p, h in zip(start, has)]
    r_mm = F.r_mm.dropna().iloc[0]      # same radius as in compare_models.py

    good = [np.ones(len(cat), bool)] * len(ims)
    with ProcessPoolExecutor(min(10, os.cpu_count())) as pool:
        for n in range(ROUNDS + 1):
            idx = [match(cat, q) for q in xy]
            out = list(pool.map(fit_image, [(i, cat, p, j, g, n == ROUNDS) for i, p, j, g in zip(ims, start, idx, good)]))
            start, good = [par[2] for _, par, _ in out], [g for *_, g in out]
            xy = [transform(i, par[2], i["px"], i["py"]) for i, (_, par, _) in zip(ims, out)]
            if n < ROUNDS:
                new = median(np.stack([positions(q, j) for q, j in zip(xy, idx)]))
                print(f"round {n + 1}: catalogue of {len(cat)} cobras moved by {np.sqrt(((new - cat)**2).sum(1).mean()) * 1000:.2f} um rms")
                cat = new

    rows = []
    for i, (row, *_) in zip(ims, out):
        w = r_mm**2
        for m in (1, 2):
            C = row.pop(f"m{m}_cov")
            row[f"m{m}_scale"] = 1 + row[f"m{m}_dscale"] + w * row[f"m{m}_scale2"]
            row[f"m{m}_scale_err"] = np.sqrt(C[3, 3] + 2 * w * C[3, 4] + w**2 * C[4, 4])
        rows.append({k: i[k] for k in ("file", "date", "mirror_temp")} | dict(r_mm=r_mm) | row)
    T = pd.DataFrame(rows)
    # changes relative to the mean before the jump; both means use the images that have a fiducial fit
    pre = (T.date < JUMP).to_numpy()
    f = F.loc[T.file].reset_index()
    for s, q in (("fid", f), ("cob", T)):
        for name, col in (("scale", "m1_scale"), ("e1", "m2_e1"), ("e2", "m2_e2")):
            T[f"{s}_{name}_ppm"] = (q[col] - q[col][pre & has].mean()) * 1e6
            T[f"{s}_{name}_ppm_err"] = q[f"{col}_err"] * 1e6
    T.to_csv(OUT / "results.csv", index=False)

    res = {m: np.stack([positions(transform(i, par[m], i["px"], i["py"]), j) for i, (_, par, _), j in zip(ims, out, idx)]) - cat for m in (1, 2)}
    dist = np.hypot(res[2][..., 0], res[2][..., 1]) * 1000
    dev = median(dist)
    pd.DataFrame(dict(x_mm=cat[:, 0], y_mm=cat[:, 1], n_images=np.isfinite(dist).sum(0), median_um=dev,
                      max_um=np.nanmax(dist, 0))).to_csv(OUT / "cobras.csv", index=False)

    fid = fid[fid.id.isin(common)].set_index(["file", "id"]).sort_index()
    q = [(i, par[2], fid.loc[i["file"]].loc[common]) for i, (_, par, _), h in zip(ims, out, has) if h]
    xyf = q[0][2][["fx", "fy"]].to_numpy()
    shift = np.stack([transform(i, p, g.px.to_numpy(), g.py.to_numpy()) for i, p, g in q])
    shift = shift - np.median(shift, 0)
    left = xyf[:, 0] < LEFT
    near = cKDTree(xyf[left]).query(cat)[0] < NEAR
    local = np.nanmedian(res[2][has][:, near, 0], 1)
    S = pd.DataFrame(dict(file=[i["file"] for i, *_ in q], date=[i["date"] for i, *_ in q], left_um=-shift[:, left, 0].mean(1) * 1000,
                          other_um=-shift[:, ~left, 0].mean(1) * 1000, cobras_um=-(local - np.median(local)) * 1000,
                          rms_um=np.sqrt((shift**2).sum(2).mean(1)) * 1000))
    S.to_csv(OUT / "fiducial_shift.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(T[["file", "date", "n_cobras", "n_used", "m2_median_um"] + [f"{s}_{k}_ppm{e}" for k in ("scale", "e1", "e2") for s in ("fid", "cob") for e in ("", "_err")]].round(1).to_string())
    print(S.round(1).to_string(), f"\n{left.sum()} left fiducials, {near.sum()} cobras near them")
    for s in ("fid", "cob"):
        print(s, "before: sd of scale, e1, e2 [ppm]:", *(f"{T[f'{s}_{k}_ppm'][pre & has].std():.0f}" for k in ("scale", "e1", "e2")),
              "  mean change at the jump:", *(f"{T[f'{s}_{k}_ppm'][~pre].mean():.0f}" for k in ("scale", "e1", "e2")))
    print("cobra scale against mirror temperature, before the jump:", f"{np.polyfit(T.mirror_temp[pre], T.cob_scale_ppm[pre], 1)[0]:.1f} ppm / degC,",
          f"r = {np.corrcoef(T.mirror_temp[pre], T.cob_scale_ppm[pre])[0, 1]:.2f}")
    figures(T, cat, res, dev, S, xyf, shift)


if __name__ == "__main__":
    main()
