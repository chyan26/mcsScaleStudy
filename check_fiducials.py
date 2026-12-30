#!/usr/bin/env python
"""Which fiducials are unstable, and do they cause the scale jump?

    python check_fiducials.py       (after analyze_history.py, compare_models.py and compare_cobras.py)

1. The fiducials of every image are transformed with the cobra fit of that image (model 2). The shift of a fiducial
   is its position minus its median over all images, minus the median shift of the common fiducials outside the left group.
2. Model 1 is fitted again without the unstable fiducials, and the scale is compared with the cobras.
Output: output/fiducials/  stability.csv (one row per fiducial), shifts.csv (every fiducial in every image), scale.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_history as ah
import compare_cobras as cc
from compare_models import FOLDER, NAMES
from mcs_local.transform import PfiTransform

OUT = Path("output/fiducials")
UNSTABLE = [7, 8, 11, 12, *range(14, 32)]       # the left group without 96, plus 11 (not a common fiducial)
SUSPECT = [72, 91, 49]                          # other fiducials that move
LATE = "2026-10-31"                             # the shift came back in this image


def in_epoch(date):
    return (date > cc.EPOCH[0]) & (date < cc.EPOCH[1])


def one_image(job):
    """Fiducial positions from the cobra fit [mm], and the model 1 scale of every set of fiducials."""
    path, g, cobra, centre, r_mm, sets = job
    im = cc.load(path)
    m = g[(g["mask"].astype(int) & 4) > 0]
    xy = cc.transform(im, cobra, m.px.to_numpy(), m.py.to_numpy())
    t = PfiTransform(altitude=im["altitude"], insrot=im["insrot"], nsigma=0, alphaRot=0)
    row = dict(file=im["file"], date=im["date"])
    for name, ids in sets.items():
        p = ah.fit(t, g[g.id.isin(ids)].reset_index(drop=True), centre).x
        row[name] = 1 + p[3] + r_mm**2 * p[4]
    return m[["id", "fx", "fy"]].assign(file=im["file"], date=im["date"], x=xy[:, 0], y=xy[:, 1]), row


def stability(D, common):
    ref = D[D.id.isin(common) & (D.fx >= cc.LEFT)]
    for c in "xy":
        d = D[c] - D.groupby("id")[c].transform("median")
        d -= D.date.map(d[ref.index].groupby(ref.date).median())
        D[f"d{c}_um"] = (d - d.groupby(D.id).transform("median")) * 1000
    D["size"] = np.hypot(D.dx_um, D.dy_um)
    k = in_epoch(D.date) | (D.date > LATE)
    G = D.groupby("id")
    mean = lambda c, k: D[k].groupby("id")[c].mean()
    return pd.DataFrame(dict(
        fx=G.fx.first(), fy=G.fy.first(), n_images=G.size(), common=[i in common for i in G.groups],
        shift_x_um=mean("dx_um", k) - mean("dx_um", ~k), shift_y_um=mean("dy_um", k) - mean("dy_um", ~k),
        rms_um=G["size"].agg(lambda s: np.sqrt((s**2).mean())),
        rms_normal_um=D[~k].groupby("id")["size"].agg(lambda s: np.sqrt((s**2).mean())),
        max_um=G["size"].max())).sort_values("rms_um", ascending=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv("output/model_compare/results.csv").set_index("file")
    M = M[M.m1_scale.notna()]
    C = pd.read_csv(cc.OUT / "results.csv").set_index("file")
    F = pd.read_csv(ah.OUT / "fiducials.csv")
    common = [int(i) for i in (ah.OUT / "common_fiducials.txt").read_text().split()]
    without = lambda ids: [i for i in common if i not in ids]
    sets = {"all": common, "no_unstable": without(UNSTABLE), "no_unstable_suspect": without(UNSTABLE + SUSPECT)}

    jobs = [(FOLDER / f"{f}.fits", F[F.file == f], C.loc[f, [f"m2_{k}" for k in NAMES]].to_numpy(float),
             M.loc[f, ["m1_cx", "m1_cy"]].to_numpy(float), M.r_mm[f], sets) for f in M.index]
    with ProcessPoolExecutor(min(10, os.cpu_count())) as pool:
        tables, rows = zip(*pool.map(one_image, jobs))

    D = pd.concat(tables, ignore_index=True)
    R = stability(D, common)
    R.round(3).to_csv(OUT / "stability.csv")
    D[["file", "date", "id", "dx_um", "dy_um"]].round(2).to_csv(OUT / "shifts.csv", index=False)

    T = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    print(f"largest difference of the scale from compare_models.py: {(T['all'] - T.file.map(M.m1_scale)).abs().max() * 1e6:.4f} ppm")
    T["cobras"] = T.file.map(C.m1_scale)
    names, pre = [*sets, "cobras"], T.date < cc.JUMP
    T[names] = (T[names] - T.loc[pre, names].mean()) * 1e6      # change relative to the mean before the jump [ppm]
    T.round(2).to_csv(OUT / "scale.csv", index=False)

    pd.set_option("display.width", 200)
    print(R.head(26).round(1).to_string())
    diff, k = T[names].sub(T.cobras, axis=0), in_epoch(T.date)
    print("\nchange of scale [ppm]")
    print(pd.DataFrame(dict(n=pd.Series({s: len(v) for s, v in sets.items()}), jump=T.loc[~pre, names].mean(),
                            shifted_epoch_minus_cobras=diff[k].mean() - diff[pre & ~k].mean())).loc[names].round(0).to_string())


if __name__ == "__main__":
    main()
