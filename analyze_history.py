#!/usr/bin/env python
"""Change of the MCS image over time, from fiducials. Local files only.

    python analyze_history.py [files]      (default: all images listed by frames.py)

Every image gets its own image centre. Starting from the centre in
boresight.yaml, repeat {three-pass matching with the current centre -> fit the centre}
until the centre moves < 0.1 pixel and the matched fiducials stay the same. This is done
from three different starting centres (moved with the whole picture if the first start fails). extra_distortion2 is never used (mcs_local/__init__.py).
An image is used only if the first start and at least one other start converge, and all starts that converge give the same
fiducials and the same centre (< 0.1 pixel). A start that matches too few fiducials is not a disagreement. The others are in failed.csv.
The fiducials matched in every image (without 93, 94) are used to fit every image again:
  model 1: x0, y0, theta, dscale, scale2, centre x, centre y
  model 2: model 1 + x/y scale difference + non-orthogonality
Results: centers.csv, fiducials.csv, common_fiducials.txt, failed.csv in output/history/.
compare_models.py makes the figures.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import frames
import match_fiducials as mf
import scan_center as sc
from mcs_local.transform import PfiTransform

OUT = Path("output/history")
EXCLUDE = [93, 94]
STARTS = [(0, 0), (10, 10), (-10, -10)]     # offsets from the boresight.yaml centre [pixel]
REF = "PFSC13206800"        # only for view_shift
GRID = np.arange(-100, 101, 10.)


def model(t, p, x, y):
    """5 parameters of updateTransform, plus (model 2) x/y scale difference and shear."""
    a, b = t.mcsDistort.distort(x, y, *p[:5])
    if len(p) > 7:
        e1, e2 = p[7] / 2, p[8] / 2
        a, b = a + e1 * x + e2 * y, b + e2 * x - e1 * y
    return a, b


def fit(t, g, start, shape=False):
    """Fit with a free centre; start and result are absolute centres [pixel]."""
    px, py = g.px.to_numpy(), g.py.to_numpy()
    cx, cy = t.mcs_boresight_x_pix, t.mcs_boresight_y_pix

    def res(p):
        a, b = model(t, p, *sc.to_pfi(t, px, py, p[5] - cx, p[6] - cy))
        return np.concatenate([a - g.fx, b - g.fy])
    n = 2 if shape else 0
    return least_squares(res, np.r_[np.zeros(5), start, np.zeros(n)], x_scale=sc.SCALE5 + [10, 10] + [1e-4] * n,
                         diff_step=[1e-4] * 5 + [1e-5] * 2 + [1e-4] * n)


def cluster_sigma(res, ids):
    """1-sigma of all parameters; blocks of neighbouring fiducials count as one."""
    J, r, n = res.jac, res.fun, len(res.fun) // 2
    norm = np.linalg.norm(J, axis=0)
    J = J / norm
    C = np.linalg.inv(J.T @ J)
    M = np.zeros_like(C)
    for b in np.unique(ids // 8):
        k = np.where(ids // 8 == b)[0]
        v = J[np.r_[k, k + n]].T @ r[np.r_[k, k + n]]
        M += np.outer(v, v)
    return np.sqrt(np.diag(C @ M @ C)) / norm


def grid_minimum(t, g):
    """Coarse scan of the centre; returns the absolute centre and whether it is on the edge."""
    DX, DY = (a.ravel() for a in np.meshgrid(GRID, GRID))
    X, Y = sc.to_pfi(t, g.px.to_numpy()[:, None] - DX, g.py.to_numpy()[:, None] - DY, 0, 0)
    X, Y = X.reshape(len(g), -1), Y.reshape(len(g), -1)
    z = [np.sum(least_squares(lambda p: sc.residual5(t, p, X[:, k], Y[:, k], g), np.zeros(5),
                              x_scale=sc.SCALE5).fun**2) for k in range(DX.size)]
    k = int(np.argmin(z))
    edge = max(abs(DX[k]), abs(DY[k])) == GRID[-1]
    return (t.mcs_boresight_x_pix + DX[k], t.mcs_boresight_y_pix + DY[k]), edge


def view_shift(a):
    """Shift of the whole picture on the detector from the reference image [pixel]: mean position of all spots."""
    b = frames.read(frames.find_file(REF))
    return np.array([np.nanmean(a[k]) - np.nanmean(b[k]) for k in "xy"])


def one_image(path, shifted=False):
    """If the matching fails from the boresight.yaml centre, it is repeated once with all start centres moved by view_shift:
    before the collision (and in PFSC10449200) the picture was elsewhere on the detector."""
    a = frames.read(path)
    shift = view_shift(a) if shifted else np.zeros(2)
    info = {k: a[k] for k in ("file", "date", "altitude", "m2off3", "mirror_temp")} | dict(n_spots=len(a["x"]))
    runs, edge = [], None
    for s, start in enumerate(STARTS):
        off, ids, state = shift + start, None, "not converged"
        for it in range(1, 16):
            try:
                t, f = sc.three_pass(path, *off)
            except RuntimeError as e:
                state = str(e)
                break
            base = np.array([t.mcs_boresight_x_pix, t.mcs_boresight_y_pix]) - off
            g = f[((f["mask"] & 4) > 0) & ~f.id.isin(EXCLUDE)]
            if s == 0 and it == 1:
                begin, edge = grid_minimum(t, g)
            else:
                begin = base + off
            r = fit(t, g, begin)
            new = r.x[5:7] - base
            same = ids == tuple(g.id)
            moved = np.hypot(*(new - off))
            off, ids = new, tuple(g.id)
            if same and moved < 0.1:
                state = "ok"
                break
        runs.append(dict(state=state, it=it, x=base[0] + off[0], y=base[1] + off[1], ids=ids) if ids
                    else dict(state=state, it=it, x=np.nan, y=np.nan, ids=()))
        if s == 0:
            if not ids and not shifted:
                return one_image(path, shifted=True)
            if not ids:     # fails from both starts: report, do not force it
                return info | dict(state=state), None, None, None
            keep = (t, f, g)
    t, f, g = keep
    done = [r for r in runs if r["state"] == "ok"]
    spread = np.ptp([[r["x"], r["y"]] for r in done], axis=0).max() if done else np.nan
    problem = ("first start: " + runs[0]["state"] if runs[0]["state"] != "ok" else "only one start converges" if len(done) < 2 else
               "different fiducials from different starts" if len({r["ids"] for r in done}) > 1 else
               f"centres differ by {spread:.2f} pixel" if spread > .1 else None)
    if problem:
        return info | dict(state=problem), None, None, None
    xy = np.array([[r["x"], r["y"]] for r in runs])
    good = f[(f.flag.astype(int) & 3) == 0]
    info.update(start_shifted=shifted, yaml_x=base[0], yaml_y=base[1], iter_x=xy[0, 0], iter_y=xy[0, 1],
                state=" / ".join(r["state"] for r in runs), n_iter=runs[0]["it"], grid_edge=edge,
                start_spread=spread, starts_converged=len(done),
                n_matched=int(((good["mask"] & 4) > 0).sum()),
                not_matched=" ".join(map(str, good.id[(good["mask"] & 4) == 0])))
    return info, t, good.assign(file=path.stem), set(g.id)


def refit(args):
    t, g, start = args
    row = {}
    for m in (1, 2):
        r = fit(t, g, start, shape=m == 2)
        e = cluster_sigma(r, g.id.to_numpy())
        names = ["x0", "y0", "theta", "dscale", "scale2", "cx", "cy", "e1", "e2"][:len(r.x)]
        row.update({f"m{m}_{k}": v for k, v in zip(names, r.x)})
        row.update({f"m{m}_{k}_err": v for k, v in zip(names, e)})
        row[f"m{m}_rms_um"] = sc.rms(r.fun)
    return row


def centers(files):
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(12, os.cpu_count())) as pool:
        res = list(pool.map(one_image, files))
        res.sort(key=lambda r: r[0]["date"])
        failed = pd.DataFrame([r[0] for r in res if r[1] is None])
        res = [r for r in res if r[1] is not None]
        common = set.intersection(*(r[3] for r in res))
        jobs = [(t, g[g.id.isin(common)], (i["iter_x"], i["iter_y"])) for i, t, g, _ in res]
        rows = list(pool.map(refit, jobs))
    T = pd.DataFrame([i | r for (i, *_), r in zip(res, rows)])
    T.to_csv(OUT / "centers.csv", index=False)
    failed.to_csv(OUT / "failed.csv", index=False)
    print("Not used:\n" + failed.to_string(index=False) + "\n")
    pd.concat([g for _, _, g, _ in res])[["file", "id", "flag", "fx", "fy", "px", "py", "dist", "mask"]].to_csv(
        OUT / "fiducials.csv", index=False)
    (OUT / "common_fiducials.txt").write_text(" ".join(map(str, sorted(common))) + "\n")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(T[["file", "date", "n_spots", "n_matched", "not_matched", "state", "n_iter", "grid_edge", "start_spread", "starts_converged"]].round(3).to_string())
    print(f"\n{len(common)} common fiducials")
    print(T[["file", "iter_x", "iter_y", "m1_cx", "m1_cx_err", "m1_cy", "m1_cy_err", "m1_rms_um", "m2_cx", "m2_cx_err",
             "m2_cy", "m2_cy_err", "m2_rms_um"]].round(1).to_string())


def covariance(res, ids):
    """Covariance with blocks of neighbouring fiducials counted as one (see cluster_sigma)."""
    J, r, n = res.jac, res.fun, len(res.fun) // 2
    norm = np.linalg.norm(J, axis=0)
    J = J / norm
    C = np.linalg.inv(J.T @ J)
    M = np.zeros_like(C)
    for b in np.unique(ids // 8):
        k = np.where(ids // 8 == b)[0]
        v = J[np.r_[k, k + n]].T @ r[np.r_[k, k + n]]
        M += np.outer(v, v)
    return C @ M @ C / np.outer(norm, norm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="*")
    a = ap.parse_args()
    centers(a.files or frames.image_files())


if __name__ == "__main__":
    main()
