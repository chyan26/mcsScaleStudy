#!/usr/bin/env python
"""Match fiducial fibres in one MCS FITS file with the summit's establishTransform.

    python match_fiducials.py MCSimage/Home_past/PFSC10808000.fits

All coordinate and matching code is in mcs_local/ (copied from the summit). This file
only supplies the inputs (FITS instead of opdb), records each step, and writes CSVs to
output/<file name>/. It also saves the plots drawn by updateTransform itself
(passN_before/after.png, code from the summit) and residuals.png (drawn here).
"""
import argparse
import logging
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from astropy.io import fits

from mcs_local import CoordTransp, DistortionCoefficients, transform
from mcs_local.butler import DATA, Butler
from mcs_local.McsCmd import McsCmd


class LocalDB:
    """Stands in for opdb: serves the spots of one frame, keeps what would be inserted."""
    def __init__(self, spots):
        self.spots = spots
        self.tables = {}

    def query_dataframe(self, sql):
        return self.spots

    def insert_dataframe(self, table, df):
        self.tables[table] = df


class LocalMcsCmd(McsCmd):
    def __init__(self, db):
        config = yaml.full_load((DATA / "mcs.yaml").read_text())
        config = config.get("mcs", config)
        self.actor = SimpleNamespace(cameraName="canon_50m", actorConfig=config)
        self.butler = Butler()
        self.logger = logging.getLogger("mcscmd")
        self.fids = None
        self.db = db

    def connectToDB(self, cmd):
        return self.db


def read_frame(path):
    """Spots as the actor stores them in mcs_data, plus altitude and insrot."""
    with fits.open(path) as hdul:
        hdr = hdul[0].header
        altitude, insrot = float(hdr["ALTITUDE"]), float(hdr["INSROT"])
        x = hdul["SPOTS"].data["x"].astype(float)
        y = hdul["SPOTS"].data["y"].astype(float)
    # McsCmd._writeCentroids: spot_id counts from 1, and a spot_id = -1 row of NaN is appended.
    spots = pd.DataFrame({"spot_id": np.append(np.arange(len(x)) + 1, -1),
                          "mcs_center_x_pix": np.append(x, np.nan),
                          "mcs_center_y_pix": np.append(y, np.nan)})
    # dbRoutinesMCS.loadTelescopeParametersFromDB, then 90 - zenithAngle in identifyFibres
    zenith = 90 if altitude < -99 else 90 - altitude
    return spots, 90 - zenith, insrot


def add_recorders():
    """Wrap copied functions to record their inputs and outputs; results are unchanged."""
    passes, stages, plots = [], {}, []
    match, update = transform.matchIds, transform.PfiTransform.updateTransform
    Coeff = DistortionCoefficients.Coeff
    extra, extra2 = Coeff.extra_distortion, Coeff.extra_distortion2
    to_mm, coord = CoordTransp.pixel_to_mm, transform.CoordinateTransform
    plot = transform.PfiTransform._plotMatches
    calls = []

    def _plotMatches(self, fig, x_fid, y_fid, xd, yd, fid, radius, n):
        # updateTransform calls this before and after its fit; give each call its own figure.
        fig = plt.figure(figsize=(10, 10), layout="constrained")
        plot(self, fig, x_fid, y_fid, xd, yd, fid, radius, n)
        name = f"pass{len(passes) + 1}_{'after' if len(plots) % 2 else 'before'}"
        fig.gca().set_title(f"{name}: search radius = {radius:.4f} mm, matched {(fid > 0).sum()} of {len(x_fid)}")
        plots.append(dict(name=name, fig=fig, x_fid=x_fid, y_fid=y_fid, xd=xd, yd=yd,
                          fid=fid, radius=radius))

    def matchIds(*a, **k):
        fid, d = match(*a, **k)
        calls.append((int((fid > 0).sum()), float(np.median(d[fid > 0])) if (fid > 0).any() else np.nan))
        return fid, d

    def updateTransform(self, mcs, fids, **k):
        calls.clear()
        result = update(self, mcs, fids, **k)
        a = self.mcsDistort.getArgs()
        # Same formula as establishTransform: the radius it will use for the next pass
        d = result[1][result[0] > 0]
        q25, q75 = np.nanpercentile(d, [25, 75])
        print(f"pass {len(passes) + 1}: search radius = {k['matchRadius']:.4f} mm, matched {len(d)}; "
              f"next radius = mean {d.mean():.4f} + 3 * 0.741 * ({q75:.4f} - {q25:.4f}) "
              f"= {d.mean() + 3 * 0.741 * (q75 - q25):.4f} mm")
        passes.append(dict(n_pass=len(passes) + 1, n_fid=len(fids), radius_mm=k["matchRadius"],
                           alphaRot=self.alphaRot, n_before=calls[0][0], median_before_mm=calls[0][1],
                           n_after=calls[1][0], median_after_mm=calls[1][1],
                           **dict(zip(("x0", "y0", "theta", "dscale", "scale2"), a))))
        return result

    def pixel_to_mm(xyin, *a, **k):
        out = to_mm(xyin, *a, **k)
        stages.setdefault("1_centred_pix", np.array(xyin[:2]))
        stages.setdefault("2_detector_mm", np.array(out))
        return out

    def extra_distortion(self, za, inr, x, y):
        out = extra(self, za, inr, x, y)
        stages.setdefault("3_scale_offset_mm", np.array([x, y]))
        return out

    def extra_distortion2(self, x, y):
        out = extra2(self, x, y)
        stages.setdefault("4_extra1_mm", np.array([x, y]))
        stages.setdefault("5_extra2_mm", np.array(out))
        return out

    def CoordinateTransform(*a, **k):
        out = coord(*a, **k)
        stages.setdefault("6_rotated_pfi_mm", np.array(out[:2]))
        return out

    transform.matchIds = matchIds
    transform.PfiTransform.updateTransform = updateTransform
    transform.PfiTransform._plotMatches = _plotMatches
    CoordTransp.pixel_to_mm = pixel_to_mm
    Coeff.extra_distortion, Coeff.extra_distortion2 = extra_distortion, extra_distortion2
    transform.CoordinateTransform = CoordinateTransform
    return passes, stages, plots


def plot_residuals(plots, fids, title):
    """Spot minus fiducial for each updateTransform step, arrows magnified."""
    ids = dict(zip(zip(fids.x_mm, fids.y_mm), fids.fiducialId))
    fig, axes = plt.subplots(2, 3, figsize=(18, 12.5), layout="constrained", sharex=True, sharey=True)
    for i, p in enumerate(plots):
        ax = axes[i % 2, i // 2]
        d = np.hypot(p["xd"][:, None] - p["x_fid"], p["yd"][:, None] - p["y_fid"])
        near = np.nanargmin(d, axis=0)
        dist = d[near, np.arange(d.shape[1])]
        dx, dy = p["xd"][near] - p["x_fid"], p["yd"][near] - p["y_fid"]
        fid = np.array([ids[k] for k in zip(p["x_fid"], p["y_fid"])])
        ok = np.isin(fid, p["fid"][p["fid"] > 0])
        near_enough = dist < 10
        unit, mag = (5, 8) if i == 0 else (0.1, 300)   # key length [mm], arrow magnification
        for sel, color, label in ((ok, "#2a78d6", "matched"),
                                  (~ok & near_enough, "#eb6834", "outside radius")):
            if sel.any():
                q = ax.quiver(p["x_fid"][sel], p["y_fid"][sel], dx[sel], dy[sel], color=color,
                              angles="xy", scale_units="xy", scale=1 / mag, width=0.004,
                              label=f"{label} ({sel.sum()})")
        ax.quiverkey(q, 0.86, 0.04, unit, f"{unit} mm", labelpos="N", color="#52514e")
        lost = ~ok & ~near_enough
        if lost.any():
            ax.plot(p["x_fid"][lost], p["y_fid"][lost], "x", color="#0b0b0b", ms=9, mew=2,
                    label=f"no spot within 10 mm ({lost.sum()})")
        for k in np.where(~ok)[0]:
            ax.annotate(str(fid[k]), (p["x_fid"][k], p["y_fid"][k]), xytext=(-6, 6),
                        textcoords="offset points", ha="right", fontsize=10)
        ax.set(xlim=(-290, 290), ylim=(-290, 290), aspect="equal",
               title=f"{p['name']}: radius {p['radius']:.4f} mm, "
                     f"median matched {np.median(dist[ok]) * 1000:.0f} um")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
    fig.supxlabel("PFI x [mm]")
    fig.supylabel("PFI y [mm]")
    fig.suptitle(f"{title}: spot - fiducial (arrows x300; pass1_before x8)")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fits_file", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("output"))
    args = p.parse_args()

    passes, stages, plots = add_recorders()
    spots, altitude, insrot = read_frame(args.fits_file)
    db = LocalDB(spots)
    mcs = LocalMcsCmd(db)
    cmd = SimpleNamespace(inform=print)
    frame = int(args.fits_file.stem[4:])
    print(f"{args.fits_file.name}: {len(spots) - 1} spots, altitude={altitude}, insrot={insrot}")
    mcs.establishTransform(cmd, altitude, insrot, frame)

    match = db.tables["fiducial_fiber_match"].copy()
    match.insert(4, "flag", mcs.fids["flag"])
    match["dx_mm"] = match.pfi_center_x_mm - mcs.fids.x_mm
    match["dy_mm"] = match.pfi_center_y_mm - mcs.fids.y_mm
    match["dr_mm"] = np.hypot(match.dx_mm, match.dy_mm)
    pix = spots.set_index("spot_id")[["mcs_center_x_pix", "mcs_center_y_pix"]]
    match = match.join(pix.where(pix.index.to_series() > 0), on="spot_id")
    steps = spots.copy()
    for name, xy in stages.items():
        steps[name + "_x"], steps[name + "_y"] = xy

    out = args.output / args.fits_file.stem
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(passes).to_csv(out / "passes.csv", index=False)
    db.tables["mcs_pfi_transformation"].to_csv(out / "transform.csv", index=False)
    match.to_csv(out / "fiducial_match.csv", index=False)
    steps.to_csv(out / "spot_steps.csv", index=False)
    for p in plots:
        p["fig"].savefig(out / f"{p['name']}.png", dpi=130)
    plot_residuals(plots, mcs.fids, args.fits_file.name).savefig(out / "residuals.png", dpi=110)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
