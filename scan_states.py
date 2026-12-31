#!/usr/bin/env python
"""Image scale of many opdb visits at any elevation and rotator angle, to date the changes between the two scale states.

    python scan_states.py       (4 minutes; reads opdb, read-only, through ssh; after analyze_history.py)

One frame per visit of the Canon camera (camera number 0; it is not recorded for 2021-09), at most 700 visits per part.
Every spot is used by one fiducial at most (mutual nearest neighbours). Where opdb has the fiducial matching of the visit
(fiducial_fiber_match, from 2023-07 on), only fiducials for which it names the same spot are used (source = "confirmed"); earlier visits
have positions only (source = "position"). check() compares both ways, and the early home images with output/history/fiducials.csv.
Only fiducials are used, because cobras move during observations: the fiducial pattern of the reference image is turned by
the rotator angle, its shift is found from all spot differences, then shift, rotation and one scale are fitted.
Elevation, M2 and turned lens distortion change the result by a few 100 ppm: enough to tell the states (3000 ppm apart),
not for finer comparisons. m2_pos3 [mm] is the M2 position from tel_status: about -55 ppm per mm, and the same range in both
states, so M2 does not make the states. On 2025-03-19 M2 stood at +59.7 mm all night. Output: output/states/  visits.csv, changes.csv, states.png, m2.png
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import frames
from compare_models import BLUE, INK, ORANGE, mark_events, style
from fetch_elevation import sql

OUT = Path("output/states")
REF = "PFSC13206800"
CENTRE = 4445 + 2850j       # the picture turns about this point [pixel]
PARTS = [("2021-09-20", "2022-01-01"), ("2022-05-01", "2022-11-01"), ("2022-11-01", "2023-01-01"), ("2023-04-01", "2024-02-01"), ("2024-02-01", "2027-01-01")]
LIMIT = 1500                # ppm between the two states


def visits(part):
    e = sql("copy (select distinct on (mcs_frame_id/100) mcs_frame_id, taken_at, altitude, insrot from mcs_exposure where "
            f"taken_at >= '{part[0]}' and taken_at < '{part[1]}' and mcs_frame_id > 6000000 and (mcs_camera_id = 0 or (mcs_camera_id is null and "
            "taken_at < '2022-01-01')) order by mcs_frame_id/100, mcs_frame_id) to stdout csv header;")
    return e.iloc[np.unique(np.linspace(0, len(e) - 1, 700).astype(int))]


def matched(ids):
    """Fiducial and spot numbers from the matching stored in opdb; bit 4 of match_mask = matched in the last pass."""
    v = ",".join(f"({i})" for i in ids)
    return sql("set enable_hashjoin=off; set enable_mergejoin=off; set enable_seqscan=off; copy (select v.v mcs_frame_id, f.fiducial_fiber_id id, "
               f"f.spot_id from (values {v}) v(v) join fiducial_fiber_match f on f.pfs_visit_id = v.v/100 and f.iteration = v.v%100 "
               "where f.spot_id > 0 and (f.match_mask & 4) > 0) to stdout csv header;")


def spots(ids):
    return sql("copy (select mcs_frame_id, spot_id, mcs_center_x_pix x, mcs_center_y_pix y from mcs_data where mcs_frame_id in "
               f"({','.join(map(str, ids))}) and spot_id > 0) to stdout csv header;").dropna()


def similarity(a, b):
    k = np.ones(len(a), bool)
    for _ in range(8):
        A, B = a - a[k].mean(), b - b[k].mean()
        m = (A[k].conj() * B[k]).sum() / (abs(A[k])**2).sum()
        d = abs(B - m * A)
        new = d < max(4 * np.median(d[k]), 1)
        if (new == k).all():
            break
        k = new
    return b[k].mean() - m * a[k].mean(), m, k.sum(), np.sqrt((d[k]**2).mean())


def scale(job):
    """Fit of one frame. ppm is the scale against the reference image, rms and the shift of the picture centre are in pixels.
    pos_*: all fiducials found by position. The other values: only fiducials confirmed by opdb, if it has the matching."""
    frame, z, spot, rot, ref, ids, known = job
    tree = cKDTree(np.c_[z.real, z.imag])
    r = CENTRE + (ref - CENTRE) * np.exp(-1j * np.radians(rot))
    d = np.concatenate([z[j] - q for q, j in zip(r, tree.query_ball_point(np.c_[r.real, r.imag], 200)) if j] or [np.zeros(0, complex)])
    H, ex, ey = np.histogram2d(d.real, d.imag, bins=np.arange(-200, 201, 8))
    H = H[:-1, :-1] + H[1:, :-1] + H[:-1, 1:] + H[1:, 1:]
    i, j = np.unravel_index(H.argmax(), H.shape)
    q = r + ex[i + 1] + 1j * ey[j + 1]
    out = dict(mcs_frame_id=frame, source="position" if known is None else "confirmed", n_fid=0)
    for radius in (16, 8, 4):
        e, j = tree.query(np.c_[q.real, q.imag])
        back = cKDTree(np.c_[q.real, q.imag]).query(np.c_[z[j].real, z[j].imag])[1]
        k = (e < radius) & (back == np.arange(len(q)))          # one spot, one fiducial
        if k.sum() < 15:
            return out
        c, m, n, rms = similarity(r[k], z[j[k]])
        q = c + m * r
    assert len(set(j[k])) == k.sum()
    out |= dict(pos_n=int(n), pos_ppm=(abs(m) - 1) * 1e6)
    if known is not None:
        named = np.array([known.get(i, -1) for i in ids])
        same = named == spot[j]
        out |= dict(n_both=int((k & (named > 0)).sum()), n_wrong=int((k & (named > 0) & ~same).sum()), n_unnamed=int((k & (named < 0)).sum()))
        k &= same
        if k.sum() < 15:
            return out
        c, m, n, rms = similarity(r[k], z[j[k]])
    s = c + m * CENTRE - CENTRE
    return out | dict(n_fid=int(n), scale_ppm=(abs(m) - 1) * 1e6, rms_pix=rms, dx_pix=s.real, dy_pix=s.imag)


def check(T, jobs):
    """How reliable is a fiducial found by position only?"""
    c = T[(T.source == "confirmed") & T.ok]
    print(f"confirmed visits: {len(c)}; fiducials found by position and named by opdb {c.n_both.sum():.0f}, of them another spot {c.n_wrong.sum():.0f}, "
          f"not named by opdb {c.n_unnamed.sum():.0f}")
    d = (c.pos_ppm - c.scale_ppm).abs()
    print(f"scale by position minus confirmed: median |d| {d.median():.1f}, 99% {d.quantile(.99):.1f}, largest {d.max():.1f} ppm; "
          f"other state in {((c.pos_ppm > LIMIT) != (c.scale_ppm > LIMIT)).sum()} visits")
    f = pd.read_csv("output/history/fiducials.csv")
    f = f[f.px.notna() & ((f["mask"] & 4) > 0) & (f.file < "PFSC09")]
    n = bad = files = 0
    for name, g in f.groupby("file"):
        job = jobs.get(int(name[4:]))
        if job is not None:
            z, spot = job
            tree = cKDTree(np.c_[z.real, z.imag])
            known = dict(zip(g.id, spot[tree.query(g[["px", "py"]])[1]]))
            r = scale((0, z, spot, 0, *REFERENCE, known))
            n, bad, files = n + r["n_both"], bad + r["n_wrong"], files + 1
    print(f"home images of 2021 and 2022 matched by the summit procedure: {files} images, {n} fiducials, of them another spot {bad}")


def reference():
    f = pd.read_csv("output/history/fiducials.csv")
    f = f[(f.file == REF) & f.px.notna() & ~f.id.isin([93, 94])]
    return (f.px + 1j * f.py).to_numpy(), f.id.to_numpy()


REFERENCE = reference()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        V = pd.concat(pool.map(visits, PARTS)).set_index("mcs_frame_id")
        ids = V.index.tolist()
        S = pd.concat(pool.map(spots, [ids[i:i + 80] for i in range(0, len(ids), 80)]))
        M = pd.concat(pool.map(matched, [ids[i:i + 150] for i in range(0, len(ids), 150)]))
    M = {i: dict(zip(g.id, g.spot_id)) for i, g in M.groupby("mcs_frame_id") if len(g) >= 15}
    S = {i: ((g.x + 1j * g.y).to_numpy(), g.spot_id.to_numpy()) for i, g in S.groupby("mcs_frame_id") if len(g) > 300}
    with ProcessPoolExecutor(6) as pool:
        T = pd.DataFrame(pool.map(scale, [(i, *S[i], V.insrot[i], *REFERENCE, M.get(i)) for i in S], chunksize=16))
    T = V.join(T.set_index("mcs_frame_id")).reset_index()
    T["visit"] = T.mcs_frame_id // 100
    M = sql("copy (select pfs_visit_id visit, min(m2_pos3) m2_pos3, max(m2_pos3) m2_max from tel_status where pfs_visit_id in "
            f"({','.join(map(str, T.visit))}) group by 1) to stdout csv header;")
    M.loc[M.m2_max - M.m2_pos3 > .3, "m2_pos3"] = np.nan           # M2 moved during the visit
    T = T.merge(M.drop(columns="m2_max"), on="visit", how="left")
    T["ok"] = (T.n_fid > 40) & (T.rms_pix < 1.5)
    T["date_ut"] = pd.to_datetime(T.taken_at, format="mixed") + pd.Timedelta("10h")
    T = T.sort_values("date_ut")
    check(T, S)
    T.to_csv(OUT / "visits.csv", index=False, float_format="%.4f")
    print(len(T), "visits,", T.ok.sum(), "measured:", T[T.ok].source.value_counts().to_dict())
    report()


def report():
    """Table of the changes and the two figures, from visits.csv."""
    T = pd.read_csv(OUT / "visits.csv", parse_dates=["date_ut"])
    T = T[T.ok].copy()
    T["state"] = np.where(T.scale_ppm > LIMIT, "large", "small")
    c = np.flatnonzero(T.state != T.state.shift())[1:]
    C = pd.DataFrame(dict(last_before_hst=T.taken_at.str[:16].iloc[c - 1].to_numpy(), first_after_hst=T.taken_at.str[:16].iloc[c].to_numpy(),
                          frame_before=T.mcs_frame_id.iloc[c - 1].to_numpy(), frame_after=T.mcs_frame_id.iloc[c].to_numpy(), new_state=T.state.iloc[c].to_numpy()))
    C.to_csv(OUT / "changes.csv", index=False)
    print(C.to_string())
    print(T.groupby((T.state != T.state.shift()).cumsum()).agg(state=("state", "first"), n=("state", "size"), ppm=("scale_ppm", "median")).round(0).to_string())

    z = T[(T.altitude > 89.5) & T.m2_pos3.notna()]
    fits = {s: np.polyfit(*z.loc[(z.state == s) & z.m2_pos3.between(-12, 12), ["m2_pos3", "scale_ppm"]].to_numpy().T, 1) for s in ("small", "large")}
    print("ppm per mm of M2:", {s: round(k[0], 1) for s, k in fits.items()})

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), layout="constrained")
    zoom = T.date_ut.between("2022-11-14", "2022-11-22")
    for ax, k, ti in ((axes[0], T.ok, "All visits"), (axes[1], zoom, "2022-11-14 to 21 (UT): three changes in one observing run")):
        for s, col in (("small", BLUE), ("large", ORANGE)):
            q = T[k & (T.state == s)]
            ax.plot(q.date_ut, q.scale_ppm, "o", color=col, ms=5, mec="w", mew=.5, label=f"{s} image")
        ax.axhline(0, color=INK, lw=.8)
        style(ax, "image size [ppm]", ti)
    mark_events(axes[0])
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(.55, .7))
    fig.suptitle("Image size on the detector from fiducials only, relative to 2025-09-28 (large image = fewer mm per pixel)", fontsize=13)
    fig.savefig(OUT / "states.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 10), height_ratios=[1.3, 1], layout="constrained")
    out = z.m2_pos3 > 12
    for s, col in (("small", BLUE), ("large", ORANGE)):
        q = z[z.state == s]
        axes[0].plot(q.m2_pos3, q.scale_ppm, "o", color=col, ms=5, mec="w", mew=.5, label=f"{s} image: {fits[s][0]:.0f} ppm per mm")
        e = np.array([-10, 61 if s == "small" else 11])
        axes[0].plot(e, np.polyval(fits[s], e), color=INK, lw=1)
        q = q[q.m2_pos3 < 12]
        axes[1].plot(q.date_ut, q.m2_pos3, "o", color=col, ms=5, mec="w", mew=.5)
    axes[0].annotate("2025-03-19, M2 at +59.7 mm all night\n(not used for the line)", (z.m2_pos3[out].mean(), z.scale_ppm[out].mean()), xytext=(-14, -4),
                     textcoords="offset points", ha="right", va="center")
    axes[0].set_xlabel("M2 position m2_pos3 [mm]")
    axes[0].set_ylim(-3900, None)
    axes[0].legend(frameon=False, loc="upper right")
    style(axes[0], "image size [ppm]", "Image size against M2 position")
    style(axes[1], "m2_pos3 [mm]", "M2 position against date (2025-03-19 at +59.7 mm is outside the panel)")
    mark_events(axes[1])
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("The two sizes occur at the same M2 positions (elevation > 89.5 deg, M2 not moving during the visit)", fontsize=13)
    fig.savefig(OUT / "m2.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
