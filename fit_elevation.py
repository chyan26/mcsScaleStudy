#!/usr/bin/env python
"""Does the MCS image change more with elevation after the scale jump? Refit from raw opdb spots.

    python fetch_elevation.py    (once)
    python fit_elevation.py

Every frame is fitted on its own, pixel = f(fiducial mm), without summit transform code. In the detector frame,
with u = rotated ideal position / 238 mm:
  d = shift + rotation + scale u + e1/2 (u,-v) + e2/2 (v,u) + p (u^2,uv) + q (uv,v^2) + k (r^2 - r0^2) u
e1, e2: x/y scale difference and skew; p, q: tilt (keystone); k: radial term, defined so that scale is the
scale at r0 = 207 mm. A static error of each fiducial position (PFI frame) is solved for, common to all frames.
Elevation term: slope against cos(elevation) with a free offset for every night; errors from resampling nights.
scale_corr = scale with the measured focus effect (output/psf/through_focus_scale.csv) of M2 z removed.
dx, dy: position of the PFI centre on the detector, after removing its circle with the instrument rotator
(one cos/sin(insrot) term for all periods).
Output: output/elevation/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("output/elevation")
R, PIX, R0 = 238., .0845, 207 / 238
NAMES = ["scale", "e1", "e2", "p", "q", "k"]
PAR = ["scale", "scale_corr", "dx", "dy", "e1", "e2", "p", "q", "k", "size", "sxx", "syy"]
PERIODS = ["2023 low", "high 1", "high 2", "2026 low"]
COLOR = dict(zip(PERIODS, ["#eda100", "#1baf7a", "#2a78d6", "#eb6834"]))


def frame_fit(w, z, off):
    """w: fiducial (complex mm), z: spot (complex pixel), off: static fiducial error (complex mm)."""
    c = np.conj(w + off)
    k = np.ones(len(w), bool)
    for _ in range(3):                      # similarity, robust start
        X = np.c_[c, np.ones(len(c))]
        m, b = np.linalg.lstsq(X[k], z[k], rcond=None)[0]
        d = abs(z - m * c - b)
        k = d < max(5 * np.median(d), 1.)
    u = m / abs(m) * c / R
    x, y, n = u.real, u.imag, len(u)
    o, l, r2 = np.zeros(n), np.ones(n), abs(u)**2 - R0**2
    A = np.stack([np.r_[l, o], np.r_[o, l], np.r_[-y, x], np.r_[x, y], np.r_[x / 2, -y / 2], np.r_[y / 2, x / 2],
                  np.r_[x * x, x * y], np.r_[x * y, y * y], np.r_[r2 * x, r2 * y]], 1)
    L = R / PIX                             # pixels per unit of u
    t = np.r_[z.real, z.imag] - L * np.r_[x, y]
    for _ in range(6):
        q = np.r_[k, k]
        s = np.linalg.lstsq(A[q], t[q], rcond=None)[0]
        res = t - A @ s
        res = res[:n] + 1j * res[n:]
        new = abs(res) < max(4 * np.median(abs(res)), .5)
        if (new == k).all():
            break
        k = new
    mm = np.conj(res * abs(m) / m) * PIX    # residual back in the PFI frame, mm
    return np.r_[s[:2], s[3:] / L * 1e6], np.sqrt((abs(res[k])**2).mean()), k, mm


def fit_all(F, S):
    P = pd.read_csv("mcs_local/data/fiducial_positions.csv", comment="#").set_index("fiducialId")
    S = S[S.id.isin(P.index[(P.flag & 3) == 0]) & ~S.id.isin([93, 94])]
    S = S.assign(w=P.x_mm.reindex(S.id).to_numpy() + 1j * P.y_mm.reindex(S.id).to_numpy(), z=S.x + 1j * S.y, off=0j)
    groups = [(f, g.index.to_numpy()) for f, g in S.reset_index(drop=True).groupby("mcs_frame_id") if len(g) > 50]
    w, z, ids = S.w.to_numpy(), S.z.to_numpy(), S.id.to_numpy()
    off = pd.Series(0j, index=np.unique(ids))
    for step in range(3):
        ov, rows, rs, ri = off.loc[ids].to_numpy(), [], [], []
        for f, i in groups:
            a, rms, k, mm = frame_fit(w[i], z[i], ov[i])
            rows.append([f, *a, rms, k.sum()])
            rs.append(mm[k])
            ri.append(ids[i][k])
        d = pd.DataFrame(dict(id=np.concatenate(ri), r=np.concatenate(rs).real, i=np.concatenate(rs).imag)).groupby("id").median()
        off = off.add(d.r + 1j * d.i, fill_value=0)
    T = pd.DataFrame(rows, columns=["mcs_frame_id", "dx", "dy", *NAMES, "rms_pix", "n"])
    m = S.groupby("mcs_frame_id")[["sxx", "syy", "sxy", "peak"]].median()
    m["size"] = np.sqrt((m.sxx + m.syy) / 2)
    return F.merge(T, on="mcs_frame_id").merge(m, on="mcs_frame_id", how="left")


def slope(d, c, rng, n=1000):
    """Slope of c against cos(elevation) within nights; 95 % interval from resampled nights; scatter about it."""
    d = d[d[c].notna() & (d.altitude < 88)]
    d = d[d.groupby("night").altitude.transform(np.ptp) > 10]
    x = np.cos(np.radians(d.altitude))
    dx, dy = x - x.groupby(d.night).transform("mean"), d[c] - d.groupby("night")[c].transform("mean")
    for _ in range(3):
        b = (dx * dy).sum() / (dx**2).sum()
        e = dy - b * dx
        k = abs(e) < 5 * 1.4826 * np.median(abs(e))
        dx, dy = dx[k], dy[k]
    g = pd.DataFrame(dict(n=d.night.loc[dx.index], a=dx * dy, b=dx**2)).groupby("n").sum().to_numpy()
    s = g[rng.integers(0, len(g), (n, len(g)))].sum(1)
    return b, *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]), 1.4826 * np.median(abs(dy - b * dx)), len(dx), len(g)


def remove_rotator(T):
    """Subtract the circle of the PFI centre with insrot; fitted within nights, elevation slope free in every period."""
    d = T[(T.altitude < 88) & (T.rms_pix < 1.5) & (T.n > 50)]
    c = lambda q: np.c_[np.cos(np.radians(q.insrot)), np.sin(np.radians(q.insrot))]
    X = np.c_[c(d), np.stack([np.cos(np.radians(d.altitude)) * (d.period == p) for p in PERIODS], 1)]
    inside = lambda a: a - pd.DataFrame(a, index=d.index).groupby(d.night).transform("mean").to_numpy()
    X, y = inside(X), inside(d[["dx", "dy"]].to_numpy())
    k = np.ones(len(X), bool)
    for _ in range(4):
        b = np.linalg.lstsq(X[k], y[k], rcond=None)[0]
        e = np.hypot(*(y - X @ b).T)
        k = e < 5 * np.median(e)
    print("rotator circle [pixel], rows cos, sin; columns x, y:", b[:2].round(2).tolist())
    T[["dx", "dy"]] -= c(T) @ b[:2]
    return T


def jump(T, c, rng, bins=(28, 35, 45, 55, 65, 75, 91)):
    """after (2026 low) minus before (high 2) per elevation bin; medians of nightly medians, nights resampled."""
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        g = T[(T.altitude > a) & (T.altitude <= b)]
        v = [g[g.period == p].groupby("night")[c].median().to_numpy() for p in ("high 2", "2026 low")]
        s = [np.median(rng.choice(x, (2000, len(x))), 1) for x in v]
        rows.append((f"{a}-{b}", (a + b) / 2, np.median(v[1]) - np.median(v[0]), *np.percentile(s[1] - s[0], [2.5, 97.5]), len(v[1])))
    return pd.DataFrame(rows, columns=["elevation", "mid", "jump", "lo", "hi", "nights_after"])


def returns(T, c):
    """Same night, same elevation (< 3 deg): change of c when the telescope moved > 20 deg away in between, or stayed < 5 deg."""
    out = {True: [], False: []}
    for _, g in T.sort_values("taken_at").groupby("night"):
        a, v, h = g.altitude.to_numpy(), g[c].to_numpy(), g.taken_at.to_numpy()
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if abs(a[i] - a[j]) < 3 and (h[j] - h[i]) / np.timedelta64(1, "h") < 6:
                    far = abs(a[i:j + 1] - a[i]).max()
                    if far > 20 or far < 5:
                        out[far > 20].append(v[j] - v[i])
    return {k: (len(x), np.median(x), 1.4826 * np.median(abs(np.array(x) - np.median(x)))) if len(x) > 5 else (len(x), np.nan, np.nan)
            for k, x in out.items()}


def figure(T, Q, J, Mo):
    """Scale is drawn in 1e-3, the unit of dscale; the CSV files keep ppm."""
    span = T.groupby("period").taken_at.agg(["min", "max"])
    label = {p: f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for p, a, b in span.itertuples()}
    fig, ax = plt.subplots(3, 2, figsize=(14, 14), layout="constrained")
    a = ax[0, 0]
    a.errorbar(J.mid, J.jump / 1e3, yerr=[(J.jump - J.lo) / 1e3, (J.hi - J.jump) / 1e3], fmt="o", color="#0b0b0b", ms=8, mec="w")
    a.set(ylim=(0, 3.4), ylabel="change of image scale [$10^{-3}$]",
          title=f"Scale jump at each elevation:\n({label['2026 low']}) minus ({label['high 2']})")
    def trend(a, c, yl, ti, unit=1.):
        mid = [31.5, 40, 50, 60, 70]
        d = T[T.altitude < 88].copy()
        d["b"] = pd.cut(d.altitude, [28, 35, 45, 55, 65, 75], labels=mid).astype(float)
        d = d[d.b.notna()]
        for p in PERIODS[1:]:
            g = d[d.period == p]
            r = Q[(Q.period == p) & (Q.par == c)].iloc[0]
            x = np.cos(np.radians(g.altitude))
            y = g[c] - (g.groupby("night")[c].transform("mean") - r.slope * (x.groupby(g.night).transform("mean") - np.cos(np.radians(60))))
            y = y[g.groupby("night").altitude.transform(np.ptp) > 10]
            q = y.groupby(g.b.loc[y.index])
            a.errorbar(q.median().index, q.median() * unit, yerr=1.4826 * unit * q.apply(lambda v: np.median(abs(v - v.median()))), fmt="o", color=COLOR[p],
                       ms=8, mec="w", elinewidth=1, label=label[p])
            h = np.linspace(29, 76)
            a.plot(h, unit * r.slope * (np.cos(np.radians(h)) - np.cos(np.radians(60))), color=COLOR[p], lw=2)
        a.set(ylabel=yl, title=ti)
        a.legend(frameon=False)
    trend(ax[0, 1], "scale", "scale relative to elevation 60 [$10^{-3}$]", "Scale against elevation, same night (bars: scatter of frames)", 1e-3)
    trend(ax[1, 0], "dx", "relative to elevation 60 [pixel]", "Image position x against elevation, same night")
    trend(ax[1, 1], "dy", "relative to elevation 60 [pixel]", "Image position y against elevation, same night")
    for a in ax[1]:
        a.set_ylim(-25, 15)
    a = ax[2, 0]
    for p in PERIODS[1:]:
        v = np.array([Q[(Q.period == p) & (Q.par == c)].slope.iloc[0] for c in ("dx", "dy")])
        h = np.array([30, 45, 60, 75])
        q = v[:, None] * (np.cos(np.radians(h)) - .5)
        a.plot(*q, "-o", color=COLOR[p], lw=2, ms=8, mec="w", label=label[p])
        if p != "high 1":
            for t, x, y in zip(h, *q):
                left = p == "high 2"
                a.annotate(f"{t}", (x, y), xytext=(-9 if left else 9, -3), textcoords="offset points", ha="right" if left else "left")
    a.set(aspect="equal", xlim=(-20, 25), ylim=(-20, 14), xlabel="x [pixel]", ylabel="y [pixel]",
          title="Fitted path of the image centre (numbers: elevation; elevation 60 at 0, 0)")
    a.legend(frameon=False, loc="lower left")
    a = ax[2, 1]
    for p in PERIODS:
        for c, mk in (("dx", "s"), ("dy", "o")):
            g = Mo[(Mo.period == p) & (Mo.par == c)]
            a.errorbar(pd.to_datetime(g.month) + pd.Timedelta(days=14), g.slope, yerr=[g.slope - g.lo, g.hi - g.slope], fmt=mk,
                       color=COLOR[p], ms=8, mec="w", label=label[p] if c == "dy" else None)
    for c, y in (("x", 27), ("y", -22)):
        a.text(pd.Timestamp("2025-03-01"), y, f"{c} ({'squares' if c == 'x' else 'circles'})", ha="center")
    a.axhline(0, color="#0b0b0b", lw=.8)
    a.set(ylim=(-90, 35), ylabel="slope [pixel per unit cos(elevation)]", title="Slope of x and y position, month by month")
    a.legend(frameon=False, loc="lower left", ncols=2)
    a.tick_params(axis="x", rotation=30)
    for a in ax.flat:
        a.title.set_fontsize(11)
        a.grid(color="#e1e0d9", lw=.6)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[:2].flat:
        a.set_xlabel("elevation [deg]")
    fig.savefig(OUT / "elevation.png", dpi=85)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv("opdb/elevation_frames.csv", parse_dates=["taken_at"])
    T = fit_all(F, pd.read_csv("opdb/elevation_spots.csv.gz"))
    T["night"] = (T.taken_at - pd.Timedelta(hours=12)).dt.date
    f = pd.read_csv("output/psf/through_focus_scale.csv")
    T.loc[T.m2_pos3.abs() < .1, "m2_pos3"] = np.nan       # no reading
    T["scale_corr"] = T.scale - np.polyfit(f.m2off3, f.scale_ppm, 1)[0] * (T.m2_pos3 - 5.)
    T = remove_rotator(T)
    T.to_csv(OUT / "frames.csv", index=False)
    print(T.groupby("period")[["rms_pix", "n", "scale", "m2_pos3"]].median())
    T = T[(T.rms_pix < 1.5) & (T.n > 50)]
    rng = np.random.default_rng(1)
    rows = [dict(period=p, par=c, **dict(zip(["slope", "lo", "hi", "scatter", "frames", "nights"], slope(T[T.period == p], c, rng))))
            for c in PAR for p in PERIODS if T[T.period == p][c].notna().sum() > 60]
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / "slopes.csv", index=False)
    pd.set_option("display.width", 200)
    print(Q.round(2).to_string())
    for c in ("scale", "scale_corr"):
        J = jump(T, c, rng)
        J.to_csv(OUT / f"jump_{c}.csv", index=False)
        print(f"\njump of {c} [ppm]\n" + J.round(0).to_string(index=False))
    Mo = pd.DataFrame([dict(period=p, month=str(m), par=c, **dict(zip(["slope", "lo", "hi", "scatter", "frames", "nights"], slope(g, c, rng))))
                       for (p, m), g in T[T.altitude < 88].groupby(["period", T.taken_at.dt.to_period("M")])
                       if (g.groupby("night").altitude.agg(np.ptp) > 10).sum() >= 3 for c in ("dx", "dy")])
    Mo.to_csv(OUT / "xy_slope_by_month.csv", index=False)
    print("\nslope of dx, dy by month\n" + Mo.round(1).to_string(index=False))
    print("\nreturn to the same elevation in one night: (pairs, median change, scatter); True = moved > 20 deg in between")
    for c in ("scale", "dy", "dx"):
        for p in PERIODS[1:]:
            print(c, p, {k: tuple(np.round(v, 2).tolist()) for k, v in returns(T[T.period == p], c).items()})
    figure(T, Q, pd.read_csv(OUT / "jump_scale.csv"), Mo)


if __name__ == "__main__":
    main()
