#!/usr/bin/env python
"""Fetch raw fiducial spots from opdb (read-only, through ssh shell-ics) for the elevation study.

    python fetch_elevation.py

One frame per visit (the last one). Period after the jump: all visits. Before: up to 250 visits per
elevation bin and period. Output: opdb/elevation_frames.csv, opdb/elevation_spots.csv.gz
"""
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

# "2026 low" ends with the last image known to be in that state (2026-11-26 06:29 HST); the scale returned before 2026-12-17 19:02
PERIODS = {"2023 low": ("2023-03-01", "2023-11-01"), "high 1": ("2023-12-01", "2025-08-01"),
           "high 2": ("2025-08-01", "2026-08-01"), "2026 low": ("2026-08-15", "2026-11-26 12:00"),
           "returned": ("2026-12-10", "2027-01-01")}
BINS = [28, 35, 45, 55, 65, 75, 88, 91]


def sql(text):
    cmd = ["ssh", "-o", "BatchMode=yes", "chyan@shell-ics", "PGOPTIONS='-c default_transaction_read_only=on "
           "-c statement_timeout=100000' psql -w -X -q -v ON_ERROR_STOP=1 -h db-ics -U pfs -d opdb"]
    r = subprocess.run(cmd, input=text, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return pd.read_csv(io.StringIO(r.stdout))


def main():
    e = pd.read_csv("opdb/mcs_exposure.csv", parse_dates=["taken_at"], low_memory=False)
    t = pd.read_csv("opdb/mcs_pfi_transformation.csv")
    e = e.merge(t[t.dscale.notna()][["mcs_frame_id"]], on="mcs_frame_id")
    e = e[e.mcs_camera_id == 0]             # the Canon camera
    e["period"] = ""
    for k, (a, b) in PERIODS.items():
        e.loc[(e.taken_at >= a) & (e.taken_at < b), "period"] = k
    e = e[(e.period != "") & e.altitude.between(28, 91) & (e.mcs_frame_id > 0)].sort_values("mcs_frame_id")
    e = e.drop_duplicates("pfs_visit_id", keep="last")
    e["bin"] = pd.cut(e.altitude, BINS, labels=False)
    e = pd.concat([g if p == "2026 low" and b < 6 else g.sample(min(len(g), 250), random_state=1)
                   for (p, b), g in e.groupby(["period", "bin"])]).sort_values("mcs_frame_id")
    print(e.groupby(["period", "bin"]).size().unstack())
    ids = e.mcs_frame_id.tolist()

    def part(c):
        v = ",".join(f"({x})" for x in c)
        return sql(f"""set enable_hashjoin=off; set enable_mergejoin=off; set enable_seqscan=off;
copy (select d.mcs_frame_id,f.fiducial_fiber_id id,d.mcs_center_x_pix x,d.mcs_center_y_pix y,d.mcs_second_moment_x_pix sxx,
d.mcs_second_moment_y_pix syy,d.mcs_second_moment_xy_pix sxy,d.peakvalue peak,f.match_mask from (values {v}) v(v)
join fiducial_fiber_match f on f.pfs_visit_id=v.v/100 and f.iteration=v.v%100
join mcs_data d on d.mcs_frame_id=v.v and d.spot_id=f.spot_id where f.spot_id>=0) to stdout csv header;""")

    with ThreadPoolExecutor(3) as pool:
        s = pd.concat(pool.map(part, [ids[i:i + 100] for i in range(0, len(ids), 100)]))
    s.to_csv("opdb/elevation_spots.csv.gz", index=False)
    lo, hi = int(e.pfs_visit_id.min()), int(e.pfs_visit_id.max())
    m = sql(f"copy (select pfs_visit_id,avg(m2_pos3) m2_pos3,avg(m2_off3) m2_off3 from tel_status where pfs_visit_id between {lo} and {hi} "
            "and m2_pos3 between -50 and 50 group by 1) to stdout csv header;")
    e = e.merge(m, on="pfs_visit_id", how="left")
    e[["mcs_frame_id", "pfs_visit_id", "taken_at", "period", "altitude", "azimuth", "insrot", "mcs_exptime", "mcs_m1_temperature",
       "dome_temperature", "m2_pos3", "m2_off3"]].to_csv("opdb/elevation_frames.csv", index=False)
    print(len(e), "frames", s.mcs_frame_id.nunique(), "with spots", len(s), "spots; m2_pos3 known", e.m2_pos3.notna().sum())


if __name__ == "__main__":
    main()
