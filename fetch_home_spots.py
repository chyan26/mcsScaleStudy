#!/usr/bin/env python
"""Fetch the spots of Canon home images without FITS files from opdb (read-only, through ssh):
27 of 2021-09 to 2022-12, 12 of 2023-04 to 07 and 13 of 2026-12.

    python fetch_home_spots.py      (needed once)

Output: opdb/home_spots/PFSC<frame>.csv, one file per image: x, y [pixel], date_ut, altitude, insrot.

How the 2021 and 2022 images were chosen (never by their scale): the first home image of each night, altitude > 89.9,
|insrot| < 0.05, 14 visits per day looked at, M2 steady at m2_pos3 = 2 to 6.5 mm
(tel_status), not one of the through-focus visits 78181 to 78193. The camera number is not recorded for 2021-09.

How the 2026-12 images were chosen (never by their scale): one exposure in the visit, altitude > 89.9, |insrot| < 0.01,
cobras at home (spots within 0.4 pixel of the usual pattern), M2 in the normal position (tel_status m2_off3 = 3.2,
which leaves out 4 images of 2026-12-18 04:23 to 06:06 HST), and at least 1.5 hours apart. opdb ended at 2026-12-20 05:56 HST.
"""
import pandas as pd

from fetch_elevation import sql
from frames import OPDB

EARLY = [6831900, 6843000, 6853500, 6865600, 6873700, 7009900, 7040900, 7584700, 7621400, 7670000, 7706800, 7718000,
         7739700, 7819600, 7830600, 7950200, 7973200, 7977300, 8024300, 8029900, 8194800, 8218700, 8243900,
         8274500, 8310200, 8312100, 8412700]
BEFORE = [9106300, 9129100, 9140700, 9165800, 9195600, 9234200, 9256700, 9325300, 9691500, 9700100, 9703500, 9759800]
RETURNED = [15781300, 15784200, 15811100, 15819000, 15831300, 15840000, 15844700,
            15849400, 15854800, 15860200, 15864600, 15867700, 15876800]
FRAMES = EARLY + BEFORE + RETURNED


def main():
    e = sql(f"copy (select mcs_frame_id, taken_at, altitude, insrot from mcs_exposure where mcs_frame_id in "
            f"({','.join(map(str, FRAMES))})) to stdout csv header;").set_index("mcs_frame_id").loc[FRAMES]
    s = sql(f"copy (select mcs_frame_id, spot_id, mcs_center_x_pix x, mcs_center_y_pix y from mcs_data where mcs_frame_id in "
            f"({','.join(map(str, FRAMES))}) and spot_id > 0 order by 1, 2) to stdout csv header;")
    OPDB.mkdir(parents=True, exist_ok=True)
    for i, g in s.groupby("mcs_frame_id"):
        when = pd.Timestamp(e.taken_at[i]) + pd.Timedelta("10h")        # opdb is HST, the FITS headers are UT
        g[["x", "y"]].assign(date_ut=str(when)[:19], altitude=e.altitude[i], insrot=e.insrot[i]).to_csv(OPDB / f"PFSC{i:08d}.csv", index=False)
        print(i, when, len(g), "spots")


if __name__ == "__main__":
    main()
