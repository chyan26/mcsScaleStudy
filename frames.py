"""The images of parts A and C: FITS files, and spots from opdb where there are no FITS files
(before the collision, and after the scale returned in 2026-12).

The opdb spots are the same numbers as the SPOTS table of the FITS files (checked on 8 images: < 0.0003 pixel).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

HOME = Path("MCSimage/Home_past")
OPDB = Path("opdb/home_spots")          # made by fetch_home_spots.py
COLLISION = "2023-12-04"                # limits of the periods (UT)
REPAIR = "2024-01-13", "2024-01-19"     # 01-13 to the end of 01-18
JUMP = "2026-08-15"                     # the scale changed between 2026-07-24 and 08-31
RETURN = "2026-12-10"                   # and back between 2026-11-26 and 12-17


def image_files():
    return sorted([*OPDB.glob("PFSC*.csv"), *HOME.glob("*.fits")], key=lambda p: p.stem)


def find_file(name):
    return next(p for p in image_files() if p.stem == name)


def read(path):
    """Header values and spot positions [pixel]; date is UT. Values not known in opdb are NaN."""
    if path.suffix == ".csv":
        s = pd.read_csv(path)
        a = s.iloc[0]
        return dict(file=path.stem, date=a.date_ut, altitude=float(a.altitude), insrot=float(a.insrot), m2off3=np.nan,
                    mirror_temp=np.nan, x=s.x.to_numpy(float), y=s.y.to_numpy(float))
    with fits.open(path) as h:
        a, s = h[0].header, h["SPOTS"].data
        return dict(file=path.stem, date=f"{a['DATE-OBS']} {a['UT-STR'][:8]}", altitude=float(a["ALTITUDE"]), insrot=float(a["INSROT"]),
                    m2off3=a["W_M2OFF3"], mirror_temp=a["W_MCM1T"], x=s["x"].astype(float), y=s["y"].astype(float))
