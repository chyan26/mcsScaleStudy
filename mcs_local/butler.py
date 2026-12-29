"""Local stand-in for pfs.utils.butler: reads the copied files in data/. Not a copy of summit code."""
from pathlib import Path

import pandas as pd
import yaml

DATA = Path(__file__).parent / "data"


class Butler:
    def get(self, name):
        if name == "mcsBoresight":
            return yaml.full_load((DATA / "boresight.yaml").read_text())
        if name == "fiducials":
            return pd.read_csv(DATA / "fiducial_positions.csv", comment="#")
        raise KeyError(name)
