"""Summit transform code for this study. Not a copy of summit code; the copied files stay as they are.

extra_distortion2 is NEVER used here: importing the package replaces it by "no change", for every script.
It is a fixed correction (run 31, 2026-11) that contains a scale of 1 / (1 - 0.00315), so it would add
about 3000 ppm to all scales, about the size of the scale jump that is studied.
"""
from .DistortionCoefficients import Coeff


def _no_extra_distortion2(self, x, y):
    return x, y


Coeff.extra_distortion2 = _no_extra_distortion2
