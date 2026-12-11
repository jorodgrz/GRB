"""
Quantities every methods section shares: the cosmology, solar metallicity and
the maximum NS mass.

Cosmology
---------
One cosmology everywhere: ``COSMOLOGY``, the astropy ``Planck15`` instance
(H0 = 67.74 km/s/Mpc; Om0 = 0.3075 in baryons and cold dark matter plus one
0.06 eV neutrino, 0.3089 in total, the value IllustrisTNG ran with; radiation
included).  COMPAS ``FastCosmicIntegration`` defaults to Planck18, so every
call into it is handed ``COSMOLOGY`` explicitly; look-back times, angular
scales and the halo critical density read the same object.

``M_TOV`` sets both the cold-stability cut of the populations
(``grb_population``) and every BNS class edge (``grb_classification``), so an
EOS sweep moves the two together.
"""

import numpy as np
from astropy.cosmology import Planck15

# ---------------------------------------------------------------------------
# Cosmology
# ---------------------------------------------------------------------------
COSMOLOGY = Planck15
"""The project cosmology (see the module docstring).  Pass it to COMPAS
``calculate_redshift_related_params(cosmology=COSMOLOGY)`` and use its methods
for any distance or time, so nothing re-derives a cosmology from constants."""

# Solar metallicity, Asplund et al. (2009) bulk (protosolar) Z; their present-day
# photospheric value is 0.0134 (Sec. 3.12, Table 4).  Only ever used to
# put a metallicity axis in Z/Zsun; no COMPAS quantity depends on it.
Z_SUN = 0.0142


# ---------------------------------------------------------------------------
# Maximum NS mass
# ---------------------------------------------------------------------------
M_TOV = 2.2
"""Maximum non-rotating NS mass [Msun].  Raaijmakers et al. (2021,
arXiv:2105.06981, v2), Table 2, "Combined with" column (NICER + GW + KN),
medians with 95% credible intervals: 2.23 +0.14/-0.23 (PP), 2.11 +0.29/-0.16
(CS).  2.2 sits between the two medians; the rounding is ours."""


def lookback_time_Gyr(z):
    """Look-back time [Gyr] in the project cosmology."""
    return COSMOLOGY.lookback_time(np.asarray(z, dtype=float)).to_value("Gyr")
