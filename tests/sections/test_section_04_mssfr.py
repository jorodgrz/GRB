"""Section 4 of grb_main.ipynb: Cosmic Integration / MSSFR Grid Setup.

Smoke-level invariants on the project fiducial MSSFR (Levina+ 2026 TNG100-1)
delivered through ``compas_python_utils.cosmic_integration.FastCosmicIntegration``.

Reference: Levina et al. (2026), arXiv:2601.20202, Eq. (3-6) and Table 1.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.requires_compas
@pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 2.0])
def test_levina_dPdlogZ_normalises_at_redshift(z):
    """FCI ``find_metallicity_distribution`` integrates to ~1 across a wide
    Z window for the Levina+ 2026 TNG100-1 parameters."""
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_metallicity_distribution,
    )

    from grb_rates import (
        MSSFR_PARAMS_LEVINA26_TNG100,
        check_dPdlogZ_normalization,
    )

    redshifts = np.array([z])
    dPdlogZ, mets, _ = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(1e-4),
        max_logZ_COMPAS=np.log(0.03),
        **MSSFR_PARAMS_LEVINA26_TNG100,
    )
    norm = check_dPdlogZ_normalization(dPdlogZ, mets, rtol=0.05)
    assert np.all(np.isfinite(norm))
