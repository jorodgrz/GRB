"""Section 5 of grb_main.ipynb: Physical Host-Galaxy Offset Distributions.

Smoke-level invariants on the Hernquist (1990) potential helpers and
the per-class weighted offset CDF that the figure plots.

End-to-end real-data offset KS tests live in
``tests/integration/test_notebook_output_vs_literature.py::test_offset_cdf_ks_pvalue_lbgrb_above_threshold``;
this section file is the thin synthetic wrapper.

Reference: Hernquist (1990), ApJ 356, 359; Fong and Berger (2013),
ApJ 776, 18; Fong et al. (2015), ApJ 815, 102.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from grb_offsets import (
    KPC_CM,
    MSUN_G,
    HostPotential,
    hernquist_scale_radius,
    total_potential,
)
from tests.sections._model_cache import data_path


def test_hernquist_scale_radius_positive():
    a = hernquist_scale_radius(R_e=4.0)
    assert a > 0.0


def test_hernquist_potential_is_negative_and_rises_with_radius():
    M_gal = 1e10 * MSUN_G
    a = 5.0 * KPC_CM
    r = np.array([0.5, 2.0, 10.0]) * a
    phi = total_potential(r, HostPotential(M_star=M_gal, a=a, Mc=0.0, r_s=1.0))
    assert (phi < 0.0).all(), phi
    assert phi[0] < phi[-1], "potential should rise toward zero with r"


def test_mixed_hosts_return_host_normalised_offsets():
    """``mixed_offsets_re`` is each offset over the R_e of the host it was integrated in."""
    from grb_offsets import HOST_MODELS, compute_offsets_mixed_hosts

    rng = np.random.default_rng(3)
    n = 200
    res = compute_offsets_mixed_hosts(
        rng.uniform(20.0, 300.0, n), rng.uniform(10.0, 3000.0, n), rng=np.random.default_rng(5)
    )
    assert res["mixed_offsets_re"].shape == res["mixed_offsets"].shape == res["mixed_weights"].shape
    expected = np.concatenate(
        [
            res["per_host"][name]["offsets_kpc"] / (hp["R_e"] / KPC_CM)
            for name, hp in HOST_MODELS.items()
        ]
    )
    np.testing.assert_allclose(res["mixed_offsets_re"], expected)
    # Three templates, so three distinct kpc-per-R_e ratios and no others.
    ratios = np.unique(np.round(res["mixed_offsets"] / res["mixed_offsets_re"], 6))
    np.testing.assert_allclose(ratios, sorted(hp["R_e"] / KPC_CM for hp in HOST_MODELS.values()))


@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_sgrb_median_offset_is_insensitive_to_the_core_collapse_kick():
    """Section 5.3: 6.58, 6.52 and 6.18 kpc at sigma = 265, 100 and 30 km/s.

    Most sbGRB progenitors get small natal kicks in every model, so the
    core-collapse sigma hardly moves their offsets.
    """
    pytest.importorskip("compas_python_utils")
    from grb_classification import bns_display_classes
    from grb_constants import M_TOV
    from grb_io import (
        METALLICITY_GRID,
        filter_systems,
        load_bns_with_kicks,
        verify_shared_metallicity_prior,
    )
    from grb_offsets import compute_offsets_mixed_hosts, orbits_per_system, weighted_offset_cdf
    from grb_population import cold_stable_ns_mask
    from grb_rates import (
        Z_FIRST_SF_LEVINA26,
        cosmic_sf_mass_fraction_per_grid_point,
        cosmic_z_weights,
    )

    paths = {s: data_path(f"COMPASCompactOutput_BNS_{s}.h5") for s in ("A", "M", "N")}
    bhns = data_path("COMPASCompactOutput_BHNS_A.h5")
    if not all(os.path.exists(p) for p in (*paths.values(), bhns)):
        pytest.skip("COMPAS data not available")
    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    f_cosmic = cosmic_sf_mass_fraction_per_grid_point(
        grid,
        verify_shared_metallicity_prior(paths["A"], bhns),
        max_redshift=Z_FIRST_SF_LEVINA26,
        tng_box="TNG100-1",
    )
    for suffix, expected in (("A", 6.58), ("M", 6.52), ("N", 6.18)):
        d = load_bns_with_kicks(path=paths[suffix], expected_model=suffix)
        d = filter_systems(d, cold_stable_ns_mask(d["m1"], d["m2"], m_tov=M_TOV))
        m = bns_display_classes(d["m1"], d["m2"])["sbGRB + blue KN"]
        w = cosmic_z_weights(d["weights"], d["metallicity"], grid, f_cosmic)
        res = compute_offsets_mixed_hosts(
            d["v_sys"][m],
            d["t_inspiral"][m],
            weights=w[m],
            v_sys_1_km=d["v_sys_1"][m],
            t_leg1_myr=(d["t_sn2"] - d["t_sn1"])[m],
            n_orbits=orbits_per_system(m.sum()),
        )
        x, cdf = weighted_offset_cdf(res["mixed_offsets"], res["mixed_weights"])
        assert np.interp(0.5, cdf, x) == pytest.approx(expected, abs=0.05), suffix
