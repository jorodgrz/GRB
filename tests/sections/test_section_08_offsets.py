"""Section 8 of grb_main.ipynb: Physical Host-Galaxy Offset Distributions.

Smoke-level invariants on the Hernquist (1990) potential helpers and
the per-class weighted offset CDF that the figure plots.

End-to-end real-data offset KS tests live in
``tests/integration/test_notebook_output_vs_literature.py::test_offset_cdf_ks_pvalue_lbgrb_above_threshold``;
this section file is the thin synthetic wrapper.

Reference: Hernquist (1990), ApJ 356, 359; Fong and Berger (2013),
ApJ 776, 18; Fong et al. (2015), ApJ 815, 102.
"""

from __future__ import annotations

import numpy as np

from grb_offsets import (
    KPC_CM,
    MSUN_G,
    HostPotential,
    hernquist_scale_radius,
    total_potential,
)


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
