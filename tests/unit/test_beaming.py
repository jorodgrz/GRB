"""Beaming correction: intrinsic rate to observable rate.

Smoke-level invariants on ``beamed_rate``, ``beamed_rate_mixed`` and the
project's per-class ``CLASS_THETA_J`` table, which Section 3.5 of
``grb_main.ipynb`` uses to put the model curve on the Swift-BAT axis.

The literature anchors for ``CLASS_THETA_J`` and the Fong+ 2015 beaming
factors live in ``tests/anchors/test_literature_anchors.py``; this file pins
the round-trip relations.

References: Rouco Escorial et al. (2023), ApJ 959, 13; Fong et al. (2015), ApJ 815, 102.
"""

from __future__ import annotations

import numpy as np
import pytest

from grb_rates import CLASS_THETA_J, beamed_rate


def test_beamed_rate_zero_opening_angle_is_zero():
    assert beamed_rate(100.0, 0.0) == pytest.approx(0.0, abs=1e-12)


def test_beamed_rate_round_trip_for_sbgrb_fiducial():
    R_int = 100.0
    theta = CLASS_THETA_J["sbGRB"]["fid"]
    R_obs = beamed_rate(R_int, theta)
    f_beam = 1.0 - np.cos(np.radians(theta))
    assert R_obs == pytest.approx(R_int * f_beam, rel=1e-12)


def test_class_theta_j_lo_fid_hi_ordered():
    """Bands are ordered ``lo <= fid <= hi`` for both classes."""
    for cls_name in ("sbGRB", "lbGRB"):
        band = CLASS_THETA_J[cls_name]
        assert band["lo"] <= band["fid"] <= band["hi"], (cls_name, band)


def test_mean_beaming_angle_undoes_the_detection_bias():
    """Draw jets, detect each with probability f_b, and recover the mean f_b of
    all jets from the detected ones.  The plain mean overshoots by a factor 2."""
    from grb_rates import mean_beaming_angle

    rng = np.random.default_rng(3)
    theta = np.exp(rng.normal(np.log(6.0), 0.8, 2_000_000))
    theta = theta[theta < 60.0]
    f_b = 1.0 - np.cos(np.radians(theta))
    seen = rng.random(theta.size) < f_b
    truth = np.degrees(np.arccos(1.0 - f_b.mean()))
    assert mean_beaming_angle(theta[seen]) == pytest.approx(truth, rel=0.03)
    plain = np.degrees(np.arccos(1.0 - f_b[seen].mean()))
    assert plain > 2.0 * truth


def test_mean_beaming_angle_edge_cases():
    from grb_rates import mean_beaming_angle

    assert mean_beaming_angle([7.0, 7.0, 7.0]) == pytest.approx(7.0, rel=1e-12)
    with pytest.raises(ValueError):
        mean_beaming_angle([5.0, 0.0])


def test_jet_angle_to_match_inverts_beamed_rate():
    from grb_rates import jet_angle_to_match

    assert jet_angle_to_match(beamed_rate(40.0, 12.3), 40.0) == pytest.approx(12.3, rel=1e-10)
    # Even an isotropic burst cannot lift the observed rate above the intrinsic one.
    assert np.isnan(jet_angle_to_match(2.0, 1.0))
    assert jet_angle_to_match(1.0, 1.0) == pytest.approx(90.0)
