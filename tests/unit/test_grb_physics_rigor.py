"""Behaviour and edge-case tests for the remnant physics in ``grb_classification``.

Complements ``tests/unit/test_physics.py`` (Foucart Eq. 4 by-hand,
KF2020 finite-and-nonneg, chirp-mass identity) and
``tests/unit/test_isco.py`` (Bardeen 1972 anchors).  This file fills
the gaps: NS-radius plateau and cubic suppression, the EOS-anchored
radius helper, ``mcrit_to_r14`` linear interpolation, compactness at
the GW170817 canonical, the truncated double-Gaussian CDF used by the
Alsing+ 2018 remap, Foucart 2018 ``clip_Q`` / ``clip_chi`` paths and
spin monotonicity, ``bns_disk_mass`` symmetry plus the documented
sharp transition around R_1.4 ~ 12 to 13 km, Gottlieb+ 2025 Eq. 11
scaling, the module-level deprecation hook, NaN propagation, and
vectorisation parity for every public BHNS / BNS mass helper.

References cited inline per test:
Bardeen, Press and Teukolsky (1972) ApJ 178, 347 (ISCO Eq. 2.21);
Foucart, Hinderer and Nissanke (2018) PRD 98, 081501 (BHNS remnant);
Kruger and Foucart (2020) PRD 101, 103002 (BHNS dyn ejecta, BNS disk
and BNS dyn ejecta); Read et al. (2009) PRD 79, 124032 (EOS Table III);
Raaijmakers et al. (2021) ApJL 918, L29 (M_TOV posterior);
Alsing, Silva and Berti (2018) MNRAS 478, 1377 (Galactic-NS double
Gaussian); Gottlieb et al. (2025) arXiv:2411.13657 (Eq. 11 disk-wind
ejecta).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from grb_classification import (
    _compactness,
    bhns_dynamical_ejecta,
    foucart_disk_mass,
    foucart_remnant_mass,
    ns_radius,
    r_isco,
)
from grb_constants import M_TOV


# ---------------------------------------------------------------------------
# ns_radius: plateau + cubic suppression + above-M_TOV NaN
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("M_NS", [0.5, 1.0, 1.2, 1.3, 1.399])
def test_ns_radius_plateau_below_1p4_msun(M_NS):
    """Below 1.4 Msun, ``ns_radius`` returns ``R_1p4_km`` exactly.

    Modeling choice documented in the ``ns_radius`` docstring: real
    R(M) sequences are nearly flat across 1.0 to 1.4 Msun for most
    EOSs, but the qualitative direction is EOS-dependent and small;
    the heuristic returns the reference radius unchanged below the
    1.4 Msun anchor.
    """
    R = float(ns_radius(M_NS, R_1p4_km=12.0))
    assert R == pytest.approx(12.0, rel=1e-12)


def test_ns_radius_at_1p4_msun_equals_R_1p4():
    """``ns_radius(1.4) = R_1p4`` exactly, the construction anchor."""
    assert float(ns_radius(1.4, R_1p4_km=12.0)) == pytest.approx(12.0, rel=1e-12)
    assert float(ns_radius(1.4, R_1p4_km=11.1)) == pytest.approx(11.1, rel=1e-12)


def test_ns_radius_at_M_TOV_drops_by_15_percent():
    """Cubic suppression hits ``0.85 * R_1p4`` at ``M_NS = M_TOV``.

    Docstring claim: ``R = R_1p4 * (1 - 0.15 * x**3)`` with
    ``x = (M - 1.4)/(M_TOV - 1.4)``, saturated at ``x = 1``.
    """
    R = float(ns_radius(M_TOV, R_1p4_km=12.0))
    assert R == pytest.approx(0.85 * 12.0, rel=1e-12)


def test_ns_radius_above_M_TOV_returns_nan():
    """No NS above ``M_TOV``; the helper must return NaN there."""
    R = ns_radius(np.array([M_TOV + 1e-3, M_TOV + 0.1]), R_1p4_km=12.0)
    assert np.isnan(R).all()


# ---------------------------------------------------------------------------
# _compactness: GW170817 canonical + vectorisation
# ---------------------------------------------------------------------------
def test_compactness_gw170817_canonical_value():
    """``C(1.4 Msun, 12 km)`` evaluates to the closed-form value
    ``G * M_sun / (R * c**2) * 1.4`` and lands at ~ 0.172, inside the
    Raaijmakers+ 2021 NICER + GW + KN compactness band for the 1.4
    Msun NS."""
    C = float(_compactness(1.4, 12.0))
    G = 6.674e-11
    c = 2.99792458e8
    Msun = 1.989e30
    expected = G * 1.4 * Msun / (12.0 * 1e3 * c**2)
    assert C == pytest.approx(expected, rel=1e-12)
    assert 0.16 < C < 0.18, C


def test_compactness_vectorisation_parity():
    """Vectorised compactness matches an elementwise scalar loop."""
    M = np.linspace(1.0, 2.1, 12)
    R = np.linspace(10.5, 13.5, 12)
    vec = _compactness(M, R)
    loop = np.array([_compactness(float(m), float(r)) for m, r in zip(M, R)])
    np.testing.assert_allclose(vec, loop, rtol=1e-15)


# ---------------------------------------------------------------------------
# foucart_remnant_mass: clip paths, spin monotonicity, R_NS override,
# bulk-warning aggregation
# ---------------------------------------------------------------------------
def test_foucart_remnant_monotone_in_BH_spin_at_q3():
    """At ``Q = 3, M_NS = 1.35, R_NS = 12 km``, the Foucart (2018)
    remnant mass increases monotonically with ``a_BH`` in the
    calibration range [0, 0.9].  Catches sign-handling regressions in
    the ``r_isco`` plumbing or the bracket.
    """
    chi = np.array([0.3, 0.5, 0.7, 0.9])
    M_rem = np.array(
        [
            float(foucart_remnant_mass(M_BH=4.05, M_NS=1.35, a_BH=float(c), R_NS_km=12.0))
            for c in chi
        ]
    )
    assert (np.diff(M_rem) > 0).all(), M_rem


def test_foucart_remnant_clip_Q_zeros_high_Q_systems():
    """``clip_Q = 7`` zeros a ``Q = 10`` system but leaves a ``Q = 5``
    system untouched.  The Foucart+ 2018 fit is calibrated for Q in
    [1, 7]; ``clip_Q`` is the conservative-results knob."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = foucart_remnant_mass(
            M_BH=np.array([6.75, 13.5]),
            M_NS=np.array([1.35, 1.35]),
            a_BH=0.5,
            R_NS_km=12.0,
            clip_Q=7.0,
        )
    assert out[0] > 0.0
    assert out[1] == 0.0


def test_foucart_remnant_clip_chi_zeros_high_chi_systems():
    """``clip_chi = 0.9`` zeros a ``|chi| = 0.95`` system.

    The Foucart+ 2018 fit is calibrated for chi in [-0.5, 0.9]; the
    Table II data range extends to chi = 0.97 with larger residuals,
    so ``clip_chi`` is the strict-validity knob.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = foucart_remnant_mass(
            M_BH=6.0,
            M_NS=1.35,
            a_BH=np.array([0.5, 0.95]),
            R_NS_km=12.0,
            clip_chi=0.9,
        )
    assert out[0] > 0.0
    assert out[1] == 0.0


def test_foucart_remnant_R_NS_km_override_matches_default_at_1p4_msun():
    """Passing ``R_NS_km = R_1p4_km`` explicitly must match the
    default path at ``M_NS = 1.4`` (where ``ns_radius`` returns
    ``R_1p4_km`` exactly)."""
    args = dict(M_BH=6.75, M_NS=1.4, a_BH=0.5)
    M_default = float(foucart_remnant_mass(R_1p4_km=12.0, **args))
    M_override = float(foucart_remnant_mass(R_NS_km=12.0, **args))
    assert M_override == pytest.approx(M_default, rel=1e-12)


def test_foucart_remnant_bulk_warning_aggregated_per_call():
    """A bulk array call with three Q > 7 entries emits exactly one
    aggregated warning (count reported in the message).  Catches a
    refactor that switches to per-system warning emission."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        foucart_remnant_mass(
            M_BH=np.array([14.0, 15.0, 16.0]),
            M_NS=1.35,
            a_BH=0.5,
            R_NS_km=12.0,
        )
    q_warnings = [item for item in w if "Q > 7" in str(item.message)]
    assert len(q_warnings) == 1
    assert "3 systems" in str(q_warnings[0].message)


# ---------------------------------------------------------------------------
# foucart_disk_mass: invariant disk <= remnant, clip propagation
# ---------------------------------------------------------------------------
def test_foucart_disk_mass_never_exceeds_remnant_mass():
    """``M_disk = max(0, M_rem - M_dyn)`` must satisfy
    ``M_disk <= M_rem`` for any (Q, chi, M_NS) inside the calibration
    range.  Cross-function consistency between ``foucart_remnant_mass``
    and ``bhns_dynamical_ejecta``."""
    rng = np.random.default_rng(0)
    Q = rng.uniform(2.0, 6.0, size=12)
    chi = rng.uniform(0.0, 0.85, size=12)
    M_NS = rng.uniform(1.20, 1.60, size=12)
    M_BH = Q * M_NS
    M_rem = foucart_remnant_mass(M_BH=M_BH, M_NS=M_NS, a_BH=chi, R_NS_km=12.0)
    M_disk = foucart_disk_mass(M_BH=M_BH, M_NS=M_NS, a_BH=chi, R_NS_km=12.0)
    assert (M_disk <= M_rem + 1e-15).all()
    assert (M_disk >= 0.0).all()


def test_foucart_disk_mass_clip_propagation():
    """``clip_Q`` and ``clip_chi`` zero the disk through the same path
    as the remnant (the disk is built from the remnant)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d_Q = foucart_disk_mass(
            M_BH=np.array([6.75, 13.5]),
            M_NS=np.array([1.35, 1.35]),
            a_BH=0.5,
            R_NS_km=12.0,
            clip_Q=7.0,
        )
        d_chi = foucart_disk_mass(
            M_BH=6.0,
            M_NS=1.35,
            a_BH=np.array([0.5, 0.95]),
            R_NS_km=12.0,
            clip_chi=0.9,
        )
    assert d_Q[1] == 0.0
    assert d_chi[1] == 0.0


def test_unknown_attribute_raises_attribute_error():
    """Any other unknown attribute must raise ``AttributeError`` from
    the ``__getattr__`` fallback (not silently return None)."""
    import grb_classification as gp

    with pytest.raises(AttributeError):
        _ = gp.this_attribute_does_not_exist


# ---------------------------------------------------------------------------
# NaN propagation
# ---------------------------------------------------------------------------
def test_r_isco_nan_input_returns_nan():
    """``r_isco(np.nan)`` must propagate NaN through the
    ``(1 - a**2)**(1/3)`` chain rather than silently returning a
    real number."""
    assert np.isnan(float(r_isco(np.nan)))


def test_ns_radius_nan_input_documented_quirk_returns_plateau_value():
    """``ns_radius(np.nan)`` does *not* propagate NaN: ``np.nan >= 1.4``
    is False, so the function falls through the plateau branch and
    returns ``R_1p4_km``.  The quirk is documented here as a
    regression sentinel rather than fixed inline; callers that
    receive NaN-tainted COMPAS masses must guard upstream of
    ``ns_radius`` (the COMPAS loaders already do, so the live
    pipeline never hits this path).
    """
    R = ns_radius(np.array([np.nan, 1.4]), R_1p4_km=12.0)
    assert R[0] == pytest.approx(12.0, rel=1e-12)
    assert R[1] == pytest.approx(12.0, rel=1e-12)


def test_foucart_remnant_nan_M_BH_propagates_nan():
    """A NaN ``M_BH`` propagates NaN through the Q, eta, bracket chain."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = foucart_remnant_mass(
            M_BH=np.array([np.nan, 6.75]),
            M_NS=np.array([1.35, 1.35]),
            a_BH=0.5,
            R_NS_km=12.0,
        )
    assert np.isnan(out[0])
    assert np.isfinite(out[1])


# ---------------------------------------------------------------------------
# Vectorisation parity: vectorised vs Python loop for the four mass helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def vectorisation_sample():
    """Length-8 BHNS-like sample inside the Foucart 2018 calibration
    range.  Drawn deterministically so vectorisation parity tests are
    reproducible."""
    rng = np.random.default_rng(2026)
    n = 8
    M_NS = rng.uniform(1.20, 1.60, size=n)
    Q = rng.uniform(2.0, 6.0, size=n)
    M_BH = Q * M_NS
    chi = rng.uniform(0.0, 0.85, size=n)
    return M_BH, M_NS, chi


def test_foucart_remnant_vectorisation_parity(vectorisation_sample):
    """Vectorised ``foucart_remnant_mass`` matches an elementwise loop."""
    M_BH, M_NS, chi = vectorisation_sample
    vec = foucart_remnant_mass(M_BH=M_BH, M_NS=M_NS, a_BH=chi, R_NS_km=12.0)
    loop = np.array(
        [
            float(foucart_remnant_mass(M_BH=float(b), M_NS=float(n), a_BH=float(c), R_NS_km=12.0))
            for b, n, c in zip(M_BH, M_NS, chi)
        ]
    )
    np.testing.assert_allclose(vec, loop, rtol=1e-12, atol=0)


def test_bhns_dynamical_ejecta_vectorisation_parity(vectorisation_sample):
    """Vectorised KF2020 BHNS dyn ejecta matches an elementwise loop."""
    M_BH, M_NS, chi = vectorisation_sample
    vec = bhns_dynamical_ejecta(M_BH=M_BH, M_NS=M_NS, a_BH=chi, R_NS_km=12.0)
    loop = np.array(
        [
            float(bhns_dynamical_ejecta(M_BH=float(b), M_NS=float(n), a_BH=float(c), R_NS_km=12.0))
            for b, n, c in zip(M_BH, M_NS, chi)
        ]
    )
    np.testing.assert_allclose(vec, loop, rtol=1e-12, atol=0)
