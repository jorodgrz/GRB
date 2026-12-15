"""Strict literature-anchor tests for `grb_*.py` modules.

Each test pins a numerical constant or a function output to the
corresponding paper in ``literature/``.  Policy (``strict_paper``): any
in-code value that lies outside the paper-quoted central plus
uncertainty band fails this suite even when the docstring rationalizes
it.  Failures here are not regressions; they are scientific
discrepancies that should be resolved in a separate change.

Each test docstring states paper, equation or table number, and the
exact number being pinned, so the failure message is actionable.

Conventions:
- Pure-function tests; no ``data/`` access.  All run in well under one
  second per test.
- Where a paper quotes a 1-sigma band, the test asserts membership.
  Where it quotes a range (e.g. Perna et al. 2025, ``M_ls / M_TOV in
  [1.3, 1.4]``), the test asserts inclusion in that closed range.
- Where the project explicitly documents a heuristic that does not
  come from the cited paper (``K_VL_CG26 = 1.12``,
  ``MISALIGNMENT_SYSTEMATIC_FACTOR = 0.5``), the test pins the
  heuristic to the supporting-paper rationale band (e.g. Margalit and
  Metzger 2017, Kawaguchi 2015) since that is the closest thing to a
  paper-quoted bound.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────
# Raaijmakers et al. (2021) ApJL 918, L29 [literature/classification/Raaijmakers_2021.pdf]
# Combined NICER + GW + KN posterior on M_TOV.
# ─────────────────────────────────────────────────────────────────────
def test_raaijmakers_2021_M_TOV_inside_combined_posterior():
    """`M_TOV = 2.2` Msun must lie inside the Raaijmakers (2021) posterior band.

    Raaijmakers et al. (2021, arXiv:2105.06981) combined NICER X-ray
    timing of PSR J0740+6620 with GW170817 and AT2017gfo kilonova
    constraints to obtain the maximum non-rotating NS mass:

      PP (piecewise polytrope): M_TOV = 2.23 +0.14 / -0.23 Msun
      CS (speed of sound):      M_TOV = 2.11 +0.29 / -0.16 Msun

    The project's fiducial `M_TOV = 2.2` lies inside both posteriors.
    Allowed band conservative wrt the looser CS posterior: [1.95, 2.40].
    """
    from grb_constants import M_TOV

    assert 1.95 <= M_TOV <= 2.40, (
        f"M_TOV = {M_TOV} Msun is outside the Raaijmakers (2021) "
        f"NICER + GW + KN combined posterior band [1.95, 2.40] Msun "
        f"(PP 2.23 +0.14/-0.23, CS 2.11 +0.29/-0.16)."
    )


def test_ns_radius_heuristic_drops_by_15_percent_from_1p4_to_M_TOV():
    """`ns_radius(M_TOV) / ns_radius(1.4)` must equal 0.85.

    The phenomenological R(M) sequence in `ns_radius` applies a cubic
    suppression `R = R_1.4 * (1 - 0.15 * x^3)` with
    `x = (M - 1.4) / (M_TOV - 1.4)` saturated at `x = 1`, so the
    drop from the 1.4 Msun anchor to M_TOV is exactly 15 percent.
    The 0.15 amplitude is a CODE HEURISTIC, chosen to sit inside the
    Raaijmakers et al. (2021) NICER + GW + KN posterior on R(M) at the
    high-mass end.
    """
    from grb_classification import ns_radius
    from grb_constants import M_TOV

    R_anchor = float(ns_radius(1.4, R_1p4_km=12.0))
    R_top = float(ns_radius(M_TOV, R_1p4_km=12.0))
    ratio = R_top / R_anchor
    assert ratio == pytest.approx(0.85, rel=1e-12), (
        f"ns_radius R(M_TOV) / R(1.4) = {ratio} deviates from the "
        f"documented 0.15 cubic-suppression coefficient (-> 0.85)."
    )


# ─────────────────────────────────────────────────────────────────────
# Gao, Hu, Lu, Tian, Lu (2020) Front. Phys. 15, 24603
# [literature/classification/Gao_2020.pdf]
# NS baryon mass: M_b = M_g + A * M_g^2 (Gao 2020 Eq. 4), A = 0.080.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("M_g", [1.20, 1.30, 1.35, 1.40, 1.60, 1.80, 2.00])
def test_ns_baryon_mass_matches_gao_2020_eq4(M_g):
    """`ns_baryon_mass(M_g)` must equal M_g + 0.080 * M_g^2.

    Gao et al. (2020) Eq. 4 is the EOS-independent quadratic
    M_b = M_g + A * M_g^2; the best-fit A over all their EOSs for
    non-rotating NSs is 0.080 (abstract), with a residual of up to
    about 0.12 Msun. Lattimer and Prakash (2001) ApJ 550, 426
    [literature/classification/Lattimer_2001.pdf] do not give this
    coefficient: their Eq. 32 is 0.084 M^2 (after Lattimer and Yahil
    1989) and Eq. 33 is the compactness form 0.6 beta / (1 - 0.5 beta).
    """
    from grb_classification import ns_baryon_mass

    expected = M_g + 0.080 * M_g**2
    got = float(ns_baryon_mass(M_g))
    assert got == pytest.approx(expected, rel=1e-12), (
        f"ns_baryon_mass({M_g}) = {got} != Gao et al. (2020) "
        f"Eq. 4 value {M_g} + 0.080 * {M_g}^2 = {expected}.  "
        f"The 0.080 coefficient is paper-pinned; do not change without "
        f"updating the citation."
    )


# ─────────────────────────────────────────────────────────────────────
# Foucart, Hinderer and Nissanke (2018) PRD 98, 081501
# [literature/classification/Foucart_2018.pdf]
# Eq. (4) coefficients and validity ranges.
# ─────────────────────────────────────────────────────────────────────
def test_foucart_2018_simulated_range():
    """Foucart et al. (2018), the text that defines C_NS: Q in [1, 7], C_NS in [0.13, 0.182]."""
    from grb_classification import FOUCART18_C_NS, FOUCART18_Q, outside_foucart18

    assert (FOUCART18_Q, FOUCART18_C_NS) == ((1.0, 7.0), (0.13, 0.182))
    # Inside; Q = 8; C_NS = 0.185 (1.5 Msun at 12 km); C_NS = 0.123 (1.1 Msun at 13.2 km).
    got = outside_foucart18([7.0, 11.2, 7.0, 5.0], [1.4, 1.4, 1.5, 1.1], [12.0, 12.0, 12.0, 13.2])
    assert got.tolist() == [False, True, True, True]


def test_foucart_2018_eq4_coefficients_match_paper():
    """`foucart_remnant_mass` must use Eq. (6) coefficients (0.406, 0.139, 0.255, 1.761).

    Foucart, Hinderer and Nissanke (2018) PRD 98, 081501, Eq. (6) give

        (alpha, beta, gamma, delta) = (0.406, 0.139, 0.255, 1.761)

    as the rms-minimizing fit to 75 NR simulations spanning Q in [1, 7],
    chi_BH in [-0.5, 0.97], C_NS in [0.13, 0.182].  The
    `test_foucart_remnant_matches_eq4_by_hand` in `tests/unit/test_physics.py`
    already verifies the Foucart formula for one canonical input; this
    test pins the coefficients themselves by reading them from the
    function via two well-chosen probes that constrain the four
    parameters jointly (Q=2 and Q=5 at the same C_NS, chi_BH).
    """
    from grb_classification import _compactness, foucart_remnant_mass, ns_baryon_mass, r_isco

    def expected(Q, chi, M_NS, R_km, alpha=0.406, beta=0.139, gamma=0.255, delta=1.761):
        M_BH = Q * M_NS
        C_NS = float(_compactness(M_NS, R_km))
        eta = M_NS * M_BH / (M_NS + M_BH) ** 2
        R_hat = float(r_isco(chi))
        bracket = alpha * (1 - 2 * C_NS) / eta ** (1 / 3) - beta * R_hat * C_NS / eta + gamma
        M_b = float(ns_baryon_mass(M_NS))
        return max(0.0, bracket) ** delta * M_b

    M_NS = 1.35
    R_km = 12.0
    chi = 0.5
    for Q in (2.0, 5.0):
        got = float(foucart_remnant_mass(M_BH=Q * M_NS, M_NS=M_NS, a_BH=chi, R_NS_km=R_km))
        ref = expected(Q, chi, M_NS, R_km)
        assert got == pytest.approx(ref, rel=1e-10), (
            f"foucart_remnant_mass(Q={Q}, chi={chi}) drifted from "
            f"Foucart (2018) Eq. (6) coefficients (0.406, 0.139, "
            f"0.255, 1.761): got {got}, expected {ref}."
        )


def test_foucart_2018_validity_ranges_documented_warning_thresholds():
    """`foucart_remnant_mass` must warn at Q > 7 and |chi| > 0.9.

    Foucart (2018) Discussion: the average relative error in the
    remnant-mass prediction is ~15 percent for Q in [1, 7], chi_BH in
    [-0.5, 0.9], and ``M_rem <= 0.3 M_b^NS``.  The module emits a
    bulk-aggregated warning when either the Q or chi bound is
    exceeded.  The test pins the threshold values to the paper.
    """
    from grb_classification import foucart_remnant_mass

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        foucart_remnant_mass(M_BH=8.0 * 1.35, M_NS=1.35, a_BH=0.5, R_NS_km=12.0)
    assert any("Q > 7" in str(item.message) for item in w), [str(i.message) for i in w]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        foucart_remnant_mass(M_BH=5.0 * 1.35, M_NS=1.35, a_BH=0.95, R_NS_km=12.0)
    assert any("|chi_BH| > 0.9" in str(item.message) for item in w), [str(i.message) for i in w]


def test_foucart_2018_qualitative_low_Q_below_FF12():
    """Low-Q (Q ~ 1.2) Foucart 2018 prediction must be below the FF12 prediction.

    Foucart et al. (2018, text after Eq. 6): the new model predicts a substantially
    smaller `M_rem` for nearly equal-mass NSBH mergers compared to
    Foucart and Faber (2012, FF12).  The ``eta = Q/(1+Q)^2``
    substitution in Eq. (4) is what produces this; the test verifies
    the qualitative trend by comparing the Foucart 2018 model output at
    Q = 1.2 against a hand-coded FF12-style prediction (without the eta
    substitution).
    """
    from grb_classification import _compactness, foucart_remnant_mass, ns_baryon_mass, r_isco

    M_NS = 1.35
    R_km = 11.5
    chi = 0.0
    Q = 1.2
    M_BH = Q * M_NS

    new_model = float(foucart_remnant_mass(M_BH=M_BH, M_NS=M_NS, a_BH=chi, R_NS_km=R_km))

    alpha, beta, gamma, delta = 0.406, 0.139, 0.255, 1.761
    C_NS = float(_compactness(M_NS, R_km))
    R_hat = float(r_isco(chi))
    bracket_ff12 = alpha * (1 - 2 * C_NS) * Q ** (1 / 3) - beta * R_hat * C_NS * Q + gamma
    M_b = float(ns_baryon_mass(M_NS))
    ff12_style = max(0.0, bracket_ff12) ** delta * M_b

    assert new_model < ff12_style, (
        f"Foucart (2018) prediction at Q={Q}, chi={chi} ({new_model:.4f}) "
        f"is not below FF12-style prediction ({ff12_style:.4f}); the eta "
        f"substitution in Eq. (4) is supposed to suppress M_rem at low Q."
    )


# ─────────────────────────────────────────────────────────────────────
# Kruger and Foucart (2020) PRD 101, 103002 [literature/classification/Kruger_2020.pdf]
# Eqs. (4), (6), (9): BNS disk mass, BNS dyn ejecta, BHNS dyn ejecta.
# ─────────────────────────────────────────────────────────────────────
def test_kruger_foucart_2020_bhns_dyn_ejecta_eq9_coefficients_by_hand():
    """`bhns_dynamical_ejecta` must reproduce KF2020 Eq. (9) elementwise.

    Kruger and Foucart (2020) PRD 101, 103002, Eq. 9 and the text below it (BHNS fit):

        a1 = 0.007116, a2 = 0.001436, a4 = -0.02762,
        n1 = 0.8636, n2 = 1.6840.

    The disk-disrupting bracket is

        a1 * Q**n1 * (1 - 2*C_NS) / C_NS - a2 * Q**n2 * R_hat + a4

    and the unbound ejecta is `max(0, bracket) * M_b^NS`.
    """
    from grb_classification import _compactness, bhns_dynamical_ejecta, ns_baryon_mass, r_isco

    M_NS = 1.35
    M_BH = 6.75
    a_BH = 0.5
    R_km = 12.0
    Q = M_BH / M_NS
    C_NS = float(_compactness(M_NS, R_km))
    R_hat = float(r_isco(a_BH))
    M_b = float(ns_baryon_mass(M_NS))

    a1, a2, a4 = 0.007116, 0.001436, -0.02762
    n1, n2 = 0.8636, 1.6840
    bracket = a1 * Q**n1 * (1 - 2 * C_NS) / C_NS - a2 * Q**n2 * R_hat + a4
    expected = max(0.0, bracket) * M_b

    got = float(bhns_dynamical_ejecta(M_BH=M_BH, M_NS=M_NS, a_BH=a_BH, R_NS_km=R_km))
    assert got == pytest.approx(expected, rel=1e-10), (
        f"bhns_dynamical_ejecta drifted from KF2020 Eq. (9) "
        f"coefficients: got {got}, expected {expected}."
    )


# ─────────────────────────────────────────────────────────────────────
# Abbott et al. (2019) PRX 9, 031040  -- GWTC-1, GW170817; not in literature/
# Abbott et al. (2020) ApJL 892, L3   -- GW190425 [literature/classification/Abbott_2020.pdf]
# Pin `OBSERVED_GW_EVENTS` to the published low-spin 90% CL ranges and
# source-frame chirp masses so the plot annotations cannot drift from the
# discovery papers.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "name, M1_range, M2_range, Mtot_range, Mc_central, Mc_tol",
    [
        # GW170817 (GWTC-1, Abbott+ 2019 PRX 9, 031040 Table III, low-spin
        # |chi| < 0.05): m1 = 1.46 +0.12/-0.10, m2 = 1.27 +0.09/-0.09,
        # Mc (source) = 1.186 +0.001/-0.001 Msun.  Total mass 2.73 +0.04/-0.01
        # is from the properties paper (PRX 9, 011001, Table II, low-spin).
        ("GW170817", (1.36, 1.58), (1.18, 1.36), (2.72, 2.77), 1.186, 0.05),
        # GW190425 (Abbott+ 2020 ApJL 892, L3 Table 1, low-spin |chi| < 0.05):
        # m1 in [1.60, 1.87], m2 in [1.46, 1.69], Mtot = 3.3 +0.1/-0.1,
        # Mc (source) = 1.44 +0.02/-0.02 Msun.
        ("GW190425", (1.60, 1.87), (1.46, 1.69), (3.20, 3.40), 1.44, 0.05),
    ],
)
def test_observed_gw_events_in_published_bands(
    name, M1_range, M2_range, Mtot_range, Mc_central, Mc_tol
):
    """`OBSERVED_GW_EVENTS[name]` must lie inside the discovery-paper 90% CL bands.

    Each pinned (M1, M2) pair must satisfy three conditions taken from
    the discovery paper Table I / Table 1 under the low-spin prior:

      (i)   M1 inside the published primary-mass 90% range,
      (ii)  M2 inside the published secondary-mass 90% range,
      (iii) M1 + M2 inside the published total-mass 90% range,
      (iv)  source-frame chirp mass M_c = (M1 M2)^(3/5) / (M1+M2)^(1/5)
            within ``Mc_tol`` of the published source-frame value.

    The (i)-(iii) bands come straight from the tables; (iv) catches the
    case where M1 and M2 are individually inside their bands but their
    combination violates the more tightly measured chirp-mass anchor.
    """
    from grb_io import OBSERVED_GW_EVENTS

    ev = OBSERVED_GW_EVENTS[name]
    M1, M2 = float(ev["M1"]), float(ev["M2"])

    assert M1_range[0] <= M1 <= M1_range[1], (
        f"OBSERVED_GW_EVENTS[{name!r}]['M1'] = {M1} Msun is outside the "
        f"published low-spin 90% range {M1_range} Msun."
    )
    assert M2_range[0] <= M2 <= M2_range[1], (
        f"OBSERVED_GW_EVENTS[{name!r}]['M2'] = {M2} Msun is outside the "
        f"published low-spin 90% range {M2_range} Msun."
    )

    Mtot = M1 + M2
    assert Mtot_range[0] <= Mtot <= Mtot_range[1], (
        f"OBSERVED_GW_EVENTS[{name!r}] total mass = {Mtot:.3f} Msun is "
        f"outside the published low-spin 90% range {Mtot_range} Msun."
    )

    Mc = (M1 * M2) ** 0.6 / (M1 + M2) ** 0.2
    assert abs(Mc - Mc_central) <= Mc_tol, (
        f"OBSERVED_GW_EVENTS[{name!r}] chirp mass = {Mc:.3f} Msun differs "
        f"from the published source-frame value {Mc_central} Msun by more "
        f"than {Mc_tol} Msun."
    )


# ─────────────────────────────────────────────────────────────────────
# Hernquist (1990) ApJ 356, 359 [literature/offsets/Hernquist_1990.pdf]
# Closed-form anchors for `grb_offsets`.
# ─────────────────────────────────────────────────────────────────────
def test_hernquist_scale_radius_uses_projected_half_light_ratio():
    """`hernquist_scale_radius(R_e) = R_e / 1.8153` (Hernquist 1990 Eq. 38).

    Hernquist (1990) Eq. 38 quotes the projected half-light radius
    R_e in units of the scale radius a as R_e / a ~ 1.8153 (numerical
    Abel-transform result; differs from the 3-D half-mass relation
    r_half = a * (1 + sqrt(2)) ~ 2.414 a in Eq. 4).  Observational
    R_e values from Sersic fits (e.g. Fong and Berger 2013 HST data)
    are projected, so the projected ratio is the right one to use.
    """
    from grb_offsets import hernquist_scale_radius

    for R_e in [1.0, 5.0, 8.0, 13.7]:
        assert hernquist_scale_radius(R_e) == pytest.approx(R_e / 1.8153, rel=1e-9), (
            f"hernquist_scale_radius({R_e}) does not match Hernquist "
            f"(1990) Table 1 projected half-light ratio 1.8153."
        )


def test_hernquist_birth_radius_inverse_cdf_anchor():
    """Median birth radius from `hernquist_birth_radius` must equal `a * (1 + sqrt(2))`.

    Hernquist (1990) Eq. 3: enclosed mass fraction M(<r) / M = (r /
    (r + a))^2.  Setting this to 0.5 gives r_50 = a / (sqrt(2) - 1) =
    a * (1 + sqrt(2)) ~ 2.414 a.  The inverse-CDF sampler in the
    module is r = a * sqrt(u) / (1 - sqrt(u)) for u in (0, 1); for
    u = 0.5, this evaluates to a * sqrt(0.5) / (1 - sqrt(0.5)) ~
    2.414 a, identical to the Hernquist 50-percent enclosed-mass
    radius.  We test the empirical median over a large sample.
    """
    from grb_offsets import hernquist_birth_radius

    a = 1.0
    rng = np.random.default_rng(0)
    sample = hernquist_birth_radius(a=a, rng=rng, size=50_000)
    expected = a * (1.0 + np.sqrt(2.0))
    median_rel = abs(float(np.median(sample)) - expected) / expected
    assert median_rel < 0.02, (
        f"Hernquist birth-radius sample median = {np.median(sample):.4f} a, "
        f"expected {expected:.4f} a per Hernquist (1990) Eq. 38; "
        f"|delta|/expected = {median_rel:.4f}."
    )


def test_hernquist_potential_and_acceleration_signs():
    """Stellar-only potential: Phi = -GM/(r+a) < 0 and an inward acceleration.

    Hernquist (1990) Eq. 5, evaluated through the galpy-backed host.
    """
    from grb_offsets import (
        G_CGS,
        KPC_CM,
        MSUN_G,
        HostPotential,
        total_acceleration,
        total_potential,
    )

    M_gal = 1e10 * MSUN_G
    a = 5.0 * KPC_CM
    r = 2.0 * a
    host = HostPotential(M_star=M_gal, a=a, Mc=0.0, r_s=1.0)
    assert float(total_potential(r, host)) == pytest.approx(-G_CGS * M_gal / (r + a), rel=1e-12)
    assert float(total_acceleration(r, host)) == pytest.approx(
        -G_CGS * M_gal / (r + a) ** 2, rel=1e-12
    )


def test_grb_offsets_cgs_constants_match_codata_values():
    """`grb_offsets` CGS unit-conversion constants match CODATA / IAU values.

    CODATA 2018 / IAU 2015 nominal values, converted to CGS:

      G        = 6.67430e-8  cm^3 g^-1 s^-2  (CODATA 2018)
      M_sun    = 1.98892e33  g               (IAU 2015 nominal)
      1 kpc    = 3.0857e21   cm              (IAU)
      1 Myr    = 3.15576e13  s               (Julian year x 1e6)
      1 km     = 1.0e5       cm              (exact)

    The module truncates these to 4-5 significant figures; the
    pinned relative tolerance of 5e-4 catches a typo or a unit-system
    swap without locking the values to spurious precision.
    """
    from grb_offsets import G_CGS, KM_CM, KPC_CM, MSUN_G, MYR_S

    assert G_CGS == pytest.approx(6.67430e-8, rel=5e-4)
    assert MSUN_G == pytest.approx(1.98892e33, rel=5e-4)
    assert KPC_CM == pytest.approx(3.0857e21, rel=5e-4)
    assert MYR_S == pytest.approx(3.15576e13, rel=5e-4)
    assert KM_CM == pytest.approx(1.0e5, rel=1e-12)


def test_R_CAP_FACTOR_pileup_matches_hernquist_eq3_closed_form():
    """`_R_CAP_FACTOR = 1000` gives a pileup fraction of (1/1001)^2 ~ 1e-6.

    Hernquist (1990) ApJ 356, 359, Eq. 3 gives the enclosed mass
    fraction ``M(<r)/M = (r / (r+a))^2`` for the cumulative inverse
    CDF used in ``hernquist_birth_radius``.  The fraction of draws
    that fall above ``r > f * a`` is then ``1 - (f / (f+1))^2 =
    (1 / (f+1))^2``.  Pinning the closed-form pileup at ``f = 1000``
    catches an accidental cap-factor change that would bias the
    offset CDF tail.
    """
    from grb_offsets import _R_CAP_FACTOR

    assert _R_CAP_FACTOR == 1000.0
    pileup = (1.0 / (1.0 + _R_CAP_FACTOR)) ** 2
    assert pileup == pytest.approx(9.98e-7, rel=1e-3), (
        f"Hernquist Eq. 3 pileup fraction at f = {_R_CAP_FACTOR} = "
        f"{pileup:.3e}; the documented 'negligible pileup ~ 1e-6' "
        f"claim is broken."
    )


# ─────────────────────────────────────────────────────────────────────
# Behroozi, Wechsler & Conroy (2013) ApJ 770, 57 (arXiv:1207.6105)
# Dutton & Maccio (2014) MNRAS 441, 3359 (arXiv:1402.7073)
# Dark-matter halo added to the Section 5 offset host potential.
# ─────────────────────────────────────────────────────────────────────
def test_behroozi13_intrinsic_params_match_published_values():
    """`BEHROOZI13_PARAMS` reproduces the Behroozi+2013 Eq. 3-4 intrinsic fit."""
    from grb_offsets import BEHROOZI13_PARAMS as p

    assert p["log10_M1_0"] == pytest.approx(11.514, abs=1e-6)
    assert p["log10_M1_a"] == pytest.approx(-1.793, abs=1e-6)
    assert p["log10_M1_z"] == pytest.approx(-0.251, abs=1e-6)
    assert p["log10_eps_0"] == pytest.approx(-1.777, abs=1e-6)
    assert p["log10_eps_a2"] == pytest.approx(-0.119, abs=1e-6)
    assert p["alpha_0"] == pytest.approx(-1.412, abs=1e-6)
    assert p["delta_0"] == pytest.approx(3.508, abs=1e-6)
    assert p["gamma_0"] == pytest.approx(0.316, abs=1e-6)


def test_behroozi_smhm_inversion_round_trips_against_forward_relation():
    """`halo_mass_from_stellar_mass` inverts the published forward relation.

    Feeding a halo mass through the Behroozi+2013 forward M_*(M_h) and then
    back through the numerical inverse must recover the original halo mass.
    """
    from grb_offsets import (
        MSUN_G,
        _behroozi_log10_mstar,
        halo_mass_from_stellar_mass,
    )

    z = 0.5
    for log10_Mh in (11.0, 12.0, 13.0):
        log10_Mstar = _behroozi_log10_mstar(log10_Mh, z)
        M_star_g = 10.0**log10_Mstar * MSUN_G
        recovered = halo_mass_from_stellar_mass(M_star_g, z)
        assert np.log10(recovered / MSUN_G) == pytest.approx(log10_Mh, abs=1e-4)


def test_halo_to_stellar_ratio_is_tens_for_sgrb_hosts():
    """The recovered M_halo / M_* lands in the tens for the sGRB host masses.

    Behroozi+2013 puts peak star-formation efficiency near
    log M_*/Msun ~ 10.5 with M_h/M_* ~ 30, rising on either side.  The
    HOST_MODELS templates should therefore all sit in the tens, never near
    unity (which would signal a unit slip in the inversion).
    """
    from grb_offsets import HALO_FIDUCIAL_Z, HOST_MODELS, halo_mass_from_stellar_mass

    for name, hp in HOST_MODELS.items():
        m_halo = halo_mass_from_stellar_mass(hp["M_gal"], HALO_FIDUCIAL_Z)
        ratio = m_halo / hp["M_gal"]
        assert 10.0 < ratio < 300.0, f"{name}: M_halo/M_* = {ratio:.1f} outside [10, 300]"


def test_halo_fiducial_z_is_median_measured_bright_redshift():
    """`HALO_FIDUCIAL_Z` is the median of the measured BRIGHT redshifts.

    Derived from the sample rather than chosen: the bursts Fong et al. 2022
    place at an assumed z = 1 are excluded so the fiducial reflects the
    measured-redshift subset only.
    """
    from grb_offsets import (
        FONG22_SGRB_ASSUMED_Z1,
        FONG22_SGRB_NAMES,
        FONG22_SGRB_REDSHIFTS,
        HALO_FIDUCIAL_Z,
    )

    measured = ~np.isin(np.asarray(FONG22_SGRB_NAMES), np.asarray(FONG22_SGRB_ASSUMED_Z1))
    expected = float(np.median(FONG22_SGRB_REDSHIFTS[measured]))
    assert HALO_FIDUCIAL_Z == pytest.approx(expected, abs=1e-9)
    assert 0.2 < HALO_FIDUCIAL_Z < 1.0


# ─────────────────────────────────────────────────────────────────────
# Fong and Berger (2013) ApJ 776, 18 [literature/offsets/Fong_2013.pdf]
# Fong et al. (2022) hosts I/II [literature/offsets/Fong_2022.pdf,
# literature/offsets/Nugent_2022.pdf]
# Default host R_e and host-type weights.
# ─────────────────────────────────────────────────────────────────────
def test_fong_berger_2013_default_R_e_within_observed_sgrb_band():
    """`DEFAULT_R_E = 5.0 kpc` must be inside the Fong sGRB host R_e median band.

    Fong and Berger (2013) ApJ 776, 18 (Sec. 3.2) report a median
    sGRB host effective radius R_e ~ 4 to 6 kpc; the Fong et al.
    (2022) follow-up (ApJ 940, 56 / 936, 16) confirms a median of
    5.0 +/- 1.0 kpc when star-forming and elliptical hosts are
    co-fit.
    """
    from grb_offsets import DEFAULT_R_E, KPC_CM

    R_e_kpc = DEFAULT_R_E / KPC_CM
    assert 3.0 <= R_e_kpc <= 7.0, (
        f"DEFAULT_R_E = {R_e_kpc:.2f} kpc lies outside the Fong "
        f"and Berger (2013) sGRB host R_e median band [3, 7] kpc."
    )


def test_fong_berger_2013_host_model_weights_sum_to_one():
    """`HOST_MODELS` weights must sum to 1 (75/25 SF/elliptical mix).

    Fong and Berger (2013) Sec. 4 quote a sGRB host-type breakdown
    of ~75 percent star-forming and ~25 percent elliptical; the
    project sub-divides star-forming into ``SF_disk`` (50 percent)
    and ``SF_massive`` (25 percent), giving the 50/25/25 mix that is
    consistent with their Table 4.
    """
    from grb_offsets import HOST_MODELS

    weights = sum(host["weight"] for host in HOST_MODELS.values())
    assert weights == pytest.approx(1.0, rel=1e-12), (
        f"HOST_MODELS weights sum to {weights}, not 1.0 as required "
        f"by Fong and Berger (2013) Sec. 4 host-type fractions."
    )
    sf_weight = HOST_MODELS["SF_disk"]["weight"] + HOST_MODELS["SF_massive"]["weight"]
    el_weight = HOST_MODELS["Elliptical"]["weight"]
    # Fong+ 2013 reports ~75/25 SF/elliptical; allow +/- 0.10 absolute.
    assert abs(sf_weight - 0.75) <= 0.10, sf_weight
    assert abs(el_weight - 0.25) <= 0.10, el_weight


def test_nugent_2022_star_forming_host_fraction():
    """Nugent et al. (2022) Abstract, Fig. 1: about 84 percent of hosts are star-forming."""
    from grb_offsets import HOST_MODELS, NUGENT22_SF_HOST_FRACTION, host_models_with_sf_fraction

    assert NUGENT22_SF_HOST_FRACTION == 0.84
    w = {k: h["weight"] for k, h in host_models_with_sf_fraction(0.84).items()}
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["Elliptical"] == pytest.approx(0.16)
    assert w["SF_disk"] / w["SF_massive"] == pytest.approx(
        HOST_MODELS["SF_disk"]["weight"] / HOST_MODELS["SF_massive"]["weight"]
    )
    # The fiducial fraction reproduces the fiducial mixture.
    for name, h in host_models_with_sf_fraction(0.75).items():
        assert h["weight"] == pytest.approx(HOST_MODELS[name]["weight"])


# ─────────────────────────────────────────────────────────────────────
# Leibler and Berger (2010) ApJ 725, 1202 [arXiv:1009.1147]
# Nugent et al. (2022) ApJ 940, 57 [literature/offsets/Nugent_2022.pdf]
# Fong et al. (2022) ApJ 940, 56 [literature/offsets/Fong_2022.pdf]
# sGRB host stellar masses and effective radii per host type.
# ─────────────────────────────────────────────────────────────────────
def test_host_models_stellar_masses_within_leibler_berger_2010_bands():
    """`HOST_MODELS` stellar masses must match the sGRB host populations.

    Leibler and Berger (2010) ApJ 725, 1202 fit stellar masses for
    the sGRB host sample with two clusters: a low-to-intermediate-mass
    SF-host group (log M*/Msun ~ 9.5 to 10.7) and a high-mass
    elliptical group (log M*/Msun ~ 10.7 to 11.2).  Nugent et al.
    (2022), ApJ 940, 57 (Fong+ 2022 hosts II) confirms the SF-host
    median at log M*/Msun = 9.69 +0.75/-0.65 from 69 events.  The
    project's three host templates must sit inside these bands.
    """
    from grb_offsets import HOST_MODELS, MSUN_G

    log_m_sf_disk = np.log10(HOST_MODELS["SF_disk"]["M_gal"] / MSUN_G)
    log_m_sf_massive = np.log10(HOST_MODELS["SF_massive"]["M_gal"] / MSUN_G)
    log_m_elliptical = np.log10(HOST_MODELS["Elliptical"]["M_gal"] / MSUN_G)

    assert 9.5 <= log_m_sf_disk <= 10.0, (
        f"SF_disk log M*/Msun = {log_m_sf_disk:.2f} outside the Leibler "
        f"and Berger (2010) low-mass SF-host band [9.5, 10.0]."
    )
    assert 10.3 <= log_m_sf_massive <= 10.7, (
        f"SF_massive log M*/Msun = {log_m_sf_massive:.2f} outside the "
        f"Leibler and Berger (2010) massive SF-host band [10.3, 10.7]."
    )
    assert 10.7 <= log_m_elliptical <= 11.2, (
        f"Elliptical log M*/Msun = {log_m_elliptical:.2f} outside the "
        f"Leibler and Berger (2010) elliptical-host band [10.7, 11.2]."
    )


def test_host_models_R_e_within_fong_2022_hosts_bands():
    """`HOST_MODELS` R_e values must match Fong+ 2022 hosts I / 2013 fits.

    Fong and Berger (2013) ApJ 776, 18, Sec. 3.2 report a median sGRB
    host R_e ~ 3.6 kpc for the SF subset.  Fong et al. (2022) ApJ 940,
    56 (hosts I) refit the larger HST sample and find R_e ~ 5 +/- 1
    kpc for the co-fit population.  Ellipticals run somewhat larger,
    R_e ~ 6 to 10 kpc.
    """
    from grb_offsets import HOST_MODELS, KPC_CM

    re_sf_disk_kpc = HOST_MODELS["SF_disk"]["R_e"] / KPC_CM
    re_sf_massive_kpc = HOST_MODELS["SF_massive"]["R_e"] / KPC_CM
    re_elliptical_kpc = HOST_MODELS["Elliptical"]["R_e"] / KPC_CM

    assert 3.0 <= re_sf_disk_kpc <= 5.0, re_sf_disk_kpc
    assert 4.0 <= re_sf_massive_kpc <= 6.0, re_sf_massive_kpc
    assert 6.0 <= re_elliptical_kpc <= 10.0, re_elliptical_kpc


def test_sf_host_transition_t_myr_is_the_leibler_berger_2010_early_type_median():
    """`SF_HOST_TRANSITION_T_MYR` is the early-type progenitor-age median.

    Leibler and Berger (2010), ApJ 725, 1202, Sec. 5.3: progenitor ages in
    early-type hosts of 0.8 to 4.4 Gyr with a median of about 3 Gyr, and
    delays of 0.03 to 0.5 Gyr (median about 0.25 Gyr) after the latest star
    formation in late-type hosts.  Using that median as the routing
    boundary in ``host_weight_by_delay`` is a CODE HEURISTIC.
    """
    from grb_offsets import SF_HOST_TRANSITION_T_MYR

    assert SF_HOST_TRANSITION_T_MYR == 3000.0


def test_sf_disk_frac_consistent_with_host_models_weights():
    """`SF_DISK_FRAC_OF_SF_HOSTS` must match the SF-host weight ratio.

    Internal consistency check: the per-event SF_disk routing
    probability has to equal the within-SF weight ratio in
    ``HOST_MODELS``, otherwise ``host_weight_by_delay`` drifts away from
    the static host mixture that ``compute_offsets_mixed_hosts`` compares
    it with.
    """
    from grb_offsets import HOST_MODELS, SF_DISK_FRAC_OF_SF_HOSTS

    w_disk = HOST_MODELS["SF_disk"]["weight"]
    w_massive = HOST_MODELS["SF_massive"]["weight"]
    expected = w_disk / (w_disk + w_massive)
    assert abs(SF_DISK_FRAC_OF_SF_HOSTS - expected) <= 0.05, (
        f"SF_DISK_FRAC_OF_SF_HOSTS = {SF_DISK_FRAC_OF_SF_HOSTS} drifted "
        f"from HOST_MODELS-derived SF-disk fraction {expected:.3f}."
    )


# ─────────────────────────────────────────────────────────────────────
# Long-GRB-with-kilonova projected offsets
# Della Valle et al. (2006) Nature 444, 1050 [060614];
# Rastinejad et al. (2022) Nature 612, 223 [literature/kilonovae_ejecta/Rastinejad_2022.pdf] [211211A];
# Levan et al. (2024) Nature 626, 737 [literature/kilonovae_ejecta/Levan_2024.pdf]
# [230307A].
# ─────────────────────────────────────────────────────────────────────
def test_lgrb_kn_offsets_match_skobe_2026_table_2():
    """`OBSERVED_LGRB_KN_OFFSETS_KPC` must match Skobe et al. (2026) Table 2.

    Skobe et al. (2026) arXiv:2604.06586 Sec. 2 classify four of their
    nine kilonova-bearing GRBs as LGRB-KNe: 050709, 060614, 211211A and
    230307A.  GRBs 050709 and 060614 are short bursts with extended
    emission, which they count as merger-driven long events.  Physical
    offsets are their Table 2, sourced from Fong et al. (2022) Table 4.
    """
    from grb_offsets import (
        OBSERVED_LGRB_KN_NAMES,
        OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9,
    )

    arr = np.asarray(OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9, dtype=float)
    assert arr.size == 4, (
        f"OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9 has {arr.size} entries; Skobe "
        f"et al. (2026) classify 4 events as LGRB-KN."
    )
    assert len(OBSERVED_LGRB_KN_NAMES) == arr.size

    expected = {"060614": 0.70, "050709": 3.76, "211211A": 7.92, "230307A": 38.90}
    assert tuple(OBSERVED_LGRB_KN_NAMES) == tuple(expected)
    for name, got in zip(OBSERVED_LGRB_KN_NAMES, arr):
        assert abs(got - expected[name]) <= 0.01, (
            f"LGRB-KN offset for {name} = {got} kpc drifted from the "
            f"Skobe et al. (2026) Table 2 value {expected[name]} kpc."
        )
    assert np.all(np.diff(arr) > 0), "LGRB-KN offsets must stay in ascending order."


def test_sgrb_kn_offsets_match_skobe_2026_table_2():
    """The published kpc column must match Skobe et al. (2026) Table 2.

    The five events they classify as sGRB-KNe are 130603B, 150101B,
    160821B, 170817A and 200522A, with physical offsets from their
    Table 2 (sourced from Fong et al. 2022 Table 4).  These are the
    physical offsets, not the host-normalised R/r50 column.
    """
    from grb_offsets import (
        OBSERVED_SGRB_KN_NAMES,
        OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9,
    )

    arr = np.asarray(OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9, dtype=float)
    assert arr.size == 5, (
        f"OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9 has {arr.size} entries; Skobe "
        f"et al. (2026) classify 5 events as sGRB-KN."
    )
    expected = {
        "200522A": 0.93,
        "170817A": 2.125,
        "130603B": 5.40,
        "150101B": 7.35,
        "160821B": 15.74,
    }
    assert tuple(OBSERVED_SGRB_KN_NAMES) == tuple(expected)
    for name, got in zip(OBSERVED_SGRB_KN_NAMES, arr):
        assert abs(got - expected[name]) <= 0.01, (
            f"sGRB-KN offset for {name} = {got} kpc drifted from the "
            f"Skobe et al. (2026) Table 2 value {expected[name]} kpc."
        )
    assert np.all(np.diff(arr) > 0), "sGRB-KN offsets must stay in ascending order."


def test_kn_offsets_are_physical_not_host_normalised():
    """The KN arrays must hold Table 2 kpc, never the R/r50 column.

    Skobe et al. (2026) Table 2 carries both a physical offset and a
    host-normalised R/r50.  Only the physical column is comparable with the
    orbit-integrated model, and R/r50 is filter-dependent besides (r50 comes
    from the per-band GALFIT fit).  060614 is the trap worth pinning: its
    F606W R/r50 is 0.73, numerically identical to the discovery-paper kpc
    offset this module used to carry, so picking the wrong column there
    reproduces a stale value rather than raising.
    """
    from grb_offsets import (
        OBSERVED_LGRB_KN_NAMES,
        OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9,
        OBSERVED_SGRB_KN_NAMES,
        OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9,
    )

    r_over_r50 = {
        "200522A": 0.25,
        "170817A": 0.374,
        "130603B": 1.62,
        "150101B": 0.58,
        "160821B": 2.14,
        "060614": 0.94,
        "050709": 1.91,
        "211211A": 3.21,
        "230307A": 12.12,
    }
    stored = dict(
        zip(OBSERVED_SGRB_KN_NAMES, np.asarray(OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9, float))
    ) | dict(zip(OBSERVED_LGRB_KN_NAMES, np.asarray(OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9, float)))

    for name, normalised in r_over_r50.items():
        assert abs(stored[name] - normalised) > 0.05, (
            f"{name} is stored as {stored[name]}, which matches the Skobe "
            f"et al. (2026) Table 2 host-normalised R/r50 = {normalised} "
            f"rather than the physical kpc offset."
        )

    # The specific historical collision.
    assert abs(stored["060614"] - 0.73) > 0.02, (
        "060614 must not carry 0.73: that is its F606W R/r50 and also the "
        "superseded discovery-paper kpc offset."
    )


def test_fong_2022_bright_offsets_match_published_summary():
    """`FONG22_SGRB_OFFSETS_KPC_WMAP9` must reproduce Fong et al. (2022) Table 4.

    Their Sec. 6.2 quotes an observed median projected offset of 7.92 kpc with
    a [-6.13, +20.71] kpc interval from the 16th and 84th percentiles of the
    full 83-burst distribution.  Reproducing all three from the transcribed
    array is the check that no row was dropped or mistyped; the median alone
    would not catch a swapped tail.
    """
    from grb_offsets import (
        FONG22_SGRB_ASSUMED_Z1,
        FONG22_SGRB_NAMES,
        FONG22_SGRB_OFFSET_ERR_KPC_WMAP9,
        FONG22_SGRB_OFFSETS_KPC_WMAP9,
        FONG22_SGRB_REDSHIFTS,
    )

    arr = np.asarray(FONG22_SGRB_OFFSETS_KPC_WMAP9, dtype=float)
    assert arr.size == 83, (
        f"Fong et al. (2022) Table 4 lists 83 measured offsets (plus one upper "
        f"limit for 081226A, excluded); got {arr.size}."
    )
    for parallel in (FONG22_SGRB_REDSHIFTS, FONG22_SGRB_OFFSET_ERR_KPC_WMAP9):
        assert np.asarray(parallel).size == arr.size
    assert len(FONG22_SGRB_NAMES) == arr.size
    assert len(set(FONG22_SGRB_NAMES)) == arr.size, "Duplicate burst in the catalog."
    assert "081226A" not in FONG22_SGRB_NAMES, (
        "081226A is an upper limit (< 4.06 kpc), not a measurement."
    )

    assert np.median(arr) == pytest.approx(7.92, abs=0.01), (
        f"Median offset {np.median(arr):.2f} kpc drifted from the published 7.92 kpc."
    )
    p16, p84 = np.percentile(arr, [16, 84])
    assert p16 == pytest.approx(7.92 - 6.13, abs=0.05), f"16th percentile {p16:.2f} kpc"
    assert p84 == pytest.approx(7.92 + 20.71, abs=0.05), f"84th percentile {p84:.2f} kpc"

    # Table 4 note a: bursts without a redshift get their physical offset at an
    # assumed z = 1, which the stored redshifts have to reproduce for the
    # cosmology rescaling to be defined.
    assert len(FONG22_SGRB_ASSUMED_Z1) == 11
    assert set(FONG22_SGRB_ASSUMED_Z1) <= set(FONG22_SGRB_NAMES)
    at_unity = {n for n, z in zip(FONG22_SGRB_NAMES, FONG22_SGRB_REDSHIFTS) if z == 1.0}
    assert at_unity == set(FONG22_SGRB_ASSUMED_Z1)


def test_fong_2022_sample_grades_match_published_counts_and_gold_median():
    """Gold / Silver / Bronze counts and the 4.92 kpc Gold median, Table 2 and Sec. 6.2.

    Fong et al. grade the 84 host associations by minimum probability of chance
    coincidence: 49 Gold, 22 Silver, 13 Bronze, with 6 further bursts
    Inconclusive.  Our arrays carry the 83 with measured offsets, so Gold drops
    to 48 (081226A is Gold but censored) and the other two grades are complete.

    The Gold median is the anchor that matters, because Sec. 6.2 reads it as a
    minimum on the short-GRB offset distribution and it is the conservative edge
    of the Section 5 band.
    """
    from grb_offsets import (
        FONG22_SGRB_BRONZE,
        FONG22_SGRB_NAMES,
        FONG22_SGRB_OFFSETS_KPC_WMAP9,
        FONG22_SGRB_SAMPLE_GRADE,
        FONG22_SGRB_SILVER,
    )

    grades = np.asarray(FONG22_SGRB_SAMPLE_GRADE)
    assert grades.size == len(FONG22_SGRB_NAMES) == 83
    counts = {g: int((grades == g).sum()) for g in ("Gold", "Silver", "Bronze")}
    assert counts == {"Gold": 48, "Silver": 22, "Bronze": 13}, (
        f"Grade counts {counts} drifted from Fong et al. (2022) Table 2 "
        f"(49 / 22 / 13 including the censored 081226A)."
    )

    # Every named Silver / Bronze burst has to exist in the catalog, or a typo
    # would silently promote it to Gold.
    for name in FONG22_SGRB_SILVER + FONG22_SGRB_BRONZE:
        assert name in FONG22_SGRB_NAMES, f"{name} is graded but not in the catalog."

    gold = np.asarray(FONG22_SGRB_OFFSETS_KPC_WMAP9)[grades == "Gold"]
    assert np.median(gold) == pytest.approx(4.92, abs=0.02), (
        f"Gold median {np.median(gold):.2f} kpc drifted from the published 4.92 kpc."
    )

    # The grade is not a neutral quality flag: robustness of association
    # correlates with offset, which is what forces the band in Section 5.
    bronze = np.asarray(FONG22_SGRB_OFFSETS_KPC_WMAP9)[grades == "Bronze"]
    assert np.median(bronze) > 4 * np.median(gold), (
        "Bronze associations should sit far outside the Gold ones (Sec. 7.1)."
    )


def test_rice_resampling_reproduces_the_fong_2022_sampled_distribution():
    """The Rice draws must land on Fong et al. (2022) Sec. 6.2's sampled quantiles.

    They quote a sampled median of 9.82 kpc with a [-7.50, +22.86] kpc interval
    against an observed 7.92 [-6.13, +20.71], the shift coming from the 15
    bursts whose uncertainty exceeds their offset.  Agreement here is at the
    1 to 2 percent level rather than exact, because the realizations come from a
    different random stream than theirs.
    """
    from grb_offsets import (
        FONG22_SGRB_OFFSET_ERR_KPC_WMAP9,
        FONG22_SGRB_OFFSETS_KPC_WMAP9,
        rice_resample_offsets,
    )

    off = np.asarray(FONG22_SGRB_OFFSETS_KPC_WMAP9)
    err = np.asarray(FONG22_SGRB_OFFSET_ERR_KPC_WMAP9)
    assert int((err > off).sum()) == 15, (
        "Sec. 6.2: 15 bursts have a measurement uncertainty larger than their offset."
    )

    draws = rice_resample_offsets(off, err)
    assert np.median(draws) == pytest.approx(9.82, abs=0.35), (
        f"Sampled median {np.median(draws):.2f} kpc against the published 9.82 kpc."
    )
    p16, p84 = np.percentile(draws, [16, 84])
    assert p16 == pytest.approx(9.82 - 7.50, abs=0.25), f"16th percentile {p16:.2f} kpc"
    assert p84 == pytest.approx(9.82 + 22.86, abs=1.0), f"84th percentile {p84:.2f} kpc"
    assert np.median(draws) > np.median(off), (
        "Folding in the uncertainties must raise the distribution, not lower it."
    )


# ─────────────────────────────────────────────────────────────────────
# Madau and Dickinson (2014) ARA&A 52, 415 [literature/rates/Madau_2014.pdf]
# Neijssel et al. (2019) MNRAS 490, 3740, Eq. 6 [literature/shared/Neijssel_2019.pdf]
# SFR(z) Madau-Dickinson functional form with Neijssel COMPAS-default fits.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_compas
def test_neijssel_2019_compas_default_sfr_peak_at_z_2p13():
    """COMPAS `find_sfr` defaults peak at z ~ 2.13 +/- 0.10 (Neijssel 2019 Eq. 6 fit).

    Sanity-checks the COMPAS `find_sfr` defaults; the project fiducial
    is the Levina+ 2026 TNG100-1 best-fit (see
    ``test_levina_2026_tng100_sfr_parameters_match_table_1``).

    COMPAS `FastCosmicIntegration.find_sfr` uses the Madau and
    Dickinson (2014) ARA&A 52, 415 functional form

        psi(z) = a * (1+z)^b / (1 + ((1+z)/c)^d)  [Msun yr^-1 Mpc^-3]

    with the Neijssel et al. (2019) MNRAS 490, 3740, Eq. 6 fit
    parameters ``(a, b, c, d) = (0.01, 2.77, 2.9, 4.7)`` instead of the
    Madau-Dickinson Table 1 values ``(0.015, 2.7, 2.9, 5.6)``.  The
    closed-form peak of psi(z) is

        1 + z_peak = c * (b / (d - b))^(1/d)

    which evaluates to 1+z = 2.9 * (2.77/1.93)^(1/4.7) ~ 3.13, i.e.
    z_peak ~ 2.13.  This test pins the COMPAS upstream SFR-slice peak
    to that value and so guards against an upstream coefficient drift
    that would silently re-shape every cosmic-integration rate curve.
    """
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )
    z = np.linspace(0.0, 6.0, 601)
    sfr = np.asarray(fci.find_sfr(z), dtype=float)
    z_peak = float(z[np.argmax(sfr)])
    # Closed-form peak from the differentiation above.
    a, b, c, d = 0.01, 2.77, 2.9, 4.7  # noqa: F841 (Neijssel 2019 Eq. 6 coefficients)
    z_peak_analytic = c * (b / (d - b)) ** (1.0 / d) - 1.0
    assert abs(z_peak - z_peak_analytic) <= 0.10, (
        f"COMPAS SFR peak z = {z_peak:.3f} drifted from the Neijssel "
        f"(2019) Eq. 6 closed-form peak {z_peak_analytic:.3f}; "
        f"upstream coefficients (a, b, c, d) = (0.01, 2.77, 2.9, 4.7) "
        f"may have changed."
    )
    # Sanity bound matches the COMPAS-default location to within the
    # SFR-shape tolerance Neijssel (2019) Sec. 3.2 quotes (~0.1 in z).
    assert 1.95 <= z_peak <= 2.30, z_peak


# ─────────────────────────────────────────────────────────────────────
# Kroupa (2001) MNRAS 322, 231 [literature/shared/Kroupa_2001.pdf]
# IMF slopes (0.3, 1.3, 2.3); mean stellar mass.
# ─────────────────────────────────────────────────────────────────────
def test_kroupa_2001_imf_slopes_and_breakpoints():
    """`kroupa_imf` must use Kroupa (2001) Eq. 2 slopes (0.3, 1.3, 2.3).

    Kroupa (2001) MNRAS 322, 231, Eq. (2):

        0.01 <= m < 0.08 Msun:    xi(m) ~ m^-0.3 (alpha_0 = 0.3)
        0.08 <= m < 0.5 Msun:     xi(m) ~ m^-1.3 (alpha_1 = 1.3)
        m >= 0.5 Msun:            xi(m) ~ m^-2.3 (alpha_2 = alpha_3 = 2.3)

    Continuity coefficients (1.0, 0.08, 0.04) follow from imposing
    xi(0.08-) = xi(0.08+) and xi(0.5-) = xi(0.5+).  Test pins the
    slopes by sampling the IMF at three points spanning each segment
    and recovering the local power-law slope by finite differences.
    """
    from grb_rates import kroupa_imf

    masses = [0.04, 0.06]
    f0 = float(kroupa_imf(masses[0]))
    f1 = float(kroupa_imf(masses[1]))
    slope_1 = -np.log(f1 / f0) / np.log(masses[1] / masses[0])
    assert slope_1 == pytest.approx(0.3, abs=1e-3), slope_1

    masses = [0.10, 0.30]
    f0 = float(kroupa_imf(masses[0]))
    f1 = float(kroupa_imf(masses[1]))
    slope_2 = -np.log(f1 / f0) / np.log(masses[1] / masses[0])
    assert slope_2 == pytest.approx(1.3, abs=1e-3), slope_2

    masses = [1.0, 10.0]
    f0 = float(kroupa_imf(masses[0]))
    f1 = float(kroupa_imf(masses[1]))
    slope_3 = -np.log(f1 / f0) / np.log(masses[1] / masses[0])
    assert slope_3 == pytest.approx(2.3, abs=1e-3), slope_3


def test_kroupa_2001_imf_continuity_at_breakpoints():
    """`kroupa_imf` must be continuous at the m = 0.08 and m = 0.5 breakpoints."""
    from grb_rates import kroupa_imf

    # Kroupa Eq. 2 piecewise definition is C^0; the segment coefficients
    # 1.0, 0.08, 0.04 enforce xi(0.08-) = xi(0.08+) etc.
    eps = 1e-9
    f_left_low = float(kroupa_imf(0.08 - eps))
    f_right_low = float(kroupa_imf(0.08))
    assert f_left_low == pytest.approx(f_right_low, rel=1e-3), (
        f"kroupa_imf discontinuous at m = 0.08: {f_left_low} vs {f_right_low}."
    )

    f_left_high = float(kroupa_imf(0.5 - eps))
    f_right_high = float(kroupa_imf(0.5))
    assert f_left_high == pytest.approx(f_right_high, rel=1e-3), (
        f"kroupa_imf discontinuous at m = 0.5: {f_left_high} vs {f_right_high}."
    )


def test_kroupa_2001_mean_stellar_mass_in_published_band():
    """Mean stellar mass from `verify_mean_mass_evolved` must match Kroupa convention.

    The published Kroupa <m> depends on the integration limits.  The
    project's `verify_mean_mass_evolved` defaults to [0.01, 200] Msun
    (brown-dwarf-inclusive), so the expected mean lies in the Kroupa
    (2002) Sci. 295, 82 Table 1 brown-dwarf-inclusive band ~0.36 to
    0.42 Msun.  Restricting to [0.08, 100] Msun (no brown dwarfs)
    gives the more commonly quoted ~0.55 to 0.65 Msun.  The test
    pins the brown-dwarf-inclusive value at the project default
    integration range and the no-brown-dwarf value at the standard
    Kroupa 2001 range.
    """
    from grb_rates import verify_mean_mass_evolved

    bd_inclusive = verify_mean_mass_evolved(
        m_lo_full=0.01,
        m_hi_full=200.0,
        m_lo_prim=5.0,
        m_hi_prim=150.0,
        mean_mass_evolved=1.0,
    )
    mean_bd = bd_inclusive["mean_star_mass"]
    assert 0.30 <= mean_bd <= 0.50, (
        f"Kroupa brown-dwarf-inclusive [0.01, 200] mean = {mean_bd:.3f} "
        f"Msun outside Kroupa (2002) Sci. Table 1 band [0.30, 0.50]."
    )

    no_bd = verify_mean_mass_evolved(
        m_lo_full=0.08,
        m_hi_full=100.0,
        m_lo_prim=5.0,
        m_hi_prim=150.0,
        mean_mass_evolved=1.0,
    )
    mean_nobd = no_bd["mean_star_mass"]
    assert 0.45 <= mean_nobd <= 0.75, (
        f"Kroupa no-brown-dwarf [0.08, 100] mean = {mean_nobd:.3f} "
        f"Msun outside Kroupa (2001) Eq. 2 band [0.45, 0.75]."
    )


def test_broekgaarden_2021_star_forming_mass_per_binary():
    """One simulated binary stands for 79.11 Msun of star formation.

    Broekgaarden+ 2021 (arXiv:2103.02608) Sec. 2.2 and Table 1 draw primaries
    from a Kroupa (2001) IMF over [5, 150] Msun with a flat mass ratio,
    m2 >= 0.1 Msun, and correct to f_bin = 1.  Under the COMPAS
    ``totalMassEvolvedPerZ.analytical_star_forming_mass_per_binary_using_kroupa_imf``
    convention that is 79.110 Msun of Universe star formation per simulated
    binary, and 53 x 1e6 binaries put the run's total at 4.193e9 Msun.

    Pinned because it is the denominator of the Section 3.2 formation yield.
    Digitising all 53 model-A points of Broekgaarden+ 2022 Fig. 1 implies
    77.2 Msun per binary for NSNS and 78.4 for BHNS, so the band below is
    the published figure's own readback tolerance.
    """
    from grb_rates import simulation_star_forming_mass, star_forming_mass_per_binary

    per_binary = star_forming_mass_per_binary()
    assert per_binary == pytest.approx(79.110, rel=1e-3), (
        f"star_forming_mass_per_binary = {per_binary:.3f} Msun, expected the "
        f"COMPAS analytic 79.110 for the Broekgaarden+ 2021 sampling."
    )
    assert 75.0 <= per_binary <= 82.0, (
        f"{per_binary:.2f} Msun per binary is outside the 75 to 82 band read "
        f"back from Broekgaarden+ 2022 Fig. 1."
    )

    total = simulation_star_forming_mass()
    assert total == pytest.approx(53 * 1.0e6 * per_binary, rel=1e-12)
    assert total == pytest.approx(4.193e9, rel=1e-3)


def test_compas_classmssfr_outer_metallicity_bin_edges():
    """The outer Riemann-cell edges are the COMPAS ClassMSSFR defaults.

    ``ClassMSSFR.__init__`` defaults ``metallicityLowerLimit = 1e-90`` and
    ``metallicityUpperLimit = 1``, and ``calculateMetallicityBinEdges`` places
    them at the two ends of the metallicity sum, so the outermost simulated
    metallicities carry the star formation off the ends of the grid.  Pinned
    because ``dPdlogZ_binned_to_grid`` is what puts the Model A BNS local rate
    on the published ``w_000`` anchor.
    """
    from grb_rates import MSSFR_Z_LOWER_LIMIT, MSSFR_Z_UPPER_LIMIT

    assert MSSFR_Z_LOWER_LIMIT == 1e-90
    assert MSSFR_Z_UPPER_LIMIT == 1.0


def test_dPdlogZ_binned_to_grid_conserves_the_metallicity_probability():
    """Re-binning must move the out-of-grid tails in, not create or lose mass.

    Summed over the 53 grid columns with FCI's own ``1 / (N p_draw)`` weight,
    the re-binned array has to integrate to 1 at every redshift: the bins tile
    ``[MSSFR_Z_LOWER_LIMIT, MSSFR_Z_UPPER_LIMIT]`` without overlap or gap.  The
    pointwise array does not, and the shortfall is exactly the star formation
    outside the simulated range.
    """
    from grb_rates import dPdlogZ_binned_to_grid

    n_grid = 53
    grid = np.geomspace(1e-4, 0.03, n_grid)
    ln_fine = np.arange(-12.0, 0.0, 0.01)
    fine = np.exp(ln_fine)
    p_draw = 1.0 / (np.log(grid[-1]) - np.log(grid[0]))

    # Two log-normals in ln Z, one centred inside the grid and one above its
    # ceiling, so the tail term is large in the second.
    dP = np.stack(
        [
            np.exp(-0.5 * ((ln_fine - mu) / 0.5) ** 2) / (0.5 * np.sqrt(2 * np.pi))
            for mu in (np.log(1e-3), np.log(0.05))
        ]
    )
    binned = dPdlogZ_binned_to_grid(dP, fine, grid, p_draw)

    cols = np.digitize(grid, fine)
    total = binned[:, cols].sum(axis=1) / (n_grid * p_draw)
    assert np.allclose(total, 1.0, rtol=2e-3), (
        f"re-binned probability {total} should be 1 at every redshift."
    )

    pointwise = dP[:, cols].sum(axis=1) / (n_grid * p_draw)
    assert pointwise[1] < 0.5 * total[1], (
        "the pointwise convention should lose most of a distribution centred "
        "above the grid ceiling; if it does not, the test no longer exercises "
        "the term dPdlogZ_binned_to_grid restores."
    )


def test_verify_mean_mass_evolved_recovers_the_table_1_binary_count():
    """A run-configuration mass must read back as 1e6 binaries per metallicity.

    ``verify_mean_mass_evolved`` divides by the star-forming mass per binary,
    so feeding it ``simulation_star_forming_mass()`` has to return the 53e6
    binaries of Broekgaarden+ 2021 Table 1.  The earlier version divided by
    ``mean_star_mass / f_primary`` = 52.1 Msun, which counts the primary but
    not its companion and so passed on a mass a factor 1.5 too small.
    """
    from grb_rates import simulation_star_forming_mass, verify_mean_mass_evolved

    out = verify_mean_mass_evolved(mean_mass_evolved=simulation_star_forming_mass())
    assert out["N_sim_implied"] / 53.0 == pytest.approx(1.0e6, rel=1e-3), (
        f"{out['N_sim_implied'] / 53.0:.3e} binaries per metallicity, expected "
        f"the 1e6 of Broekgaarden+ 2021 Table 1."
    )


# ─────────────────────────────────────────────────────────────────────
# Pracchia & Salafia (2026) A&A, arXiv:2601.03861
#   [literature/delay_times/Pracchia_2026.pdf]
# Eq. 9 numerical convolution of Madau & Fragos 2017 SFR (Eq. 10) with
# a DTD kernel (Eq. 7 power-law or Eq. 8 log-normal).  Table 2 posteriors.
# ─────────────────────────────────────────────────────────────────────
def test_pracchia_salafia_2026_table2_posteriors_within_paper_band():
    """Pin all four Table 2 rows to the paper's 90 percent CR posteriors.

    Pracchia and Salafia (2026) Table 2 reports log10(R_0 / Gpc^-3 yr^-1)
    plus DTD parameters for (ELF, QUSJ) x (power-law, log-normal DTD).
    R_0 is intrinsic source-frame, per merger, all-orientation.
    """
    from grb_rates import (
        MADAU_FRAGOS_2017_SFR,
        PRACCHIA_SALAFIA_2026_ELF_LOGNORMAL,
        PRACCHIA_SALAFIA_2026_ELF_POWERLAW,
        PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL,
        PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW,
        PRACCHIA_SALAFIA_2026_ROWS,
    )

    # ELF power-law: log10 R_0 = 1.92 +1.50/-0.92, alpha_tau = 3.20,
    # tau_min = 0.03 Gyr, <tau_d> = 77 Myr.
    p = PRACCHIA_SALAFIA_2026_ELF_POWERLAW
    assert p["log10_R0"] == 1.92
    assert p["log10_R0_plus90"] == 1.50
    assert p["log10_R0_minus90"] == 0.92
    assert p["alpha_tau"] == 3.20
    assert p["tau_min_Gyr"] == 0.03
    assert p["mean_tau_d_Myr"] == 77

    # ELF log-normal: log10 R_0 = 2.60 +1.23/-1.49, mu_tau = 0.08 Gyr,
    # sigma = 0.11, <tau_d> = 92 Myr.
    p = PRACCHIA_SALAFIA_2026_ELF_LOGNORMAL
    assert p["log10_R0"] == 2.60
    assert p["log10_R0_plus90"] == 1.23
    assert p["log10_R0_minus90"] == 1.49
    assert p["mu_tau_Gyr"] == 0.08
    assert p["sigma_tau"] == 0.11
    assert p["mean_tau_d_Myr"] == 92

    # QUSJ power-law: log10 R_0 = 2.57 +0.67/-0.63, alpha_tau = 3.33,
    # tau_min = 0.04 Gyr, <tau_d> = 105 Myr.
    p = PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW
    assert p["log10_R0"] == 2.57
    assert p["log10_R0_plus90"] == 0.67
    assert p["log10_R0_minus90"] == 0.63
    assert p["alpha_tau"] == 3.33
    assert p["tau_min_Gyr"] == 0.04
    assert p["mean_tau_d_Myr"] == 105

    # QUSJ log-normal: log10 R_0 = 2.25 +0.53/-0.50, mu = 0.09 Gyr,
    # sigma = 0.14, <tau_d> = 116 Myr.
    p = PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL
    assert p["log10_R0"] == 2.25
    assert p["log10_R0_plus90"] == 0.53
    assert p["log10_R0_minus90"] == 0.50
    assert p["mu_tau_Gyr"] == 0.09
    assert p["sigma_tau"] == 0.14
    assert p["mean_tau_d_Myr"] == 116

    # Registry keys match the four labelled rows.
    assert set(PRACCHIA_SALAFIA_2026_ROWS.keys()) == {
        "ELF_powerlaw",
        "ELF_lognormal",
        "QUSJ_powerlaw",
        "QUSJ_lognormal",
    }

    # Madau and Fragos (2017); Pracchia and Salafia Eq. 10:
    # (a_psi, b_psi, z_psi) = (2.6, 6.2, 2.2).
    assert MADAU_FRAGOS_2017_SFR["a_psi"] == 2.6
    assert MADAU_FRAGOS_2017_SFR["b_psi"] == 6.2
    assert MADAU_FRAGOS_2017_SFR["z_psi"] == 2.2


def test_pracchia_salafia_2026_Rz_local_rate_matches_R0():
    """R(z=0) equals 10^log10_R0 (Table 2) for every row at rel 1e-6.

    The numerical convolution is normalised so R(z=0) hits the fitted
    local rate exactly; this pins the calibration.
    """
    from grb_rates import PRACCHIA_SALAFIA_2026_ROWS, pracchia_salafia_2026_Rz

    for row, params in PRACCHIA_SALAFIA_2026_ROWS.items():
        R_0 = 10.0 ** params["log10_R0"]
        out = pracchia_salafia_2026_Rz(np.array([0.0]), row=row)
        assert out["R_best"][0] == pytest.approx(R_0, rel=1e-6), (
            f"{row}: R(z=0) = {out['R_best'][0]:.4f} != R_0 = {R_0:.4f}"
        )
        # 90 percent CR bounds scale R_0 by 10^plus90 / 10^minus90.
        assert out["R_rate_hi"][0] == pytest.approx(
            10.0 ** (params["log10_R0"] + params["log10_R0_plus90"]), rel=1e-6
        )
        assert out["R_rate_lo"][0] == pytest.approx(
            10.0 ** (params["log10_R0"] - params["log10_R0_minus90"]), rel=1e-6
        )


def test_pracchia_salafia_2026_Rz_shape_tracks_short_DTD_sfr():
    """Short-DTD R(z) tracks SFR(z) within 15 percent for z <= 3.

    Table 2 rows all have <tau_d> = 77 to 116 Myr (short compared to the
    Madau and Fragos SFR variation timescale), so R(z) ~ SFR(z) up to a
    normalisation, and the peak of R(z) sits near the SFR peak at z ~ 1.9.
    Both are load-bearing shape features: a bug in the DTD kernel or the
    tau-substitution integrator would push the peak off or under-resolve
    the low-z rise.
    """
    from grb_rates import madau_fragos_2017_sfr, pracchia_salafia_2026_Rz

    z_grid = np.linspace(0.0, 5.0, 200)
    out = pracchia_salafia_2026_Rz(z_grid, row="ELF_powerlaw")
    sfr = (
        madau_fragos_2017_sfr(z_grid) * out["R_best"][0] / madau_fragos_2017_sfr(np.array([0.0]))[0]
    )
    zpeak = z_grid[np.argmax(out["R_best"])]
    assert 1.7 <= zpeak <= 2.3, f"R(z) peak = {zpeak:.2f}; expected ~1.9 (SFR peak)"
    ratio = out["R_best"][z_grid <= 3.0] / sfr[z_grid <= 3.0]
    assert np.all(np.abs(ratio - 1.0) < 0.15), (
        f"R/SFR for z<=3 deviates by more than 15 percent; got range "
        f"[{ratio.min():.3f}, {ratio.max():.3f}]."
    )


# ─────────────────────────────────────────────────────────────────────
# Du et al. (2025) ApJL 987, L13, DOI 10.3847/2041-8213/ade1d0
#   [literature/rates/Du_2025.pdf]
# Table 5 observer-frame local rates per detector across five SFR + DTD
# combinations; Sec. 4.4 beaming.  Eq. 16 coefficients not published.
# ─────────────────────────────────────────────────────────────────────
def test_du25_swift_bat_table5_rates_match_paper():
    """Pin every Swift/BAT rate in Table 5 (Gpc^-3 yr^-1, +/- 1sigma).

    Du et al. (2025) Table 5 Swift/BAT row: five SFR + DTD combinations
    (Yuksel+ 2008 undelayed, Gauss-Yuksel, Lognormal-Yuksel, PowerLaw-Yuksel,
    Madau+ 2014 undelayed) with L_min = 2.57e48 erg/s and theta_j = 9.8 deg
    (Sec. 4.4; citing Soderberg+ 2006 and Zhang+ 2018).
    """
    from grb_rates import DU25_L_MIN_SWIFT_BAT_ERG_S, DU25_LOCAL_RATES_SWIFT_BAT, DU25_THETA_J_DEG

    expected = {
        "Yuksel2008_undelayed": (0.60, 0.18),
        "Gauss_Yuksel": (0.56, 0.16),
        "Lognormal_Yuksel": (0.57, 0.15),
        "PowerLaw_Yuksel": (0.97, 0.26),
        "Madau2014_undelayed": (0.73, 0.18),
    }
    assert set(DU25_LOCAL_RATES_SWIFT_BAT.keys()) == set(expected.keys())
    for k, (r, err) in expected.items():
        assert DU25_LOCAL_RATES_SWIFT_BAT[k] == pytest.approx((r, err), rel=1e-9), (
            f"{k}: got {DU25_LOCAL_RATES_SWIFT_BAT[k]}, expected ({r}, {err})"
        )
    assert DU25_L_MIN_SWIFT_BAT_ERG_S == pytest.approx(2.57e48, rel=1e-9)
    assert DU25_THETA_J_DEG == pytest.approx(9.8, rel=1e-9)


# ─────────────────────────────────────────────────────────────────────
# Chong-Yu Gao (2025) MNRAS 542, 1841, DOI 10.1093/mnras/staf1368
#   [literature/delay_times/Gao_2025.pdf]
# Table 2 Gaussian-DTD row (DIC-preferred); Fermi/GBM local rate.
# ─────────────────────────────────────────────────────────────────────
def test_gao25_fermi_gbm_gaussian_dtd_local_rate_matches_table2():
    """Pin the Gaussian-DTD local rate R(z=0) = 1.37 +0.30/-0.27.

    Chong-Yu Gao (2025) Table 2 Gaussian-DTD row: DIC-preferred (DIC =
    94996 vs 95053/95058 for log-normal/power-law).  Fermi/GBM sample,
    N = 478 sGRBs.  tau_G = 1.14 Gyr central (posterior +0.02/-0.17);
    sigma_G < 0.26 Gyr is the upper bound in the same Table 2 row.
    """
    from grb_rates import GAO25_LOCAL_RATE_FERMI_GBM

    p = GAO25_LOCAL_RATE_FERMI_GBM
    assert p["R0"] == pytest.approx(1.37, rel=1e-9)
    assert p["R0_plus"] == pytest.approx(0.30, rel=1e-9)
    assert p["R0_minus"] == pytest.approx(0.27, rel=1e-9)
    assert p["tau_G_Gyr"] == pytest.approx(1.14, rel=1e-9)
    assert p["sigma_G_Gyr"] == pytest.approx(0.26, rel=1e-9)
    assert p["detector"] == "Fermi/GBM"


# ─────────────────────────────────────────────────────────────────────
# Rouco Escorial et al. (2023) ApJ 959, 13
#   [literature/rates/RoucoEscorial_2023.pdf]
# Fong et al. (2015) ApJ 815, 102 [literature/rates/Fong_2015.pdf]
# Jet half-opening angle bands per class.
# ─────────────────────────────────────────────────────────────────────
def test_class_theta_j_sbgrb_band_is_rouco_escorial_2023():
    """`CLASS_THETA_J['sbGRB']` is the Rouco Escorial et al. (2023) median.

    Their Sec. 5.2 and abstract: theta_j = 6.1 (+9.3 / -3.2) deg, 68 percent
    on the full distribution, from jet measurements alone.  Their median
    beaming factor for that sample is 0.6e-2 (Sec. 5.4).
    """
    from grb_rates import CLASS_THETA_J, beamed_rate

    sb = CLASS_THETA_J["sbGRB"]
    assert sb["fid"] == pytest.approx(6.1, abs=1e-12), sb["fid"]
    assert sb["lo"] == pytest.approx(6.1 - 3.2, abs=1e-12), sb["lo"]
    assert sb["hi"] == pytest.approx(6.1 + 9.3, abs=1e-12), sb["hi"]
    assert float(beamed_rate(1.0, sb["fid"])) == pytest.approx(0.006, abs=5e-4)


def test_rouco_escorial_2023_table_4_angles():
    """The ten measured jets of Table 4, against the beaming factors printed in
    its column 9 and the mean-beaming angles quoted in Section 3.5."""
    from grb_rates import (
        ROUCO23_JET_ANGLES_DEG,
        ROUCO23_WIDE_JETS_DEG,
        beamed_rate,
        mean_beaming_angle,
    )

    f_b_table = {
        "050724A": 1.7e-1, "051221A": 7.2e-3, "111020A": 1.0e-2, "130603B": 2.1e-3,
        "140903A": 1.6e-3, "150424A": 2.8e-3, "160821B": 1.1e-2, "200411A": 3.9e-4,
        "200522A": 5.8e-3, "211106A": 3.9e-2,
    }  # fmt: skip
    assert set(ROUCO23_JET_ANGLES_DEG) == set(f_b_table)
    for burst, (theta, _, _) in ROUCO23_JET_ANGLES_DEG.items():
        assert float(beamed_rate(1.0, theta)) == pytest.approx(f_b_table[burst], rel=0.07), burst
    jets = [t[0] for t in ROUCO23_JET_ANGLES_DEG.values()]
    assert mean_beaming_angle(jets) == pytest.approx(3.8, abs=0.05)
    assert ROUCO23_WIDE_JETS_DEG == (20.0,) * 6
    assert mean_beaming_angle([*jets, *ROUCO23_WIDE_JETS_DEG]) == pytest.approx(4.7, abs=0.05)


def test_class_theta_j_lbgrb_band_is_the_project_heuristic():
    """`CLASS_THETA_J['lbGRB']` is the project's 5 to 8 deg band.

    CODE HEURISTIC; not from any single paper.  Gottlieb et al. (2023)
    Sec. 3 and Gottlieb et al. (2025) Eq. 10 both adopt the Fong et al.
    (2015) beaming range 0.01 <= f_b <= 0.11 for every class, so they do
    not supply an lbGRB angle.  No figure uses this band; the test pins the
    numbers.
    """
    from grb_rates import CLASS_THETA_J

    lb = CLASS_THETA_J["lbGRB"]
    assert lb["lo"] == pytest.approx(5.0, abs=1e-12), lb["lo"]
    assert lb["fid"] == pytest.approx(6.5, abs=1e-12), lb["fid"]
    assert lb["hi"] == pytest.approx(8.0, abs=1e-12), lb["hi"]


def test_fong_2015_comparison_angle_gives_their_beaming_factor():
    """`THETA_J_FONG15_DEG` is the Fong et al. (2015) median, 16 +/- 10 deg.

    Sec. 5.2 and Fig. 8 (11 bursts, 30 deg cap).  They quote the median
    beaming factor as f_b = 0.04 (+0.07 / -0.03) and f_b^-1 = 27;
    1 - cos(16 deg) = 0.0387 rounds to the first and inverts to 25.8.
    """
    from grb_rates import THETA_J_FONG15_DEG, beamed_rate

    assert THETA_J_FONG15_DEG == pytest.approx(16.0, abs=1e-12)
    f_b = float(beamed_rate(1.0, THETA_J_FONG15_DEG))
    assert f_b == pytest.approx(0.04, abs=0.005), f_b
    assert 1.0 / f_b == pytest.approx(27.0, abs=1.5), 1.0 / f_b


# ─────────────────────────────────────────────────────────────────────
# Fong et al. (2022) ApJ 940, 56 [arXiv:2206.01763]
# Du et al. (2025) ApJL 987, L13, Table 2
# Swift-BAT observing envelope + sky fraction, used for the
# Section 3.5 BRIGHT counts-to-rate-density conversion.
# ─────────────────────────────────────────────────────────────────────
def test_swift_bright_window_matches_fong_2022_sample_span():
    """`T_SWIFT_BRIGHT_YR` must span the Fong+ 2022 BRIGHT catalogue window.

    Fong et al. (2022, ApJ 940, 56, arXiv:2206.01763) Sec. 3 defines
    the BRIGHT sample as "107 events discovered over 2004-2021 which
    meet the criteria for our starting sample" (p. 4), i.e. from Swift's
    launch in November 2004 through the sample cutoff at December 2021.
    That envelope is ~17.1 detector-frame years; allowance kept for the
    exact launch-to-cutoff arithmetic and any downstream re-cut.
    """
    from grb_rates import T_SWIFT_BRIGHT_YR

    assert 16.5 <= T_SWIFT_BRIGHT_YR <= 17.5, (
        f"T_SWIFT_BRIGHT_YR = {T_SWIFT_BRIGHT_YR} yr is outside the "
        f"Fong+ 2022 BRIGHT window [16.5, 17.5] yr."
    )


def test_bat_sky_fraction_matches_du_2025_table_2():
    """`F_SKY_BAT` is the Du et al. (2025) Table 2 Swift/BAT field of view.

    Du et al. (2025, ApJL 987, L13) Table 2 list Omega = 1.40 sr for
    Swift/BAT, so Omega / 4pi = 0.1114.  It replaced an unsourced 1/6 that
    had been credited to Ghirlanda et al. (2016), who give no BAT value.
    """
    from grb_rates import F_SKY_BAT

    assert F_SKY_BAT == pytest.approx(1.40 / (4.0 * np.pi), rel=1e-12)


# ─────────────────────────────────────────────────────────────────────
# Kawaguchi et al. (2015) PRD 92, 024014 [literature/classification/Kawaguchi_2015.pdf]
# MISALIGNMENT_SYSTEMATIC_FACTOR is a code heuristic; no paper sets it.
# ─────────────────────────────────────────────────────────────────────
def test_kawaguchi_2015_misalignment_factor_in_physical_band():
    """`MISALIGNMENT_SYSTEMATIC_FACTOR = 0.5` must be in [0.4, 0.7].

    Kawaguchi et al. (2015) PRD 92, 024014 show that tilt suppresses the
    BHNS disk.  The population factor 0.5 and the band [0.4, 0.7] are code
    heuristics, pinned here so the fiducial cannot drift unnoticed; they
    are not derived from a published tilt distribution.
    """
    from grb_rates import MISALIGNMENT_SYSTEMATIC_FACTOR

    assert 0.4 <= MISALIGNMENT_SYSTEMATIC_FACTOR <= 0.7, (
        f"MISALIGNMENT_SYSTEMATIC_FACTOR = {MISALIGNMENT_SYSTEMATIC_FACTOR} "
        f"is outside the heuristic band [0.4, 0.7]."
    )


# ─────────────────────────────────────────────────────────────────────
# Levina et al. (2026) arXiv:2601.20202 [literature/shared/Levina_2026.pdf]
# Table 1: TNG100-1 best-fit S(Z, z) parameters (project fiducial).
# Eq. (2) Madau and Dickinson (2014) S(z), Eq. (3-6) Azzalini skew-log-normal
# dP/dlnZ; the COMPAS ``find_metallicity_distribution`` parametrisation maps
# Levina's omega_0 / omega_z onto COMPAS sigma_0 / sigma_z with alpha as the
# skewness parameter.
# ─────────────────────────────────────────────────────────────────────
def test_levina_2026_tng100_mssfr_parameters_match_table_1():
    """MSSFR_PARAMS_LEVINA26_TNG100 must match Levina+ 2026 Table 1, TNG100-1 column."""
    from grb_rates import MSSFR_PARAMS_LEVINA26_TNG100 as P

    assert P["mu0"] == pytest.approx(0.0247, rel=1e-9), P["mu0"]
    assert P["muz"] == pytest.approx(-0.0521, rel=1e-9), P["muz"]
    assert P["sigma_0"] == pytest.approx(1.1509, rel=1e-9), P["sigma_0"]
    assert P["sigma_z"] == pytest.approx(0.0477, rel=1e-9), P["sigma_z"]
    assert P["alpha"] == pytest.approx(-1.8801, rel=1e-9), P["alpha"]


def test_levina_2026_tng100_sfr_parameters_match_table_1():
    """SFR_PARAMS_LEVINA26_TNG100 must match Levina+ 2026 Table 1, TNG100-1 column."""
    from grb_rates import SFR_PARAMS_LEVINA26_TNG100 as S

    assert S["a"] == pytest.approx(0.0172, rel=1e-9), S["a"]
    assert S["b"] == pytest.approx(1.4425, rel=1e-9), S["b"]
    assert S["c"] == pytest.approx(4.5299, rel=1e-9), S["c"]
    assert S["d"] == pytest.approx(6.2261, rel=1e-9), S["d"]


def test_levina_2026_star_formation_onset_is_z14():
    """Z_FIRST_SF_LEVINA26 must match Levina+ 2026 v2 Sec. 4.1.1 (z = 14)."""
    from grb_rates import Z_FIRST_SF_LEVINA26

    assert Z_FIRST_SF_LEVINA26 == 14.0


@pytest.mark.requires_compas
def test_levina_2026_tng100_sfr_peak_around_z_2p7():
    """Levina+ 2026 TNG100-1 SFR peak sits at z ~ 2.74.

    The TNG-fit d = 6.2261 (vs Neijssel d = 4.7) and c = 4.53 (vs 2.9)
    together with the shallower low-z slope b = 1.44 push the peak of
    ``a*(1+z)^b / (1 + ((1+z)/c)^d)`` to z ~ 2.7, later than Madau-Fragos
    or the Neijssel COMPAS default.  Anchored to the closed-form peak
    ``z_peak = c * (b/(d-b))**(1/d) - 1`` so a drift in any of the four
    parameters surfaces here, not deep inside a rate calculation.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import find_sfr

    from grb_rates import SFR_PARAMS_LEVINA26_TNG100

    z = np.linspace(0.0, 8.0, 4001)
    sfr = find_sfr(z, **SFR_PARAMS_LEVINA26_TNG100)
    z_peak = float(z[np.argmax(sfr)])
    a, b, c, d = (  # noqa: F841
        SFR_PARAMS_LEVINA26_TNG100["a"],
        SFR_PARAMS_LEVINA26_TNG100["b"],
        SFR_PARAMS_LEVINA26_TNG100["c"],
        SFR_PARAMS_LEVINA26_TNG100["d"],
    )
    z_peak_analytic = c * (b / (d - b)) ** (1.0 / d) - 1.0
    assert abs(z_peak - z_peak_analytic) <= 0.10, (z_peak, z_peak_analytic)
    assert 2.5 <= z_peak <= 3.0, z_peak


# ─────────────────────────────────────────────────────────────────────
# LVK GWTC-5.0 population: LVK 2026, arXiv:2605.27226.
# ─────────────────────────────────────────────────────────────────────
def test_lvk_gwtc5_local_rates_match_lvk_2026():
    """LVK_GWTC5_LOCAL_RATES pin LVK 2026 (GWTC-5.0) 90 percent CRs.

    LVK 2026, "GWTC-5.0: Population Properties of Merging Compact
    Binaries", arXiv:2605.27226.  The paper reports the intrinsic
    merger rate density as the "Joint" row of Table 2, the union of the
    PixelPop (weakly-modelled) and FullPop (strongly-modelled) 90
    percent credible intervals, marginalising over modelling-systematic
    uncertainty between the two population approaches:

        BNS  : 5.1  - 154.7 Gpc^-3 yr^-1  (z = 0)
        NSBH : 6.7  -  32.8 Gpc^-3 yr^-1  (z = 0)
        BBH  : 27.5 -  49.4 Gpc^-3 yr^-1  (z = 0.2)

    These supersede the GWTC-4 values (Abac+ 2025, arXiv:2508.18083;
    BNS 7.6-250, NSBH 9.1-84, BBH 14-26); GWTC-5.0 added no new BNS or
    NSBH candidates, so the NS-side bands tightened.  This anchor fails
    loudly if the constants drift from the GWTC-5.0 paper numbers.
    """
    from grb_rates import LVK_GWTC5_LOCAL_RATES

    expected = {
        "BNS": (5.1, 154.7),
        "NSBH": (6.7, 32.8),
        "BBH": (27.5, 49.4),
    }
    for pop, (lo, hi) in expected.items():
        assert pop in LVK_GWTC5_LOCAL_RATES, f"LVK_GWTC5_LOCAL_RATES missing {pop!r}"
        assert LVK_GWTC5_LOCAL_RATES[pop]["R_lo"] == pytest.approx(lo, rel=1e-9), (
            f"LVK_GWTC5_LOCAL_RATES[{pop!r}]['R_lo'] = "
            f"{LVK_GWTC5_LOCAL_RATES[pop]['R_lo']}, expected {lo} (LVK 2026)."
        )
        assert LVK_GWTC5_LOCAL_RATES[pop]["R_hi"] == pytest.approx(hi, rel=1e-9), (
            f"LVK_GWTC5_LOCAL_RATES[{pop!r}]['R_hi'] = "
            f"{LVK_GWTC5_LOCAL_RATES[pop]['R_hi']}, expected {hi} (LVK 2026)."
        )
        assert "arXiv:2605.27226" in LVK_GWTC5_LOCAL_RATES[pop]["reference"], (
            f"LVK_GWTC5_LOCAL_RATES[{pop!r}] missing arXiv:2605.27226 reference; "
            f"got {LVK_GWTC5_LOCAL_RATES[pop]['reference']!r}."
        )


# ─────────────────────────────────────────────────────────────────────
# Cosmology pin: Planck Collaboration 2016, A&A 594, A13.
# ─────────────────────────────────────────────────────────────────────
def test_planck15_cosmology_constants_match_compas_pin():
    """Planck 2015 H0 / Omega_m / Omega_Lambda must match COMPAS pin.

    Project cosmology (Ade et al. 2016, A&A 594, A13, TT+lowP+lensing+ext;
    matches COMPAS FastCosmicIntegration TNG-consistent default):

        H0 = 67.74 km/s/Mpc, Omega_m = 0.3089, Omega_Lambda = 0.6911.

    Mixing with Planck 2018 introduces ~2 percent inconsistencies at
    high z; that drift is enough to shift class fractions
    substantively.

    Note: ``astropy.cosmology.Planck15.Om0 = 0.3075`` is from the
    Planck 2015 baseline TT+lowP column (Ade et al. 2016, Table 4);
    `grb_constants.py` quotes Om0 = 0.3089 from the TT+lowP+lensing+ext
    column.  The project's stated value sits 1.4 sigma from the astropy
    default; the strict_paper test surfaces that discrepancy with a
    0.005 absolute tolerance band that admits either Planck 2015 column.
    A future change should reconcile by either updating the docstrings
    to 0.3075 or constructing an explicit
    `FlatLambdaCDM(H0=67.74, Om0=0.3089)` cosmology.
    """
    from astropy.cosmology import Planck15

    assert abs(Planck15.H0.value - 67.74) < 0.01, (
        f"astropy.Planck15.H0 = {Planck15.H0.value} drifted from "
        f"the project cosmology pin 67.74 km/s/Mpc (Ade et al. 2016)."
    )
    assert abs(Planck15.Om0 - 0.3089) <= 0.005, (
        f"astropy.Planck15.Om0 = {Planck15.Om0} more than 0.005 from "
        f"project cosmology pin 0.3089 (Ade et al. 2016, TT+lowP+lensing+ext)."
    )
    assert abs(Planck15.Ode0 - 0.6911) <= 0.005, (
        f"astropy.Planck15.Ode0 = {Planck15.Ode0} more than 0.005 from "
        f"project cosmology pin 0.6911 (Ade et al. 2016)."
    )


# ─────────────────────────────────────────────────────────────────────
# Bardeen, Press and Teukolsky (1972) ApJ 178, 347 [literature/classification/Bardeen_1972.pdf]
# ISCO closed-form anchor values (extends test_isco.py).
# ─────────────────────────────────────────────────────────────────────
def test_bardeen_1972_isco_textbook_anchors():
    """`r_isco(0) = 6`, `r_isco(+1) ~ 1`, `r_isco(-1) ~ 9` per Bardeen Eq. 2.21.

    Three textbook anchor values for the ISCO in units of GM_BH/c^2:
    Schwarzschild (chi = 0) at r = 6, prograde extremal Kerr at r = 1,
    retrograde extremal at r = 9.  Anchored against Bardeen, Press
    and Teukolsky (1972) ApJ 178, 347, Eq. 2.21.
    """
    from grb_classification import r_isco

    assert r_isco(0.0) == pytest.approx(6.0, rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # |a|=1 triggers clip warning
        assert r_isco(+1.0) == pytest.approx(1.0, abs=5e-3)
        assert r_isco(-1.0) == pytest.approx(9.0, abs=5e-3)


# ─────────────────────────────────────────────────────────────────────
# Gottlieb (2023, 2025) classification thresholds [literature/classification/Gottlieb_2023.pdf,
# literature/classification/Gottlieb_2024.pdf]
# ─────────────────────────────────────────────────────────────────────
def test_gottlieb_2023_disk_mass_thresholds_match_paper():
    """BHNS disk-mass thresholds must equal Gottlieb (2023) Sec. 4 / Fig. 6."""
    from grb_classification import MDISK_LONG, MDISK_SHORT

    assert MDISK_SHORT == pytest.approx(0.01, rel=1e-9), MDISK_SHORT
    assert MDISK_LONG == pytest.approx(0.10, rel=1e-9), MDISK_LONG


def test_grid_class_labels_match_chen_gottlieb_2026_taxonomy():
    """`GRID_CLASS_LABELS` must encode the BNS display classes of Chen and
    Gottlieb (2026, Sec. 2) and the Gottlieb et al. 2025 BHNS classes.

    The label map drives the Section 2.2 decision tree: integers
    1 to 4 are the BNS classes (No GRB, lbGRB + red KN (HMNS),
    sbGRB + blue KN, lbGRB + red KN (BNS disk)) and integers 5 to 6
    are the BHNS classes (Faint lbGRB (BHNS), lbGRB + red KN (BHNS
    disk)).  Integer 0 is reserved for background (BBH or
    out-of-range) and is intentionally absent from the map.

    A future refactor that reshuffles the integers would silently
    mistint every cell on the Section 2.3 colourbar; pinning the exact
    label-to-integer mapping here catches that drift.
    """
    from grb_classification import GRID_CLASS_LABELS

    expected = {
        1: "No/faint GRB (BNS)",
        2: "lbGRB + red KN (HMNS)",
        3: "sbGRB + blue KN (long-lived NS)",
        4: "lbGRB + red KN (BNS disk)",
        5: "Faint lbGRB (BHNS)",
        6: "lbGRB + red KN (BHNS disk)",
    }
    assert GRID_CLASS_LABELS == expected, GRID_CLASS_LABELS


# ─────────────────────────────────────────────────────────────────────
# Broekgaarden et al. (2021) [literature/shared/Broekgaarden_2021.pdf]
# Project-level NS_MAX_BNS pin.
# ─────────────────────────────────────────────────────────────────────
def test_metallicity_grid_endpoints_and_size_match_broekgaarden_2021_prior():
    """`METALLICITY_GRID` must encode the Broekgaarden+ 2021 prior schema.

    Broekgaarden et al. (2021) arXiv:2103.02608 Sec. 3.2 describes the
    COMPAS metallicity prior as approximately log-uniform on
    ``Z in [1e-4, 3e-2]`` discretised to 53 bins.  A future drift
    (a duplicated end value, an inserted bin, or a copy-edit that
    shifts an endpoint) would silently re-bin every downstream
    rate computation that uses this grid.  Pinning the size and
    both endpoints here turns that drift into an immediate failure.
    """
    from grb_io import METALLICITY_GRID

    assert len(METALLICITY_GRID) == 53, len(METALLICITY_GRID)
    assert METALLICITY_GRID[0] == pytest.approx(1e-4, rel=1e-12), METALLICITY_GRID[0]
    assert METALLICITY_GRID[-1] == pytest.approx(3e-2, rel=1e-12), METALLICITY_GRID[-1]


def test_metallicity_grid_is_approximately_log_uniform():
    """`METALLICITY_GRID` log-spacing variation stays under 1.0.

    Broekgaarden+ 2021 Sec. 3.2 describes the prior as
    "approximately log-uniform"; the actual COMPAS grid has a
    measurable but bounded variation in log spacing (the relative
    range ``(max - min) / mean`` evaluates to roughly 0.85 on the
    current 53-entry grid).  A relative range of 1.0 is a
    conservative regression sentinel: an accidental linear-spaced
    insertion would land an outlier spacing well above this bound,
    while the documented log-uniform curvature stays comfortably
    inside.
    """
    from grb_io import METALLICITY_GRID

    log_z = np.log10(METALLICITY_GRID)
    dlog = np.diff(log_z)
    rel_range = (dlog.max() - dlog.min()) / dlog.mean()
    assert rel_range < 1.0, (
        f"METALLICITY_GRID log-spacing relative range = {rel_range:.3f} "
        f"exceeds 1.0; the grid is no longer approximately log-uniform "
        f"per Broekgaarden+ 2021 Sec. 3.2."
    )
    # Bonus: all spacings should be strictly positive (already
    # implied by the strict-monotonicity unit test).
    assert (dlog > 0).all()


# ─────────────────────────────────────────────────────────────────────
# Section 2.3 mass-plane anchors.
#
# These pin the literature numbers that the two Section 2.3 figures of
# grb_main.ipynb display directly: the observed BNS GW event coordinates
# (Abbott+ 2019, 2020), the COMPAS Model A NS-mass cap shown in the
# panel extent, and the three boundary-line constants drawn in the
# legend (M_thresh = 2.79 Msun, 1.2 M_TOV = 2.64 Msun, q = 1.2).
# A drift in any of these is a drift between the legend and the data,
# which is the visible form of "honest plot" the audit guards against.
# ─────────────────────────────────────────────────────────────────────
def test_observed_gw_events_match_abbott_2019_2020():
    """`OBSERVED_GW_EVENTS` coordinates must sit inside the Abbott+ 2019 / 2020 low-spin 90% CR.

    GWTC-1 (Abbott et al. 2019, PRX 9, 031040) Table III (low-spin prior)
    reports GW170817 medians ``M1 = 1.46 +0.12/-0.10`` and
    ``M2 = 1.27 +0.09/-0.09 Msun``, which are the pinned point and its
    90% CR.
    Abbott et al. (2020) ApJL 892, L3 Table 1 (low-spin prior) reports
    GW190425 component-mass 90% CR ``M1 in [1.60, 1.87]``,
    ``M2 in [1.46, 1.69] Msun``; the pinned point ``M1 = 1.742,
    M2 = 1.565 Msun`` is the 1D median of the public PhenomPNRT-LS samples,
    since the table has no medians.  These are the coordinates Section 2.3 of grb_main.ipynb
    annotates as star markers on the BNS panel; a drift means the
    labelled stars no longer sit inside the published low-spin CRs.
    """
    from grb_io import OBSERVED_GW_EVENTS

    assert set(OBSERVED_GW_EVENTS) >= {"GW170817", "GW190425"}, OBSERVED_GW_EVENTS

    gw170817 = OBSERVED_GW_EVENTS["GW170817"]
    assert gw170817["M1"] == pytest.approx(1.46, abs=0.02), gw170817
    assert gw170817["M2"] == pytest.approx(1.27, abs=0.02), gw170817
    assert "Abbott" in gw170817["reference"], gw170817["reference"]
    assert "PRX 9, 031040" in gw170817["reference"], gw170817["reference"]
    # m1 >= m2 invariant (Section 2.3 plots M2 on x-axis, M1 on y-axis).
    assert gw170817["M1"] >= gw170817["M2"], gw170817

    gw190425 = OBSERVED_GW_EVENTS["GW190425"]
    assert gw190425["M1"] == pytest.approx(1.742, abs=0.001), gw190425
    assert gw190425["M2"] == pytest.approx(1.565, abs=0.001), gw190425
    assert "Abbott" in gw190425["reference"], gw190425["reference"]
    assert "ApJL 892, L3" in gw190425["reference"], gw190425["reference"]
    assert gw190425["M1"] >= gw190425["M2"], gw190425


@pytest.mark.parametrize(
    "name, M1, M1_lo, M1_hi, M2, M2_lo, M2_hi",
    [
        # GWTC-1 (PRX 9, 031040) Table III, low-spin: 1.46 +0.12/-0.10,
        # 1.27 +0.09/-0.09.
        ("GW170817", 1.46, 1.36, 1.58, 1.27, 1.18, 1.36),
        # Abbott+ 2020 (ApJL 892, L3) Table 1, low-spin: m1 1.60-1.87,
        # m2 1.46-1.69; the point is the median of the public samples.
        ("GW190425", 1.742, 1.60, 1.87, 1.565, 1.46, 1.69),
    ],
)
def test_observed_gw_event_error_bars(name, M1, M1_lo, M1_hi, M2, M2_lo, M2_hi):
    """The 90% CRs quoted with the Section 2.3 star markers."""
    from grb_io import OBSERVED_GW_EVENTS

    ev = OBSERVED_GW_EVENTS[name]
    got = tuple(ev[k] for k in ("M1", "M1_lo", "M1_hi", "M2", "M2_lo", "M2_hi"))
    assert got == pytest.approx((M1, M1_lo, M1_hi, M2, M2_lo, M2_hi), abs=1e-9)
    assert ev["M1_lo"] <= ev["M1"] <= ev["M1_hi"]
    assert ev["M2_lo"] <= ev["M2"] <= ev["M2_hi"]


# ─────────────────────────────────────────────────────────────────────
# Broekgaarden et al. (2021) 20-model variation grid
# arXiv:2103.02608 (Table 2; physics knobs Sec. 3-5) + arXiv:2112.05763
# ─────────────────────────────────────────────────────────────────────
def test_broekgaarden21_grid_has_twenty_variations():
    """The model registry carries all 20 Broekgaarden+ 2021 variations.

    Broekgaarden et al. (2021), arXiv:2103.02608, vary one binary-physics
    assumption at a time around the fiducial Model A to produce a 20-model
    grid.  The project ships all 20 (paper-I letters A-O plus the five
    paper-II-only tokens EH, alpha0p1, alpha10, fWR0p1, fWR5).
    """
    from grb_io import BROEKGAARDEN21_MODELS

    assert len(BROEKGAARDEN21_MODELS) == 20, (
        f"registry has {len(BROEKGAARDEN21_MODELS)} models, expected the "
        f"20-variation Broekgaarden+ 2021 grid."
    )
    expected = {
        "A", "B", "C", "D", "E", "EH", "alpha0p1", "F", "G", "alpha10",
        "H", "I", "J", "K", "L", "M", "N", "O", "fWR0p1", "fWR5",
    }  # fmt: skip
    assert set(BROEKGAARDEN21_MODELS) == expected


def test_broekgaarden21_alpha_CE_grid_values():
    """alpha_CE spans {0.1, 0.5, 1.0, 2.0, 10.0} across the grid.

    Broekgaarden et al. (2021) Sec. 5.2 vary the common-envelope efficiency
    over half a dozen values bracketing the fiducial alpha_CE = 1.0:
    0.1 (alpha0p1), 0.5 (F), 2.0 (G), 10 (alpha10).  Every other variation
    holds the fiducial 1.0.
    """
    from grb_io import BROEKGAARDEN21_MODELS

    alphas = {m["alpha_ce"] for m in BROEKGAARDEN21_MODELS.values()}
    assert alphas == {0.1, 0.5, 1.0, 2.0, 10.0}
    assert BROEKGAARDEN21_MODELS["A"]["alpha_ce"] == 1.0
    assert BROEKGAARDEN21_MODELS["alpha0p1"]["alpha_ce"] == 0.1
    assert BROEKGAARDEN21_MODELS["F"]["alpha_ce"] == 0.5
    assert BROEKGAARDEN21_MODELS["G"]["alpha_ce"] == 2.0
    assert BROEKGAARDEN21_MODELS["alpha10"]["alpha_ce"] == 10.0


def test_broekgaarden21_mass_transfer_efficiency_grid_values():
    """Fixed mass-transfer efficiency beta in {0.25, 0.5, 0.75} for B/C/D.

    Broekgaarden et al. (2021) Sec. 5.1 replace the fiducial adaptive
    (response-based) mass-transfer efficiency with three fixed values.
    The fiducial run leaves ``beta`` unset (``None``).
    """
    from grb_io import BROEKGAARDEN21_MODELS

    betas = {m["beta"] for m in BROEKGAARDEN21_MODELS.values() if m["beta"] is not None}
    assert betas == {0.25, 0.5, 0.75}
    assert BROEKGAARDEN21_MODELS["B"]["beta"] == 0.25
    assert BROEKGAARDEN21_MODELS["C"]["beta"] == 0.5
    assert BROEKGAARDEN21_MODELS["D"]["beta"] == 0.75
    assert BROEKGAARDEN21_MODELS["A"]["beta"] is None


def test_broekgaarden21_ns_max_grid_values():
    """Maximum NS mass spans {2.0, 2.5, 3.0} Msun across the grid.

    Broekgaarden et al. (2021) Sec. 3.4: fiducial M_NS,max = 2.5 Msun,
    lowered to 2.0 (Model J) and raised to 3.0 (Model K).
    """
    from grb_io import BROEKGAARDEN21_MODELS

    ns_maxes = {m["ns_max"] for m in BROEKGAARDEN21_MODELS.values()}
    assert ns_maxes == {2.0, 2.5, 3.0}
    assert BROEKGAARDEN21_MODELS["J"]["ns_max"] == 2.0
    assert BROEKGAARDEN21_MODELS["K"]["ns_max"] == 3.0
    assert BROEKGAARDEN21_MODELS["A"]["ns_max"] == 2.5


def test_broekgaarden21_sn_kick_and_engine_grid_values():
    """Core-collapse kick sigma in {30, 100} km/s; rapid engine only for I.

    Broekgaarden et al. (2021): the ccSN Maxwellian kick dispersion is
    lowered from the fiducial Hobbs+ 2005 value to 100 km/s (Model M) and
    30 km/s (Model N); the rapid Fryer+ 2012 remnant prescription replaces
    the fiducial delayed engine in exactly one variation (Model I).
    """
    from grb_io import BROEKGAARDEN21_MODELS

    sigmas = {
        m["sigma_kick_kms"]
        for m in BROEKGAARDEN21_MODELS.values()
        if m["sigma_kick_kms"] is not None
    }
    assert sigmas == {30.0, 100.0}
    rapid = {s for s, m in BROEKGAARDEN21_MODELS.items() if m["engine"] == "rapid"}
    assert rapid == {"I"}
    assert BROEKGAARDEN21_MODELS["A"]["engine"] == "delayed"


def test_broekgaarden21_wolf_rayet_wind_grid_values():
    """Wolf-Rayet wind multiplier f_WR in {0.1, 5.0} for the WR variations.

    Broekgaarden et al. (2021) Sec. 5.3 scale the Wolf-Rayet mass-loss rate
    by 0.1 (fWR0p1) and 5 (fWR5) around the fiducial multiplier of 1.
    """
    from grb_io import BROEKGAARDEN21_MODELS

    fwr = {m["f_WR"] for m in BROEKGAARDEN21_MODELS.values() if m["f_WR"] is not None}
    assert fwr == {0.1, 5.0}
    assert BROEKGAARDEN21_MODELS["fWR0p1"]["f_WR"] == 0.1
    assert BROEKGAARDEN21_MODELS["fWR5"]["f_WR"] == 5.0


def test_broekgaarden22_paper_ii_letter_map():
    """`BROEKGAARDEN22_PAPER_II_LETTERS` maps paper I onto the paper II release.

    The Broekgaarden et al. (2022) Zenodo records relabel the grid; the two
    conventions agree through model E and diverge afterwards (paper II K is the
    optimistic-CE variation, not M_NS,max = 3.0 Msun).
    """
    from grb_io import BROEKGAARDEN21_MODELS, BROEKGAARDEN22_PAPER_II_LETTERS

    # Bijection covering exactly the 20 registry models.
    assert set(BROEKGAARDEN22_PAPER_II_LETTERS) == set(BROEKGAARDEN21_MODELS)
    letters = list(BROEKGAARDEN22_PAPER_II_LETTERS.values())
    assert sorted(letters) == list("ABCDEFGHIJKLMNOPQRST")
    # Agreement through E, then the documented divergence.
    for s in ("A", "B", "C", "D", "E"):
        assert BROEKGAARDEN22_PAPER_II_LETTERS[s] == s
    assert BROEKGAARDEN22_PAPER_II_LETTERS["EH"] == "F"
    assert BROEKGAARDEN22_PAPER_II_LETTERS["F"] == "H"
    assert BROEKGAARDEN22_PAPER_II_LETTERS["I"] == "L"
    assert BROEKGAARDEN22_PAPER_II_LETTERS["K"] == "N"


def test_broekgaarden22_paper_ii_labels_and_groups():
    """Labels and groups follow Broekgaarden et al. (2022) Table 1 and caption.

    Spot checks against the Label column, and the caption grouping: B to F
    mass transfer, G to K common envelope, L to R supernova, S and T WR winds.
    """
    from grb_io import (
        BROEKGAARDEN22_PAPER_II_GROUPS,
        BROEKGAARDEN22_PAPER_II_LABELS,
        BROEKGAARDEN22_PAPER_II_LETTERS,
    )

    letters = sorted(BROEKGAARDEN22_PAPER_II_LETTERS.values())
    assert sorted(BROEKGAARDEN22_PAPER_II_LABELS) == letters
    grouped = [m for ms in BROEKGAARDEN22_PAPER_II_GROUPS.values() for m in ms]
    assert grouped == letters
    assert BROEKGAARDEN22_PAPER_II_GROUPS["mass transfer"] == list("BCDEF")
    assert BROEKGAARDEN22_PAPER_II_GROUPS["common envelope"] == list("GHIJK")
    assert BROEKGAARDEN22_PAPER_II_GROUPS["supernova"] == list("LMNOPQR")
    assert BROEKGAARDEN22_PAPER_II_GROUPS["Wolf-Rayet winds"] == list("ST")
    assert BROEKGAARDEN22_PAPER_II_LABELS["B"] == r"$\beta=0.25$"
    assert BROEKGAARDEN22_PAPER_II_LABELS["F"] == "E + K"
    assert BROEKGAARDEN22_PAPER_II_LABELS["J"] == r"$\alpha_{\rm CE}=10$"
    assert BROEKGAARDEN22_PAPER_II_LABELS["L"] == "rapid SN"
    assert BROEKGAARDEN22_PAPER_II_LABELS["O"] == "no PISN"


def test_z_sun_matches_asplund_2009_photospheric():
    """``Z_SUN`` is the Asplund et al. (2009) photospheric metallicity."""
    from grb_constants import Z_SUN

    assert Z_SUN == pytest.approx(0.0142, abs=1e-5)


def test_metallicity_grid_is_the_broekgaarden_2021_table1_design_grid():
    """The 53-point grid is uniform in log Z, as Broekgaarden+ 2021 Table 1 states.

    Table 1 gives the metallicity range [0.0001, 0.03] "distributed using a
    uniform grid in log(Z_i) with 53 metallicities", and samples about 10^6
    binaries at each grid point.  Equal star-forming mass per point follows
    from that, and is what ``metallicity_prior_mass_fraction`` returns.

    The published values are rounded, most coarsely at the low-Z end, so the
    check is against the design grid rather than against uniform spacing:
    consecutive ln Z gaps in the stored values differ by a factor 2.54, which
    is rounding and not a real non-uniformity.
    """
    from grb_io import METALLICITY_GRID
    from grb_population import GRID_LOG_UNIFORM_RTOL, metallicity_prior_mass_fraction

    grid = np.unique(METALLICITY_GRID)
    assert grid.size == 53
    assert grid.min() == pytest.approx(1e-4)
    assert grid.max() == pytest.approx(0.03)

    design = np.geomspace(grid.min(), grid.max(), grid.size)
    assert np.abs(grid / design - 1.0).max() == pytest.approx(0.036, abs=0.005)
    np.testing.assert_allclose(grid, design, rtol=GRID_LOG_UNIFORM_RTOL)

    # Rounding, not physics: the stored spacings are far from uniform even
    # though the design grid is.
    gaps = np.diff(np.log(grid))
    assert gaps.max() / gaps.min() == pytest.approx(2.54, rel=0.02)

    f = metallicity_prior_mass_fraction(grid)
    np.testing.assert_allclose(f, 1.0 / grid.size, rtol=1e-12)


def test_ce_lambda_bifurcation_matches_broekgaarden_2022_fig1():
    """``Z_CE_LAMBDA_BIFURCATION`` is the Broekgaarden+ 2022 Fig. 1 artefact Z.

    Their Fig. 1 caption puts the artificial yield jump, from a bifurcation
    in the COMPAS common-envelope lambda values, at Z ~ 0.0105.  It has to
    sit strictly inside the simulated metallicity grid and below solar, or
    the Section 3.2 cut would either remove everything or nothing.
    """
    from grb_constants import Z_SUN
    from grb_io import METALLICITY_GRID
    from grb_population import Z_CE_LAMBDA_BIFURCATION

    assert Z_CE_LAMBDA_BIFURCATION == pytest.approx(0.0105, abs=1e-5)
    assert METALLICITY_GRID.min() < Z_CE_LAMBDA_BIFURCATION < Z_SUN
    # The cut has to separate the two grid points the step falls between,
    # otherwise it lands in the middle of a native bin.
    grid = np.unique(METALLICITY_GRID)
    below = grid[grid < Z_CE_LAMBDA_BIFURCATION].max()
    above = grid[grid > Z_CE_LAMBDA_BIFURCATION].min()
    assert below == pytest.approx(0.01018, rel=1e-3)
    assert above == pytest.approx(0.01137, rel=1e-3)


@pytest.mark.requires_data
def test_ce_lambda_bifurcation_is_visible_in_the_compas_lambda_column(bns_a_path):
    """The CE-lambda artefact is in the data, not only in a caption.

    Broekgaarden+ 2022 Fig. 1 attribute the yield step near Z = 0.0105 to
    "an artificial bifurcation in our lambda values for the common-envelope
    treatment in COMPAS at this Z", without saying what the lambda values do.
    Every Section 3.2 caveat and the shaded band rest on that claim, so it
    is checked against the stored lambda column instead of taken on trust.

    Model A adopts the Nanjing prescription.  Read the step off ``lambda1``
    only after dropping the events where star 1 has no envelope to unbind:
    there ``lambda1`` is exactly 1.0 as a default, and the share of such events
    jumps from 0.3 to 63 per cent across the step, so a median over the raw
    column tracks which star is the donor rather than the prescription.
    Restricted to real donors the median lambda falls by a factor 3 and the
    median envelope binding energy rises by a factor 4, which is the direction
    Broekgaarden+ 2022 Sec. 3.1 describe: more orbital energy is needed to
    unbind the envelope above Z = 0.0105.
    """
    import h5py

    from grb_population import Z_CE_LAMBDA_BIFURCATION

    with h5py.File(bns_a_path, "r") as f:
        ce = f["commonEnvelopes"]
        lam = ce["lambda1"][...].squeeze()
        lam_nanjing = ce["lambdaNanjing1"][...].squeeze()
        m_env = ce["massEnvelope1"][...].squeeze()
        binding = ce["bindingEnergy1"][...].squeeze()
        seed = ce["randomSeed"][...].squeeze()
        sys_seed = f["systems"]["SEED"][...].squeeze()
        sys_Z = f["systems"]["Metallicity1"][...].squeeze()

    live = np.isfinite(lam) & (lam > 0)
    assert np.isclose(lam[live], lam_nanjing[live]).all(), (
        "Model A is expected to adopt lambda_Nanjing; a different prescription "
        "would change what the artefact is"
    )
    # lambda1 == 1.0 is the no-envelope default, not a fitted lambda.
    clamped = np.isclose(lam, 1.0)
    assert (m_env[clamped] == 0).all()
    assert (binding[clamped] == 0).all()
    assert (m_env[~clamped] > 0).all()

    uniq, first = np.unique(sys_seed, return_index=True)
    Z = sys_Z[first[np.clip(np.searchsorted(uniq, seed), 0, uniq.size - 1)]]

    grid = np.unique(Z)
    below = grid[grid < Z_CE_LAMBDA_BIFURCATION].max()
    above = grid[grid > Z_CE_LAMBDA_BIFURCATION].min()
    assert below == pytest.approx(0.01018, rel=1e-3)
    assert above == pytest.approx(0.01137, rel=1e-3)

    donor = live & (m_env > 0)
    at_below = donor & np.isclose(Z, below, rtol=1e-4)
    at_above = donor & np.isclose(Z, above, rtol=1e-4)

    # Donor composition itself steps at the branch, which is why the cut matters.
    frac_below = float((~clamped)[np.isclose(Z, below, rtol=1e-4)].mean())
    frac_above = float((~clamped)[np.isclose(Z, above, rtol=1e-4)].mean())
    assert frac_below == pytest.approx(0.997, abs=0.01)
    assert frac_above == pytest.approx(0.369, abs=0.01)

    med_below = float(np.median(lam[at_below]))
    med_above = float(np.median(lam[at_above]))
    assert med_below == pytest.approx(0.387, rel=0.02)
    assert med_above == pytest.approx(0.125, rel=0.02)
    assert med_below / med_above > 2.0, "the bifurcation has to be a step, not a drift"

    # A lower lambda is a more tightly bound envelope, so the binding energy
    # has to move the other way for the Broekgaarden+ 2022 mechanism to hold.
    be_below = float(np.median(binding[at_below]))
    be_above = float(np.median(binding[at_above]))
    assert be_below == pytest.approx(1.10e48, rel=0.02)
    assert be_above == pytest.approx(4.31e48, rel=0.02)
    assert be_above / be_below > 2.0


def test_a_bh_fid_is_a_declared_fiducial_inside_the_foucart_calibration_range():
    """``A_BH_FID`` is a project choice, and every consumer must share it.

    No paper prefers chi_BH = 0.5.  What can be checked is that it sits inside
    the Foucart et al. (2018) calibration interval chi_BH in [-0.5, 0.9]
    (arXiv:1807.00011 Eq. 4), that it is the centre of the standard sweep, and
    that it lives in ``grb_classification`` rather than being retyped per notebook
    cell, which is how it drifted before: ``classify_bhns`` carried a literal
    0.5 default while the notebook defined its own copy twice.
    """
    import inspect

    from grb_classification import A_BH_FID, classify_bhns

    assert A_BH_FID == 0.5
    assert -0.5 <= A_BH_FID <= 0.9, "outside the Foucart 2018 calibrated chi range"
    assert A_BH_FID in (0.0, 0.3, 0.5, 0.7, 0.9)

    default = inspect.signature(classify_bhns).parameters["a_BH"].default
    assert default is A_BH_FID, (
        "classify_bhns no longer defaults to grb_classification.A_BH_FID; the fiducial "
        "spin has forked again."
    )


def test_pracchia_salafia_2026_power_law_dtd_intervals_match_table2():
    """Table 2 power-law DTD rows: alpha_tau and tau_min with 90 percent intervals."""
    from grb_rates import PRACCHIA_SALAFIA_2026_ELF_POWERLAW as elf
    from grb_rates import PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW as qusj

    assert (elf["alpha_tau"], elf["alpha_tau_plus90"], elf["alpha_tau_minus90"]) == (
        3.20,
        1.60,
        1.55,
    )
    assert (elf["tau_min_Gyr"], elf["tau_min_plus90_Gyr"], elf["tau_min_minus90_Gyr"]) == (
        0.03,
        0.28,
        0.02,
    )
    assert (qusj["alpha_tau"], qusj["alpha_tau_plus90"], qusj["alpha_tau_minus90"]) == (
        3.33,
        1.48,
        1.59,
    )
    assert (qusj["tau_min_Gyr"], qusj["tau_min_plus90_Gyr"], qusj["tau_min_minus90_Gyr"]) == (
        0.04,
        0.33,
        0.03,
    )
    # The Section 4.2 tau_min panel reads these intervals from the literature table.
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE as lit

    assert lit["PS26_ELF"]["tau_min_range_Gyr"] == pytest.approx((0.01, 0.31))
    assert lit["PS26_QUSJ"]["tau_min_range_Gyr"] == pytest.approx((0.01, 0.37))


def test_sgrb_dtd_powerlaw_literature_values_and_provenance():
    """Section 4.2 literature indices, each pinned to the paper it was read from.

    Gao 2025 Table 2: gamma = 2.04 +0.44 -0.48 (1 sigma), tau_min fixed at 10
    Myr.  Zevin et al. 2022 abstract: alpha = -1.83 +0.35 -0.39 and t_min =
    184 +67 -79 Myr (90 percent).  Khadkikar et al. 2026 (arXiv:2612.08246 v1)
    Sec. 3 and Table 2: alpha = -1.46 +0.28 -0.29 over 136 Myr to 11.4 Gyr and
    0.17 +0.20 -0.14 of mergers within 150 Myr (90 percent).  D'Avanzo et al. 2014 Sec. 4.2.4: n = -1.5
    favoured and -1 still acceptable among three fixed indices, 10 Myr cutoff.
    Wanderman and Piran 2015 Table 2 (power law, SFR1): 0.81 +0.25 -0.24 (1
    sigma), tau_min 20 Myr.  Chen et al. (arXiv:2402.03696) Sec. 4: alpha <=
    -2.0 at 90 percent.  Pins against the two summaries this table was first
    built from (Ghirlanda+ 2016's 20 Myr for D'Avanzo; Pracchia and Salafia
    2026's rounded "~1" and "1.5 - 2.2") and against the superseded PS26 v1
    Table 2 (ELF 80 Myr and 3.33, QUSJ 30 Myr and 3.08); the values pinned
    here are v2, the accepted A&A 710, A267 text.
    """
    from grb_delay_times import SGRB_DTD_POWERLAW_LITERATURE as lit

    assert set(lit) == {
        "PS26_ELF",
        "PS26_QUSJ",
        "Gao25",
        "Zevin22",
        "Khadkikar26",
        "DAvanzo14",
        "WP15",
        "MN25_slow",
        "MN25_fast",
        "Chen25",
    }
    assert lit["PS26_ELF"]["alpha_tau"] == 3.20 and lit["PS26_ELF"]["tau_min_Gyr"] == 0.03
    assert lit["PS26_QUSJ"]["alpha_tau"] == 3.33 and lit["PS26_QUSJ"]["tau_min_Gyr"] == 0.04
    assert lit["PS26_ELF"]["alpha_tau_lo"] == pytest.approx(1.65)
    assert lit["PS26_ELF"]["alpha_tau_hi"] == pytest.approx(4.80)
    assert lit["PS26_QUSJ"]["alpha_tau_lo"] == pytest.approx(1.74)
    assert lit["PS26_QUSJ"]["alpha_tau_hi"] == pytest.approx(4.81)
    for k in ("PS26_ELF", "PS26_QUSJ"):
        assert "v2" in lit[k]["source"] and "A267" in lit[k]["source"], k
    g = lit["Gao25"]
    assert (g["alpha_tau"], g["tau_min_Gyr"], g["ci"]) == (2.04, 0.01, "1 sigma")
    assert (g["alpha_tau_lo"], g["alpha_tau_hi"]) == (pytest.approx(1.56), pytest.approx(2.48))
    z = lit["Zevin22"]
    assert (z["alpha_tau"], z["tau_min_Gyr"], z["ci"]) == (1.83, 0.184, "90%")
    assert (z["alpha_tau_lo"], z["alpha_tau_hi"]) == (pytest.approx(1.48), pytest.approx(2.22))
    assert z["tau_min_range_Gyr"] == (pytest.approx(0.105), pytest.approx(0.251))
    k = lit["Khadkikar26"]
    assert (k["alpha_tau"], k["ci"], k["fit_window_Gyr"]) == (1.46, "90%", (0.136, 11.4))
    assert (k["alpha_tau_lo"], k["alpha_tau_hi"]) == (pytest.approx(1.18), pytest.approx(1.75))
    assert np.isnan(k["tau_min_Gyr"]), "the flexible DTD has no minimum delay"
    e = k["early_share"]
    assert (e["t_Gyr"], e["f"], k["t_max_Gyr"]) == (0.15, 0.17, 13.8)
    assert (e["f_lo"], e["f_hi"]) == (pytest.approx(0.03), pytest.approx(0.37))
    d = lit["DAvanzo14"]
    assert (d["alpha_tau"], d["alpha_tau_acceptable"], d["tau_min_Gyr"]) == (1.5, 1.0, 0.01)
    assert np.isnan(d["alpha_tau_lo"]) and np.isnan(d["alpha_tau_hi"]), (
        "D'Avanzo did not fit an interval"
    )
    w = lit["WP15"]
    assert (w["alpha_tau"], w["tau_min_Gyr"], w["ci"]) == (0.81, 0.02, "1 sigma")
    assert (w["alpha_tau_lo"], w["alpha_tau_hi"]) == (pytest.approx(0.57), pytest.approx(1.06))
    assert lit["Chen25"]["alpha_tau_lo"] == 2.0 and lit["Chen25"]["ci"] == "lower limit"
    ms, mf = lit["MN25_slow"], lit["MN25_fast"]
    assert (ms["alpha_tau"], ms["alpha_tau_lo"], ms["alpha_tau_hi"]) == (
        1.1,
        pytest.approx(0.95),
        pytest.approx(1.25),
    )
    assert (mf["alpha_tau"], mf["alpha_tau_lo"], mf["alpha_tau_hi"]) == (
        1.9,
        pytest.approx(1.5),
        pytest.approx(2.3),
    )
    for k, r in lit.items():
        assert r["source"].startswith("primary"), k


def test_pracchia_salafia_2026_mean_delay_intervals():
    """Sec. 3: <tau_d> = 77 +619 -65 Myr (ELF) and 105 +665 -93 Myr (QUSJ), median
    and 90 percent, for the power-law DTD (their Eq. 17)."""
    from grb_rates import PRACCHIA_SALAFIA_2026_ELF_POWERLAW as elf
    from grb_rates import PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW as qusj

    assert (elf["mean_tau_d_Myr"], elf["mean_tau_d_plus90_Myr"], elf["mean_tau_d_minus90_Myr"]) == (
        77,
        619,
        65,
    )
    assert (
        qusj["mean_tau_d_Myr"],
        qusj["mean_tau_d_plus90_Myr"],
        qusj["mean_tau_d_minus90_Myr"],
    ) == (105, 665, 93)


def test_dtd_index_windows_are_above_the_peaks_and_end_at_the_hubble_truncation():
    """CODE HEURISTIC windows of Section 4.3: contiguous, ending at 14.1 Gyr."""
    from grb_delay_times import DTD_INDEX_WINDOWS_MYR

    assert DTD_INDEX_WINDOWS_MYR == ((100.0, 1000.0), (1000.0, 14100.0))


def test_dutton_maccio14_c200_zeropoint_and_slope_at_z0():
    """`DUTTON14_C200` reproduces the Planck NFW c200-M200 fit (their Eq. 8/10/11).

    At z = 0 the relation is log10 c200 = 0.905 - 0.101 log10(M200/[1e12 h^-1 Msun]).
    """
    from grb_offsets import COSMOLOGY, MSUN_G, concentration_dutton_maccio
    from grb_offsets import DUTTON14_C200 as d

    assert d["b_0"] == pytest.approx(-0.101, abs=1e-6)
    assert d["b_z"] == pytest.approx(0.026, abs=1e-6)
    assert (d["a_0"] + d["a_inf_offset"]) == pytest.approx(0.905, abs=1e-6)
    assert d["z_scale"] == pytest.approx(0.617, abs=1e-6)
    assert d["z_index"] == pytest.approx(1.21, abs=1e-6)

    # A 1e12 h^-1 Msun halo at z = 0 has log10 c200 = 0.905 (c ~ 8.04).
    h = COSMOLOGY.H0.value / 100.0
    M200_g = (1e12 / h) * MSUN_G
    c = concentration_dutton_maccio(M200_g, 0.0)
    assert c == pytest.approx(10.0**0.905, rel=1e-6)


def test_fong22_host_normalised_offsets_match_table_4():
    """The host-normalised column reproduces Fong et al. (2022) Sec. 6.2.

    Table 4 gives an offset in units of r_e for 34 of the 83 bursts.  Their
    Sec. 6.2 quotes the observed median and its 16th to 84th percentile range
    as 1.45 r_e [-0.93, +2.57], which the transcribed column must return.
    """
    from grb_offsets import (
        FONG22_SGRB_HOST_NORMALISED_RE,
        FONG22_SGRB_NAMES,
        OBSERVED_SGRB_OFFSET_ERR_CLASSICAL_RE,
        OBSERVED_SGRB_OFFSETS_CLASSICAL_RE,
        OBSERVED_SGRB_OFFSETS_CLASSICAL_WITH_RE_KPC,
        OBSERVED_SGRB_OFFSETS_GOLD_RE,
        SGRB_RECLASSIFIED_AS_LGRB_KN,
    )

    table = FONG22_SGRB_HOST_NORMALISED_RE
    assert len(table) == 34
    assert set(table) <= set(FONG22_SGRB_NAMES)
    values = np.array([v[0] for v in table.values()])
    lo, med, hi = np.percentile(values, [16, 50, 84])
    assert med == pytest.approx(1.45, abs=0.005)
    assert med - lo == pytest.approx(0.93, abs=0.01)
    assert hi - med == pytest.approx(2.57, abs=0.01)
    assert table["090515"] == (13.98, 0.03)
    assert table["200522A"] == (0.24, 0.048)

    # The three bursts counted as LGRB-KNe all have a host fit, so 31 remain.
    assert all(n in table for n in SGRB_RECLASSIFIED_AS_LGRB_KN)
    assert OBSERVED_SGRB_OFFSETS_CLASSICAL_RE.size == 31
    assert OBSERVED_SGRB_OFFSET_ERR_CLASSICAL_RE.size == 31
    assert OBSERVED_SGRB_OFFSETS_CLASSICAL_WITH_RE_KPC.size == 31
    assert 0 < OBSERVED_SGRB_OFFSETS_GOLD_RE.size < 31
    assert np.all(np.isin(OBSERVED_SGRB_OFFSETS_GOLD_RE, OBSERVED_SGRB_OFFSETS_CLASSICAL_RE))


def test_kn_host_normalised_offsets_match_skobe_2026_table_2():
    """R/r50 for the kilonova events, in the filter Skobe et al. (2026) Fig. 2 uses.

    F160W, except F814W for 050709 and F150W for 230307A (their Fig. 2
    caption).  Their text quotes 12.92 for 230307A where Table 2 lists 13.20 in
    F150W; the table value is the one kept.
    """
    from grb_offsets import (
        OBSERVED_LGRB_KN_NAMES,
        OBSERVED_LGRB_KN_OFFSETS_R50,
        OBSERVED_SGRB_KN_NAMES,
        OBSERVED_SGRB_KN_OFFSETS_R50,
    )

    expected = {
        "200522A": 0.26,
        "170817A": 0.30,
        "130603B": 1.62,
        "150101B": 0.58,
        "160821B": 2.41,
        "060614": 0.94,
        "050709": 1.91,
        "211211A": 3.15,
        "230307A": 13.20,
    }
    got = dict(zip(OBSERVED_SGRB_KN_NAMES, OBSERVED_SGRB_KN_OFFSETS_R50))
    got.update(zip(OBSERVED_LGRB_KN_NAMES, OBSERVED_LGRB_KN_OFFSETS_R50))
    assert got == pytest.approx(expected)


def test_mandel26_offset_bound_matches_equation_4():
    """Mandel et al. (2026), ApJL 999, L29: Eq. 4.

    Eq. 4 is 17 kpc at 1e11 Msun with a -7/4 slope, and meets the 5 Mpc
    ceiling near its 4e9 Msun switch.
    """
    from grb_offsets import mandel26_max_offset_kpc

    assert mandel26_max_offset_kpc(1e11) == pytest.approx(17.0)
    assert mandel26_max_offset_kpc(1e10) == pytest.approx(17.0 * 10**1.75)
    assert mandel26_max_offset_kpc(1e9) == pytest.approx(5000.0)
    assert mandel26_max_offset_kpc(4.0001e9) == pytest.approx(5000.0, rel=0.06)


# ─────────────────────────────────────────────────────────────────────
# Chen and Gottlieb (2026) ApJ accepted, arXiv:2506.18151v2 [literature/classification/Chen_2026.pdf]
# Perna, Gottlieb, Shukla and Radice (2025) PRD 111, 063015 [literature/classification/Perna_2025.pdf]
# ─────────────────────────────────────────────────────────────────────
def test_chen_gottlieb_2026_thresholds_are_the_table_1_fiducial_row():
    """Chen and Gottlieb (2026) Table 1, fiducial row: k1 = 1.12 +0.12/-0.08,
    k2 = 1.36 +0.08/-0.09, k3 = 1.43 +0.07/-0.08, M_TOV = 2.21 +0.18/-0.13;
    q_low = 1.2 from Sec. 2."""
    from grb_classification import K_CG26_SIGMA, K_LS_CG26, K_PC_CG26, K_VL_CG26, Q_LOW_CG26
    from grb_constants import M_TOV

    assert (K_VL_CG26, K_LS_CG26, K_PC_CG26, Q_LOW_CG26) == (1.12, 1.36, 1.43, 1.2)
    assert K_CG26_SIGMA == {
        "k_vl": (0.08, 0.12),
        "k_ls": (0.09, 0.08),
        "k_pc": (0.08, 0.07),
        "m_tov": (0.13, 0.18),
    }
    assert 2.21 - 0.13 <= M_TOV <= 2.21 + 0.18, (
        "project M_TOV outside the Chen and Gottlieb 68 percent interval"
    )


def test_chen_gottlieb_split_agrees_with_perna_2025_numerical_relativity():
    """Perna et al. (2025) Sec. III.C and Fig. 5: the long/short-lived transition
    in 273 CoRe runs spans 1.3 <= M_ls / M_TOV <= 1.4."""
    from grb_classification import K_LS_CG26

    assert 1.3 <= K_LS_CG26 <= 1.4


# ─────────────────────────────────────────────────────────────────────
# Remaining Section 2.3, 3.1 and 5 inputs, each checked against the paper text
# (literature/HTML, or the PDF where no HTML exists).
# ─────────────────────────────────────────────────────────────────────
def test_tng_box_sizes_are_nelson_2019_table_1():
    """TNG50-1, TNG100-1 and TNG300-1 side lengths 35, 75 and 205 Mpc/h.

    Nelson et al. (2019), Comput. Astrophys. Cosmol. 6, 2, Table 1.
    """
    from grb_io import TNG_BOX_SIZE_MPC_H

    assert TNG_BOX_SIZE_MPC_H == {"TNG50-1": 35.0, "TNG100-1": 75.0, "TNG300-1": 205.0}


def test_hernquist_half_light_radius_ratio():
    """R_e = 1.8153 a for a Hernquist profile (Hernquist 1990, Eq. 38)."""
    from grb_offsets import HERNQUIST_RE_OVER_A, hernquist_scale_radius

    assert HERNQUIST_RE_OVER_A == 1.8153
    assert hernquist_scale_radius(1.8153) == pytest.approx(1.0)


def test_mandel26_constants_are_their_eq_4():
    """Mandel et al. (2026), arXiv:2512.12018 v2, Eq. 4: 17 kpc
    (M*/1e11)^(-7/4) above M* = 4e9 Msun, 5 Mpc below.
    """
    import grb_offsets as go

    assert go.MANDEL26_D_MAX_KPC == 5000.0
    assert go.MANDEL26_HOST_D_KPC == 17.0
    assert go.MANDEL26_HOST_MSTAR_PIVOT_MSUN == 1e11
    assert go.MANDEL26_HOST_MSTAR_MIN_MSUN == 4e9


def test_catalog_cosmology_is_the_fong22_and_skobe26_choice():
    """Flat, H0 = 69.6, Om0 = 0.286: Fong et al. (2022) Sec. 1 and Skobe et
    al. (2026, v2) Sec. 4.1, both citing Bennett et al. (2014).
    """
    from grb_offsets import CATALOG_COSMOLOGY

    assert CATALOG_COSMOLOGY.H0.value == 69.6
    assert CATALOG_COSMOLOGY.Om0 == 0.286
    assert CATALOG_COSMOLOGY.Ok0 == 0.0


def test_broekgaarden21_sampling_is_their_table_1():
    """Broekgaarden et al. (2021), arXiv:2103.02608, Table 1 and Sec. 2.2:
    m1 in [5, 150] Msun, m2 >= 0.1 Msun, f_bin = 1, about 1e6 binaries at
    each of 53 metallicities.
    """
    from grb_rates import BROEKGAARDEN21_SAMPLING

    assert BROEKGAARDEN21_SAMPLING == {
        "m1_min": 5.0,
        "m1_max": 150.0,
        "m2_min": 0.1,
        "f_bin": 1.0,
        "n_binaries_per_Z": 1.0e6,
        "n_metallicities": 53,
    }


def test_kilonova_offsets_are_skobe26_v2_table_2():
    """Skobe et al. (2026), v2, Table 2: redshift, physical offset (WMAP9)
    and R/r50 (F160W, except F814W for 050709 and F150W for
    230307A) for the five sGRB-KN and four lGRB-KN events.
    """
    import grb_offsets as go

    assert go.OBSERVED_SGRB_KN_NAMES == ("200522A", "170817A", "130603B", "150101B", "160821B")
    np.testing.assert_array_equal(
        go.OBSERVED_SGRB_KN_REDSHIFTS, [0.554, 0.0098, 0.356, 0.1341, 0.1613]
    )
    np.testing.assert_array_equal(
        go.OBSERVED_SGRB_KN_OFFSETS_KPC_WMAP9, [0.93, 2.125, 5.40, 7.35, 15.74]
    )
    np.testing.assert_array_equal(go.OBSERVED_SGRB_KN_OFFSETS_R50, [0.26, 0.30, 1.62, 0.58, 2.41])

    assert go.OBSERVED_LGRB_KN_NAMES == ("060614", "050709", "211211A", "230307A")
    np.testing.assert_array_equal(go.OBSERVED_LGRB_KN_REDSHIFTS, [0.125, 0.161, 0.0762, 0.065])
    np.testing.assert_array_equal(go.OBSERVED_LGRB_KN_OFFSETS_KPC_WMAP9, [0.70, 3.76, 7.92, 38.90])
    np.testing.assert_array_equal(go.OBSERVED_LGRB_KN_OFFSETS_R50, [0.94, 1.91, 3.15, 13.20])


def test_behroozi13_remaining_intrinsic_params():
    """The evolution terms the first Behroozi pin leaves out (Behroozi et al.
    2013, Sec. 5, intrinsic best fit).
    """
    from grb_offsets import BEHROOZI13_PARAMS as p

    assert (p["log10_eps_a"], p["log10_eps_z"]) == (-0.006, -0.000)
    assert p["alpha_a"] == 0.731
    assert (p["delta_a"], p["delta_z"]) == (2.608, -0.043)
    assert (p["gamma_a"], p["gamma_z"]) == (1.319, 0.279)


def test_mtov_brackets_raaijmakers21_combined_medians():
    """M_TOV = 2.2 sits between the Raaijmakers et al. (2021, v2) Table 2
    "Combined with" medians, 2.11 (CS) and 2.23 (PP).
    """
    from grb_constants import M_TOV

    assert M_TOV == 2.2
    assert 2.11 <= M_TOV <= 2.23


def test_r_isco_limits_bardeen72_eq_2_21():
    """Bardeen, Press & Teukolsky (1972), below Eq. 2.21: r_ms = 6M at a = 0,
    M (direct) and 9M (retrograde) at |a| = M.
    """
    from grb_classification import r_isco

    assert r_isco(0.0) == pytest.approx(6.0)
    assert r_isco(1.0 - 1e-12) == pytest.approx(1.0, abs=2e-3)
    assert r_isco(-(1.0 - 1e-12)) == pytest.approx(9.0, abs=1e-3)


def test_eos_models_match_kashyap22_table_1():
    """Kashyap et al. (2022, v2) Table I: M_g,max [Msun], R_1.4 [km] and
    Lambda_1.4; SLy is SRO(SLy).  The fiducial row is the project's M_TOV and the ns_radius default."""
    from grb_classification import EOS_FID, EOS_LAMBDA_1P4, EOS_MODELS, ns_radius
    from grb_constants import M_TOV

    table_1 = {
        "SLy": (2.05, 11.75),
        "SFHo": (2.06, 11.90),
        "BLh": (2.10, 12.42),
        "DD2": (2.42, 13.23),
    }
    # Kochankovski et al. (2025, v2) Table III, M_max and R_1.4.
    table_3 = {"DSH": (2.17, 11.73), "APR": (2.20, 11.57), "DSH large Mmax": (2.22, 12.65)}
    got = {k: (e["m_tov"], e["R_1p4_km"]) for k, e in EOS_MODELS.items()}
    assert got.pop(EOS_FID) == (M_TOV, float(ns_radius(1.4)))
    assert got == table_1 | table_3
    assert EOS_LAMBDA_1P4 == {"SLy": 310.44, "SFHo": 332.67, "BLh": 430.29, "DD2": 769.37}


def test_eos_intervals_mauviard25_and_koehn25():
    """Mauviard et al. (2025, v2) Table 2, and Koehn et al. (2025, v3) Table
    III, sets A and C, 95 percent: median, minus, plus."""
    from grb_classification import EOS_INTERVALS_95

    tables = {
        "Mauviard et al. (2025) PP": {
            "m_tov": (2.13, 0.18, 0.13),
            "R_1p4_km": (12.05, 0.79, 0.56),
        },
        "Mauviard et al. (2025) CS": {
            "m_tov": (2.05, 0.16, 0.24),
            "R_1p4_km": (11.71, 0.63, 0.71),
        },
        "Koehn et al. (2025) set A": {
            "m_tov": (2.25, 0.22, 0.42),
            "R_1p4_km": (12.26, 0.91, 0.80),
        },
        "Koehn et al. (2025) set C": {
            "m_tov": (2.30, 0.20, 0.07),
            "R_1p4_km": (12.17, 0.51, 0.46),
        },
    }
    assert set(EOS_INTERVALS_95) == set(tables)
    for source, rows in tables.items():
        for key, (mid, minus, plus) in rows.items():
            assert EOS_INTERVALS_95[source][key] == pytest.approx((mid - minus, mid + plus))


def test_eos_status_against_current_intervals():
    """DD2 misses every R_1.4 interval, three of four in M_TOV, and the Abbott et al.
    (2018, v2) Lambda_1.4 = 190 +390/-120.  SLy and SFHo miss only the M_TOV of Koehn et
    al. (2025) set C; the fiducial and BLh miss none."""
    from grb_classification import (
        EOS_INTERVALS_95,
        EOS_LAMBDA_1P4,
        EOS_MODELS,
        LAMBDA_1P4_ABBOTT18,
        M_TOV_ROMANI26,
        eos_outside_95,
    )

    pp, cs, set_a, set_c = EOS_INTERVALS_95
    outside = {k: {i: v for i, v in eos_outside_95(k).items() if v} for k in EOS_MODELS}
    assert outside == {
        "fiducial": {},
        "SLy": {"m_tov": [set_c]},
        "SFHo": {"m_tov": [set_c]},
        "BLh": {},
        "DSH": {},
        "APR": {"R_1p4_km": [set_c]},
        "DSH large Mmax": {"R_1p4_km": [pp, cs, set_c]},
        "DD2": {"m_tov": [pp, cs, set_c], "R_1p4_km": [pp, cs, set_a, set_c]},
    }
    # Romani et al. (2026, v1) abstract: M_TOV > 2.27 (2.12) at 1 (3) sigma.
    assert M_TOV_ROMANI26 == {"1 sigma": 2.27, "3 sigma": 2.12}
    below = {k for k, e in EOS_MODELS.items() if e["m_tov"] < M_TOV_ROMANI26["3 sigma"]}
    assert below == {"SLy", "SFHo", "BLh"}
    assert LAMBDA_1P4_ABBOTT18 == pytest.approx((190 - 120, 190 + 390))
    low, high = LAMBDA_1P4_ABBOTT18
    assert {k for k, v in EOS_LAMBDA_1P4.items() if not low <= v <= high} == {"DD2"}


def test_own_edges_of_the_tabulated_eos():
    """k_pc: k_th of Kashyap et al. (2022, v2) Table I.  k_vl: M_max / M_TOV = 1 + alpha
    P_k^beta of Gao et al. (2020) Eq. 10 and Table 1 (alpha in 1e-10 s^-beta, P_k in ms), and
    Margalit and Metzger (2017) Table 1 for SLy.  k_ls: Perna et al. (2025) Sec. III.C."""
    from grb_classification import EOS_FID, EOS_MODELS, EOS_OWN_EDGES, K_LS_PERNA25, eos_edges

    assert {k: e["k_pc"] for k, e in EOS_OWN_EDGES.items()} == {
        "SLy": 1.36,
        "SFHo": 1.37,
        "BLh": 1.39,
        "DSH": 1.332,
        "APR": 1.305,
        "DSH large Mmax": 1.419,
        "DD2": 1.35,
    }
    # Kochankovski et al. (2025, v2) Table III: M_thresh and M_max.
    for name, m_thresh, m_max in (
        ("DSH", 2.89, 2.17),
        ("APR", 2.87, 2.20),
        ("DSH large Mmax", 3.15, 2.22),
    ):
        assert EOS_OWN_EDGES[name]["k_pc"] == pytest.approx(m_thresh / m_max, abs=6e-4)
    both = (("SLy", 2.83, 2.05), ("SFHo", 2.87, 2.06), ("BLh", 2.99, 2.10), ("DD2", 3.31, 2.42))
    for name, m_thresh, m_max in both:
        assert 0.015 < m_thresh / m_max - EOS_OWN_EDGES[name]["k_pc"] < 0.036
    gao_table_1 = {"SLy": (2.311, -2.734, 0.55), "DD2": (2.269, -2.811, 0.65)}
    gao_table_1["APR"] = (2.095, -2.721, 0.51)  # their AP4
    for name, (alpha, beta, p_k) in gao_table_1.items():
        k_rot = 1 + alpha * 1e-10 * (p_k * 1e-3) ** beta
        assert EOS_OWN_EDGES[name]["k_vl"] == pytest.approx(k_rot, abs=0.005), name
    assert EOS_OWN_EDGES["SLy"]["k_vl"] == pytest.approx(2.43 / 2.05, abs=0.01)
    assert EOS_OWN_EDGES["SFHo"]["k_vl"] == EOS_OWN_EDGES["BLh"]["k_vl"] == 1.2
    assert 1.3 <= K_LS_PERNA25 <= 1.4
    assert set(EOS_OWN_EDGES) == set(EOS_MODELS) - {EOS_FID}
    for name in EOS_OWN_EDGES:
        k = eos_edges(name, own=True)
        assert 1 < k["k_vl"] < k["k_ls"] == K_LS_PERNA25 < k["k_pc"]
        assert eos_edges(name) == {"k_vl": 1.12, "k_ls": 1.36, "k_pc": 1.43}
    assert eos_edges(EOS_FID, own=True) == eos_edges(EOS_FID)


def test_ns_radius_against_tabulated_eos():
    """The heuristic R(M) against real tables: compactness within 2 percent of Kruger and
    Foucart (2020, v3) Table II, and R_1.6 within 0.15 km of Kashyap et al. (2022) Table I."""
    from grb_classification import EOS_MODELS, _compactness, ns_radius

    compactness = {
        "DD2": {1.2: 0.135, 1.25: 0.140, 1.35: 0.151, 1.4: 0.156, 1.5: 0.167, 1.6: 0.178},
        "SFHo": {1.2: 0.148, 1.25: 0.154, 1.35: 0.167, 1.4: 0.174, 1.46: 0.182},
    }  # fmt: skip
    r_16 = {"SLy": 11.59, "SFHo": 11.77, "BLh": 12.24, "DD2": 13.27}

    def radius(m, name):
        eos = EOS_MODELS[name]
        return ns_radius(m, R_1p4_km=eos["R_1p4_km"], M_TOV_local=eos["m_tov"])

    for name, rows in compactness.items():
        for m, c in rows.items():
            assert float(_compactness(m, radius(m, name))) == pytest.approx(c, rel=0.02), (name, m)
    for name, r in r_16.items():
        assert float(radius(1.6, name)) == pytest.approx(r, abs=0.15), name


def test_burns_2026_on_axis_rates_and_jet_angle():
    """Burns (2026, arXiv:2612.11665v1) Table 5, neutron star merger short GRBs on axis:
    bright 0.34 to 4.5 (best 0.51 to 0.96), all 3.7 to 190 (best 4.4 to 7.1); Sec. 3.5:
    median jet angle about 12 deg."""
    from grb_rates import BURNS26_ON_AXIS_RATES as r
    from grb_rates import THETA_J_BURNS26_DEG

    assert r["bright"] == {"L_min_erg_s": 5e49, "range": (0.34, 4.5), "best": (0.51, 0.96)}
    assert r["all"] == {"L_min_erg_s": 1e47, "range": (3.7, 190.0), "best": (4.4, 7.1)}
    assert THETA_J_BURNS26_DEG == 12.0


def test_cao_2026_local_rate():
    """Cao et al. (2026, arXiv:2609.35994v1) Sec. 3: 22.6 +15.0 -10.6 Gpc^-3 yr^-1."""
    from grb_rates import CAO26_LOCAL_RATE, cao26_interval

    assert (CAO26_LOCAL_RATE["R0_minus"], CAO26_LOCAL_RATE["R0_plus"]) == (10.6, 15.0)
    assert cao26_interval() == pytest.approx((12.0, 22.6, 37.6))


def test_disberg_2025_pulsar_kicks():
    """Disberg and Mandel (2025, arXiv:2505.22102v2) Table 1, parallax pulsars younger than
    10 Myr: mu = 5.60, sigma = 0.68, median 266 and mode 170 km/s.  The Hobbs et al. (2005)
    Maxwellian, sigma = 265 km/s, has a median about 50 percent higher (their Sec. 4)."""
    from grb_population import (
        KICK_LOGNORMAL_DISBERG25,
        KICK_SIGMA_CC_KMS,
        KICK_SIGMA_STRIPPED_KMS,
    )

    mu, width = KICK_LOGNORMAL_DISBERG25
    assert np.exp(mu) == pytest.approx(266.0, rel=0.02)
    assert np.exp(mu - width**2) == pytest.approx(170.0, rel=0.01)
    assert 1.5382 * KICK_SIGMA_CC_KMS == pytest.approx(408.0, abs=0.5)
    assert 1.5382 * 265.0 / 266.0 == pytest.approx(1.5, abs=0.05)
    # Broekgaarden et al. (2021) Table 1.
    assert (KICK_SIGMA_CC_KMS, KICK_SIGMA_STRIPPED_KMS) == (265.0, 30.0)


def test_virial_overdensity_against_dutton_2014_table_3(monkeypatch):
    """Bryan and Norman (1998) Eq. 6 in the Dutton and Maccio (2014) Planck cosmology
    (Omega_m = 0.3175, their Table 1), against the overdensities of their Table 3, which
    come from another fitting function (their Sec. 2.1)."""
    from astropy.cosmology import FlatLambdaCDM

    import grb_offsets as go

    monkeypatch.setattr(go, "COSMOLOGY", FlatLambdaCDM(H0=67.1, Om0=0.3175, Tcmb0=0.0))
    for z, published in ((0.0, 104.2), (0.5, 138.4), (1.0, 156.9), (2.0, 170.6), (5.0, 177.3)):
        assert go.virial_overdensity(z) == pytest.approx(published, rel=0.012), z
