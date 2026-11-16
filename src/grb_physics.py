"""
Shared physics functions for GRB classification from compact binary mergers.

Foucart et al. (2018) remnant mass formula, Kruger & Foucart (2020)
dynamical ejecta fits, NS equation-of-state helpers, and
Gottlieb et al. (2023, 2024) classification thresholds.

Cosmology
---------
One cosmology everywhere: ``COSMOLOGY``, the astropy ``Planck15`` instance
(H0 = 67.74 km/s/Mpc; Om0 = 0.3075 in baryons and cold dark matter plus one
0.06 eV neutrino, 0.3089 in total, the value IllustrisTNG ran with; radiation
included).  COMPAS ``FastCosmicIntegration`` defaults to Planck18, so every
call into it is handed ``COSMOLOGY`` explicitly; look-back times, angular
scales and the halo critical density read the same object.

Supernova engine
----------------
The COMPAS simulations (Broekgaarden et al. 2021, all five Tier-1 models
A, F, G, J, K) use the Fryer et al. (2012) *delayed* supernova
explosion mechanism (Broekgaarden+ 2021 Table 1; the rapid prescription
is Model I, a variation).  The delayed engine under-populates NS
gravitational masses from 1.65 to 1.80 Msun and leaves [1.70, 1.76)
Msun exactly empty, inherited from the Fryer 2012 Eqs. 18-20
remnant-mass jump at M_CO = 3.5 Msun, converted to gravitational mass by
Eq. 13 (Broekgaarden+ 2021 footnote 3).  The rapid engine does not share the void: Model I populates
[1.70, 1.76) with 812 systems where Model A has none, so the void is
specific to the delayed prescription.  Fixing it at the prescription
level (Mandel & Muller 2020) means re-running COMPAS, which is out of
scope here, so Model I (the rapid engine) is the only self-consistent
alternative on hand.

The mass treatment keeps the raw COMPAS masses under
:func:`cold_stable_ns_mask`; no remap onto an observed NS mass function is
applied.

Jet efficiency caveat
---------------------
The disk-mass-based GRB classifications assume 100% jet launching
efficiency above the disk-mass threshold.  In reality, the jet must
break out of the merger ejecta and the disk must reach the MAD
(magnetically arrested disk) state on a timescale shorter than the
accretion time (Gottlieb 2023).  Every disk-mass rate is therefore an
upper bound.
"""

import warnings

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
# Classification thresholds
# ---------------------------------------------------------------------------
Q_THRESH_BNS = 1.2  # BNS mass ratio q = M_max / M_min >= 1 (Gottlieb 2023, Sec. 4.1)
MDISK_SHORT = 0.01  # BHNS Faint-lbGRB / lbGRB-disk split [Msun] (Gottlieb 2023 Sec. 4.1)
MDISK_LONG = 0.1  # BHNS lbGRB + red KN (BHNS disk) [Msun] (Gottlieb 2023 Sec. 4.1)

A_BH_FID = 0.5
"""Fiducial dimensionless BH spin for the BHNS classification.

A project choice, not a measured or published value: it sits mid-range in the
Foucart et al. (2018) calibration interval chi_BH in [-0.5, 0.9] and is the
central point of the standard sweep {0.0, 0.3, 0.5, 0.7, 0.9}.  Every BHNS
result quoted at a single spin uses it, and Section 7 marginalises over the
sweep rather than relying on it.  Nothing in the literature prefers 0.5; treat
a result that changes qualitatively across the sweep as spin-limited."""

# ---------------------------------------------------------------------------
# Gottlieb et al. (2024) additions
# ---------------------------------------------------------------------------
M_TOV = 2.2
"""Maximum non-rotating NS mass [Msun].  Raaijmakers et al. (2021,
arXiv:2105.06981) combined NICER + GW + KN: 2.23 +0.14/-0.23 (PP),
2.11 +0.29/-0.16 (CS); 2.2 is a central estimate."""

K_THRESH_DEFAULT = 1.27
"""Default ratio M_THRESH / M_TOV.  CODE HEURISTIC: 1.27 appears in neither
Gottlieb paper.  It is their M_thresh = 2.8 Msun (Gottlieb 2023, Sec. 4.1) divided by
this project's M_TOV = 2.2 and rounded, so the default line sits at 2.794
Msun.  Gottlieb et al. (2024) Fig. 3 pair 2.8 Msun with M_TOV = 2.05, which
is k = 1.37.  This is NOT a value taken from the Bauswein Table I.  The prompt-collapse threshold
concept itself is from Bauswein et al. (2013, arXiv:1307.5191) and
Bauswein et al. (2020, arXiv:2004.00846), who find EOS-dependent
``k = M_thresh / M_TOV`` in the range ~1.3-1.7 (stiffer EOS -> larger
k); see also Koppel et al. (2019).  Override per-EOS for sensitivity
studies via the ``k_thresh`` kwarg of
``grb_classify.classify_bns_2024`` (see ``EOS_MODELS`` for tabulated
M_crit values per EOS)."""

M_THRESH = K_THRESH_DEFAULT * M_TOV  # 2.794 ~ 2.8 by default
"""Prompt-collapse total-mass threshold [Msun], expressed as
``K_THRESH_DEFAULT * M_TOV`` so EOS sweeps that change ``M_TOV`` also
move ``M_THRESH``."""

HMNS_FACTOR_DEFAULT = 1.2
"""Multiplier on ``M_TOV`` for the long-lived / short-lived HMNS split,
1.2 * M_TOV ~ 2.64 Msun.  The factor is published: Margalit and Metzger
(2017, ApJL 850, L19) find a long-lived supramassive remnant for
M_tot <~ 1.2 M_max, and Gottlieb et al. (2024) Fig. 3 place the long-lived
remnant at M_tot ~ 1.2 M_TOV, with M_TOV = 2.05.  CODE HEURISTIC: using it
as a sharp class edge at M_TOV = 2.2.  Neither paper draws one, and
Gottlieb et al. (2024) Fig. 1 put short-lived HMNSs at M_tot >~ 2.7 Msun.
Overrideable through the ``hmns_factor`` kwarg in ``grb_classify``."""

# ---------------------------------------------------------------------------
# EOS reference models
# ---------------------------------------------------------------------------
# M_crit : BNS prompt-collapse threshold binary mass [Msun].  Bauswein et al.
#          (2020, arXiv:2004.00846) Table I, M_thres(q = 1).  That table is the
#          right source rather than the earlier Bauswein et al. (2013) Table I:
#          it is one self-consistent study covering all four EOS used here
#          (APR4 appears there as "APR"), it surveys 40 EOS rather than 12, and
#          it resolves asymmetric binaries.  The 2013 table does not contain
#          APR at all, so it cannot source a value for it.
# R_1p4  : NS radius at 1.4 Msun [km].  SFHo 11.9 matches Steiner, Hempel and
#          Fischer (2013) Table 2 (11.88 km).  APR4 11.1 does not match Read et
#          al. (2009) Table III, which gives 11.43 km for AP4.  DD2 13.2 is not
#          tabulated in Typel et al. (2010), which defines the EOS but gives no
#          NS radii.  LS220 is Lattimer and Swesty (1991).  Bauswein tabulates
#          R_1.6, not R_1.4, so it is not the source for this column.  No cell
#          of grb_main.ipynb reads this column.
# M_TOV  : maximum non-rotating NS mass [Msun], same per-EOS sources, and
#          consistent with the Bauswein (2020) Table I M_max column to under
#          one percent for all four (2.187, 2.056, 2.041, 2.419).
EOS_MODELS = {
    "APR4": {"M_crit": 2.825, "R_1p4": 11.1, "M_TOV": 2.20},
    "SFHo": {"M_crit": 2.875, "R_1p4": 11.9, "M_TOV": 2.06},
    "LS220": {"M_crit": 2.975, "R_1p4": 12.7, "M_TOV": 2.04},
    "DD2": {"M_crit": 3.325, "R_1p4": 13.2, "M_TOV": 2.42},
}


# ---------------------------------------------------------------------------
# Chirp mass
# ---------------------------------------------------------------------------
def chirp_mass(m1, m2):
    """Chirp mass (m1 m2)^(3/5) / (m1 + m2)^(1/5) [Msun].

    Symmetric in (m1, m2); vectorises over arrays.
    """
    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


# ---------------------------------------------------------------------------
# ISCO
# ---------------------------------------------------------------------------
def r_isco(a_BH):
    """ISCO radius in units of G*M_BH/c^2 (Bardeen et al. 1972).

    Uses np.where so that a_BH = 0 maps to the prograde ISCO (sign = +1)
    without silently mis-handling small negative (retrograde) spins.

    Inputs with ``|a_BH| >= 1`` are unphysical (Kerr spins satisfy
    ``|a| < 1``) and would make ``(1 - a**2)**(1/3)`` complex,
    silently propagating ``complex128`` values through the entire
    Foucart chain.  Such inputs are clipped to +/- (1 - 1e-9) and a
    single aggregated warning is emitted.
    """
    a = np.asarray(a_BH, dtype=float)
    if np.any(np.abs(a) >= 1.0):
        n_bad = int(np.sum(np.abs(a) >= 1.0))
        warnings.warn(
            f"r_isco received {n_bad} spin values with |a| >= 1 "
            f"(max |a|={float(np.max(np.abs(a))):.6f}); clipping to "
            f"+/- (1 - 1e-9). Physical Kerr spins satisfy |a| < 1.",
            stacklevel=2,
        )
    a = np.clip(a, -1.0 + 1e-9, 1.0 - 1e-9)
    Z1 = 1 + (1 - a**2) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    Z2 = np.sqrt(3 * a**2 + Z1**2)
    sign = np.where(a >= 0, 1.0, -1.0)
    return 3 + Z2 - sign * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))


# ---------------------------------------------------------------------------
# Neutron star helpers
# ---------------------------------------------------------------------------
def ns_baryon_mass(M_NS):
    """Approximate NS baryon mass from gravitational mass [M_sun].

    M^b ~ M_g + A * M_g^2 with A = 0.080, the best fit over all EOSs for
    non-rotating NSs in Gao et al. (2020, Front. Phys. 15, 24603, Eq. 4 and
    abstract); the residual is up to about 0.12 Msun. Lattimer & Prakash
    (2001, ApJ 550, 426, Eq. 33) give the compactness form
    BE/M ~ 0.6 beta / (1 - 0.5 beta) instead.
    """
    return M_NS + 0.080 * M_NS**2


def ns_radius(M_NS, R_1p4_km=12.0, M_TOV_local=None):
    """Mass-dependent NS radius [km] (heuristic model).

    Phenomenological interpolation NOT derived from a specific EOS table.
    The cubic suppression R = R_1p4*(1 - 0.15*x^3) with x = (M - 1.4) /
    (M_TOV - 1.4) is anchored at M = 1.4 Msun so that R(1.4) = R_1p4_km
    exactly, matching the observational anchor (Raaijmakers et al. 2021,
    arXiv:2105.06981: R_1.4 = 12.18 +0.56/-0.79 km, CS model).  Above
    1.4 Msun the cubic suppression drops R by ~15% at M_TOV.

    Below 1.4 Msun this function returns ``R_1p4_km`` exactly (flat
    plateau).  This is a *modeling choice*, not a derivation: real NS
    R(M) sequences are nearly flat or weakly varying across 1.0 - 1.4
    Msun for most EOSs (small *increase* in R for stiff EOSs, small
    *decrease* for soft), but the qualitative direction is EOS-
    dependent and small in magnitude.  The plateau biases compactness
    by at most a few percent for low-mass NSs but is consequential for
    populations dominated by sub-1.4 Msun NSs (Galactic BNS, the
    sub-Chandrasekhar end of the COMPAS NS distribution).  Pass
    ``R_NS_km`` directly to ``foucart_disk_mass()`` for EOS-realistic
    low-mass behaviour.

    Qualitative behaviour:
      - Flat plateau at R_1p4_km for M < 1.4 Msun (modeling choice)
      - Steepening drop from 1.4 Msun to M_TOV (~15% below R_1.4)
      - No neutron star above M_TOV (returns NaN)

    Quantitative comparison at M_NS = 1.4 Msun with default R_1p4_km:
      - This heuristic: 12.0 km (by construction)
      - APR4: 11.1 km  |  SFHo: 11.9 km  |  DD2: 13.2 km
    The ~10% spread in R propagates as ~10% in compactness C_NS, which
    can shift disk masses near the MDISK_SHORT/MDISK_LONG thresholds.
    """
    if M_TOV_local is None:
        M_TOV_local = M_TOV
    M_NS = np.asarray(M_NS, dtype=float)
    # x in (-inf, 1] -- negative below 1.4 Msun, clipped on the upper
    # end so the cubic suppression saturates at M_TOV.  The flat
    # plateau below 1.4 Msun is made explicit via np.where rather than
    # buried in a clip; see the docstring for the modeling rationale.
    x = (M_NS - 1.4) / (M_TOV_local - 1.4)
    R = np.where(M_NS >= 1.4, R_1p4_km * (1.0 - 0.15 * np.clip(x, 0.0, 1.0) ** 3), R_1p4_km)
    R = np.where(M_TOV_local < M_NS, np.nan, R)
    return R


# ---------------------------------------------------------------------------
# Cold-stability masks
# ---------------------------------------------------------------------------


def cold_stable_ns_mask(*component_masses, m_tov=M_TOV):
    """Boolean mask of systems whose every NS component is cold-stable.

    COMPAS types a remnant as a neutron star up to its own ``M_NS_max``
    (2.5 Msun for Model A; 2.0 / 3.0 for Models J / K), a run-time
    configuration knob that is unrelated to, and larger than, the
    cold-stability limit ``M_TOV = 2.2`` adopted here (Raaijmakers et
    al. 2021).  A "neutron star" heavier than ``M_TOV`` cannot exist as
    a cold, non-rotating star under that EOS, so a BNS row containing
    such a component is not a BNS at all and must leave the sample
    before classification.  Passing the EOS-specific ``m_tov`` makes the
    cut move with the equation of state in an EOS sweep.

    Accepts one array per component (``m1, m2`` for BNS; a single
    ``M_NS`` for the BHNS neutron star) and returns the elementwise AND
    of ``m_i <= m_tov`` across all of them.  All inputs must share one
    shape.
    """
    if not component_masses:
        raise ValueError("cold_stable_ns_mask needs at least one mass array")
    arrs = [np.asarray(m, dtype=float) for m in component_masses]
    mask = np.ones(arrs[0].shape, dtype=bool)
    for m in arrs:
        if m.shape != mask.shape:
            raise ValueError("all component-mass arrays must share one shape")
        mask &= m <= m_tov
    return mask


def cold_stable_bhns_mask(M_BH, M_NS, m_tov=M_TOV):
    """BHNS systems whose COMPAS types agree with ``m_tov``: NS at or below
    it, BH above it.

    The BH test matters only when a run's ``M_NS_max`` sits below
    ``m_tov`` (Model J, 2.0 Msun, whose BHs start at 2.07).  Such a "BH" is
    an NS under the adopted EOS, but it cannot be moved into the BNS sample:
    COMPAS gives NSs and BHs different baryonic-to-gravitational mass
    relations (Fryer et al. 2012, Eqs. 13 and 14; Broekgaarden et al. 2021,
    footnote 3), so its mass is not the one an NS would have had.  It is
    dropped, as BNS rows with a super-``m_tov`` component are.
    """
    M_BH = np.asarray(M_BH, dtype=float)
    return cold_stable_ns_mask(M_NS, m_tov=m_tov) & (m_tov < M_BH)


# ---------------------------------------------------------------------------
# NS compactness helper
# ---------------------------------------------------------------------------
def _compactness(M_NS, R_km):
    """Dimensionless NS compactness C = G*M/(R*c^2)."""
    G = 6.674e-11
    c = 2.99792458e8
    Msun = 1.989e30
    return G * np.asarray(M_NS, dtype=float) * Msun / (np.asarray(R_km, dtype=float) * 1e3 * c**2)


# ---------------------------------------------------------------------------
# Foucart et al. (2018) total remnant baryon mass
# ---------------------------------------------------------------------------
def foucart_remnant_mass(
    M_BH, M_NS, a_BH=0.0, R_NS_km=None, R_1p4_km=12.0, clip_Q=None, clip_chi=None
):
    """Foucart et al. (2018) Eq. (4) & (6) [arXiv:1807.00011].

    Returns the *total* baryon mass outside the BH after merger (disk +
    tidal tail + dynamical ejecta), **not** the disk mass alone.

    Validity ranges (Foucart+ 2018):
      - *Calibration range* (abstract / Eq. 4 fit validity):
            Q in [1, 7],  chi_BH in [-0.5, 0.9],  C_NS in [0.13, 0.182]
        Stay within these bounds for the documented ~15% accuracy.
      - *Data range* (Table II coverage):
            individual NR simulations extend to chi_BH = 0.97, but with
            larger residuals (Q=3, chi=0.97 underestimates the NR disk
            mass by ~30%).

    A warning is emitted when Q > 7 OR |a_BH| > 0.9 (count and max
    value reported per call).  Use ``clip_Q`` and ``clip_chi`` to zero
    out extrapolated systems instead of returning fit values.

    Note on bulk usage: the warnings are aggregated to a single
    ``warnings.warn`` per call (with a count), so they do NOT flood
    when called once on a large array.  If you call this in a Python
    loop over many systems and want to suppress repeated messages,
    wrap the loop in ``warnings.catch_warnings()`` with
    ``warnings.simplefilter('once')`` (see the standard library
    ``warnings`` documentation).

    Parameters
    ----------
    clip_Q : float, optional
        If given, systems with Q > clip_Q are assigned zero remnant mass
        instead of extrapolating the fit.  Set to 7.0 for conservative
        results within the calibration range.
    clip_chi : float, optional
        If given, systems with |a_BH| > clip_chi are assigned zero
        remnant mass instead of extrapolating the fit.  Set to 0.9 to
        stay strictly within the Foucart+ 2018 calibration range.
    """
    M_BH_a = np.asarray(M_BH, dtype=float)
    M_NS_a = np.asarray(M_NS, dtype=float)
    a_BH_a = np.asarray(a_BH, dtype=float)
    Q = M_BH_a / M_NS_a
    if np.any(Q > 7.0):
        n_extrap = int(np.sum(Q > 7.0))
        warnings.warn(
            f"Foucart (2018) formula applied to {n_extrap} systems with "
            f"Q > 7 (max Q={float(np.max(Q)):.1f}); "
            f"calibrated for Q in [1, 7]",
            stacklevel=2,
        )
    if np.any(np.abs(a_BH_a) > 0.9):
        n_chi = int(np.sum(np.abs(a_BH_a) > 0.9))
        warnings.warn(
            f"Foucart (2018) formula applied to {n_chi} systems with "
            f"|chi_BH| > 0.9 (max |chi|={float(np.max(np.abs(a_BH_a))):.3f}); "
            f"calibrated for chi_BH in [-0.5, 0.9]",
            stacklevel=2,
        )

    R_km = R_NS_km if R_NS_km is not None else ns_radius(M_NS, R_1p4_km=R_1p4_km)
    C_NS = _compactness(M_NS, R_km)
    eta = M_NS_a * M_BH_a / (M_NS_a + M_BH_a) ** 2
    R_hat = r_isco(a_BH)

    alpha, beta, gamma, delta = 0.406, 0.139, 0.255, 1.761  # Foucart+ 2018 Eq. 6 fit
    bracket = alpha * (1 - 2 * C_NS) / eta ** (1 / 3) - beta * R_hat * C_NS / eta + gamma

    M_b = ns_baryon_mass(M_NS)
    result = np.maximum(0.0, bracket) ** delta * M_b

    if clip_Q is not None:
        result = np.where(clip_Q < Q, 0.0, result)
    if clip_chi is not None:
        result = np.where(np.abs(a_BH_a) > clip_chi, 0.0, result)

    return result


# ---------------------------------------------------------------------------
# Kruger & Foucart (2020) dynamical ejecta  [arXiv:2002.07728]
# ---------------------------------------------------------------------------
def bhns_dynamical_ejecta(M_BH, M_NS, a_BH, R_NS_km=None, R_1p4_km=12.0):
    """BHNS dynamical ejecta mass [Msun] -- Kruger & Foucart (2020) Eq. (9).

    Fitted to 45+ NR simulations (Kawaguchi+ 2015, Foucart+ 2019).
    Valid for Q ~ 3-7, chi_BH ~ 0-0.9, C_NS ~ 0.14-0.18.
    """
    R_km = R_NS_km if R_NS_km is not None else ns_radius(M_NS, R_1p4_km=R_1p4_km)
    C_NS = _compactness(M_NS, R_km)
    M_b = ns_baryon_mass(M_NS)
    Q = np.asarray(M_BH, dtype=float) / np.asarray(M_NS, dtype=float)
    R_hat = r_isco(a_BH)

    a1, a2, a4 = 0.007116, 0.001436, -0.02762  # Kruger & Foucart 2020 Eq. 9, Table I
    n1, n2 = 0.8636, 1.6840  # Kruger & Foucart 2020 Eq. 9, Table I
    bracket = a1 * Q**n1 * (1 - 2 * C_NS) / C_NS - a2 * Q**n2 * R_hat + a4
    return np.maximum(0.0, bracket) * M_b


# ---------------------------------------------------------------------------
# Disk mass = remnant mass - dynamical ejecta
# ---------------------------------------------------------------------------
def foucart_disk_mass(
    M_BH, M_NS, a_BH=0.0, R_NS_km=None, R_1p4_km=12.0, clip_Q=None, clip_chi=None
):
    """BHNS *late-time effective* accretion disk mass [Msun].

        M_disk = M_rem(Foucart 2018) - M_dyn(Kruger & Foucart 2020)

    which separates the disk from dynamical ejecta.  The subtraction is this
    project's decomposition; neither paper writes it as a disk-mass formula.

    Time-scope note.  Foucart (2018) defines ``M_rem`` as the bound
    baryon mass outside the BH at t ~ 10 ms after merger.  At that
    snapshot ``M_rem`` includes (i) the accretion disk, (ii) the bound
    tidal tail that falls back over ~0.1 - 1 s, and (iii) the unbound
    dynamical ejecta.  Subtracting ``M_dyn`` (component iii) therefore
    gives the *late-time effective disk mass* after tidal-tail
    fallback has accreted onto the disk -- not the instantaneous
    t = 10 ms accretion disk.  This is the right quantity for
    powering the GRB jet engine (which operates on the viscous /
    accretion timescale, well after the 10 ms snapshot) and for
    comparison with downstream classification thresholds
    (``MDISK_SHORT``, ``MDISK_LONG``).

    Parameters
    ----------
    clip_Q : float, optional
        Forwarded to ``foucart_remnant_mass``.  Systems with Q > clip_Q
        get zero remnant (and therefore zero disk) mass.
    clip_chi : float, optional
        Forwarded to ``foucart_remnant_mass``.  Systems with
        |a_BH| > clip_chi get zero remnant (and therefore zero disk)
        mass; set to 0.9 to stay strictly within the Foucart+ 2018
        calibration range.
    """
    M_rem = foucart_remnant_mass(
        M_BH, M_NS, a_BH=a_BH, R_NS_km=R_NS_km, R_1p4_km=R_1p4_km, clip_Q=clip_Q, clip_chi=clip_chi
    )
    M_dyn = bhns_dynamical_ejecta(M_BH, M_NS, a_BH, R_NS_km=R_NS_km, R_1p4_km=R_1p4_km)
    return np.maximum(0.0, M_rem - M_dyn)


# ---------------------------------------------------------------------------
# BH spin misalignment
# ---------------------------------------------------------------------------
MISALIGNMENT_SYSTEMATIC_FACTOR = 0.5
"""CODE HEURISTIC: an order-unity population-averaged reduction in BHNS GRB
fractions from BH spin-orbit misalignment.  No paper sets this value.
Kawaguchi et al. (2015, PRD 92, 024014) show that tilt suppresses the disk:
at Q = 5, chi = 0.75 a disk above 0.1 Msun needs tilt < 70 deg (C = 0.140)
or < 50 deg (C = 0.160).  Fragos et al. (2010, ApJL 719, L79) point
the other way for the size of the effect: they predict that most (> 67
percent) Galactic field BH X-ray binaries have tilts <~ 10 deg, though that
population is not BHNS progenitors.  Applied at
the *population* level by ``grb_rates.apply_bhns_misalignment``; never
also cut the sample."""
