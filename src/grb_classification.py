"""
Engine classification of BNS and BHNS mergers (methods: engine classification).

BNS: the five-class scheme of Chen and Gottlieb (2026), set by M_tot and q with
every edge a multiple of ``M_TOV``.  BHNS: the remnant disk mass,
Foucart et al. (2018) remnant mass minus the Kruger & Foucart (2020) dynamical
ejecta, cut at the Gottlieb et al. (2023) disk masses.  The NS radius,
baryon-mass and ISCO helpers that feed the disk mass live here too.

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

from grb_constants import M_TOV

# ---------------------------------------------------------------------------
# Classification thresholds
# ---------------------------------------------------------------------------
# BHNS disk-mass edges [Msun].  Gottlieb et al. 2023 (v2) Sec. 4.1 contrasts
# massive disks, Md ~ 0.1, with light ones, Md <~ 1e-2; using them as hard
# class edges is a CODE HEURISTIC, not a measured cutoff (see classify_bhns).
MDISK_SHORT = 0.01  # No GRB / Faint lbGRB (BHNS) split
MDISK_LONG = 0.1  # Faint lbGRB (BHNS) / lbGRB + red KN (BHNS disk) split

A_BH_FID = 0.5
"""Fiducial dimensionless BH spin for the BHNS classification.

A project choice, not a measured or published value: it sits mid-range in the
Foucart et al. (2018) calibration interval chi_BH in [-0.5, 0.9] and is the
central point of the standard sweep {0.0, 0.3, 0.5, 0.7, 0.9}.  Every BHNS
result quoted at a single spin uses it, and Section 3.3 marginalises over the
sweep rather than relying on it.  Nothing in the literature prefers 0.5; treat
a result that changes qualitatively across the sweep as spin-limited."""


# ---------------------------------------------------------------------------
# Chen and Gottlieb (2026) remnant-lifetime thresholds
# ---------------------------------------------------------------------------
# Chen and Gottlieb (2026, ApJ accepted, arXiv:2506.18151v2) Table 1, fiducial
# row: medians of the posterior from GWTC-4 merger rates against the observed
# sGRB and kilonova lGRB rates, all as multiples of M_TOV.  Their own
# M_TOV posterior is 2.21 +0.18/-0.13, which the project's M_TOV = 2.2 sits in.
K_VL_CG26 = 1.12
"""M_VL / M_TOV, the maximum uniformly rotating mass (Chen and Gottlieb 2026,
Sec. 2 and Table 1).  Below it the remnant lives for t >> 1 s and would inject
rotational energy that kilonovae and radio afterglows do not show (Beniamini
and Lu 2021), so it makes no GRB."""

K_LS_CG26 = 1.36
"""M_LS / M_TOV, the long-lived / short-lived split (Chen and Gottlieb 2026,
Table 1; k2 > 1.24 at 90 percent).  Perna et al. (2025, PRD 111, 063015,
Fig. 5) find the same transition at 1.3 to 1.4 M_TOV in 273 CoRe numerical
relativity runs."""

K_PC_CG26 = 1.43
"""M_PC / M_TOV, prompt collapse (Chen and Gottlieb 2026, Table 1; their prior
is the Kashyap et al. 2022 Eq. 1b fit on the Legred et al. 2021 EOS posterior)."""

Q_LOW_CG26 = 1.2
"""Prompt-collapse BNS with q below this form no disk and no GRB (Chen and
Gottlieb 2026, Sec. 2).  Varying it over 1.15 to 1.35 leaves k1 to k3 unchanged
(their Table 1)."""

K_CG26_SIGMA = {
    "k_vl": (0.08, 0.12),
    "k_ls": (0.09, 0.08),
    "k_pc": (0.08, 0.07),
    "m_tov": (0.13, 0.18),
}
"""(minus, plus) 68 percent intervals of the Chen and Gottlieb (2026) Table 1
fiducial row, for the one-at-a-time sensitivity bands.  The posteriors are
correlated (k_ls with k_pc, k_ls against M_TOV; their Fig. 2), so the bands
are not a joint interval."""


# ---------------------------------------------------------------------------
# Named equations of state for the Section 6 sweep
# ---------------------------------------------------------------------------
EOS_FID = "fiducial"
EOS_MODELS: dict[str, dict[str, float]] = {
    EOS_FID: {"m_tov": M_TOV, "R_1p4_km": 12.0},
    "SLy": {"m_tov": 2.05, "R_1p4_km": 11.75},
    "SFHo": {"m_tov": 2.06, "R_1p4_km": 11.90},
    "BLh": {"m_tov": 2.10, "R_1p4_km": 12.42},
    "DSH": {"m_tov": 2.17, "R_1p4_km": 11.73},
    "APR": {"m_tov": 2.20, "R_1p4_km": 11.57},
    "DSH large Mmax": {"m_tov": 2.22, "R_1p4_km": 12.65},
    "DD2": {"m_tov": 2.42, "R_1p4_km": 13.23},
}
"""Maximum non-rotating mass [Msun] and radius at 1.4 Msun [km] per equation of
state.  SLy, SFHo, BLh and DD2: Kashyap et al. (2022, arXiv:2111.05183v2) Table I,
columns M_g,max and R_1.4 (their SLy is SRO(SLy)).  APR and the two DSH tables
("fiducial" and "large Mmax" of Du, Steiner and Holt 2022, arXiv:2107.06697v1, Table I): Kochankovski et al. (2025,
arXiv:2501.12905v2) Table III, columns M_max and R_1.4, which also lists the other four
with the same M_max and R_1.4 within 0.05 km.  APR versions differ between papers, so its
three numbers all come from that one table.  The fiducial row is the project's ``M_TOV`` and the
12 km default of ``ns_radius``, not a tabulated EOS.

An EOS enters through these two numbers only: ``m_tov`` moves the cold-stability
cut and every BNS edge together (the Chen and Gottlieb 2026 multiples are kept,
although they were fitted jointly with M_TOV = 2.21 +0.18/-0.13), and
``R_1p4_km`` sets the BHNS disk mass through the CODE HEURISTIC ``ns_radius``, which
stays within 2 percent of the compactness Kruger and Foucart (2020, v3) Table II list
for SFHo (1.2 to 1.46 Msun) and DD2 (1.2 to 1.6 Msun).  The prompt-collapse edge stays at ``K_PC_CG26`` =
1.43, not the k_th of each EOS (``EOS_OWN_EDGES``).

``eos_outside_95`` gives the status of each against ``EOS_INTERVALS_95``.  SLy, SFHo and
BLh have an M_TOV below the 3 sigma limit of ``M_TOV_ROMANI26``; DD2 is the stiff extreme.
LS220 is left out because its symmetry energy lies in the region excluded by the
conjectured neutron-matter bound of Tews et al. (2017, arXiv:1611.07133v3) Fig. 9, and
BHBLambdaPhi because its R_1.4 = 13.22 km misses every interval below."""

EOS_INTERVALS_95 = {
    "Mauviard et al. (2025) PP": {"m_tov": (1.95, 2.26), "R_1p4_km": (11.26, 12.61)},
    "Mauviard et al. (2025) CS": {"m_tov": (1.89, 2.29), "R_1p4_km": (11.08, 12.42)},
    "Koehn et al. (2025) set A": {"m_tov": (2.03, 2.67), "R_1p4_km": (11.35, 13.06)},
    "Koehn et al. (2025) set C": {"m_tov": (2.10, 2.37), "R_1p4_km": (11.66, 12.63)},
}
"""95 percent credible intervals on M_TOV [Msun] and R_1.4 [km].

Mauviard et al. (2025, arXiv:2506.14883v2) Table 2, N3LO chiral EFT up to 1.5 n_0, for
two EOS models: 2.13 +0.13/-0.18 and 12.05 +0.56/-0.79 (PP), 2.05 +0.24/-0.16 and 11.71
+0.71/-0.63 (CS).  Koehn et al. (2025, arXiv:2402.04172v3)
Table III: 2.25 +0.42/-0.22 and 12.26 +0.80/-0.91 (set A, the constraints they deem
reliable), 2.30 +0.07/-0.20 and 12.17 +0.46/-0.51 (set C, everything, including data with
potentially large systematics).  Their abstract gives 12.20 +0.50/-0.48 for set C.

Left out because they are 68 percent intervals: Miller et al. (2026, arXiv:2609.00965v1)
Table 3, 2.02 to 2.38 and 11.91 to 12.88, or 2.26 to 2.59 and 11.88 to 12.82 with
PSR J0952-0607."""

M_TOV_ROMANI26 = {"1 sigma": 2.27, "3 sigma": 2.12}
"""Lower limits on M_TOV [Msun] with the mass of PSR J0952-0607, 2.35 +/- 0.11 Msun
(Romani et al. 2026, arXiv:2512.05099v1, abstract).  Not in ``EOS_INTERVALS_95``: Miller
et al. (2026, arXiv:2609.00965v1) advise caution with this class of pulsar, and the limit
from Shapiro-delay pulsars alone is 1.93 Msun at 3 sigma (Romani et al.)."""


EOS_LAMBDA_1P4 = {"SLy": 310.44, "SFHo": 332.67, "BLh": 430.29, "DD2": 769.37}
"""Tidal deformability at 1.4 Msun, Kashyap et al. (2022, v2) Table I; Kochankovski et al.
(2025) do not tabulate it for APR and DSH.  A consistency
check on the EOS choice; no rate uses it."""

LAMBDA_1P4_ABBOTT18 = (70.0, 580.0)
"""GW170817 with a common EOS: Lambda_1.4 = 190 +390/-120 at 90 percent (Abbott et al.
2018, arXiv:1805.11581v2, text on the Lambda_1 - Lambda_2 posterior)."""


K_LS_PERNA25 = 1.30
"""M_LS / M_TOV of the long-lived / short-lived HMNS split in 273 CoRe simulations of 12
EOSs together (Perna et al. 2025, Sec. III.C, Fig. 5: a transition near 1.3, spanning 1.3
to 1.4).  They leave a sharper split to later work, and no paper in ``literature/`` gives
one per EOS."""

EOS_OWN_EDGES: dict[str, dict[str, float]] = {
    "SLy": {"k_vl": 1.19, "k_ls": K_LS_PERNA25, "k_pc": 1.36},
    "SFHo": {"k_vl": 1.20, "k_ls": K_LS_PERNA25, "k_pc": 1.37},
    "BLh": {"k_vl": 1.20, "k_ls": K_LS_PERNA25, "k_pc": 1.39},
    "DSH": {"k_vl": 1.20, "k_ls": K_LS_PERNA25, "k_pc": 1.332},
    "APR": {"k_vl": 1.19, "k_ls": K_LS_PERNA25, "k_pc": 1.305},
    "DSH large Mmax": {"k_vl": 1.20, "k_ls": K_LS_PERNA25, "k_pc": 1.419},
    "DD2": {"k_vl": 1.21, "k_ls": K_LS_PERNA25, "k_pc": 1.35},
}
"""M_tot edges of each EOS in units of its own M_TOV, the alternative to the Chen and
Gottlieb (2026) multiples.

k_vl: maximum mass of a uniformly rotating star, the Chen and Gottlieb (2026, Sec. 2)
definition of M_VL.  SLy and DD2 from Gao et al. (2020) Eq. 10 with alpha, beta and P_k of
Table 1 (1.189 and 1.206), APR from their AP4 (1.190); Margalit and Metzger 2017, Table 1, give 2.43 / 2.05 = 1.185 for
SLy.  The rest are in neither table and take the Gao et al. typical value, 1.2.  The limit is
for the remnant, the edge for the binary, which also loses mass to gravitational waves and
ejecta, so k_vl is a lower estimate.
k_ls: ``K_LS_PERNA25`` for every EOS; not a per-EOS value.
k_pc: k_th of Kashyap et al. (2022, v2) Table I, standard resolution, equal masses; for APR
and DSH, M_thresh / M_max of Kochankovski et al. (2025, v2) Table III (2.87 / 2.20,
2.89 / 2.17, 3.15 / 2.22), equal masses, full temperature dependence.  That table is 0.02 to
0.03 above Kashyap et al. for the four EOSs in both.  APR collapses so early that its
short-lived class, 1.30 to 1.305, is almost empty."""


def eos_edges(name, own=False):
    """k_vl, k_ls and k_pc of a named EOS.  The fiducial has no simulations of its own and
    keeps the Chen and Gottlieb (2026) multiples."""
    if own and name in EOS_OWN_EDGES:
        return dict(EOS_OWN_EDGES[name])
    return {"k_vl": K_VL_CG26, "k_ls": K_LS_CG26, "k_pc": K_PC_CG26}


def eos_outside_95(name):
    """The ``EOS_INTERVALS_95`` entries that each input of a named EOS falls outside."""
    eos = EOS_MODELS[name]
    return {
        key: [
            source
            for source, box in EOS_INTERVALS_95.items()
            if not box[key][0] <= eos[key] <= box[key][1]
        ]
        for key in ("m_tov", "R_1p4_km")
    }


# ---------------------------------------------------------------------------
# ISCO
# ---------------------------------------------------------------------------
def r_isco(a_BH):
    """ISCO radius in units of G*M_BH/c^2 (Bardeen, Press & Teukolsky 1972, Eq. 2.21).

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
# NS compactness helper
# ---------------------------------------------------------------------------
def _compactness(M_NS, R_km):
    """Dimensionless NS compactness C = G*M/(R*c^2), as Foucart et al. (2018) define it."""
    G = 6.674e-11
    c = 2.99792458e8
    Msun = 1.989e30
    return G * np.asarray(M_NS, dtype=float) * Msun / (np.asarray(R_km, dtype=float) * 1e3 * c**2)


FOUCART18_Q = (1.0, 7.0)
FOUCART18_C_NS = (0.13, 0.182)
"""Mass ratios and NS compactnesses of the simulations behind the Foucart et al. (2018)
fit (the text that defines C_NS); their spins, -0.5 to 0.97, cover every spin used here."""


def outside_foucart18(M_BH, M_NS, R_NS_km):
    """True where the Foucart et al. (2018) remnant fit is extrapolated in Q or C_NS."""
    q, c_ns = np.asarray(M_BH) / np.asarray(M_NS), _compactness(M_NS, R_NS_km)
    inside = (q >= FOUCART18_Q[0]) & (q <= FOUCART18_Q[1])
    return ~(inside & (c_ns >= FOUCART18_C_NS[0]) & (c_ns <= FOUCART18_C_NS[1]))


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

    a1, a2, a4 = 0.007116, 0.001436, -0.02762  # Kruger & Foucart 2020, text below Eq. 9
    n1, n2 = 0.8636, 1.6840  # Kruger & Foucart 2020, text below Eq. 9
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


# ═══════════════════════════════════════════════════════════════════════════
# BNS classification: Chen and Gottlieb (2026)
# ═══════════════════════════════════════════════════════════════════════════
def classify_bns_chen_gottlieb(
    m1,
    m2,
    m_tov=M_TOV,
    k_vl=K_VL_CG26,
    k_ls=K_LS_CG26,
    k_pc=K_PC_CG26,
    q_low=Q_LOW_CG26,
):
    """Five-class BNS scheme of Chen and Gottlieb (2026, arXiv:2506.18151v2, Sec. 2).

    The later form of the Gottlieb et al. (2025) picture: remnant lifetime set
    by M_tot / M_TOV, with the thresholds fitted to GW and GRB rates.

    Classes
    -------
    'No/faint GRB (very long-lived NS)' : M_tot < k_vl M_TOV.  Stable or uniformly
        rotating remnant, t >> 1 s; its spin-down energy is not seen.
    'sbGRB + blue KN' : k_vl M_TOV <= M_tot < k_ls M_TOV.  Collapse on the
        viscous time, hundreds of ms.
    'lbGRB + red KN (HMNS)' : k_ls M_TOV <= M_tot < k_pc M_TOV.  Collapse in
        about 10 ms after enriching the disk.
    'lbGRB + red KN (disk)' : M_tot >= k_pc M_TOV and q >= q_low.
    'No/faint GRB (prompt collapse)' : M_tot >= k_pc M_TOV and q < q_low.  Near-equal
        masses leave no disk.  Chen and Gottlieb count these as no GRB or a
        low-luminosity one; Gottlieb et al. (2025) Fig. 3 drew a faint band.

    Their disk window is q_low <= q <= q_high = 3.  q_high is not applied:
    after the cold-stability cut (both masses <= M_TOV), M_tot >= k_pc M_TOV
    forces m_light >= (k_pc - 1) M_TOV, so q <= 1 / 0.43 = 2.33.  For the lower k_pc
    of ``EOS_OWN_EDGES`` the NS masses bound it instead: the lightest of the 20 models
    is 1.108 Msun, so q <= 2.42 / 1.108 = 2.18.

    The k values are posterior medians, not physics constants; the
    ``K_CG26_SIGMA`` intervals give the sensitivity range.
    """
    if not 1.0 < k_vl < k_ls < k_pc:
        raise ValueError(
            f"Chen and Gottlieb (2026) require 1 < k_vl < k_ls < k_pc; got "
            f"k_vl={k_vl}, k_ls={k_ls}, k_pc={k_pc}"
        )
    m1, m2 = np.asarray(m1), np.asarray(m2)
    m_heavy = np.maximum(m1, m2)
    m_light = np.minimum(m1, m2)
    M_tot = m_heavy + m_light
    q = m_heavy / m_light
    prompt = M_tot >= k_pc * m_tov
    return {
        "No/faint GRB (very long-lived NS)": M_tot < k_vl * m_tov,
        "sbGRB + blue KN": (M_tot >= k_vl * m_tov) & (M_tot < k_ls * m_tov),
        "lbGRB + red KN (HMNS)": (M_tot >= k_ls * m_tov) & ~prompt,
        "lbGRB + red KN (disk)": prompt & (q >= q_low),
        "No/faint GRB (prompt collapse)": prompt & (q < q_low),
    }


BNS_SCHEMES = {
    "chen_gottlieb26": classify_bns_chen_gottlieb,
}

BNS_SCHEME_DEFAULT = "chen_gottlieb26"
"""Fiducial BNS scheme.  Cache stamps carry this name, so changing it forces
the per-model scans to rerun."""

BNS_NO_GRB = "No/faint GRB (BNS)"
"""Display class for the two Chen and Gottlieb (2026) outcomes outside their rate
comparison, which they count as no GRB or a low-luminosity one (Sec. 2)."""

BNS_DISPLAY_CLASSES = (
    "sbGRB + blue KN",
    "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)",
    BNS_NO_GRB,
)
"""The four BNS classes the figures draw, in plotting order."""


def classify_bns(m1, m2, scheme=BNS_SCHEME_DEFAULT, **kwargs):
    """BNS class masks under a named scheme (``BNS_SCHEMES``); kwargs pass through."""
    try:
        fn = BNS_SCHEMES[scheme]
    except KeyError:
        raise ValueError(
            f"unknown BNS scheme {scheme!r}; choose from {sorted(BNS_SCHEMES)}"
        ) from None
    return fn(m1, m2, **kwargs)


def bns_display_classes(m1, m2, **kwargs):
    """The four plotted BNS classes (``BNS_DISPLAY_CLASSES``) under the fiducial scheme.

    The very long-lived and prompt-collapse no/faint-GRB outcomes share one mask,
    ``BNS_NO_GRB``; the light/heavy split stays available from ``classify_bns``.
    """
    c = classify_bns_chen_gottlieb(m1, m2, **kwargs)
    return {
        "sbGRB + blue KN": c["sbGRB + blue KN"],
        "lbGRB + red KN (HMNS)": c["lbGRB + red KN (HMNS)"],
        "lbGRB + red KN (disk)": c["lbGRB + red KN (disk)"],
        BNS_NO_GRB: c["No/faint GRB (very long-lived NS)"] | c["No/faint GRB (prompt collapse)"],
    }


def bns_boundary_lines_chen_gottlieb(
    m2,
    m_tov=M_TOV,
    k_vl=K_VL_CG26,
    k_ls=K_LS_CG26,
    k_pc=K_PC_CG26,
    q_low=Q_LOW_CG26,
    m1_lim=None,
):
    """Chen and Gottlieb (2026) BNS class edges on (M2, M1), clipped to m1 >= m2.

    Returns {'VL': M_tot = k_vl M_TOV, 'LS': M_tot = k_ls M_TOV,
    'PC': M_tot = k_pc M_TOV, 'q': m1 = q_low m2 above k_pc M_TOV}, each a
    (m2_arr, m1_arr) pair.  ``m1_lim = (lo, hi)`` also clips to the plot range.
    """
    m2 = np.asarray(m2, dtype=float)

    def _clip(m1, keep=True):
        ok = (m1 >= m2) & keep
        if m1_lim is not None:
            lo, hi = m1_lim
            ok &= (m1 >= lo) & (m1 <= hi)
        return m2[ok], m1[ok]

    # q splits classes only under prompt collapse, so the line stops at k_pc.
    m1_q = q_low * m2
    return {
        "VL": _clip(k_vl * m_tov - m2),
        "LS": _clip(k_ls * m_tov - m2),
        "PC": _clip(k_pc * m_tov - m2),
        "q": _clip(m1_q, keep=m1_q + m2 >= k_pc * m_tov),
    }


# ═══════════════════════════════════════════════════════════════════════════
# BHNS classification from disk mass
# ═══════════════════════════════════════════════════════════════════════════
def classify_bhns(
    M_BH, M_NS, a_BH=A_BH_FID, md_short=MDISK_SHORT, md_long=MDISK_LONG, **foucart_kw
):
    """Classify BHNS mergers by Foucart et al. (2018) disk mass.

    The disk masses (0.01, 0.1 Msun) are the light and massive disks of
    Gottlieb et al. (2023, v2) Sec. 4.1; the class names follow the Gottlieb
    et al. (2025) engine + ejecta labels and match ``GRID_CLASS_LABELS``
    entries 5 and 6.

    Only the massive-disk class is a firm lbGRB prediction.  The faint class
    reads lighter disks as fainter lbGRBs, the constant-phi case Gottlieb et
    al. (2025, v2) Sec. 2.3.1 favour (about 100 times fainter at 1e-3 Msun,
    same duration); Chen and Gottlieb (2026, v2) Secs. 1 and 2 leave such
    low-luminosity bursts out of their scheme.  Under constant Phi, Gottlieb
    et al. (2023) Sec. 4.1 would instead let disks below 0.01 Msun power
    sbGRB-like jets.  Brightness falls smoothly with disk mass, so neither
    edge is a physical cutoff.

    Returns
    -------
    dict of boolean arrays:
        'No GRB'                       : M_disk < md_short
        'Faint lbGRB (BHNS)'           : md_short <= M_disk < md_long
        'lbGRB + red KN (BHNS disk)'   : M_disk >= md_long
    Also includes 'M_disk' key with the raw disk mass array.
    """
    M_BH, M_NS = np.asarray(M_BH), np.asarray(M_NS)
    M_disk = foucart_disk_mass(M_BH, M_NS, a_BH=a_BH, **foucart_kw)
    return {
        "No GRB": (M_disk < md_short),
        "Faint lbGRB (BHNS)": (M_disk >= md_short) & (M_disk < md_long),
        "lbGRB + red KN (BHNS disk)": (M_disk >= md_long),
        "M_disk": M_disk,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Class numbering (Chen and Gottlieb 2026 BNS, Gottlieb et al. 2025 BHNS)
# ═══════════════════════════════════════════════════════════════════════════
GRID_CLASS_LABELS = {
    1: "No/faint GRB (BNS)",
    2: "lbGRB + red KN (HMNS)",
    3: "sbGRB + blue KN (long-lived NS)",
    4: "lbGRB + red KN (BNS disk)",
    5: "Faint lbGRB (BHNS)",
    6: "lbGRB + red KN (BHNS disk)",
}
"""Integer class -> display label, the numbering of the Section 2.2 decision
tree.  Classes 1 to 4 are the BNS display classes (``bns_display_classes``,
Chen and Gottlieb 2026), 5 and 6 BHNS (``classify_bhns``); BHNS with no GRB
carries no number."""
