"""
The BNS and BHNS populations (methods: population synthesis data, BNS and BHNS
populations).

The cold-stability cut, the Broekgaarden et al. (2021) formation channels and
their cross-tabulation with the GRB classes, the Kish effective sample size of
the STROOPWAFEL weights, bootstrap class fractions, and the formation
efficiency eta(Z) per simulated metallicity.  Loading, the failed-CE cut and
the mass ordering happen in ``grb_io``.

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
"""

import numpy as np

from grb_constants import M_TOV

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


# ═══════════════════════════════════════════════════════════════════════════
# Formation channel classification (Broekgaarden et al.)
# ═══════════════════════════════════════════════════════════════════════════
BROEKGAARDEN21_CHANNEL_CODE = (
    "https://github.com/FloorBroekgaarden/DCO_FormationChannels/blob/"
    "2779b913b1090ea9265cd800bfb25f6cbdab114e/Scripts/formation_channels.py"
)
"""Reference implementation of the Broekgaarden+ 2021 Sec. 3.1 channels.
Pinned at the 2021-04 commit; the 2022-07 revision is identical.  The
2022-09 revision adds a Case A branch that is not part of the paper and
labels every Case A system "only stable", common envelope or not."""

FORMATION_CHANNEL_INPUTS = (
    "mt1_star1",
    "mt1_CE",
    "mt1_K1",
    "mt1_K2",
    "mt2_star2",
    "mt2_CE",
    "mt2_K2",
)
"""Loader keys ``classify_formation_channels`` reads, for
``classify_formation_channels(**{k: d[k] for k in FORMATION_CHANNEL_INPUTS})``."""

# Hurley+ 2000 stellar types; 0 and 1 are the main sequence.
_HG, _FGB, _TPAGB, _HE_MS = 2, 3, 6, 7


def classify_formation_channels(*, mt1_star1, mt1_CE, mt1_K1, mt1_K2, mt2_star2, mt2_CE, mt2_K2):
    """Broekgaarden+ 2021 (Sec. 3.1) formation channels from the first two
    mass-transfer episodes.

    Reproduces ``BROEKGAARDEN21_CHANNEL_CODE`` system by system.  Inputs are
    the first (``mt1_*``) and second (``mt2_*``) rows of the COMPAS ``RLOF``
    group: ``star1`` / ``star2`` say which star overflowed (star 1 is the
    initially more massive primary), ``CE`` whether the episode became a
    common envelope, ``K1`` / ``K2`` the Hurley types just before it.

    I classic: the primary transfers stably with a core-envelope structure
      (HG to TPAGB) onto a main-sequence secondary, then the unstripped
      secondary overflows into a CE.
    II only stable: as I, but the second episode is stable.
    III single-core CE: the first episode is a CE from a giant primary
      (FGB to TPAGB) onto a main-sequence secondary.
    IV double-core CE: the same with a giant secondary.
    V other: everything else, including Case A first transfer (their
      Sec. 3.1.5), a secondary that overflows first, a Hertzsprung-gap donor
      entering a CE, and systems with no mass transfer.

    The second episode is the second RLOF row whatever it is, so a stable
    case BB transfer before the secondary's CE also sends a system to V.
    """
    classic_mt1 = mt1_star1 & ~mt1_CE & (mt1_K1 >= _HG) & (mt1_K1 <= _TPAGB) & (mt1_K2 <= 1)
    secondary_mt2 = mt2_star2 & (mt2_K2 < _HE_MS)
    ce_mt1 = mt1_star1 & mt1_CE & (mt1_K1 >= _FGB) & (mt1_K1 <= _TPAGB)

    ch_I = classic_mt1 & secondary_mt2 & mt2_CE
    ch_II = classic_mt1 & secondary_mt2 & ~mt2_CE
    ch_III = ce_mt1 & (mt1_K2 <= 1)
    ch_IV = ce_mt1 & (mt1_K2 >= _FGB) & (mt1_K2 <= _TPAGB)
    ch_other = ~(ch_I | ch_II | ch_III | ch_IV)

    return {
        "I  Stable MT + CE": ch_I,
        "II  Stable MT only": ch_II,
        "III Single-core CE": ch_III,
        "IV  Double-core CE": ch_IV,
        "V   Other": ch_other,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Channel-by-class joint contingency
# ═══════════════════════════════════════════════════════════════════════════
def channel_class_crosstab(channel_masks, class_masks, weights, normalise=None):
    """STROOPWAFEL-weighted (channel x GRB class) contingency table.

    Combines ``classify_formation_channels`` (Broekgaarden I to V) with a
    class-mask dict (``bns_display_classes`` or ``classify_bhns``) into one
    matrix showing which formation channels feed which GRB class.

    Parameters
    ----------
    channel_masks : dict[str, 1-D bool array]
        Output of ``classify_formation_channels`` (5 keys, length N).
    class_masks : dict[str, 1-D bool array]
        Boolean class masks, e.g. from ``bns_display_classes``.
        Non-mask keys like ``'M_disk'`` from ``classify_bhns`` are
        ignored automatically.
    weights : 1-D array, shape (N,)
        STROOPWAFEL weights aligned with the masks.
    normalise : {None, 'channel', 'class', 'total'}, optional
        Optional renormalisation of each cell:
        - None (default): raw weighted counts (sum_w over mask & class).
        - 'channel': each row sums to 1 (P(class | channel)).
        - 'class': each column sums to 1 (P(channel | class)).
        - 'total': all entries sum to 1 (joint distribution).

    Returns
    -------
    crosstab : pandas.DataFrame
        Rows are channel labels, columns are class labels.  Returned as
        a DataFrame (not a bare ndarray) so the row / column ordering
        is preserved for CSV export and heatmap labelling.
    """
    import pandas as pd

    weights = np.asarray(weights, dtype=float)
    class_keys = [
        k for k, v in class_masks.items() if isinstance(v, np.ndarray) and v.dtype == bool
    ]
    channel_keys = list(channel_masks.keys())

    matrix = np.zeros((len(channel_keys), len(class_keys)), dtype=float)
    for i, ch in enumerate(channel_keys):
        ch_mask = np.asarray(channel_masks[ch], dtype=bool)
        for j, cl in enumerate(class_keys):
            cl_mask = np.asarray(class_masks[cl], dtype=bool)
            matrix[i, j] = float(weights[ch_mask & cl_mask].sum())

    crosstab = pd.DataFrame(matrix, index=channel_keys, columns=class_keys)

    if normalise == "channel":
        row_sums = crosstab.sum(axis=1).replace(0.0, np.nan)
        crosstab = crosstab.div(row_sums, axis=0).fillna(0.0)
    elif normalise == "class":
        col_sums = crosstab.sum(axis=0).replace(0.0, np.nan)
        crosstab = crosstab.div(col_sums, axis=1).fillna(0.0)
    elif normalise == "total":
        total = crosstab.values.sum()
        if total > 0:
            crosstab = crosstab / total
    elif normalise is not None:
        raise ValueError(
            f"normalise must be None, 'channel', 'class', or 'total'; got {normalise!r}"
        )
    return crosstab


# ═══════════════════════════════════════════════════════════════════════════
# Effective sample size of the STROOPWAFEL weights
# ═══════════════════════════════════════════════════════════════════════════
KICK_SIGMA_CC_KMS = 265.0
"""Maxwellian sigma of ordinary core collapse in Model A and every model but P and Q
(Broekgaarden et al. 2021, Table 1, after Hobbs et al. 2005)."""

KICK_SIGMA_STRIPPED_KMS = 30.0
"""Maxwellian sigma of electron-capture and ultra-stripped supernovae in every run
(Broekgaarden et al. 2021, Table 1)."""

KICK_LOGNORMAL_DISBERG25 = (5.60, 0.68)
"""(mu, sigma) of ln(v / km s^-1) for pulsars younger than 10 Myr with a parallax (Disberg
and Mandel 2025, arXiv:2505.22102v2, Sec. 3 and Table 1; +/- 0.12 and 0.10).  They show in
Sec. 4 that the 265 km/s Maxwellian of Hobbs et al. (2005) lacks a Jacobian."""


def supernova_kick_weights(sn, sigma_cc, *, core_collapse=None, applied=True, **stripped_sigma):
    """Factor per system that turns the kick distributions of a run into other ones.

    Each kick was drawn independently of the binary, so a system counts by the ratio of
    the new to the old probability density of its two draws.  ``sn`` comes from
    ``grb_io.load_supernova_kicks`` and ``sigma_cc`` is the core-collapse sigma of the run.

    core_collapse : "disberg25" or a Maxwellian sigma [km/s]; None keeps the run's.
    applied : for "disberg25", take the pulsar velocities as the kick a neutron star ends
        up with (True) or as the draw before the fallback reduction (False).  A black
        hole's kick is always the reduced draw.
    stripped_sigma : ``USSN=`` and ``ECSN=``, new Maxwellian sigmas [km/s].

    It cannot add systems that no draw of the run left bound, so check the effective sample
    size; taking Model A to the sigma of Model P recovers P's rate to 10 percent.
    """
    unknown = set(stripped_sigma) - {"USSN", "ECSN"}
    if unknown:
        raise TypeError(f"unknown supernova type {sorted(unknown)}")

    def maxwell(v, sigma):
        return np.sqrt(2.0 / np.pi) * v**2 / sigma**3 * np.exp(-0.5 * (v / sigma) ** 2)

    def lognormal(v):
        mu, width = KICK_LOGNORMAL_DISBERG25
        return np.exp(-0.5 * ((np.log(v) - mu) / width) ** 2) / (v * width * np.sqrt(2 * np.pi))

    factor = np.ones(sn["draw"].shape)
    if core_collapse is not None:
        m = (sn["kind"] == "CC") & (sn["draw"] > 0.0)
        v = sn["draw"][m]
        if core_collapse == "disberg25":
            kept = 1.0 - sn["fallback"][m] if applied else np.ones(v.size)
            kept = np.where(sn["is_bh"][m], 1.0, kept)
            new = lognormal(v * kept) * kept
        else:
            new = maxwell(v, float(core_collapse))
        factor[m] = new / maxwell(v, sigma_cc)
    for kind, sigma in stripped_sigma.items():
        m = (sn["kind"] == kind) & (sn["draw"] > 0.0)
        v = sn["draw"][m]
        factor[m] = maxwell(v, sigma) / maxwell(v, KICK_SIGMA_STRIPPED_KMS)
    return factor.prod(axis=0)


def kish_effective_sample_size(weights):
    """Kish (1965) effective sample size for an importance-sampled set.

    n_eff = (sum w)^2 / sum(w^2); equals N for uniform weights and
    collapses to ~1 when a single entry dominates the sum.  Use as the
    small-N diagnostic in any per-Z reduction over the STROOPWAFEL
    sample: a bin with N_raw >= 50 but n_eff ~ 2 is statistically
    indistinguishable from a single-system bin and should be masked.

    Reference: Kish (1965), Survey Sampling, Wiley, Sec. 1.6.
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    if np.any(w < 0):
        raise ValueError("Kish ESS requires non-negative weights")
    s1 = w.sum()
    s2 = np.sum(w * w)
    if s2 == 0.0:
        return 0.0
    return float(s1 * s1 / s2)


# ═══════════════════════════════════════════════════════════════════════════
# Fraction helpers
# ═══════════════════════════════════════════════════════════════════════════


def bootstrap_class_fractions(
    class_masks, weights, n_boot=1000, rng=None, percentiles=(16.0, 50.0, 84.0)
):
    """Resampling-bootstrap credible interval on weighted class fractions.

    The class fraction ``f_c = sum_{i in c} w_i / sum_i w_i`` is a ratio of
    weighted sums; its sampling uncertainty under the finite STROOPWAFEL
    draw is obtained here by a nonparametric bootstrap rather than the
    closed-form weighted-Poisson sqrt(sum w^2) / sum w.  Each of
    ``n_boot`` replicates resamples the ``N`` systems with replacement and
    recomputes every class fraction on the resampled weights; the requested
    percentiles of the replicate distribution give the interval.  To leading
    order the two agree; the bootstrap does not assume the Poisson/large-N
    limit and captures the (1 - f) ratio structure exactly.

    Replicates are looped (not stacked into one ``(n_boot, N)`` array) so
    peak memory stays at ``O(N)`` even for the BHNS sample (``N ~ 1.5e6``).

    Parameters
    ----------
    class_masks : 2-D bool array, shape (n_class, N)
        Row ``c`` is the membership of class ``c`` over the ``N`` systems.
        Rows need not be mutually exclusive, but for disjoint classes the
        per-replicate fractions sum to one.
    weights : 1-D array, shape (N,)
        STROOPWAFEL weights of the full population.
    n_boot : int, optional
        Number of bootstrap replicates (default 1000).
    rng : numpy.random.Generator, optional
        Defaults to ``np.random.default_rng(0)`` for reproducibility.
    percentiles : sequence of float, optional
        Percentiles returned per class (default the 16/50/84 central
        68 percent interval).

    Returns
    -------
    ndarray, shape (n_class, len(percentiles))
        Per-class percentiles of the bootstrap fraction distribution.
        All-NaN when the population is empty or its weight sum is
        non-positive.
    """
    masks = np.atleast_2d(np.asarray(class_masks, dtype=bool))
    w = np.asarray(weights, dtype=float)
    n_class, n_sys = masks.shape
    pct = np.asarray(percentiles, dtype=float)
    if masks.shape[1] != w.shape[0]:
        raise ValueError("class_masks and weights disagree on the system count")
    if n_sys == 0 or not np.isfinite(w.sum()) or w.sum() <= 0.0:
        return np.full((n_class, pct.size), np.nan)

    if rng is None:
        rng = np.random.default_rng(0)

    reps = np.empty((n_boot, n_class), dtype=float)
    masks_f = masks.astype(float)
    for b in range(n_boot):
        idx = rng.integers(0, n_sys, size=n_sys)
        wb = w[idx]
        denom = wb.sum()
        # masks_f[:, idx] @ wb is the per-class resampled weight sum.
        reps[b] = (masks_f[:, idx] * wb).sum(axis=1) / denom
    return np.percentile(reps, pct, axis=0).T


# ═══════════════════════════════════════════════════════════════════════════
# Formation efficiency (per metallicity bin)
# ═══════════════════════════════════════════════════════════════════════════
# Birth metallicity above which the Broekgaarden+ 2021 COMPAS grid carries an
# artificial jump in formation yield.  Their paper II (Broekgaarden+ 2022,
# arXiv:2112.05763) states in the Fig. 1 caption that the sharp yield increase
# around Z = 0.0105, "particularly visible in the NSNS panel", comes from a
# bifurcation in the common-envelope lambda values at this Z, not from stellar
# physics.  The value is not read off their figure: COMPAS hardcodes it as
# LAMBDA_NANJING_ZLIMIT = 0.0105 in src/constants.h, the branch that picks the
# Xu & Li (2010) Population I lambda coefficients above it and Population II
# below, with no interpolation on the path this grid was run with.  It is a
# step and not a spike: eta jumps between the adjacent grid points at
# Z = 0.01018 and 0.01137 and stays at the new level for the rest of the grid,
# so Section 3.2 shades the range and draws the curves through it faded, never
# cut.  Model A jump factors (Chen and Gottlieb 2026 classes, cold-stability
# cut) are 5.7 (BNS sbGRB + blue KN) and 4.5 (BHNS lbGRB + red KN disk); the
# other classes move by less than a factor 2.  A population total can hide
# this: the BHNS total falls by 0.75 across the same step because the
# 82-percent-weight No GRB class declines there, which is why the check has to
# be done per class.
Z_CE_LAMBDA_BIFURCATION: float = 0.0105


# Fractional tolerance on the check that a metallicity grid really is the
# uniform-in-log design grid the equal-mass-per-point convention assumes.  The
# published Broekgaarden+ 2021 grid is stored rounded (two significant figures
# at the low-Z end, more at the high-Z end) and departs from the uniform design
# grid by at most 3.6 per cent, so the tolerance sits above the rounding and
# well below any genuinely non-uniform grid.
GRID_LOG_UNIFORM_RTOL: float = 0.05


def metallicity_prior_mass_fraction(metallicityGrid):
    """Star-forming-mass fraction simulated at each metallicity grid point.

    Broekgaarden+ 2021 (arXiv:2103.02608) Table 1 samples "about a million
    binaries per Z_i grid point" on a grid "distributed using a uniform grid
    in log(Z_i) with 53 metallicities".  Every grid point therefore draws the
    same number of binaries from the same Z-independent initial-condition
    distributions, so each carries the same star-forming mass::

        f_i = 1 / N,   sum_i f_i = 1

    Multiply by a population's total ``mean_mass_evolved`` to get the
    per-metallicity star-forming mass M_SF(Z_i), the denominator of the
    intensive formation efficiency their Fig. 5 plots.

    Do not derive f_i from differences of the stored grid values.  They are
    rounded (0.0001, 0.00011, 0.00012 at the low-Z end against a design
    spacing of Delta ln Z = 0.10969), which makes the apparent cell widths
    jitter by a factor 2.54 across the grid and would swing eta(Z) by up to
    25 per cent at interior points on rounding noise alone, and by a factor
    2.3 at the two ends, where a midpoint-edge construction gives the first
    and last points half-width cells.  Equal mass per
    point is also what the rate path already assumes: FastCosmicIntegration
    weights every system by a constant ``dlogZ / p_draw``, independent of
    where the system's Z sits in the grid.

    Raises
    ------
    ValueError
        If the grid is not uniform in log Z to within
        ``GRID_LOG_UNIFORM_RTOL``, since equal mass per point is then not
        the right convention.
    """
    Z = np.asarray(metallicityGrid, dtype=float)
    if Z.ndim != 1 or Z.size == 0:
        raise ValueError("metallicityGrid must be a non-empty 1-D array")
    if np.any(Z <= 0):
        raise ValueError("metallicity grid values must be positive")
    if Z.size > 2:
        design = np.geomspace(Z.min(), Z.max(), Z.size)
        if not np.allclose(np.sort(Z), design, rtol=GRID_LOG_UNIFORM_RTOL):
            raise ValueError(
                "metallicity grid is not uniform in log Z to within "
                f"{GRID_LOG_UNIFORM_RTOL:.0%}; equal star-forming mass per "
                "grid point does not apply"
            )
    return np.full(Z.size, 1.0 / Z.size)


def _grid_index(metallicityGrid, Z_all):
    """Index of each system's birth metallicity in a sorted metallicity grid.

    Raises if any system falls off the grid, rather than dropping it: the
    system would vanish from the eta(Z) numerator while its star-forming
    mass stayed in the denominator, biasing the yield low with no warning.
    """
    grid = np.asarray(metallicityGrid, dtype=float)
    Z = np.asarray(Z_all, dtype=float)
    idx = np.searchsorted(grid, Z)
    idx = np.clip(idx, 0, grid.size - 1)
    on_grid = np.isclose(Z, grid[idx], rtol=1e-6, atol=0.0)
    if not np.all(on_grid):
        n_off = int((~on_grid).sum())
        raise ValueError(
            f"{n_off} of {Z.size} systems carry a birth metallicity that is "
            "not on the supplied grid; eta(Z) would silently lose them"
        )
    return idx


def formation_efficiency_binned(
    metallicityGrid, Z_all, w_all, masks=None, mean_mass_evolved=None, Z_cut=None
):
    """Formation efficiency eta(Z_i) at every native grid metallicity.

    eta(Z_i) = (sum of STROOPWAFEL weights at Z_i) / M_SF(Z_i), the number of
    merging systems per solar mass of star formation at each simulated
    metallicity (Broekgaarden+ 2021 Fig. 5, Broekgaarden+ 2022 Fig. 1), with
    ``M_SF(Z_i) = mean_mass_evolved * f_i`` and ``f_i`` from
    ``metallicity_prior_mass_fraction``.  Every mask shares the denominator,
    so eta is additive over disjoint masks.

    No point is pooled, gated or given an error bar: Broekgaarden+ 2021
    Sec. 2.7 evaluate the STROOPWAFEL sampling uncertainty on this yield and
    decline to quote it.  The raw count per point is returned instead, so a
    caller can state where a curve is thin.

    ``Z_cut`` flags (never drops) the grid points at or above it, for the
    Broekgaarden+ 2022 common-envelope lambda artefact at
    ``Z_CE_LAMBDA_BIFURCATION``.

    Returns
    -------
    dict
        ``Z`` (the grid) and ``artifact`` (the ``Z_cut`` flag) are per-point
        arrays; ``eta`` and ``n_raw`` are dicts keyed as ``masks`` plus
        ``'total'``.
    """
    if mean_mass_evolved is None:
        raise ValueError("mean_mass_evolved must be provided; use simulation_star_forming_mass()")
    grid = np.asarray(metallicityGrid, dtype=float)
    M_SF = mean_mass_evolved * metallicity_prior_mass_fraction(grid)
    idx = _grid_index(grid, Z_all)
    w = np.asarray(w_all, dtype=float)

    artifact = np.zeros(grid.size, dtype=bool) if Z_cut is None else grid >= Z_cut
    out = {"Z": grid, "artifact": artifact, "eta": {}, "n_raw": {}}
    for name, m in [("total", None)] + list((masks or {}).items()):
        i, wm = (idx, w) if m is None else (idx[m], w[m])
        out["eta"][name] = np.bincount(i, weights=wm, minlength=grid.size) / M_SF
        out["n_raw"][name] = np.bincount(i, minlength=grid.size)
    return out
