"""
Cosmic merger rate computation and related utilities.

compute_merger_rate is a thin chunked accumulator around
``compas_python_utils.cosmic_integration.FastCosmicIntegration.find_formation_and_merger_rates``;
the fiducial S(Z, z) is the IllustrisTNG TNG100-1 star formation table
itself (``tng_sfr_and_dPdlogZ``), with the Levina+ 2026 (arXiv:2601.20202)
Table 1 analytic fits kept for comparison.  Also holds the star-forming-mass
normalisation (Kroupa 2001 IMF), per-system rate weights, the formation
efficiency eta(Z), delay-time index fits, BH-spin marginalisation, beaming,
and the literature rates the figures compare against.
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d as _gaussian_filter1d
from scipy.stats import chi2 as _chi2

from grb_physics import COSMOLOGY, MISALIGNMENT_SYSTEMATIC_FACTOR

# ═══════════════════════════════════════════════════════════════════════════
# MSSFR / SFR parameters: Levina+ 2026 analytic fits to IllustrisTNG
# ═══════════════════════════════════════════════════════════════════════════
# Comparison only.  The fiducial is the TNG100-1 S(Z, z) table these were fit
# to (``tng_sfr_and_dPdlogZ``); the fits put 34 percent more star formation at
# z = 0 than the table and overstate the share above Z = 0.03 (Section 4d).
# Madau and Dickinson (2014) functional form S(z) = a (1+z)^b / (1 + ((1+z)/c)^d),
# best-fit to TNG100-1 in Levina+ 2026 Table 1.
SFR_PARAMS_LEVINA26_TNG100 = {
    "a": 0.0172,
    "b": 1.4425,
    "c": 4.5299,
    "d": 6.2261,
}

# Skewed log-normal metallicity PDF (Azzalini), best-fit to TNG100-1 in
# Levina+ 2026 Table 1.  Eq. (3)-(6) of Levina+ 2026 use the parametrisation
#   <Z>(z) = mu0 * 10^(muz * z),   omega(z) = omega0 * 10^(omegaz * z)
# which matches COMPAS ``find_metallicity_distribution`` exactly: Levina's
# (omega0, omegaz) maps onto COMPAS (sigma_0, sigma_z), and Levina's alpha
# is the COMPAS skewness parameter.
MSSFR_PARAMS_LEVINA26_TNG100 = {
    "mu0": 0.0247,
    "muz": -0.0521,
    "sigma_0": 1.1509,
    "sigma_z": 0.0477,
    "alpha": -1.8801,
}

# Levina+ 2026 Table 1 TNG50-1 column (highest resolution, smallest box).
SFR_PARAMS_LEVINA26_TNG50 = {
    "a": 0.0329,
    "b": 1.4668,
    "c": 3.8412,
    "d": 5.0994,
}
MSSFR_PARAMS_LEVINA26_TNG50 = {
    "mu0": 0.0282,
    "muz": -0.0314,
    "sigma_0": 1.1136,
    "sigma_z": 0.0592,
    "alpha": -1.7353,
}

# Levina+ 2026 Table 1 TNG300-1 column (largest box, lowest resolution).
SFR_PARAMS_LEVINA26_TNG300 = {
    "a": 0.0097,
    "b": 1.5747,
    "c": 4.5428,
    "d": 6.8266,
}
MSSFR_PARAMS_LEVINA26_TNG300 = {
    "mu0": 0.0237,
    "muz": -0.0687,
    "sigma_0": 1.1196,
    "sigma_z": 0.0481,
    "alpha": -2.2726,
}

# Convenience grouping used by the TNG-resolution sweep notebook section.
LEVINA26_TNG_VARIANTS = {
    "TNG50-1": (SFR_PARAMS_LEVINA26_TNG50, MSSFR_PARAMS_LEVINA26_TNG50),
    "TNG100-1": (SFR_PARAMS_LEVINA26_TNG100, MSSFR_PARAMS_LEVINA26_TNG100),
    "TNG300-1": (SFR_PARAMS_LEVINA26_TNG300, MSSFR_PARAMS_LEVINA26_TNG300),
}

# Levina+ 2026 Table 2 published BBH local merger rates [Gpc^-3 yr^-1].
# ``R_sim`` integrates the simulation S(Z, z) directly; ``R_fit`` integrates
# the analytical skewed log-normal fit (the parameter sets above).  These
# are reference values; the project does not load BBH samples and cannot
# reproduce them end-to-end on BNS / BHNS data.  Used as a numerical anchor
# (constants pinned in tests/anchors/test_literature_anchors.py) and as the
# context for the TNG-resolution sweep in Section 4b.
LEVINA26_BBH_LOCAL_RATES = {
    "TNG50-1": {"R_sim": 58.92, "R_fit": 73.72},
    "TNG100-1": {"R_sim": 42.91, "R_fit": 45.53},
    "TNG300-1": {"R_sim": 29.34, "R_fit": 27.81},
}


MSSFR_Z_LOWER_LIMIT: float = 1e-90
MSSFR_Z_UPPER_LIMIT: float = 1.0
"""Outer metallicity bin edges of the upstream cosmic integration.  COMPAS
``ClassMSSFR.__init__`` defaults ``metallicityLowerLimit = 1e-90`` and
``metallicityUpperLimit = 1.0``, and ``calculateMetallicityBinEdges`` puts them
at the two ends of the Riemann sum, so the lowest and highest simulated
metallicities carry every star-forming galaxy off the ends of the grid."""


def dPdlogZ_binned_to_grid(dPdlogZ, metallicities, metallicityGrid, p_draw):
    """Re-bin a pointwise dP/dlnZ onto the COMPAS grid's own Riemann cells.

    ``FastCosmicIntegration.find_formation_and_merger_rates`` takes the
    metallicity PDF *pointwise*: it looks up ``dPdlogZ`` at the fine-grid
    column nearest each system's birth Z (via ``np.digitize``) and multiplies
    by ``1 / p_draw``.  That implicitly hands every one of the ``N`` simulated
    metallicities the same cell width ``(ln Z_max - ln Z_min) / N`` and, more
    importantly, assigns nothing at all to star formation outside
    ``[Z_min, Z_max]``.

    The cosmic integration that produced the Broekgaarden+ 2021 ``w_000``
    anchors does neither.  COMPAS ``ClassMSSFR.calculateMetallicityBinEdges``
    integrates dP/dZ over bins whose interior edges are the log-midpoints
    between adjacent grid points and whose outer edges are
    ``MSSFR_Z_LOWER_LIMIT`` and ``MSSFR_Z_UPPER_LIMIT``, so the top and bottom
    grid points absorb the out-of-range tails.  This function returns a
    ``dPdlogZ`` array that reproduces that convention when passed through the
    FCI call: column ``i`` of the grid is set to ``P_i / dcell`` with ``P_i``
    the bin integral and ``dcell = (ln Z_max - ln Z_min) / N`` the width FCI
    will implicitly re-multiply by.  Every other column is left alone; no
    system maps to one, since the grid spacing (0.1097 in ln Z) is ten times
    the fine-grid step.

    The difference is not cosmetic on a metallicity-loving population.  Under
    the Neijssel+ 2019 MSSFR the top bin carries 58 per cent of z = 0 star
    formation, and dropping it puts the Model A BNS R(z = 0) a factor 1.48
    below the file's own anchor while leaving BHNS, whose yield has collapsed
    by Z_max, correct to 2 per cent.

    Parameters
    ----------
    dPdlogZ : 2-D array, shape (n_z, n_fine)
        Pointwise PDF from ``find_metallicity_distribution``, per d(ln Z).
    metallicities : 1-D array
        The fine grid ``dPdlogZ`` is evaluated on (log-uniform).
    metallicityGrid : 1-D array
        The simulated COMPAS metallicities, sorted ascending.
    p_draw : float
        ``1 / (ln Z_max - ln Z_min)`` from ``find_metallicity_distribution``.

    Returns
    -------
    2-D array, same shape as ``dPdlogZ``.

    Notes
    -----
    Absorbing the tails extrapolates the outermost simulated yield to
    metallicities the run never sampled.  For BNS the top grid point sits
    inside the common-envelope lambda artefact range, so the extrapolated
    yield is the artefact-inflated one; the size of that systematic is
    reported in Section 6 rather than hidden in a normalisation.
    """
    dP = np.asarray(dPdlogZ, dtype=float)
    fine = np.asarray(metallicities, dtype=float)
    grid = np.asarray(metallicityGrid, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("metallicityGrid must hold at least two metallicities")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("metallicityGrid must be sorted and strictly increasing")

    ln_fine = np.log(fine)
    step = float(ln_fine[1] - ln_fine[0])

    ln_mid = 0.5 * (np.log(grid[:-1]) + np.log(grid[1:]))
    edges = np.concatenate(([np.log(MSSFR_Z_LOWER_LIMIT)], ln_mid, [np.log(MSSFR_Z_UPPER_LIMIT)]))

    # FCI evaluates n_formed * dPdlogZ[col] / p_draw * w, and n_formed already
    # carries 1 / M_SF over the whole run rather than per metallicity, so the
    # column that reproduces a bin probability P_i is N * P_i * p_draw.
    out = dP.copy()
    cols = np.digitize(grid, fine)
    for i, col in enumerate(cols):
        in_bin = (ln_fine >= edges[i]) & (ln_fine < edges[i + 1])
        out[:, col] = grid.size * p_draw * dP[:, in_bin].sum(axis=1) * step
    return out


def fine_metallicity_grid(Z_min_COMPAS, Z_max_COMPAS, min_logZ=-12.0, max_logZ=0.0, step_logZ=0.01):
    """The fine ln Z grid and ``p_draw`` of ``find_metallicity_distribution``, with no MSSFR.

    Reproduces FastCosmicIntegration's ``metallicities`` and
    ``p_draw_metallicity`` exactly (same ``np.arange`` in ln Z, same flat-in-
    ln Z draw probability over the COMPAS range), so the TNG table can be put
    on that grid without evaluating, and discarding, an analytic MSSFR.
    """
    metallicities = np.exp(np.arange(min_logZ, max_logZ + step_logZ, step_logZ))
    p_draw = 1.0 / (np.log(Z_max_COMPAS) - np.log(Z_min_COMPAS))
    return metallicities, p_draw


def tng_sfr_and_dPdlogZ(redshifts, metallicities, box="TNG100-1", path=None):
    """SFR(z) and pointwise dP/dlnZ taken from the IllustrisTNG S(Z, z) table itself.

    Drop-in replacement for the ``find_sfr`` / ``find_metallicity_distribution``
    pair: ``sfr`` is in Msun/yr/Gpc^3 on ``redshifts`` and ``dPdlogZ`` is per
    d(ln Z) on the ``metallicities`` fine grid, normalised to one at every
    redshift, so it goes through ``dPdlogZ_binned_to_grid`` unchanged.  This
    is the distribution Levina+ 2026 (arXiv:2601.20202) fit in their Table 1,
    without the fit.

    Within a snapshot the cumulative star formation is interpolated linearly
    in ln Z between the 0.167 dex bin edges, i.e. star formation is spread
    uniformly in ln Z inside each TNG bin; every fine cell then holds the
    exact share of the bins it overlaps and nothing is created or lost.  Star
    formation below the first fine cell (Z < e^-12) is folded into it.
    Between snapshots each bin is interpolated linearly in z.

    The Levina repository's ``FastCosmicIntegration-withdata.py`` is not used:
    its data branch weights systems by the ``Metals`` column instead of
    ``Sfr`` and normalises it by an L2 norm, which at z = 0 in TNG100-1
    over-weights Z = 1e-4 by a factor 18 and under-weights Z = 0.03 by 50.
    """
    from grb_io import load_tng_sfrd

    d = load_tng_sfrd(box=box, path=path)
    z_tng, ln_edges, sfrd = d["z"], np.log(d["Z_edges"]), d["sfrd"]
    redshifts = np.asarray(redshifts, dtype=float)
    if redshifts.min() < z_tng[0] - 1e-12 or redshifts.max() > z_tng[-1]:
        raise ValueError(
            f"redshifts span [{redshifts.min()}, {redshifts.max()}], outside the "
            f"{box} snapshots [{z_tng[0]:.3g}, {z_tng[-1]:.3g}]"
        )
    per_bin = np.column_stack(
        [np.interp(redshifts, z_tng, sfrd[:, j]) for j in range(sfrd.shape[1])]
    )
    sfr = per_bin.sum(axis=1)

    ln_fine = np.log(np.asarray(metallicities, dtype=float))
    step = float(ln_fine[1] - ln_fine[0])
    if not np.allclose(np.diff(ln_fine), step, rtol=1e-6, atol=1e-12):
        raise ValueError("metallicities must be uniform in ln Z")
    cum_edges = np.concatenate([np.zeros((sfr.size, 1)), np.cumsum(per_bin, axis=1)], axis=1)
    cells = np.append(ln_fine, ln_fine[-1] + step)
    cum_cells = np.stack([np.interp(cells, ln_edges, row) for row in cum_edges])
    P = np.diff(cum_cells, axis=1)
    P[:, 0] += cum_cells[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        dPdlogZ = np.where(sfr[:, None] > 0, P / (step * sfr[:, None]), 0.0)
    return sfr, dPdlogZ


def tng_sfr_callable(box="TNG100-1", path=None):
    """SFR(z) in Msun/yr/Gpc^3 from the TNG S(Z, z) table, as a function of z.

    Linear in z between snapshots, the same interpolation as
    ``tng_sfr_and_dPdlogZ``; for the helpers that take ``sfr=`` as a callable.
    """
    from grb_io import load_tng_sfrd

    d = load_tng_sfrd(box=box, path=path)
    z_tng, total = d["z"], d["sfrd"].sum(axis=1)
    return lambda z: np.interp(z, z_tng, total)


# ═══════════════════════════════════════════════════════════════════════════
# Cosmic integration: chunked wrapper around FastCosmicIntegration
# ═══════════════════════════════════════════════════════════════════════════
def compute_merger_rate(
    redshifts,
    times,
    time_first_SF,
    n_formed,
    p_draw,
    dPdlogZ,
    metallicities,
    COMPAS_Z,
    COMPAS_delay_times,
    COMPAS_weights,
    smooth_sigma=30,
    n_chunk=10_000,
):
    """Cosmic merger rate density [Gpc^-3 yr^-1] vs redshift, via FCI.

    Thin chunked accumulator around
    ``compas_python_utils.cosmic_integration.FastCosmicIntegration.find_formation_and_merger_rates``.
    FCI returns an ``(n_binaries, n_z)`` merger-rate matrix; at BHNS sample
    size (~1.5e6 systems) with dz = 0.01 (~1e3 redshift bins) that is
    ~24 GB and OOMs on most laptops.  We loop over chunks of ``n_chunk``
    binaries, sum each chunk's merger_rate axis-0 into a running
    ``(n_z,)`` accumulator, and keep peak allocation at
    ``n_chunk * n_z * 8 bytes ~= 80 MB`` per chunk.

    The caller computes ``dPdlogZ`` / ``metallicities`` / ``p_draw`` once
    via ``find_metallicity_distribution`` and passes them in, so the MSSFR
    convolution is not redone per spin / EOS / class subset.

    ``n_formed`` must already be divided by the star-forming mass.
    ``find_sfr`` returns raw SFR in Msun/yr/Gpc^3; divide by the
    IMF-analytical value from
    ``calibrate_mean_mass_evolved(n_systems_drawn=...)`` first.

    A light Gaussian kernel (``smooth_sigma`` redshift bins, default 30 =
    dz 0.3 at step 0.01) suppresses residual Monte-Carlo wobble from the
    discrete COMPAS metallicity grid.  Pass ``smooth_sigma=0`` to disable.

    Never quote a local rate from the smoothed array: the kernel's
    reflective boundary folds the rising side of R(z) back onto z = 0
    and inflates the smoothed R(z=0) by ~30 percent at production sample
    sizes.  Compute with ``smooth_sigma=0`` wherever R(z=0) is read off,
    and smooth a display copy via ``smooth_rate_curve`` for plotting
    (the same artifact is guarded against in
    ``calibrate_mean_mass_evolved``).

    Carries a ~1 percent numerical bias from two FCI discretisations, on
    top of whatever the astrophysics contributes.  FCI takes the
    metallicity column with ``np.digitize``, which selects the grid bin
    *above* each system's Z rather than the nearest (on the Model A BNS
    sample the two agree for only 22 percent of systems, mean offset
    +0.78 bins of dlnZ = 0.01), and it indexes formation times on its own
    redshift grid instead of interpolating.  Evaluating the same equation
    with nearest-bin metallicity and an interpolated age-redshift
    relation gives 0.988 of this function's R(z=0), rising to 1.000 by
    z ~ 4; adopting both FCI conventions reproduces it to 1.2e-4.  The
    bias is far below the modelling systematics (the common-envelope
    lambda artefact alone moves the BNS normalisation by a factor ~3.7),
    but it is a floor on how precisely any rate here can be quoted.

    Parameters
    ----------
    p_draw : float
        COMPAS metallicity sampling density
        (= 1 / (max_logZ_COMPAS - min_logZ_COMPAS)).
    dPdlogZ : 2-D array, shape (n_z, n_metallicities)
        Pointwise metallicity PDF from
        ``FastCosmicIntegration.find_metallicity_distribution``.
    metallicities : 1-D array
        Metallicity grid on which ``dPdlogZ`` is evaluated.
    n_chunk : int
        Number of binaries per chunk; default 10_000 keeps the per-chunk
        allocation at ~80 MB for n_z ~ 1000.  Result is independent of
        ``n_chunk`` (regression-tested).
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_formation_and_merger_rates,
    )

    n_z = len(redshifts)
    if len(COMPAS_delay_times) == 0:
        return np.zeros(n_z)

    Z_arr = np.asarray(COMPAS_Z, dtype=float)
    delays = np.asarray(COMPAS_delay_times, dtype=float)
    w = np.asarray(COMPAS_weights, dtype=float)
    n_total = len(Z_arr)

    total = np.zeros(n_z)
    for s in range(0, n_total, n_chunk):
        e = min(s + n_chunk, n_total)
        _, mr = find_formation_and_merger_rates(
            n_binaries=e - s,
            redshifts=redshifts,
            times=times,
            time_first_SF=time_first_SF,
            n_formed=n_formed,
            dPdlogZ=dPdlogZ,
            metallicities=metallicities,
            p_draw_metallicity=p_draw,
            COMPAS_metallicites=Z_arr[s:e],
            COMPAS_delay_times=delays[s:e],
            COMPAS_weights=w[s:e],
        )
        total += mr.sum(axis=0)

    if smooth_sigma > 0:
        total = _gaussian_filter1d(total, sigma=smooth_sigma)
    return total


def smooth_rate_curve(R, sigma=30, edge="reflect"):
    """Display-only Gaussian smoothing of an R(z) curve.

    Applies the same kernel ``compute_merger_rate`` uses internally.
    With ``edge='reflect'`` (the default, and scipy's) the boundary
    inflates the smoothed value at index 0 (z = 0) on any rising R(z);
    at sigma = 30 on the dz = 0.01 grid the kernel is 0.3 wide in z and
    the lift is 30 percent or more.  ``edge='linear'`` pads the z = 0 end
    by point reflection through R[0] (2 R[0] - R[k]), which leaves a
    locally linear curve unbiased, so a figure that places z = 0 markers
    against the curve should use it.  Quote R(z=0) from the unsmoothed
    array either way.
    """
    R = np.asarray(R, dtype=float)
    if edge == "reflect":
        return _gaussian_filter1d(R, sigma=sigma)
    if edge != "linear":
        raise ValueError(f"edge must be 'reflect' or 'linear', got {edge!r}")
    n_pad = min(int(4 * sigma), R.size - 1)
    padded = np.concatenate([2.0 * R[0] - R[1 : n_pad + 1][::-1], R])
    return _gaussian_filter1d(padded, sigma=sigma)[n_pad:]


# ═══════════════════════════════════════════════════════════════════════════
# GW detection-rate via FCI selection effects
# ═══════════════════════════════════════════════════════════════════════════
def _build_snr_detection_grids(sensitivity="O3", snr_threshold=8.0, Mc_max=300.0, eta_step=0.01):
    """Wrapper around FCI ``compute_snr_and_detection_grids``.

    Returns the SNR-vs-(M_c, eta) grid evaluated at 1 Mpc plus a 1-D
    detection-probability table indexed by SNR.  Builds them once per
    sensitivity choice; caching is the caller's responsibility (these
    arrays are < 1 MB and cheap to recompute).
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        compute_snr_and_detection_grids,
    )

    # dco_type is a no-op for non-WD types in current FCI: the (M_c, eta)
    # grid is set by Mc_max=300 Msun, Mc_step=0.1, eta_max=0.25, eta_step=0.01
    # and is independent of dco_type.  The argument only fires a warning for
    # {WDWD, NSWD, WDBH} (no LVK sensitivity defined for those).  Our BNS
    # (M_c ~ 0.9-2.2, eta ~ 0.24-0.25) and BHNS (M_c ~ 1.5-30, eta ~ 0.05-0.22)
    # samples sit well inside the grid, so passing "BHBH" gives identical
    # output to "NSNS" or "BHNS".  Revisit if the FCI pin in environment.yml
    # changes the function's contract, or if a future sweep pushes M_c above
    # 300 Msun (IMBH territory).
    return compute_snr_and_detection_grids(
        dco_type="BHBH",
        sensitivity=sensitivity,
        snr_threshold=snr_threshold,
        Mc_max=Mc_max,
        eta_step=eta_step,
    )


def detected_rate(
    redshifts,
    times,
    time_first_SF,
    n_formed,
    p_draw,
    dPdlogZ,
    metallicities,
    m1,
    m2,
    COMPAS_Z,
    COMPAS_delay_times,
    COMPAS_weights,
    distances,
    n_redshifts_detection,
    sensitivity="O3",
    snr_threshold=8.0,
    n_chunk=10_000,
):
    """Detector-frame detected merger rate density [Gpc^-3 yr^-1] vs redshift.

    Wraps FCI's ``compute_snr_and_detection_grids`` and
    ``find_detection_probability`` and folds them into the same chunked
    accumulator that ``compute_merger_rate`` uses.  At each chunk:

        merger_rate[i, j] = find_formation_and_merger_rates(...)
        det_prob[i, j]    = find_detection_probability(...)
        contrib[i, j]     = merger_rate[i, j] * det_prob[i, j]

    summed over the binary axis, returning a ``(n_redshifts_detection,)``
    array.  This is the LVK-detectable subset of the intrinsic merger
    rate as a function of redshift, given the chosen sensitivity curve.

    The shape ``(n_binaries, n_redshifts_detection)`` of FCI's
    ``find_detection_probability`` is shorter than the full
    ``(n_binaries, n_z)`` merger-rate matrix (FCI defaults
    ``max_redshift_detection = 1.0``, well below ``max_redshift = 10.0``);
    detection probabilities at z > z_detection_max are not defined and
    we cap the output at ``n_redshifts_detection`` accordingly.

    Parameters
    ----------
    m1, m2 : 1-D array
        Component masses [Msun] for chirp-mass / symmetric-mass-ratio.
    distances : 1-D array, shape (n_z,)
        Luminosity distance at each redshift [Mpc] (from
        ``calculate_redshift_related_params``).
    n_redshifts_detection : int
        Index in ``redshifts`` up to which detection probabilities are
        evaluated (``int(max_redshift_detection / redshift_step)``).
    sensitivity : {'O1', 'O3', 'design'}
        LIGO sensitivity curve.  ``'O1'`` and ``'design'`` are also accepted by
        FCI.
    snr_threshold : float
        Network-SNR detection threshold; default 8.0 (Finn-Chernoff).
    n_chunk : int
        Number of binaries per chunk.

    Returns
    -------
    R_det : 1-D array, shape (n_redshifts_detection,)
        Detected merger rate density at the source-frame redshift
        slice; multiply by ``shell_volumes / (1 + z)`` and sum to
        recover the absolute detected count per detector-frame year.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_detection_probability,
        find_formation_and_merger_rates,
    )

    from grb_physics import chirp_mass

    n_binaries = len(m1)
    if n_binaries == 0:
        return np.zeros(n_redshifts_detection)

    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    Z_arr = np.asarray(COMPAS_Z, dtype=float)
    delays = np.asarray(COMPAS_delay_times, dtype=float)
    w = np.asarray(COMPAS_weights, dtype=float)

    Mc = chirp_mass(m1, m2)
    eta = (m1 * m2) / (m1 + m2) ** 2

    snr_grid_at_1Mpc, det_prob_from_snr = _build_snr_detection_grids(
        sensitivity=sensitivity,
        snr_threshold=snr_threshold,
    )

    total = np.zeros(n_redshifts_detection)
    for s in range(0, n_binaries, n_chunk):
        e = min(s + n_chunk, n_binaries)
        _, mr_chunk = find_formation_and_merger_rates(
            n_binaries=e - s,
            redshifts=redshifts,
            times=times,
            time_first_SF=time_first_SF,
            n_formed=n_formed,
            dPdlogZ=dPdlogZ,
            metallicities=metallicities,
            p_draw_metallicity=p_draw,
            COMPAS_metallicites=Z_arr[s:e],
            COMPAS_delay_times=delays[s:e],
            COMPAS_weights=w[s:e],
        )
        det_prob_chunk = find_detection_probability(
            Mc=Mc[s:e],
            eta=eta[s:e],
            redshifts=redshifts,
            distances=distances,
            n_redshifts_detection=n_redshifts_detection,
            n_binaries=e - s,
            snr_grid_at_1Mpc=snr_grid_at_1Mpc,
            detection_probability_from_snr=det_prob_from_snr,
        )
        total += (mr_chunk[:, :n_redshifts_detection] * det_prob_chunk).sum(axis=0)

    return total


def fiducial_rate_inputs(path_a, path_b, box="TNG100-1"):
    """Cosmic-integration inputs on the fiducial S(Z, z), as Section 4 builds them.

    Section 1 draws its rate-weighted map before Section 4 runs, so it takes
    these from here.  The project cosmology, the TNG table rather than the Levina fit, the
    COMPAS ClassMSSFR metallicity bins, and one star-forming mass for both
    populations.  ``path_a`` and ``path_b`` must share a metallicity prior.

    Returns a dict with ``redshifts``, ``times``, ``time_first_SF``,
    ``metallicities``, ``p_draw``, ``dPdlogZ``, ``n_formed`` and ``Z_grid``.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
    )

    from grb_io import METALLICITY_GRID, verify_shared_metallicity_prior

    redshifts, _, times, time_first_SF, _, _ = calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.01, cosmology=COSMOLOGY
    )
    Z_grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    metallicities, p_draw = fine_metallicity_grid(*verify_shared_metallicity_prior(path_a, path_b))
    sfr, dPdlogZ_pointwise = tng_sfr_and_dPdlogZ(redshifts, metallicities, box=box)
    return {
        "redshifts": redshifts,
        "times": times,
        "time_first_SF": time_first_SF,
        "metallicities": metallicities,
        "p_draw": p_draw,
        "dPdlogZ": dPdlogZ_binned_to_grid(dPdlogZ_pointwise, metallicities, Z_grid, p_draw),
        "n_formed": sfr / simulation_star_forming_mass(n_metallicities=Z_grid.size),
        "Z_grid": Z_grid,
    }


def per_system_rate_weights(
    z_target,
    redshifts,
    times,
    time_first_SF,
    n_formed,
    p_draw,
    dPdlogZ,
    metallicities,
    COMPAS_Z,
    COMPAS_delay_times,
    COMPAS_weights,
):
    """Per-system rate weights at z_target.

    Returns ``w_i(z_target) = n_formed(z_form) * dPdlogZ(z_form, Z_i) /
    p_draw * w_i^STROOPWAFEL`` per binary, where ``z_form`` is the
    formation redshift required to merge at ``z_target`` given the
    binary's delay time.  Used for weighted-Poisson 1-sigma envelopes
    (sigma_R = sqrt(sum_i w_i^2)) and for the per-class rate-weighted Z
    and chirp-mass histograms.

    Mirrors the formation-rate column of FCI's
    ``find_formation_and_merger_rates`` (``np.digitize`` lookup against
    ``metallicities``), evaluated at the single formation time
    corresponding to ``z_target``.

    Parameters
    ----------
    dPdlogZ : 2-D array, shape (n_z, n_metallicities)
        The same array passed to ``compute_merger_rate`` (on the science
        path, the ``dPdlogZ_binned_to_grid`` output); the weights then sum
        to that rate at ``z_target``.
    metallicities : 1-D array
        Metallicity grid that ``dPdlogZ`` is evaluated on.
    """
    n_z = len(redshifts)
    redshift_step = redshifts[1] - redshifts[0]

    if len(COMPAS_weights) == 0:
        return np.zeros(0)

    times_to_z = interp1d(times, redshifts)

    j_target = np.argmin(np.abs(redshifts - z_target))
    t_merge = times[j_target]
    t_min = max(time_first_SF, times.min())

    delays = np.asarray(COMPAS_delay_times, dtype=float)
    Z_arr = np.asarray(COMPAS_Z, dtype=float)
    w_all = np.asarray(COMPAS_weights, dtype=float)

    out = np.zeros(len(w_all))

    # FCI keeps merger-rate slots j < K_i - 1, where K_i counts the redshift
    # slots whose formation time t_j - d_i lies after time_first_SF (np.digitize
    # on the decreasing time_of_formation), so it drops the last admissible
    # slot; K_i = n_z keeps the whole row.  Reproduced so the weights sum to
    # compute_merger_rate at every z_target, not only away from first SF.
    times_desc = np.asarray(times, dtype=float)
    t_asc = times_desc[::-1]
    K = n_z - np.searchsorted(t_asc, time_first_SF + delays, side="right")
    K = np.where(n_z == K, n_z + 1, K)
    valid = (j_target < K - 1) & (t_merge - delays >= t_min)
    if not valid.any():
        return out

    idx = np.where(valid)[0]
    z_form = times_to_z(t_merge - delays[idx])
    # FCI takes the formation rate at the next redshift slot up, ceil(z / dz),
    # not an interpolation between slots.
    z_form_idx = np.clip(np.ceil(z_form / redshift_step).astype(np.int64), 0, n_z - 1)

    # FCI uses np.digitize(Z, metallicities) for the column index; mirror that
    # here so subset rate weights match the per-binary formation-rate row of
    # find_formation_and_merger_rates exactly.
    cols = np.digitize(Z_arr[idx], metallicities)
    cols = np.clip(cols, 0, dPdlogZ.shape[1] - 1)

    out[idx] = n_formed[z_form_idx] * dPdlogZ[z_form_idx, cols] / p_draw * w_all[idx]
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Per-population normalization (back-derived from upstream Neijssel anchor)
# ═══════════════════════════════════════════════════════════════════════════
def calibrate_mean_mass_evolved(
    redshifts,
    times,
    time_first_SF,
    COMPAS_Z,
    COMPAS_delay_times,
    COMPAS_weights,
    expected_local_rate,
    Z_min_COMPAS=None,
    Z_max_COMPAS=None,
    metallicityGrid=None,
):
    """Back-derive the simulation's star-forming mass [Msun] from the z = 0 anchor.

    The COMPAS Broekgaarden+ 2021 files store ``weights_intrinsic/w_000``,
    which is the cosmic-integration weight at the z = 0 slice computed by the
    upstream pipeline with Neijssel+ 2019 MSSFR parameters.  Summed across
    binaries, ``w_000`` gives the published intrinsic local merger rate
    density, ``expected_local_rate``.  Re-running that integration here and
    dividing gives back the mass it was normalised by::

        M_SF = R_unnorm(z = 0; Neijssel) / expected_local_rate

    **This is a cross-check, not the science-path normalisation.** The
    simulation's star-forming mass is known from the run configuration and is
    what ``simulation_star_forming_mass`` returns (53 grid points, about a
    million binaries each, 79.11 Msun of star formation per binary;
    Broekgaarden+ 2021 Table 1 and Sec. 2.2).  Use that.  What this function
    adds is an independent test that the whole cosmic-integration chain
    reproduces the upstream anchor at that mass: pass ``metallicityGrid`` and
    it returns 4.19e9 Msun for both Model A populations, within 0.4 per cent
    of the configuration value.

    ``metallicityGrid`` is what makes it agree.  Without it the internal
    integration uses FCI's pointwise metallicity convention, which assigns
    nothing to star formation outside the simulated ``[Z_min, Z_max]``, where
    the upstream pipeline folds those tails into the outermost grid points
    (see ``dPdlogZ_binned_to_grid``).  On a metallicity-loving population that
    is not a detail: the pointwise convention returns 2.80e9 Msun for Model A
    BNS, a factor 1.50 below the configuration mass, against 4.05e9 (3 per
    cent) for BHNS, whose yield has already collapsed by ``Z_max``.  Adopting
    the returned number as a normalisation therefore hides a missing term in
    the integration inside the mass, and propagates it to anything else that
    mass divides, the Section 5 formation yield included.

    Parameters
    ----------
    COMPAS_Z, COMPAS_delay_times, COMPAS_weights : 1-D arrays
        The **full** merging population of the file, before any physics
        cut.  ``expected_local_rate`` sums ``w_000`` over every row in the
        file, so calibrating against a subset silently rescales the
        recovered mass by the subset's share of R(z = 0): feeding the
        cold-stability-cut sample makes the cut vanish from the rate
        normalisation instead of lowering it (7.6 per cent on Model A
        BHNS, which loses 18.5 per cent of its weight to that cut).
        Apply cuts to the sample passed to ``compute_merger_rate``, never
        to the sample passed here.
    expected_local_rate : float
        Sum of ``weights_intrinsic/w_000`` from the Broekgaarden+ 2021
        HDF5 file (the published intrinsic local rate, Gpc^-3 yr^-1).
        Use ``grb_io.read_expected_local_rate``.
    Z_min_COMPAS, Z_max_COMPAS : float, optional
        COMPAS metallicity sampling range [linear, not log].  Defaults
        to ``(min(COMPAS_Z), max(COMPAS_Z))``.  Pass the simulation's
        full range (``METALLICITY_GRID[0]``, ``METALLICITY_GRID[-1]``)
        if a class subset has narrower coverage.
    metallicityGrid : 1-D array, optional
        The simulated metallicities, for the upstream bin convention.  Pass
        the design grid (``grb_io.METALLICITY_GRID``, deduplicated), never
        ``np.unique(COMPAS_Z)``: models E, F and alpha0p1 leave 6 to 12 of
        the 53 points with no merging system, and inferring the grid from the
        sample would move the bin edges with the sample.  Omitting it keeps
        the FCI pointwise convention and is only correct for a population
        that produces nothing at the ends of the grid.

    Returns
    -------
    mean_mass_evolved : float
        Star-forming mass [Msun] the anchor implies.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_metallicity_distribution,
        find_sfr,
    )

    if Z_min_COMPAS is None:
        Z_min_COMPAS = float(np.min(COMPAS_Z))
    if Z_max_COMPAS is None:
        Z_max_COMPAS = float(np.max(COMPAS_Z))

    sfr_nei = find_sfr(redshifts)  # Madau and Dickinson 2014, Neijssel+19 fit
    dPdlogZ_nei, mets_nei, p_draw_nei = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(Z_min_COMPAS),
        max_logZ_COMPAS=np.log(Z_max_COMPAS),
    )  # Neijssel+19 default mu0/muz/sigma_0/sigma_z/alpha; matches w_000 anchor.

    if metallicityGrid is not None:
        dPdlogZ_nei = dPdlogZ_binned_to_grid(dPdlogZ_nei, mets_nei, metallicityGrid, p_draw_nei)

    rate_unnorm = compute_merger_rate(
        redshifts,
        times,
        time_first_SF,
        sfr_nei,
        p_draw_nei,
        dPdlogZ_nei,
        mets_nei,
        COMPAS_Z,
        COMPAS_delay_times,
        COMPAS_weights,
        smooth_sigma=0,
    )
    return float(rate_unnorm[0] / expected_local_rate)


# ═══════════════════════════════════════════════════════════════════════════
# Formation efficiency (per metallicity bin)
# ═══════════════════════════════════════════════════════════════════════════
# Right edge of the metallicity axis used for display binning, log10(Z / Zsun).
# The COMPAS STROOPWAFEL prior extends to Z = 0.03 ~ 2.1 Zsun, where the
# simulated grid runs out while cosmic star formation does not: in the
# TNG100-1 S(Z, z) table (``tng_sfr_and_dPdlogZ``) the mean birth metallicity
# is <Z>(z=0) = 0.0211 = 1.49 Zsun, and 22.1 percent of z = 0 star formation
# (14.6 percent over 0 < z < 10, weighted by SFR per unit redshift) falls above
# the grid ceiling entirely (the Levina+ 2026 fit gives 0.0247, 28.5 and 16.2).  Solar is a round place to
# stop a yield plot, not a place where the star formation stops.
#
# This is therefore a display convention, not a relevance cut and not a noise
# cut: 59.6 percent of z = 0 cosmic star formation (36.5 percent SFR-weighted)
# sits above Zsun, and the Model A merging samples hold 13.4 percent (BNS) and
# 1.7 percent (BHNS) of their STROOPWAFEL weight there, at Kish effective
# sample sizes of 4.7e4 and 4.3e3.  Any figure that applies the truncation
# should say what fraction it removed rather than imply the tail was
# unimportant or too noisy to plot.
LOGZ_MAX_PHYSICAL: float = 0.0

# Birth metallicity above which the Broekgaarden+ 2021 COMPAS grid carries an
# artificial jump in formation yield.  Their paper II (Broekgaarden+ 2022,
# arXiv:2112.05763) states in the Fig. 1 caption that the sharp yield increase
# around Z = 0.0105, "particularly visible in the NSNS panel", comes from a
# bifurcation in the common-envelope lambda values at this Z, not from stellar
# physics.  The value is not read off their figure: COMPAS hardcodes it as
# LAMBDA_NANJING_ZLIMIT = 0.0105 in src/constants.h, the branch that picks the
# Xu & Li (2010) Population I lambda coefficients above it and Population II
# below, with no interpolation on the path this grid was run with.  Yield curves plotted against Z should stop here, or the step reads
# as a prediction.  It is a step and not a spike: eta jumps between the
# adjacent grid points at Z = 0.01018 and 0.01137 and stays at the new level
# for the rest of the grid.  Both populations are affected once they are split
# by class, so neither is safe to plot through it.  Model A jump factors are
# 2.9 (BNS sbGRB + blue KN), 3.4 (BNS lbGRB + red KN HMNS) and 4.5 (BHNS
# lbGRB + red KN disk).  A population total can hide this: the BHNS total
# falls by 0.75 across the same step because the 82-percent-weight No GRB
# class declines there, which is why the check has to be done per class.
Z_CE_LAMBDA_BIFURCATION: float = 0.0105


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


def _truncated_powerlaw_log_moments(beta, u):
    """Mean and variance of y = ln(t / t_lo) for dp/dt ~ t^(beta - 1) on [t_lo, t_lo e^u].

    In y the density is proportional to exp(beta y) on [0, u].  The series
    branch avoids the 1/beta cancellation near the log-uniform case.
    """
    x = beta * u
    if abs(x) < 1e-6:
        return u / 2.0 + beta * u * u / 12.0, u * u / 12.0
    with np.errstate(over="ignore"):
        mean = u / -np.expm1(-x) - 1.0 / beta
        var = 1.0 / beta**2 - u * u / (4.0 * np.sinh(x / 2.0) ** 2)
    return float(mean), float(var)


def powerlaw_index_mle(t, w, t_lo, t_hi):
    """Weighted maximum-likelihood index alpha of dp/dt ~ t^alpha on [t_lo, t_hi].

    Fits the unbinned sample, so unlike a least-squares line through histogram
    bins the result does not move with the bin grid.  The weighted score
    equation reduces to matching the weighted mean of ln t to the truncated
    power law's, which is monotonic in alpha and solved by bracketing.

    Returns ``(alpha, sigma)``.  ``sigma`` is the sandwich (robust) error of the
    weighted estimating equation sum w_i (y_i - E[y]) = 0 with y = ln(t/t_lo),

        sigma^2 = sum w_i^2 (y_i - E[y])^2 / (sum w_i * Var[y])^2,

    which is the correct sampling variance for importance-weighted data.  The
    Fisher form with a Kish effective N assumes the model is exact and the
    weights independent of y; on the Section 3c tails it ran 10 to 40 percent
    below a bootstrap, where the sandwich agrees with it.  It is the sampling
    error of the index only and says nothing about whether a single power law
    describes the window.  Returns ``(nan, nan)`` when fewer than three
    systems fall in the window.
    """
    from scipy.optimize import brentq

    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not 0.0 < t_lo < t_hi:
        raise ValueError(f"need 0 < t_lo < t_hi, got {t_lo}, {t_hi}")
    m = (t >= t_lo) & (t <= t_hi)
    if m.sum() < 3 or w[m].sum() <= 0.0:
        return np.nan, np.nan
    u = np.log(t_hi / t_lo)
    y = np.log(t[m] / t_lo)
    wm = w[m]
    y_bar = np.average(y, weights=wm)
    beta_max = 1e3 / u
    beta = brentq(lambda b: _truncated_powerlaw_log_moments(b, u)[0] - y_bar, -beta_max, beta_max)
    mean_y, var_y = _truncated_powerlaw_log_moments(beta, u)
    sigma = np.sqrt(np.sum(wm**2 * (y - mean_y) ** 2)) / (wm.sum() * var_y)
    return float(beta - 1.0), float(sigma)


def cosmic_sf_mass_fraction_per_grid_point(
    metallicityGrid,
    Z_range,
    sfr_params=None,
    mssfr_params=None,
    max_redshift=10.0,
    redshift_step=0.01,
    tng_box=None,
):
    """Fraction of all cosmic star formation that falls in each COMPAS metallicity cell.

    The SFR and metallicity distribution come from the TNG S(Z, z) table named
    by ``tng_box`` (``tng_sfr_and_dPdlogZ``), TNG100-1 when neither it nor the
    fit parameters are given.  Pass ``sfr_params`` and ``mssfr_params``
    instead to use an analytic fit.

    F_i = int SFR(z) P_i(z) dt / int SFR(z) dt over 0 < z < ``max_redshift``,
    with P_i(z) the ClassMSSFR bin probability of grid point i
    (``dPdlogZ_binned_to_grid``: log-midpoint interior edges, outer edges at
    ``MSSFR_Z_LOWER_LIMIT`` / ``MSSFR_Z_UPPER_LIMIT``, so the end points absorb
    the tails).  Same FastCosmicIntegration calls and cosmology as
    Section 4.  The simulation weights every grid point equally (1/N each,
    ``metallicity_prior_mass_fraction``); multiplying a system's STROOPWAFEL
    weight by N * F_i turns a grid-averaged distribution into the one the
    Universe's star formation would produce, integrated over all formation
    epochs.  Sums to 1.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
        find_metallicity_distribution,
        find_sfr,
    )

    grid = np.asarray(metallicityGrid, dtype=float)
    z, _, times, _, _, _ = calculate_redshift_related_params(
        max_redshift=max_redshift, redshift_step=redshift_step, cosmology=COSMOLOGY
    )
    use_fit = sfr_params is not None or mssfr_params is not None
    if use_fit and tng_box is not None:
        raise ValueError("pass either tng_box or the fit parameters, not both")
    if use_fit and (sfr_params is None or mssfr_params is None):
        raise ValueError("an analytic fit needs both sfr_params and mssfr_params")
    if not use_fit and tng_box is None:
        tng_box = "TNG100-1"
    if use_fit:
        dP, fine, p_draw = find_metallicity_distribution(
            z,
            min_logZ_COMPAS=np.log(Z_range[0]),
            max_logZ_COMPAS=np.log(Z_range[1]),
            **mssfr_params,
        )
        sfr = find_sfr(z, **sfr_params)
    else:
        fine, p_draw = fine_metallicity_grid(Z_range[0], Z_range[1])
        sfr, dP = tng_sfr_and_dPdlogZ(z, fine, box=tng_box)
    binned = dPdlogZ_binned_to_grid(dP, fine, grid, p_draw)
    P = binned[:, np.digitize(grid, fine)] / (grid.size * p_draw)
    dt = np.abs(np.gradient(times))
    F = (sfr[:, None] * P * dt[:, None]).sum(axis=0)
    return F / F.sum()


def cosmic_z_weights(w, Z, metallicityGrid, F):
    """STROOPWAFEL weights rescaled to the cosmic star-forming mass per grid cell.

    Returns ``w * N * F[i]``, with ``i`` the grid cell of each system and ``F``
    from ``cosmic_sf_mass_fraction_per_grid_point``.  A metallicity that is not
    a grid point raises: nearest-cell matching would hide a mismatched grid.
    """
    grid = np.asarray(metallicityGrid, dtype=float)
    F = np.asarray(F, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if F.shape != grid.shape:
        raise ValueError(f"F has shape {F.shape}, the grid {grid.shape}")
    k = np.minimum(np.searchsorted(grid, Z), grid.size - 1)
    if not np.allclose(grid[k], Z):
        raise ValueError("a system metallicity is not on the grid")
    return np.asarray(w, dtype=float) * F[k] * grid.size


def powerlaw_index_loglog(t, w, t_lo, t_hi, bin_dex=0.1):
    """Straight-line fit to dp/dt against t in log-log space on [t_lo, t_hi].

    The weighted delays go into bins of equal log width that tile the window
    exactly.  An ordinary least-squares line through log10(density) at the
    geometric bin centres gives the index, so each decade counts the same however
    many systems it holds.  A power law keeps its slope under this binning at any
    bin width.  Empty bins have no logarithm and are left out, which flattens a
    fit through a very sparse tail.

    ``sigma`` propagates the bin errors, sqrt(sum w^2) / sum w / ln 10 in dex,
    through the line; the bins are independent and it matches a bootstrap.  It is
    sampling error only.  ``rms_dex`` is the scatter of the bins about the line,
    which says how far the curve is from a single power law.  ``log10_norm`` is
    the intercept for a density normalised by the weight of the whole sample, per
    unit of ``t``.  Returns NaNs when fewer than three bins hold weight.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    if not 0.0 < t_lo < t_hi:
        raise ValueError(f"need 0 < t_lo < t_hi, got {t_lo}, {t_hi}")
    if bin_dex <= 0.0:
        raise ValueError(f"need bin_dex > 0, got {bin_dex}")
    n_bins = max(int(round(np.log10(t_hi / t_lo) / bin_dex)), 3)
    edges = np.geomspace(t_lo, t_hi, n_bins + 1)
    # geomspace can miss the end by rounding, and histogram closes only the last edge.
    edges[0], edges[-1] = t_lo, t_hi
    s1 = np.histogram(t, edges, weights=w)[0]
    s2 = np.histogram(t, edges, weights=w**2)[0]
    ok = s1 > 0.0
    out = dict(
        alpha=np.nan,
        sigma=np.nan,
        log10_norm=np.nan,
        rms_dex=np.nan,
        n_bins=n_bins,
        n_empty=int(n_bins - ok.sum()),
    )
    if ok.sum() < 3:
        return out
    x = 0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:]))[ok]
    y = np.log10(s1[ok] / np.diff(edges)[ok] / w.sum())
    d = x - x.mean()
    sxx = np.sum(d**2)
    alpha = np.sum(d * y) / sxx
    sigma_y = np.sqrt(s2[ok]) / s1[ok] / np.log(10.0)
    out.update(
        alpha=float(alpha),
        sigma=float(np.sqrt(np.sum((d / sxx) ** 2 * sigma_y**2))),
        log10_norm=float(y.mean() - alpha * x.mean()),
        rms_dex=float(np.sqrt(np.mean((y - (y.mean() + alpha * d)) ** 2))),
    )
    return out


def powerlaw_loglog_from_dpdt_peak(t, w, x, density_per_dex, t_hi, bin_dex=0.1):
    """``powerlaw_index_loglog`` from the maximum of a sample's dp/dt to ``t_hi``.

    ``x, density_per_dex`` is the sample's dp/dlog10 t curve; dp/dt is that divided
    by t ln 10.  The result also carries ``t_peak`` and ``w_frac``, the weight at or
    above the peak.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=float)
    t_peak = float(x[np.argmax(np.asarray(density_per_dex, dtype=float) / x)])
    fit = powerlaw_index_loglog(t, w, t_peak, t_hi, bin_dex=bin_dex)
    return dict(fit, t_peak=t_peak, w_frac=float(w[t >= t_peak].sum() / w.sum()))


def powerlaw_index_from_dpdt_peak(t, w, x, density_per_dex, t_hi):
    """Power-law index of a delay sample from the maximum of its dp/dt to ``t_hi``.

    ``x, density_per_dex`` is the sample's dp/dlog10 t curve.  dp/dt is that
    divided by t ln 10, so its maximum is the maximum of density / x, which is
    not the per-dex maximum.  Returns ``t_peak``, ``alpha``, ``sigma`` (from
    ``powerlaw_index_mle``), ``w_frac``, the weight at or above the peak, and ``ess``,
    the effective sample inside the fit range.  ``sigma`` holds the start fixed, so it
    leaves out the error of locating the peak.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=float)
    t_peak = float(x[np.argmax(np.asarray(density_per_dex, dtype=float) / x)])
    alpha, sigma = powerlaw_index_mle(t, w, t_peak, t_hi)
    return dict(
        t_peak=t_peak,
        alpha=alpha,
        sigma=sigma,
        w_frac=w[t >= t_peak].sum() / w.sum(),
        ess=kish_effective_sample_size(w[(t >= t_peak) & (t <= t_hi)]),
    )


# CODE HEURISTIC.  Delay windows (Myr) for comparing DTD slopes between models.  The
# lower edge sits above the population peaks of the sbGRB class, which is what makes
# the window independent of the kernel; the split at 1 Gyr follows the decades printed
# in Section 3c and the upper edge is the Hubble-time truncation.
DTD_INDEX_WINDOWS_MYR = ((100.0, 1000.0), (1000.0, 14100.0))


def powerlaw_indices_in_windows(t, w, windows=DTD_INDEX_WINDOWS_MYR):
    """Weighted maximum-likelihood index of a delay sample in each fixed window.

    One dict per window: ``t_lo``, ``t_hi``, ``alpha`` and ``sigma`` from
    ``powerlaw_index_mle``, ``alpha_loglog`` from ``powerlaw_index_loglog`` as the
    check, then ``n``, ``ess`` and ``w_frac``, the share of the sample's weight in
    the window.  With the window fixed in advance, ``sigma`` is the whole sampling
    error of the index, and it stays calibrated for capped mixture weights such as
    STROOPWAFEL's down to an ``ess`` near 100; a start read off the sample adds an
    error it does not hold.
    """
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    total = w.sum()
    out = []
    for t_lo, t_hi in windows:
        m = (t >= t_lo) & (t <= t_hi)
        alpha, sigma = powerlaw_index_mle(t, w, t_lo, t_hi)
        out.append(
            dict(
                t_lo=t_lo,
                t_hi=t_hi,
                alpha=alpha,
                sigma=sigma,
                alpha_loglog=powerlaw_index_loglog(t, w, t_lo, t_hi)["alpha"],
                n=int(m.sum()),
                ess=kish_effective_sample_size(w[m]),
                w_frac=float(w[m].sum() / total) if total > 0.0 else np.nan,
            )
        )
    return out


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


def _grid_weight_sums(idx, w_all, n_grid, mask=None):
    """Per-grid-point (sum w, sum w^2, raw count) for an optional subset."""
    w = np.asarray(w_all, dtype=float)
    if mask is not None:
        idx, w = idx[mask], w[mask]
    Sw = np.bincount(idx, weights=w, minlength=n_grid)
    Sw2 = np.bincount(idx, weights=w * w, minlength=n_grid)
    N = np.bincount(idx, minlength=n_grid)
    return Sw, Sw2, N


GEHRELS86_UL_ZERO_COUNTS: float = 1.841
"""One-sigma (84.13 per cent) Poisson upper limit on the true rate given zero
observed events.  Gehrels (1986), ApJ 303, 336, Table 1, ``n = 0`` column at
``S = 1``.  Used to place an upper limit on eta in a coarse bin that holds no
system of a given subset, so an empty bin is drawn as a bound rather than as
a gap the reader cannot distinguish from an unmeasured one."""

ETA_GATE_N_MIN: int = 50
"""Raw-count floor below which ``formation_efficiency_binned`` stops calling a
coarse bin well sampled.  CODE HEURISTIC; not from any single paper.  Neither
Broekgaarden+ 2021 nor Broekgaarden+ 2022 gates their yield-versus-metallicity
figures at all (their Fig. 5 and Fig. 1 plot every simulated grid point and name
sampling noise in the caption), so no published threshold exists to inherit.
The value is returned as ``ok`` for callers who want it; the Section 5
figure does not draw it, because the cut is arbitrary at the margin: on Model A
the two bins it rejects hold 45 and 40 systems against a neighbour it accepts
at 56."""

ETA_GATE_ESS_MIN: float = 10.0
"""Kish (1965) effective-size floor paired with ``ETA_GATE_N_MIN``.  CODE
HEURISTIC; not from any single paper.  It exists because STROOPWAFEL importance
sampling lets a bin hold many raw systems whose weight is carried by one of
them, so a raw count alone can overstate the support."""

GEHRELS86_ONE_SIGMA_TAIL: float = 0.158655
"""Lower-tail probability of the one-sigma (84.13 per cent) Poisson bound,
the ``S = 1`` column Gehrels (1986) tabulates."""


def gehrels86_poisson_interval(n):
    """One-sigma Poisson bounds on a true count given ``n`` counts observed.

    Exact chi-square form of the limits Gehrels (1986), ApJ 303, 336
    tabulates at ``S = 1`` (upper in their Table 1, lower in their Table 2),
    rather than his series approximations: ``n = 0`` returns
    ``GEHRELS86_UL_ZERO_COUNTS`` (1.8410 against the tabulated 1.841) and
    ``n = 1`` a lower bound of 0.1728 against the tabulated 0.173.

    ``n`` need not be an integer.  A weighted sample enters through its Kish
    effective count, which is continuous, and the bounds are smooth in n.
    """
    n = np.asarray(n, dtype=float)
    if np.any(n < 0):
        raise ValueError("counts must be non-negative")
    lo = np.where(n > 0, 0.5 * _chi2.ppf(GEHRELS86_ONE_SIGMA_TAIL, 2.0 * n), 0.0)
    hi = 0.5 * _chi2.ppf(1.0 - GEHRELS86_ONE_SIGMA_TAIL, 2.0 * n + 2.0)
    return lo, hi


def formation_efficiency_binned(
    metallicityGrid,
    Z_all,
    w_all,
    masks=None,
    mean_mass_evolved=None,
    n_bins=15,
    Z_max=None,
    Z_cut=None,
    n_min=ETA_GATE_N_MIN,
    ess_min=ETA_GATE_ESS_MIN,
):
    """Formation efficiency eta(Z) in equal-count coarse log-Z bins.

    eta(Z_i) = (sum of STROOPWAFEL weights at Z_i) / M_SF(Z_i), the number of
    merging systems per solar mass of star formation at each metallicity
    (Broekgaarden+ 2021 Fig. 5), with ``M_SF(Z_i) = mean_mass_evolved * f_i``
    and ``f_i`` from ``metallicity_prior_mass_fraction``.

    Pooling adjacent grid points into ``n_bins`` equal-count groups trades
    metallicity resolution for per-bin sample size.  eta stays intensive
    under the pooling because numerator and denominator are summed over the
    same group, and stays additive over disjoint masks because every mask
    shares one denominator, so ``n_bins`` is a display choice and not a
    change of estimator.  Passing ``n_bins = metallicityGrid.size`` leaves
    the native grid untouched, which is what Broekgaarden+ 2021 Fig. 5 and
    Broekgaarden+ 2022 Fig. 1 plot.

    How far the pooling has to go depends on how finely the sample is cut,
    not on the grid.  A split by GRB class alone holds a few hundred systems
    per native point and needs none; a split by class and formation channel
    puts most of the weight in one channel and leaves the others empty over
    much of the grid, and there the pooling is what keeps a curve joined.

    ``ok`` marks the bins that clear raw count ``n_min`` and Kish (1965)
    effective size ``ess_min``.  It is a precision statement and nothing
    else: a bin that fails it still carries a measured eta and its
    ``eta_err``, and the caller decides how to draw it.  Deleting the bin
    instead throws away coverage the sample actually has.

    Parameters
    ----------
    Z_max : float, optional
        Drop native grid points above this metallicity before pooling.
    Z_cut : float, optional
        Flag (do not drop) any coarse bin holding a native point at or above
        this metallicity, for the Broekgaarden+ 2022 common-envelope lambda
        artefact at ``Z_CE_LAMBDA_BIFURCATION``.  Returned as ``artifact``.

    Returns
    -------
    dict
        ``Z`` (geometric-mean centre of each coarse bin), ``Z_hi`` (its
        highest native member) and ``artifact`` (the ``Z_cut`` flag) are
        per-bin arrays.  ``eta``, ``eta_err``, ``eta_err_lo``, ``eta_err_hi``,
        ``eta_ul``, ``ok``, ``n_raw`` and ``ess`` are dicts keyed as ``masks``
        plus ``'total'``.  ``eta_err`` is the symmetric sqrt(sum w^2)/M_SF;
        ``eta_err_lo`` / ``eta_err_hi`` are the asymmetric Poisson bars that
        converge to it and stay above zero at small ``ess``.

        Three states are distinguishable and a log ordinate renders them
        identically, so a caller that draws this has to separate them:
        ``ok`` (draw the point), ``~ok & n_raw > 0`` (measured but
        imprecise, draw with ``eta_err_lo`` / ``eta_err_hi``), and ``n_raw == 0`` (the subset
        genuinely produces nothing here, draw ``eta_ul`` as an upper limit).
    """
    if mean_mass_evolved is None:
        raise ValueError(
            "mean_mass_evolved must be provided; use calibrate_mean_mass_evolved() to derive it"
        )
    grid = np.asarray(metallicityGrid, dtype=float)
    f_native = metallicity_prior_mass_fraction(grid)
    idx = _grid_index(grid, Z_all)

    keep_grid = np.arange(grid.size) if Z_max is None else np.where(grid <= Z_max)[0]
    if keep_grid.size < n_bins:
        raise ValueError(
            f"{keep_grid.size} grid points below Z_max cannot fill {n_bins} coarse bins"
        )
    grp = np.arange(keep_grid.size) * n_bins // keep_grid.size
    count = np.bincount(grp, minlength=n_bins)

    Z_c = np.exp(np.bincount(grp, weights=np.log(grid[keep_grid]), minlength=n_bins) / count)
    Z_hi = np.zeros(n_bins)
    np.maximum.at(Z_hi, grp, grid[keep_grid])
    f_c = np.bincount(grp, weights=f_native[keep_grid], minlength=n_bins)
    M_SF = mean_mass_evolved * f_c

    artifact = np.zeros(n_bins, dtype=bool) if Z_cut is None else (Z_hi >= Z_cut)

    # Mean weight of every system in each coarse bin, whatever its class.  It
    # is the local estimate of what one more system would have contributed,
    # and so sets the scale of the zero-count upper limit below.
    Sw_all, _, N_all = _grid_weight_sums(idx, w_all, grid.size)
    Sw_all_c = np.bincount(grp, weights=Sw_all[keep_grid], minlength=n_bins)
    N_all_c = np.bincount(grp, weights=N_all[keep_grid], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        w_bar = np.where(N_all_c > 0, Sw_all_c / N_all_c, np.nan)
    eta_ul_bin = GEHRELS86_UL_ZERO_COUNTS * w_bar / M_SF

    def _one(mask):
        Sw, Sw2, N = _grid_weight_sums(idx, w_all, grid.size, mask)
        Sw_c = np.bincount(grp, weights=Sw[keep_grid], minlength=n_bins)
        Sw2_c = np.bincount(grp, weights=Sw2[keep_grid], minlength=n_bins)
        N_c = np.bincount(grp, weights=N[keep_grid], minlength=n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            ess = np.where(Sw2_c > 0, Sw_c * Sw_c / Sw2_c, 0.0)
        ok = (N_c >= n_min) & (ess >= ess_min)
        ul = np.where(N_c == 0, eta_ul_bin, np.nan)

        # Asymmetric bars for the bins the gate rejects.  sqrt(sum w^2) is the
        # Gaussian limit of the same statistic and runs below zero once a bin
        # holds a handful of systems, which a log ordinate cannot draw; the
        # last coarse bin of the Model A BHNS sample holds five.  Putting the
        # exact Poisson bounds on the Kish effective count and scaling by the
        # bin's effective weight sum w^2 / sum w recovers sqrt(sum w^2)
        # exactly in the large-ess limit, so this generalises eta_err rather
        # than replacing it with a different estimator.
        with np.errstate(invalid="ignore", divide="ignore"):
            w_eff = np.where(Sw_c > 0, Sw2_c / Sw_c, 0.0)
        lo_n, hi_n = gehrels86_poisson_interval(ess)
        err_lo = (ess - lo_n) * w_eff / M_SF
        err_hi = (hi_n - ess) * w_eff / M_SF
        return Sw_c / M_SF, np.sqrt(Sw2_c) / M_SF, err_lo, err_hi, ul, ok, N_c, ess

    keys = ("eta", "eta_err", "eta_err_lo", "eta_err_hi", "eta_ul", "ok", "n_raw", "ess")
    out = {"Z": Z_c, "Z_hi": Z_hi, "artifact": artifact}
    out.update({k: {} for k in keys})
    for name, m in [("total", None)] + list((masks or {}).items()):
        for k, v in zip(keys, _one(m), strict=True):
            out[k][name] = v
    return out


# ═══════════════════════════════════════════════════════════════════════════
# BH spin marginalization
# ═══════════════════════════════════════════════════════════════════════════


def marginalize_bh_spin(rate_per_spin, p_chi, spin_grid=None):
    """BH-spin-marginalised rate: integral over the BH spin PDF.

    Two input modes are accepted:

    - ``rate_per_spin`` is a dict ``{chi: rate_array_or_scalar}`` and
      ``p_chi`` is a dict with the same keys carrying weights that sum
      to 1.
    - ``rate_per_spin`` is a 1-D array indexed by ``spin_grid`` and
      ``p_chi`` is either a 1-D array of weights (same length as
      ``spin_grid``) or a callable ``p_chi(chi)`` that returns the
      probability density at each grid point.  Useful when
      integrating against an explicit prior PDF.

    Parameters
    ----------
    rate_per_spin : dict or array
        Per-spin rates.  See above for input modes.
    p_chi : dict, array, or callable
        Spin-prior weights (sum to 1) or PDF.
    spin_grid : 1-D array, optional
        Required when ``rate_per_spin`` is an array.

    Returns
    -------
    rate_marginalised : float or ndarray
        Same shape as the elements of ``rate_per_spin``.

    Caveat: this routine does not model channel-dependent spin
    evolution (Fuller and Ma 2019 efficient AM transport; tidal spin-up
    of the second-born BH's progenitor, Bavera et al. 2020).  The caller
    supplies the
    appropriate ``p_chi`` for the channel of interest.
    """
    if isinstance(rate_per_spin, dict):
        if not isinstance(p_chi, dict):
            raise TypeError(
                "When rate_per_spin is a dict, p_chi must also be a dict with matching keys."
            )
        # Sum weighted by p_chi[chi]; np.asarray handles both scalar
        # and array elements uniformly.
        return sum(p_chi[chi] * np.asarray(rate_per_spin[chi]) for chi in rate_per_spin)

    rate_arr = np.asarray(rate_per_spin)
    if spin_grid is None:
        raise ValueError("spin_grid is required when rate_per_spin is an array.")
    spin_grid = np.asarray(spin_grid, dtype=float)
    if callable(p_chi):
        weights = np.asarray([p_chi(chi) for chi in spin_grid], dtype=float)
        # Trapezoidal integration over the spin grid for a continuous PDF.
        # Falls back to discrete sum if the grid is single-point.
        if spin_grid.size > 1:
            integrand = weights[:, None] * rate_arr if rate_arr.ndim > 1 else weights * rate_arr
            # numpy>=2 prefers ``trapezoid``; fall back to ``trapz`` for 1.x.
            trap = getattr(np, "trapezoid", None) or np.trapz
            return trap(integrand, spin_grid, axis=0)
        return weights[0] * rate_arr[0]
    weights = np.asarray(p_chi, dtype=float)
    if weights.shape != spin_grid.shape:
        raise ValueError(
            f"p_chi shape {weights.shape} does not match spin_grid shape {spin_grid.shape}."
        )
    if rate_arr.ndim == 1:
        return float(np.sum(weights * rate_arr))
    return np.sum(weights[:, None] * rate_arr, axis=0)


# ═══════════════════════════════════════════════════════════════════════════
# BHNS spin-orbit misalignment population correction
# ═══════════════════════════════════════════════════════════════════════════
def apply_bhns_misalignment(rate_bhns, factor=MISALIGNMENT_SYSTEMATIC_FACTOR):
    """BHNS GRB rate * ``MISALIGNMENT_SYSTEMATIC_FACTOR``.

    Population-level half-suppression, a code heuristic (see
    ``grb_physics.MISALIGNMENT_SYSTEMATIC_FACTOR``).  Rate level only: never
    also cut the sample, or the suppression double-counts.
    """
    return np.asarray(rate_bhns) * factor


# ═══════════════════════════════════════════════════════════════════════════
# Fraction helpers
# ═══════════════════════════════════════════════════════════════════════════
def rate_label(val):
    """Format a rate value: integer for >= 1, two decimals otherwise."""
    return f"{val:,.0f}" if val >= 1 else f"{val:.2f}"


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
# Kroupa IMF verification
# ═══════════════════════════════════════════════════════════════════════════
def kroupa_imf(m):
    """Un-normalized Kroupa (2001) three-segment IMF (scalar or array).

    Power-law exponents and breakpoints from Kroupa (2001), MNRAS 322,
    231, Eq. 2: alpha_1 = 0.3 below 0.08 Msun, alpha_2 = 1.3 between 0.08
    and 0.5 Msun, alpha_3 = 2.3 above 0.5 Msun (= Salpeter 1955).
    Continuity coefficients (1.0, 0.08, 0.04) match the piecewise
    definition in Eq. 2 so the segments join without a step.
    """
    m = np.atleast_1d(np.asarray(m, dtype=float))
    result = np.piecewise(
        m,
        [m < 0.08, (m >= 0.08) & (m < 0.5), m >= 0.5],
        [
            lambda m: m ** (-0.3),  # Kroupa 2001 Eq. 2: alpha_1 = 0.3
            lambda m: 0.08 * m ** (-1.3),  # Kroupa 2001 Eq. 2: alpha_2 = 1.3
            lambda m: 0.04 * m ** (-2.3),
        ],
    )  # Kroupa 2001 Eq. 2: alpha_3 = 2.3
    return result.item() if result.size == 1 else result


BROEKGAARDEN21_SAMPLING = {
    "m1_min": 5.0,
    "m1_max": 150.0,
    "m2_min": 0.1,
    "f_bin": 1.0,
    "n_binaries_per_Z": 1.0e6,
    "n_metallicities": 53,
}
"""COMPAS initial-condition sampling of the Broekgaarden+ 2021 grid, their
Table 1: primary mass drawn from Kroupa (2001) over [5, 150] Msun, flat mass
ratio with m2 >= 0.1 Msun, binary fraction corrected to f_bin = 1
(arXiv:2103.02608 Sec. 2.2), about a million binaries at each of the 53
log-uniform metallicity grid points."""


def star_forming_mass_per_binary(
    m1_min=None, m1_max=None, m2_min=None, f_bin=None, m_lo_full=0.01, m_hi_full=200.0
):
    """Universe star-forming mass represented by one COMPAS binary [Msun].

    COMPAS evolves only the sliver of the IMF that makes DCO progenitors, so
    every simulated binary stands in for a much larger amount of star
    formation.  Following the COMPAS
    ``totalMassEvolvedPerZ.analytical_star_forming_mass_per_binary_using_kroupa_imf``
    convention (a flat mass ratio, so a fraction ``1 - m2_min / m1`` of drawn
    primaries has an admissible companion)::

        M_SF per binary = (1 + f_bin / 2) <m>  /  [f_bin * P(m1 in range, m2 >= m2_min)]

    The ``1 + f_bin / 2`` is the companion: at f_bin = 1 every system is a
    binary whose secondary averages half the primary's IMF mass, so the
    Universe carries 1.5 mean stellar masses per system.  Dropping it, and
    dividing by the bare primary fraction, is what gives the too-small
    52.1 Msun instead of 79.1 Msun for the Broekgaarden+ 2021 sampling.

    Defaults are the Broekgaarden+ 2021 values in ``BROEKGAARDEN21_SAMPLING``
    and return 79.11 Msun.
    """
    s = BROEKGAARDEN21_SAMPLING
    m1_min = s["m1_min"] if m1_min is None else m1_min
    m1_max = s["m1_max"] if m1_max is None else m1_max
    m2_min = s["m2_min"] if m2_min is None else m2_min
    f_bin = s["f_bin"] if f_bin is None else f_bin

    total_mass, _ = quad(lambda m: m * kroupa_imf(m), m_lo_full, m_hi_full)
    total_number, _ = quad(kroupa_imf, m_lo_full, m_hi_full)
    mean_star_mass = total_mass / total_number

    n_bin, _ = quad(lambda m: kroupa_imf(m) * (1.0 - m2_min / m), m1_min, m1_max)
    f_bin_in_compas = f_bin * n_bin / total_number

    return (1.0 + 0.5 * f_bin) * mean_star_mass / f_bin_in_compas


def simulation_star_forming_mass(n_binaries_per_Z=None, n_metallicities=None, **kwargs):
    """Total star-forming mass a Broekgaarden+ 2021 run represents [Msun].

    ``n_binaries_per_Z * n_metallicities * star_forming_mass_per_binary()``,
    i.e. 53 * 1e6 * 79.11 = 4.193e9 Msun for the fiducial grid.  This is the
    denominator of the formation yield ``R_form = dN_form / dM_SFR`` that
    Broekgaarden+ 2021 Fig. 5 and Broekgaarden+ 2022 Fig. 1 plot: digitising
    all 53 model-A points of their Fig. 1 recovers 77.2 Msun per binary for
    NSNS and 78.4 for BHNS against the 79.11 here.

    It is a property of the sampler, so it is the same for every model of the
    grid and the same for the BNS and BHNS runs.  Prefer it over
    ``calibrate_mean_mass_evolved`` wherever the quantity wanted is a yield
    rather than a rate; the calibration back-derives a mass from the file's
    ``w_000`` local-rate anchor and so absorbs any mismatch between this
    project's cosmic integration and the upstream 2021 pipeline into the
    normalisation (on Model A that is 3 per cent for BHNS but a factor 1.50
    for BNS).
    """
    s = BROEKGAARDEN21_SAMPLING
    n_bin = s["n_binaries_per_Z"] if n_binaries_per_Z is None else n_binaries_per_Z
    n_Z = s["n_metallicities"] if n_metallicities is None else n_metallicities
    return n_bin * n_Z * star_forming_mass_per_binary(**kwargs)


def verify_mean_mass_evolved(
    m_lo_full=0.01, m_hi_full=200.0, m_lo_prim=5.0, m_hi_prim=150.0, mean_mass_evolved=None
):
    """Analytically verify a star-forming mass via the Kroupa IMF.

    ``N_sim_implied`` divides by ``star_forming_mass_per_binary`` (79.11 Msun
    for the Broekgaarden+ 2021 sampling), so a calibrated mass that matches
    the run configuration returns ``53e6`` binaries.  The earlier version
    divided by ``mean_star_mass / f_primary`` = 52.1 Msun, which counts the
    primary but not its companion; that made the BNS calibration read as
    1.01x the Table 1 value when the mass behind it is a factor 1.50 short.

    Parameters
    ----------
    mean_mass_evolved : float
        Value to check.  Use ``calibrate_mean_mass_evolved()`` to derive
        per-population values.
    """
    if mean_mass_evolved is None:
        raise ValueError(
            "mean_mass_evolved must be provided; use "
            "calibrate_mean_mass_evolved() to derive per-population values"
        )

    total_mass, _ = quad(lambda m: m * kroupa_imf(m), m_lo_full, m_hi_full)
    total_number, _ = quad(kroupa_imf, m_lo_full, m_hi_full)
    mean_star_mass = total_mass / total_number

    n_primary, _ = quad(kroupa_imf, m_lo_prim, m_hi_prim)
    f_primary = n_primary / total_number

    mass_per_binary = star_forming_mass_per_binary(
        m1_min=m_lo_prim, m1_max=m_hi_prim, m_lo_full=m_lo_full, m_hi_full=m_hi_full
    )

    return {
        "mean_star_mass": mean_star_mass,
        "f_primary": f_primary,
        "mass_per_drawn_primary": mean_star_mass / f_primary,
        "star_forming_mass_per_binary": mass_per_binary,
        "N_sim_implied": mean_mass_evolved / mass_per_binary,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Beaming correction
# ═══════════════════════════════════════════════════════════════════════════
CLASS_THETA_J = {
    # Fong et al. 2015, ApJ 815, 102, Sec. 5.2 and Fig. 8
    "sbGRB": {"lo": 6.0, "fid": 16.0, "hi": 26.0},
    # CODE HEURISTIC; not from any single paper
    "lbGRB": {"lo": 5.0, "fid": 6.5, "hi": 8.0},
}
"""Class-dependent jet half-opening angles [deg].

sbGRB is the Fong et al. (2015) short-GRB median, 16 +/- 10 deg (1 sigma),
from 11 bursts (4 jet-break measurements, 7 lower limits) with the
lower limits spread uniformly up to theta_j,max = 30 deg.  That cap is an
assumption of theirs, motivated by merger simulations: with 90 deg the
median is 33 (+38 / -27) deg, and the four measurements alone give
6 +/- 1 deg.  The band maps to f_b = 1 - cos(theta_j) = 0.0055 to 0.101.
Fong et al. quote the beaming factor separately, rounded, as
f_b = 0.04 (+0.07 / -0.03), i.e. 8.1 to 27.1 deg, and
f_b^-1 = 27 (+158 / -18), i.e. 6.0 to 27.3 deg; the angle interval is
used here because ``beamed_rate`` takes angles.

lbGRB has no published source.  Gottlieb et al. (2023, 2024) apply the
same Fong f_b range to every class, so the narrower lbGRB band is a
project choice that encodes the expectation that BH-engine jets are more
collimated.
"""


T_SWIFT_BRIGHT_YR = 17.1
"""Swift-BAT observing envelope for the Fong et al. (2022) BRIGHT short-GRB
sample, ApJ 940, 56 (arXiv:2206.01763) Sec. 3: BAT operated from Swift's
launch in 2004-11 through the BRIGHT cutoff at 2021-12 ("107 events
discovered over 2004-2021", p. 4 of the paper), roughly 17.1 detector-frame
years.  Used to convert observed BRIGHT burst counts to an all-sky rate
density (see the Section 6c comparison in ``grb_main.ipynb``).
"""


# Du et al. 2025, ApJL 987, L13, Table 2: Swift/BAT field of view 1.40 sr.
F_SKY_BAT = 1.40 / (4.0 * np.pi)
"""Swift-BAT sky fraction Omega_BAT / 4pi = 0.1114.

The 1.40 sr field of view is the one Du et al. (2025) adopt in their
Table 2 for the Swift/BAT rate they publish, taken from the NASA BAT
instrument description.  Using it keeps the Section 6c BRIGHT points on the
same footing as the Du et al. marker on the same axis.  No duty-cycle
factor is applied, following Du et al., who instead describe their rates
as lower limits for the time lost to the South Atlantic Anomaly (Sec. 4.4).
The earlier value, 1/6, was attributed to Ghirlanda et al. (2016), who
keep Delta Omega / 4pi symbolic (their Eq. 4) and quote no BAT value.
"""


def check_dPdlogZ_normalization(dPdlogZ, metallicities, rtol=0.05):
    """Verify dP/dlogZ integrates to ~1 at every redshift slice.

    Convention: ``dPdlogZ`` is dP/d(ln Z) (natural log), consistent with
    COMPAS ``find_metallicity_distribution``.  The integration uses
    Delta(ln Z) = np.diff(np.log(Z)), NOT Delta(log10 Z).
    If your dPdlogZ is per d(log10 Z), multiply by ln(10) first.

    Returns the per-slice integral array.  Raises ValueError if any
    slice deviates by more than *rtol* from unity.
    """
    dlogZ = np.diff(np.log(metallicities))
    dlogZ = np.append(dlogZ, dlogZ[-1])
    norm = (dPdlogZ * dlogZ[None, :]).sum(axis=1)
    if np.any(np.abs(norm - 1.0) > rtol):
        bad = np.where(np.abs(norm - 1.0) > rtol)[0]
        raise ValueError(
            f"dPdlogZ integral deviates from 1 at {len(bad)} z-slices "
            f"(range {norm[bad].min():.4f}-{norm[bad].max():.4f})"
        )
    return norm


def beamed_rate(rate_intrinsic, theta_j_deg):
    """``R_obs = R_intrinsic * (1 - cos(theta_j))``, a top-hat jet."""
    theta_j = np.radians(theta_j_deg)
    f_beam = 1.0 - np.cos(theta_j)
    return rate_intrinsic * f_beam


# ═══════════════════════════════════════════════════════════════════════════
# LVK GWTC-5.0 intrinsic local merger rate references
# ═══════════════════════════════════════════════════════════════════════════
# Intrinsic merger rate densities from the GWTC-5.0 population analysis: the
# LIGO-Virgo-KAGRA Collaboration (2026), "GWTC-5.0: Population Properties of
# Merging Compact Binaries" (arXiv:2605.27226).  The published 90 percent
# credible intervals are the "Joint" row of their Table 2, the union of the
# PixelPop (weakly-modelled) and FullPop (strongly-modelled) 90 percent CRs,
# which marginalises over modelling-systematic uncertainty between the two
# population approaches.  267 merger candidates accumulated through the
# second part of the fourth LVK observing run (O4b); GWTC-5.0 added no new
# BNS or NSBH candidates, so the NS-side rates tightened relative to GWTC-4
# (which gave BNS 7.6-250, NSBH 9.1-84).  BNS and NSBH rates are quoted at
# z = 0; BBH at z = 0.2 (the redshift where the BBH rate is best measured).
# All values are intrinsic source-frame densities in Gpc^-3 yr^-1, NOT
# beaming-limited GRB rates; compare against ``compute_merger_rate(...)[iz0]``
# directly, NOT against ``beamed_rate(...)``.
LVK_GWTC5_LOCAL_RATES = {
    "BNS": {
        "R_lo": 5.1,
        "R_hi": 154.7,
        "reference": "LVK 2026, GWTC-5.0 (arXiv:2605.27226)",
        "note": "90% CR at z=0; joint union of PixelPop and FullPop model "
        "CRs (Table 2); no new BNS in GWTC-5.0",
    },
    "NSBH": {
        "R_lo": 6.7,
        "R_hi": 32.8,
        "reference": "LVK 2026, GWTC-5.0 (arXiv:2605.27226)",
        "note": "90% CR at z=0; joint union of PixelPop and FullPop model "
        "CRs (Table 2); called NSBH in GWTC-5.0 (= BHNS in this project); "
        "no new NSBH in GWTC-5.0",
    },
    "BBH": {
        "R_lo": 27.5,
        "R_hi": 49.4,
        "reference": "LVK 2026, GWTC-5.0 (arXiv:2605.27226)",
        "note": "90% CR at z=0.2; joint union of PixelPop and FullPop model "
        "CRs (Table 2); reference only, this project does not load BBH samples",
    },
}


# Inferred minimum BH mass in NSBH systems.  GWTC-5.0 added no new NS-bearing
# candidates and defers its NS-population analysis to GWTC-4 (Abac+ 2025
# Section 4.3) and to Abac+ 2024 (arXiv:2404.04248, GW230529 follow-up using
# the NSBHPop model of Biscoveanu+ 2022): 3.4 +1.0 / -1.2 Msun at 90 percent
# credibility.  Overlay this as a horizontal line + shaded band on a BHNS
# mass-plane panel to compare against the COMPAS BH-mass distribution.
LVK_GWTC5_NSBH_MIN_BH_MASS = {
    "M_BH_min": 3.4,
    "M_BH_min_lo_err": 1.2,
    "M_BH_min_hi_err": 1.0,
    "reference": "LVK 2026, GWTC-5.0 (arXiv:2605.27226); NS-population "
    "analysis inherited from Abac+ 2024 (arXiv:2404.04248)",
    "note": "Inferred minimum BH mass in NSBH systems; no new NSBH in GWTC-5.0",
}


# ═══════════════════════════════════════════════════════════════════════════
# Short-GRB rate literature (the Section 6c overlays).
#
# Three papers, three roles:
#   - Pracchia and Salafia (2026), A&A 710, A267, arXiv:2601.03861: intrinsic rho_dot(z)
#     as a numerical convolution of Madau and Fragos (2017) SFR with a DTD
#     kernel; four Table 2 posteriors (ELF/QUSJ x power-law/log-normal DTD).
#     Their preferred short delays (<tau_d> = 77 to 116 Myr) invert the
#     Wanderman and Piran (2015) ~Gyr scale.  Provided as a computable curve.
#   - Du et al. (2025), ApJL 987, L13: observer-frame Swift/BAT R_SGRB(z)
#     fit (their Eq. 16 power-law + Gaussian in 1+z), but the numerical
#     coefficients A1, A2, B, C, D are only rendered as curves in Figure 4
#     and are not published in Table 5 or the article text.  Table 5 gives
#     local rates across five SFR + DTD combinations per detector; only
#     those tabulated values are exposed here.
#   - Chong-Yu Gao (2025), MNRAS 542, 1841: Fermi/GBM Bayesian fit; R(z=0)
#     with three DTD family posteriors, but no published R(z > 0).  Local
#     rate is exposed as a Fermi/GBM anchor.
# ═══════════════════════════════════════════════════════════════════════════

# Madau and Fragos (2017), ApJ 840, 39; Pracchia & Salafia (2026) Eq. 10.
# Cosmic star-formation-rate density
#   psi(z) prop to (1+z)^a_psi / (1 + ((1+z)/(1+z_psi))^b_psi)
# with (a_psi, b_psi, z_psi) = (2.6, 6.2, 2.2).
MADAU_FRAGOS_2017_SFR = {
    "a_psi": 2.6,
    "b_psi": 6.2,
    "z_psi": 2.2,
}

# Pracchia and Salafia (2026) Table 2 posteriors on log10(R_0 / Gpc^-3 yr^-1)
# with 90 percent credible intervals, read from arXiv:2601.03861v2 (5 Aug
# 2026), the accepted A&A 710, A267 text.  v1 (7 Jan 2026) printed a different
# power-law fit (ELF tau_min 0.08 Gyr, alpha_tau 3.33; QUSJ 0.03 Gyr, 3.08), so
# a figure quoting those numbers is built on the superseded preprint.  R_0 is the SGRB local rate density
# defined by their Eq. 4 (intrinsic source-frame; Eq. 6 is the posterior
# PDF that infers it).  ELF = empirical luminosity function (broken
# power-law, their Eq. 12); QUSJ = quasi-universal structured jet
# (Salafia et al. 2023).  DTD parameters follow Eq. 7 (power-law) and
# Eq. 8 (log-normal).  Table 2 has no mean-delay column: ``mean_tau_d_Myr``
# is the median <tau_d> (their Eq. 17) quoted in the Sec. 3 text.
PRACCHIA_SALAFIA_2026_ELF_POWERLAW = {
    "log10_R0": 1.92,
    "log10_R0_plus90": 1.50,
    "log10_R0_minus90": 0.92,
    "alpha_tau": 3.20,
    "alpha_tau_plus90": 1.60,
    "alpha_tau_minus90": 1.55,
    "tau_min_Gyr": 0.03,
    "tau_min_plus90_Gyr": 0.28,
    "tau_min_minus90_Gyr": 0.02,
    "mean_tau_d_Myr": 77,
    # Sec. 3: median and 90 percent credible range of <tau_d> (their Eq. 17).
    "mean_tau_d_plus90_Myr": 619,
    "mean_tau_d_minus90_Myr": 65,
}
PRACCHIA_SALAFIA_2026_ELF_LOGNORMAL = {
    "log10_R0": 2.60,
    "log10_R0_plus90": 1.23,
    "log10_R0_minus90": 1.49,
    "mu_tau_Gyr": 0.08,
    "sigma_tau": 0.11,
    "mean_tau_d_Myr": 92,
}
PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW = {
    "log10_R0": 2.57,
    "log10_R0_plus90": 0.67,
    "log10_R0_minus90": 0.63,
    "alpha_tau": 3.33,
    "alpha_tau_plus90": 1.48,
    "alpha_tau_minus90": 1.59,
    "tau_min_Gyr": 0.04,
    "tau_min_plus90_Gyr": 0.33,
    "tau_min_minus90_Gyr": 0.03,
    "mean_tau_d_Myr": 105,
    "mean_tau_d_plus90_Myr": 665,
    "mean_tau_d_minus90_Myr": 93,
}
PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL = {
    "log10_R0": 2.25,
    "log10_R0_plus90": 0.53,
    "log10_R0_minus90": 0.50,
    "mu_tau_Gyr": 0.09,
    "sigma_tau": 0.14,
    "mean_tau_d_Myr": 116,
}
PRACCHIA_SALAFIA_2026_ROWS = {
    "ELF_powerlaw": PRACCHIA_SALAFIA_2026_ELF_POWERLAW,
    "ELF_lognormal": PRACCHIA_SALAFIA_2026_ELF_LOGNORMAL,
    "QUSJ_powerlaw": PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW,
    "QUSJ_lognormal": PRACCHIA_SALAFIA_2026_QUSJ_LOGNORMAL,
}


# Power-law delay-time distributions dP/dtau ~ tau^-alpha_tau (tau >= tau_min)
# inferred for short GRBs, for comparison with the Section 3c model indices.
# ``alpha_tau`` is positive by the literature convention; the model index is
# alpha = -alpha_tau.  ``ci`` names the interval the bounds describe.  Every
# entry is read from the paper itself (papers/: Pracchia_2026, Gao_2025,
# Zevin_2022, DAvanzo_2014, Wanderman_2014, Maoz_2024, Chen_2024).  The two later
# summaries this table was first built from were each wrong on one point:
# Ghirlanda et al. (2016) Sec. 3 give D'Avanzo et al.'s cutoff as 20 Myr where
# the paper uses 10 Myr, and Pracchia and Salafia (2026) Sec. 1 round W15's
# 0.81 to ~1 and Zevin et al.'s 90 percent interval to "1.5 - 2.2".
SGRB_DTD_POWERLAW_LITERATURE = {
    "PS26_ELF": {
        "label": "Pracchia & Salafia 2026 (ELF)",
        "alpha_tau": PRACCHIA_SALAFIA_2026_ELF_POWERLAW["alpha_tau"],
        "alpha_tau_lo": 3.20 - 1.55,
        "alpha_tau_hi": 3.20 + 1.60,
        "ci": "90%",
        "tau_min_Gyr": PRACCHIA_SALAFIA_2026_ELF_POWERLAW["tau_min_Gyr"],
        "source": "primary: Table 2 (arXiv v2 = A&A 710, A267)",
    },
    "PS26_QUSJ": {
        "label": "Pracchia & Salafia 2026 (QUSJ)",
        "alpha_tau": PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["alpha_tau"],
        "alpha_tau_lo": 3.33 - 1.59,
        "alpha_tau_hi": 3.33 + 1.48,
        "ci": "90%",
        "tau_min_Gyr": PRACCHIA_SALAFIA_2026_QUSJ_POWERLAW["tau_min_Gyr"],
        "source": "primary: Table 2 (arXiv v2 = A&A 710, A267)",
    },
    "Gao25": {
        # Fermi/GBM sample with pseudo-redshifts; tau_min fixed at 10 Myr
        # (their Eq. 5 setup, following Luo+ 2022), so it is an assumption,
        # not a fit.
        "label": "Gao 2025",
        "alpha_tau": 2.04,
        "alpha_tau_lo": 2.04 - 0.48,
        "alpha_tau_hi": 2.04 + 0.44,
        "ci": "1 sigma",
        "tau_min_Gyr": 0.01,
        "source": "primary: Table 2, power-law row",
    },
    "Zevin22": {
        # 68 short-GRB host galaxies (arXiv:2206.02814, abstract): alpha =
        # -1.83 +0.35 -0.39 and t_min = 184 +67 -79 Myr, medians and 90
        # percent credible intervals; t_max > 7.95 Gyr at 99 percent.
        "label": "Zevin+ 2022",
        "alpha_tau": 1.83,
        "alpha_tau_lo": 1.83 - 0.35,
        "alpha_tau_hi": 1.83 + 0.39,
        "ci": "90%",
        "tau_min_Gyr": 0.184,
        "tau_min_range_Gyr": (0.184 - 0.079, 0.184 + 0.067),
        "source": "primary: abstract and Sec. 3",
    },
    "DAvanzo14": {
        # Not a fit.  Sec. 4.2.4 compares f(t) ~ t^n for n = -1.5, -1, -0.5
        # with an initial cutoff of 10 Myr against their complete Swift sample:
        # -0.5 is "firmly discarded", -1 "still acceptable", -1.5 "favoured".
        "label": "D'Avanzo+ 2014",
        "alpha_tau": 1.5,
        "alpha_tau_lo": np.nan,
        "alpha_tau_hi": np.nan,
        "alpha_tau_acceptable": 1.0,
        "ci": "favoured of three tested",
        "tau_min_Gyr": 0.01,
        "source": "primary: Sec. 4.2.4",
    },
    "WP15": {
        # Table 2, power-law delay with SFR1: f(tau) = tau^-alpha_t for
        # tau > 20 Myr (Sec. 3.1).  Their likelihood ratio for this model against
        # the preferred log-normal delay is 0.038, so it is the disfavoured
        # alternative; with SFR2 the index is 0.71 +0.21 -0.23.
        "label": "Wanderman & Piran 2015",
        "alpha_tau": 0.81,
        "alpha_tau_lo": 0.81 - 0.24,
        "alpha_tau_hi": 0.81 + 0.25,
        "ci": "1 sigma",
        "tau_min_Gyr": 0.02,
        "source": "primary: Table 2 (power-law, SFR1)",
    },
    "MN25_slow": {
        # Galactic DNS pulsars, not short GRBs (Maoz & Nakar 2025, ApJ 982, 179;
        # arXiv:2406.08630, Sec. 2): two-population fit, 1 sigma statistical
        # only.  The slow population is a minority of Hubble-time mergers.
        "label": "Maoz & Nakar 2025 (DNS, slow)",
        "alpha_tau": 1.1,
        "alpha_tau_lo": 1.1 - 0.15,
        "alpha_tau_hi": 1.1 + 0.15,
        "ci": "1 sigma",
        "tau_min_Gyr": np.nan,
        "source": "primary: abstract and Sec. 2",
    },
    "MN25_fast": {
        # Same fit: the fast population outnumbers the slow one by A ~ 10-100
        # among DNSs that merge within a Hubble time, so it is the one the
        # authors tie to short GRBs and kilonovae.
        "label": "Maoz & Nakar 2025 (DNS, fast)",
        "alpha_tau": 1.9,
        "alpha_tau_lo": 1.9 - 0.4,
        "alpha_tau_hi": 1.9 + 0.4,
        "ci": "1 sigma",
        "tau_min_Gyr": np.nan,
        "source": "primary: abstract and Sec. 2",
    },
    "Chen25": {
        # Milky Way disk-star [Eu/Fe] (arXiv:2402.03696 v3, Sec. 4): alpha <=
        # -2.0 and t_min <= 40 Myr at 90 percent confidence, under the
        # assumption that BNS mergers are the only r-process site; the paper's
        # own resolution is a second star-formation-tracking channel.
        "label": "Chen+ 2025 (r-process)",
        "alpha_tau": np.nan,
        "alpha_tau_lo": 2.0,
        "alpha_tau_hi": np.nan,
        "ci": "lower limit",
        "tau_min_Gyr": np.nan,
        "tau_min_max_Gyr": 0.04,
        "source": "primary: abstract and Sec. 4 (BNS-only enrichment)",
    },
}

# Du et al. (2025), ApJL 987, L13, Table 5.  Observer-frame local rates
# rho_0 (Gpc^-3 yr^-1) per detector across five SFR + delay-time
# combinations (columns Yuksel+2008 / Gauss-Yuksel / Lognormal-Yuksel /
# Power-law-Yuksel / Madau+2014).  L_min per detector is the last column.
# Beaming: theta_j = 9.8 +/- 1.3 deg (Sec. 4.4, citing Soderberg et al.
# 2006 and Z. B. Zhang et al. 2018, PASP 130, 054202; not the more widely
# cited B. Zhang 2018 textbook) with f_B = 1 - cos(theta_j) applied only
# to local rates, not to R(z).
DU25_LOCAL_RATES_SWIFT_BAT = {
    "Yuksel2008_undelayed": (0.60, 0.18),
    "Gauss_Yuksel": (0.56, 0.16),
    "Lognormal_Yuksel": (0.57, 0.15),
    "PowerLaw_Yuksel": (0.97, 0.26),
    "Madau2014_undelayed": (0.73, 0.18),
}
DU25_L_MIN_SWIFT_BAT_ERG_S = 2.57e48
DU25_THETA_J_DEG = 9.8

# Chong-Yu Gao (2025), MNRAS 542, 1841, Table 2 Gaussian-DTD row (their
# preferred DIC-lowest model).  R(z=0) is beamed / detector-selected via
# their fitted eta = f_b * C.  Fermi/GBM-only sample (N = 478); not
# plotted in Section 6c because the axis there is Swift/BAT-normalised.
GAO25_LOCAL_RATE_FERMI_GBM = {
    "R0": 1.37,
    "R0_plus": 0.30,
    "R0_minus": 0.27,
    "tau_G_Gyr": 1.14,
    "sigma_G_Gyr": 0.26,  # upper bound (Table 2 caption)
    "detector": "Fermi/GBM",
    "note": "Not overlaid on the Swift/BAT-normalised axis; text-only anchor.",
}


def madau_fragos_2017_sfr(z, params=MADAU_FRAGOS_2017_SFR):
    """Madau and Fragos (2017) cosmic SFR density, arbitrary normalisation.

    The star formation history Pracchia & Salafia (2026, Eq. 10) assume.  Use
    it only to reproduce their analysis; the project's own rates use the
    TNG100-1 table (``tng_sfr_callable``)."""
    a = params["a_psi"]
    b = params["b_psi"]
    zp = params["z_psi"]
    x = 1.0 + np.asarray(z, dtype=float)
    return x**a / (1.0 + (x / (1.0 + zp)) ** b)


def _lookback_time_Gyr(z):
    """Look-back time [Gyr] in the project cosmology."""
    return COSMOLOGY.lookback_time(np.asarray(z, dtype=float)).to_value("Gyr")


def _dtd_pracchia_salafia_2026(tau_Gyr, row_params):
    """Pracchia & Salafia (2026) DTD kernel P(tau) in Gyr^-1.

    Eq. 7 (power-law) if row_params carries ``alpha_tau``; Eq. 8
    (log-normal) if it carries ``mu_tau_Gyr``.  Return is unnormalised
    (the outer convolution rescales to R_0), so the log-normal 1/sqrt(2pi)
    factor is skipped for numerical stability at small tau.
    """
    tau = np.asarray(tau_Gyr, dtype=float)
    if "alpha_tau" in row_params:
        alpha = row_params["alpha_tau"]
        tau_min = row_params["tau_min_Gyr"]
        out = np.zeros_like(tau)
        mask = tau >= tau_min
        out[mask] = tau[mask] ** (-alpha)
        return out
    # log-normal DTD (Eq. 8)
    mu = row_params["mu_tau_Gyr"]
    sig = row_params["sigma_tau"]
    tau_safe = np.clip(tau, 1e-6, None)
    valid = tau > 0.0
    out = np.zeros_like(tau)
    out[valid] = (
        np.exp(-0.5 * ((np.log(tau_safe[valid]) - np.log(mu)) / sig) ** 2) / tau_safe[valid]
    )
    return out


def pracchia_salafia_2026_Rz(
    z,
    row="ELF_powerlaw",
    integration_z_max=15.0,
    n_zprime=4000,
    n_tau=400,
    tau_min_floor_Gyr=1e-3,
    tau_max_Gyr=14.0,
):
    """Intrinsic short-GRB rate density, Pracchia & Salafia (2026) Eq. 9.

    Numerical convolution of the Madau and Fragos (2017) SFR (their Eq. 10)
    with the delay-time distribution family selected by ``row``, normalised
    so that R(z=0) equals 10**log10_R0 from Table 2.  R(z) is intrinsic
    (per merger, all orientations); the caller applies the beaming factor
    ``(1 - cos theta_j)`` before comparing against a Swift-like observed
    rate density.

    Integration is done as a change of variables from z' to tau (delay
    time), because the DTDs in Table 2 are extremely short-tailed
    (⟨tau_d⟩ = 77 to 116 Myr) and a uniform z' grid under-resolves the
    kernel at low z_out.  The tau grid is log-spaced from
    ``max(tau_min_floor_Gyr, DTD tau_min)`` to ``tau_max_Gyr``; tau values
    that map to z' > ``integration_z_max`` are dropped from the integral.

    ``row`` is one of ``ELF_powerlaw``, ``ELF_lognormal``, ``QUSJ_powerlaw``,
    ``QUSJ_lognormal`` (keys of ``PRACCHIA_SALAFIA_2026_ROWS``).  ELF uses
    an empirical broken-power-law luminosity function (their Eq. 12); QUSJ
    imposes a quasi-universal structured jet (Salafia et al. 2023); the
    top-hat beaming multiplier is strictly consistent with ELF but not with
    QUSJ (structured-jet inclination is folded into the luminosity function
    rather than a single opening angle).

    Look-back times use the project cosmology.  Pracchia and Salafia quote
    none and inherit Madau and Fragos (2017), who use H0 = 70, Omega_m = 0.3.
    The R(z = 0) normalisation cancels the H0 dependence, and with mean delays
    under 120 Myr the choice moves the curve by less than 0.15 percent across
    z <= 3.

    Returns a dict with:
      - ``R_best``: central curve at log10_R0 (intrinsic Gpc^-3 yr^-1).
      - ``R_rate_lo`` / ``R_rate_hi``: 90 percent CR on log10_R0, shape
        held fixed.  Shape is much better constrained than normalisation,
        so this is the dominant plotted band.
    """
    if row not in PRACCHIA_SALAFIA_2026_ROWS:
        raise ValueError(f"unknown row {row!r}; choose from {list(PRACCHIA_SALAFIA_2026_ROWS)}")
    params = PRACCHIA_SALAFIA_2026_ROWS[row]

    # Precompute look-back time on a dense z' grid; interpolate for the
    # tau -> z' inversion inside the convolution.
    z_p_grid = np.linspace(0.0, integration_z_max, n_zprime)
    t_LB_grid = _lookback_time_Gyr(z_p_grid)

    # DTD support: log-spaced tau grid from the DTD's characteristic
    # short-time cutoff to ~ age of universe.
    tau_min = max(tau_min_floor_Gyr, params.get("tau_min_Gyr", 0.0))
    tau_grid = np.logspace(np.log10(tau_min), np.log10(tau_max_Gyr), n_tau)
    P_tau = _dtd_pracchia_salafia_2026(tau_grid, params)

    def _rate_at(z_out):
        # rho_dot(z_out) prop to int P(tau) SFR(z'(tau)) dtau, with
        # z'(tau) the redshift whose look-back time is t_LB(z_out) + tau.
        t_zout = float(np.interp(z_out, z_p_grid, t_LB_grid))
        t_zprime = t_zout + tau_grid
        # tau values that push t_zprime past the grid edge (~ age of
        # universe) fall outside the integration range and get zero SFR.
        valid = t_zprime <= t_LB_grid[-1]
        if valid.sum() < 2:
            return 0.0
        z_prime = np.interp(t_zprime[valid], t_LB_grid, z_p_grid)
        sfr = madau_fragos_2017_sfr(z_prime)
        integrand = P_tau[valid] * sfr
        return float(np.trapezoid(integrand, tau_grid[valid]))

    # Compute R at z = 0 for normalisation, then at every input z.
    z_in = np.atleast_1d(np.asarray(z, dtype=float))
    rate_z0 = _rate_at(0.0)
    if rate_z0 <= 0.0:
        raise RuntimeError(
            f"P&S 2026 convolution at z=0 returned {rate_z0}; check DTD parameters for row {row!r}."
        )
    R_0 = 10.0 ** params["log10_R0"]

    R_unnorm = np.array([_rate_at(zi) for zi in z_in])
    R_best = R_unnorm * (R_0 / rate_z0)

    # Scale to the 90 percent CR bounds on log10(R_0) (shape held fixed).
    R_0_hi = 10.0 ** (params["log10_R0"] + params["log10_R0_plus90"])
    R_0_lo = 10.0 ** (params["log10_R0"] - params["log10_R0_minus90"])
    R_rate_hi = R_unnorm * (R_0_hi / rate_z0)
    R_rate_lo = R_unnorm * (R_0_lo / rate_z0)

    out_shape = np.asarray(z).shape
    return {
        "R_best": R_best.reshape(out_shape) if out_shape else R_best[0],
        "R_rate_lo": R_rate_lo.reshape(out_shape) if out_shape else R_rate_lo[0],
        "R_rate_hi": R_rate_hi.reshape(out_shape) if out_shape else R_rate_hi[0],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Forward model of Pracchia & Salafia (2026) for a model population.  Their
# alpha_tau is not a measured delay distribution but the parameter of Eq. 9,
# rho_dot(z) ~ int psi(z') P(t_LB(z') - t_LB(z)) dt, fitted to the redshift and
# flux distribution of observed short GRBs with psi fixed to Madau and Fragos
# (2017).  Section 3c puts a population-synthesis model through the same
# equation and asks which (alpha_tau, tau_min) it would return.
# ═══════════════════════════════════════════════════════════════════════════

# Look-back grid for the convolution; matches pracchia_salafia_2026_Rz.
_PS26_Z_PRIME_MAX = 15.0
_PS26_TAU_MAX_GYR = 14.0


def pracchia_salafia_2026_powerlaw_shapes(z, alpha_tau, tau_min_Gyr, *, sfr, n_tau=500):
    """R(z)/R(0) of Pracchia & Salafia (2026) Eq. 9 for power-law DTDs.

    P(tau) ~ tau^-alpha_tau above ``tau_min_Gyr`` (their Eq. 7), convolved
    with ``sfr``, a callable of redshift with no default (their own choice is
    ``madau_fragos_2017_sfr``, Eq. 10), on the same tau grid as
    ``pracchia_salafia_2026_Rz``.  Takes 1-D
    grids of ``alpha_tau`` and ``tau_min_Gyr`` and returns an array shaped
    (n_alpha, n_tau_min, n_z), so a whole fitting grid costs one pass.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    alpha = np.atleast_1d(np.asarray(alpha_tau, dtype=float))
    tmins = np.atleast_1d(np.asarray(tau_min_Gyr, dtype=float))
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = _lookback_time_Gyr(zp)
    t_out = np.interp(z, zp, tlb)
    out = np.empty((alpha.size, tmins.size, z.size))
    for j, tmin in enumerate(tmins):
        tau = np.logspace(np.log10(tmin), np.log10(_PS26_TAU_MAX_GYR), n_tau)
        kernel = tau[None, :] ** -alpha[:, None]  # unnormalised; cancels in R/R(0)
        for k, t0 in enumerate(t_out):
            ok = t0 + tau <= tlb[-1]
            psi = np.zeros_like(tau)
            psi[ok] = sfr(np.interp(t0 + tau[ok], tlb, zp))
            out[:, j, k] = np.trapezoid(kernel * psi[None, :], tau, axis=1)
    return out / out[:, :, :1]


def sfr_delay_convolution_shape(z, t_delay_Gyr, w, *, sfr):
    """R(z)/R(0) for a weighted sample of delay times convolved with ``sfr``.

    ``sfr`` is a callable of redshift and has no default: pass
    ``tng_sfr_callable()`` for the project's star formation history or
    ``madau_fragos_2017_sfr`` to reproduce Pracchia & Salafia (2026).

    The discrete form of Eq. 9 with the model's own delay distribution in place
    of a parametric one: each system formed at the look-back time t_LB(z) +
    t_delay contributes w * sfr there.  Systems whose formation time would
    precede z' = 15 contribute nothing.  No metallicity dependence, matching
    Pracchia & Salafia's single universal DTD.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    t = np.asarray(t_delay_Gyr, dtype=float)
    w = np.asarray(w, dtype=float)
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = _lookback_time_Gyr(zp)
    rate = np.empty(z.size)
    for k, t0 in enumerate(np.interp(z, zp, tlb)):
        ok = t0 + t <= tlb[-1]
        rate[k] = np.sum(w[ok] * sfr(np.interp(t0 + t[ok], tlb, zp)))
    if rate[0] <= 0.0:
        raise ValueError("no weight contributes at z = 0")
    return rate / rate[0]


def fit_pracchia_salafia_2026_powerlaw(z, shape, alpha_tau_grid, tau_min_grid_Gyr, *, sfr):
    """(alpha_tau, tau_min) of the Eq. 9 power law that best matches ``shape``.

    Least squares in ln R(z)/R(0) over the supplied redshifts.  This fits the
    rate shape only; Pracchia & Salafia also fit luminosities and model
    detector selection, so the returned values are what their DTD family would
    need to reproduce a rate history, not a mock of their full inference.
    ``at_tau_min_floor`` flags a best fit on the lowest tau_min of the grid,
    where tau_min is unconstrained rather than measured.  ``sfr`` has no
    default (see ``sfr_delay_convolution_shape``).
    """
    y = np.log(np.asarray(shape, dtype=float))
    grid = np.log(
        pracchia_salafia_2026_powerlaw_shapes(z, alpha_tau_grid, tau_min_grid_Gyr, sfr=sfr)
    )
    chi2 = ((grid - y[None, None, :]) ** 2).sum(axis=-1)
    i, j = np.unravel_index(int(np.argmin(chi2)), chi2.shape)
    return {
        "alpha_tau": float(np.asarray(alpha_tau_grid)[i]),
        "tau_min_Gyr": float(np.asarray(tau_min_grid_Gyr)[j]),
        "rms_lnR": float(np.sqrt(chi2[i, j] / y.size)),
        "at_tau_min_floor": j == 0,
    }


def merger_weighted_mean_delay_Gyr(t_delay_Gyr, w, *, sfr, z_max=8.0, n_z=161):
    """Mean delay of the systems merging at z = 0 and of all mergers since ``z_max``.

    For mergers at redshift z each system's weight is w * sfr at its formation
    time, so the mean delay falls with z (the young Universe has no room for
    long delays).  De Santis et al. (2026, App. H) quote this kind of average
    for population-synthesis models; it differs from the mean of the intrinsic
    delay distribution, sum(w t) / sum(w), which is what Pracchia & Salafia
    (2026) Eq. 17 define.  ``all_mergers`` weights each redshift by its merger
    rate per unit cosmic time, R(z) |dt|.  ``sfr`` is a callable of redshift
    with no default; the project's is ``tng_sfr_callable()``.
    """
    t = np.asarray(t_delay_Gyr, dtype=float)
    w = np.asarray(w, dtype=float)
    zp = np.linspace(0.0, _PS26_Z_PRIME_MAX, 6000)
    tlb = _lookback_time_Gyr(zp)
    t_out = np.interp(np.linspace(0.0, z_max, n_z), zp, tlb)
    rate = np.zeros(n_z)
    mean = np.full(n_z, np.nan)
    for k, t0 in enumerate(t_out):
        ok = t0 + t <= tlb[-1]
        ww = w[ok] * sfr(np.interp(t0 + t[ok], tlb, zp))
        if ww.sum() > 0.0:
            rate[k], mean[k] = ww.sum(), np.sum(ww * t[ok]) / ww.sum()
    dt = np.abs(np.gradient(t_out))
    good = rate > 0.0
    return {
        "at_z0": float(mean[0]),
        "all_mergers": float(np.sum((mean * rate * dt)[good]) / np.sum((rate * dt)[good])),
    }
