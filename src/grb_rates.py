"""
Cosmic merger rates and the comparison with observed rates (methods: cosmic
merger rates, comparison with observed rates).

compute_merger_rate is a thin chunked accumulator around
``compas_python_utils.cosmic_integration.FastCosmicIntegration.find_formation_and_merger_rates``;
the fiducial S(Z, z) is the IllustrisTNG TNG100-1 star formation table
itself (``tng_sfr_and_dPdlogZ``), with the Levina+ 2026 (arXiv:2601.20202)
Table 1 analytic fits kept for comparison.  Also holds the star-forming-mass
normalisation (Kroupa 2001 IMF), per-system rate weights, the cosmic
star-formation share of each grid metallicity, BH spin-orbit misalignment,
beaming, and the literature rates the figures compare against (Swift BRIGHT,
Du et al. 2025, Gao 2025, the Pracchia & Salafia 2026 rate model, LVK
GWTC-5.0).
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d as _gaussian_filter1d

from grb_constants import COSMOLOGY, lookback_time_Gyr

# ═══════════════════════════════════════════════════════════════════════════
# MSSFR / SFR parameters: Levina+ 2026 analytic fits to IllustrisTNG
# ═══════════════════════════════════════════════════════════════════════════
# Comparison only.  The fiducial is the TNG100-1 S(Z, z) table these were fit
# to (``tng_sfr_and_dPdlogZ``); the fits put 34 percent more star formation at
# z = 0 than the table and overstate the share above Z = 0.03 (Section 3.1 audit).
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


# Star formation starts at z = 14 in the Levina+ 2026 COMPAS setup (v2,
# Sec. 4.1.1), which interpolates the TNG S(Z, z) over 0 < z < 14 (v2,
# Sec. 2.1).  The paper figures follow it; the other notebook sections keep
# the FastCosmicIntegration default, z = 10.  Moving the start
# changes R(z = 0) by under 0.2 percent: 10 < z < 14 forms about 0.05 percent
# of the TNG100-1 stellar mass.
Z_FIRST_SF_LEVINA26: float = 14.0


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
    reported in Section 3.3 rather than hidden in a normalisation.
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

    Broekgaarden et al. (2021) Eq. 2 summed over the component masses: star formation per
    metallicity, S(Z, t(z) - t_delay), times the mergers per Msun formed and per unit delay
    (their Eq. 1), integrated over Z and t_delay.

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


def fiducial_rate_inputs(path_a, path_b, box="TNG100-1", z_first_SF=10.0):
    """Cosmic-integration inputs on the fiducial S(Z, z), as Section 3.1 builds them.

    Section 2.3 draws its rate-weighted map before Section 3.1 runs, so it takes
    these from here.  The project cosmology, the TNG table rather than the Levina fit, the
    COMPAS ClassMSSFR metallicity bins, and one star-forming mass for both
    populations.  ``path_a`` and ``path_b`` must share a metallicity prior.

    Star formation starts at ``z_first_SF`` and the grid runs from 0 to it:
    10 is the FastCosmicIntegration default, the paper figures pass
    ``Z_FIRST_SF_LEVINA26``.

    Returns a dict with ``redshifts``, ``times``, ``time_first_SF``,
    ``metallicities``, ``p_draw``, ``dPdlogZ``, ``n_formed`` and ``Z_grid``.
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
    )

    from grb_io import METALLICITY_GRID, verify_shared_metallicity_prior

    redshifts, _, times, time_first_SF, _, _ = calculate_redshift_related_params(
        max_redshift=z_first_SF, redshift_step=0.01, z_first_SF=z_first_SF, cosmology=COSMOLOGY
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
    """Per-system rate weights at z_target: the terms of Broekgaarden et al. (2021) Eq. 2.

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
    mass divides, the Section 3.2 formation yield included.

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
# Cosmic star-formation share of each grid metallicity
# ═══════════════════════════════════════════════════════════════════════════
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

    S(Z, z) is the IllustrisTNG table of Levina et al. (2026, Sec. 2.1) unless a fit is passed.

    The SFR and metallicity distribution come from the TNG S(Z, z) table named
    by ``tng_box`` (``tng_sfr_and_dPdlogZ``), TNG100-1 when neither it nor the
    fit parameters are given.  Pass ``sfr_params`` and ``mssfr_params``
    instead to use an analytic fit.

    F_i = int SFR(z) P_i(z) dt / int SFR(z) dt over 0 < z < ``max_redshift``,
    with P_i(z) the ClassMSSFR bin probability of grid point i
    (``dPdlogZ_binned_to_grid``: log-midpoint interior edges, outer edges at
    ``MSSFR_Z_LOWER_LIMIT`` / ``MSSFR_Z_UPPER_LIMIT``, so the end points absorb
    the tails).  Same FastCosmicIntegration calls and cosmology as
    Section 3.1.  The simulation weights every grid point equally (1/N each,
    ``grb_population.metallicity_prior_mass_fraction``); multiplying a system's STROOPWAFEL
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
the *population* level by ``apply_bhns_misalignment``; never
also cut the sample."""


# ═══════════════════════════════════════════════════════════════════════════
# BHNS spin-orbit misalignment population correction
# ═══════════════════════════════════════════════════════════════════════════
def apply_bhns_misalignment(rate_bhns, factor=MISALIGNMENT_SYSTEMATIC_FACTOR):
    """BHNS GRB rate * ``MISALIGNMENT_SYSTEMATIC_FACTOR``.

    Population-level half-suppression, a code heuristic (see
    ``MISALIGNMENT_SYSTEMATIC_FACTOR``).  Rate level only: never
    also cut the sample, or the suppression double-counts.
    """
    return np.asarray(rate_bhns) * factor


# ═══════════════════════════════════════════════════════════════════════════
# Kroupa IMF verification
# ═══════════════════════════════════════════════════════════════════════════
def kroupa_imf(m):
    """Un-normalized Kroupa (2001) three-segment IMF (scalar or array).

    Power-law exponents and breakpoints from Kroupa (2001), MNRAS 322,
    231, Eq. 2: alpha_0 = 0.3 for 0.01 <= m < 0.08 Msun, alpha_1 = 1.3 for
    0.08 <= m < 0.5 Msun, and alpha_2 = alpha_3 = 2.3 above 0.5 Msun, so his
    two upper segments (break at 1 Msun) merge into one here.  Continuity
    coefficients (1.0, 0.08, 0.04) join the segments without a step.
    """
    m = np.atleast_1d(np.asarray(m, dtype=float))
    result = np.piecewise(
        m,
        [m < 0.08, (m >= 0.08) & (m < 0.5), m >= 0.5],
        [
            lambda m: m ** (-0.3),  # Kroupa 2001 Eq. 2: alpha_0 = 0.3
            lambda m: 0.08 * m ** (-1.3),  # Kroupa 2001 Eq. 2: alpha_1 = 1.3
            lambda m: 0.04 * m ** (-2.3),
        ],
    )  # Kroupa 2001 Eq. 2: alpha_2 = alpha_3 = 2.3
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
    # Rouco Escorial et al. 2023, ApJ 959, 13 (arXiv:2210.05695v1), Sec. 5.2
    "sbGRB": {"lo": 2.9, "fid": 6.1, "hi": 15.4},
    # CODE HEURISTIC; not from any single paper
    "lbGRB": {"lo": 5.0, "fid": 6.5, "hi": 8.0},
}
"""Class-dependent jet half-opening angles [deg].

sbGRB is the Rouco Escorial et al. (2023) short-GRB median, 6.1 (+9.3 / -3.2)
deg (68 percent), from the 10 bursts with a measured jet break.  The band
maps to f_b = 1 - cos(theta_j) = 0.0013 to 0.036.  Wide jets break late and
faint, so the authors call the beaming factor of this sample a minimum:
adding six wide jets near 20 deg (their mock sample) moves the median f_b from
0.006 to 0.028, an angle of about 14 deg.  ``THETA_J_FONG15_DEG`` is the
earlier, wider value, kept as the comparison.

lbGRB has no published source and no figure uses it.  Gottlieb et al. (2023,
2025) apply one beaming range to every class.
"""

THETA_J_FONG15_DEG = 16.0
"""Short-GRB median jet half-opening angle of Fong et al. (2015), ApJ 815, 102,
Sec. 5.2 and Fig. 8: 16 +/- 10 deg (1 sigma) from 11 bursts, 4 of them
measured and 7 lower limits spread uniformly up to an assumed 30 deg.  With a
90 deg cap the median is 33 (+38 / -27) deg.  f_b = 0.0387, which they round to
0.04 (+0.07 / -0.03)."""

THETA_J_BURNS26_DEG = 12.0
"""Short-GRB median jet half-opening angle of Burns (2026, arXiv:2612.11665v1),
Sec. 3.5: "about 12 deg", a log-normal fit to the Rouco Escorial et al. (2023)
angles together with 19 lower limits.  The same bursts as the 6.1 deg median, so
the difference is the treatment of the wide jets, not new data.  A preprint, not yet
submitted on 2026-12-07; no interval is given."""

ROUCO23_JET_ANGLES_DEG = {
    # burst: (theta_j, +1 sigma, -1 sigma)
    "050724A": (33.9, 3.5, 4.6),
    "051221A": (6.9, 0.8, 0.7),
    "111020A": (8.0, 1.7, 1.4),
    "130603B": (3.7, 0.3, 0.3),
    "140903A": (3.2, 0.8, 2.0),
    "150424A": (4.3, 2.1, 2.5),
    "160821B": (8.4, 4.9, 3.2),
    "200411A": (1.6, 0.7, 0.5),
    "200522A": (6.2, 2.4, 1.8),
    "211106A": (15.5, 1.4, 1.4),
}
"""The ten short GRBs with a measured jet break, Rouco Escorial et al. (2023,
arXiv:2210.05695v1) Table 4, column 8 [deg]."""

ROUCO23_WIDE_JETS_DEG = (20.0,) * 6
"""The six wide jets that Rouco Escorial et al. (2023, Sec. 5.3) add for the
bursts whose lower limit exceeds 10 deg, "centered around theta_j ~ 20 deg"."""


def mean_beaming_angle(theta_j_deg, axis=-1):
    """Jet half-opening angle whose beaming factor is the mean over all jets [deg].

    ``theta_j_deg`` are angles of *detected* bursts.  A jet points at us with
    probability f_b = 1 - cos(theta_j), so wide jets are over-represented in
    that sample by f_b.  Each detected burst stands for 1 / f_b mergers, as in
    R_true = R_obs / f_b (Rouco Escorial et al. 2023, Sec. 5.4), so the mean f_b
    over all jets is the harmonic mean over the detected ones.  The plain mean of
    f_b counts wide jets twice and gives an angle that is far too large.
    """
    f_b = 1.0 - np.cos(np.radians(np.asarray(theta_j_deg, dtype=float)))
    if np.any(f_b <= 0.0):
        raise ValueError("jet angles must be positive")
    return np.degrees(np.arccos(1.0 - 1.0 / np.mean(1.0 / f_b, axis=axis)))


def jet_angle_to_match(rate_observed, rate_intrinsic):
    """Smallest half-opening angle with R_int (1 - cos theta_j) = R_obs [deg].

    The inverse of ``beamed_rate`` (Rouco Escorial et al. 2023, Sec. 5.4).

    NaN where the intrinsic rate is below the observed one: no jet, however
    wide, can match it.
    """
    f_b = np.asarray(rate_observed, dtype=float) / np.asarray(rate_intrinsic, dtype=float)
    return np.degrees(np.arccos(1.0 - np.where(f_b <= 1.0, f_b, np.nan)))


T_SWIFT_BRIGHT_YR = 17.1
"""Swift-BAT observing envelope for the Fong et al. (2022) BRIGHT short-GRB
sample, ApJ 940, 56 (arXiv:2206.01763) Secs. 2 and 3.1: BAT operated from Swift's
launch in 2004-11 through the BRIGHT cutoff at 2021-12 ("107 events
discovered over 2004-2021", p. 4 of the paper), roughly 17.1 detector-frame
years.  Used to convert observed BRIGHT burst counts to an all-sky rate
density (see the Section 3.5 comparison in ``grb_main.ipynb``).
"""


# Du et al. 2025, ApJL 987, L13, Table 2: Swift/BAT field of view 1.40 sr.
F_SKY_BAT = 1.40 / (4.0 * np.pi)
"""Swift-BAT sky fraction Omega_BAT / 4pi = 0.1114.

The 1.40 sr field of view is the one Du et al. (2025) adopt in their
Table 2 for the Swift/BAT rate they publish, taken from the NASA BAT
instrument description.  Using it keeps the Section 3.5 BRIGHT points on the
same footing as the Du et al. marker on the same axis.  No duty-cycle
factor is applied, following Du et al., who instead describe their rates
as lower limits for the time lost to the South Atlantic Anomaly (Sec. 4.4).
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
    """``R_obs = R_intrinsic * (1 - cos(theta_j))``, a top-hat jet.

    The beaming factor f_b = 1 - cos(theta_j) and R_true = R_obs / f_b are those of Rouco
    Escorial et al. (2023), Sec. 5.4.
    """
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


# ═══════════════════════════════════════════════════════════════════════════
# Short-GRB rate literature (the Section 3.5 overlays).
#
# Five papers, five roles:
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
#   - Burns (2026), arXiv:2612.11665: on-axis local rates from Fermi/GBM, set
#     against the beamed model rate.
#   - Cao et al. (2026), arXiv:2609.35994: intrinsic local rate from Fermi/GBM, set
#     against the unbeamed model rate in Section 3.4.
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

# Chong-Yu Gao (2025), MNRAS 542, 1841: t_G and sigma_G from the Gaussian-DTD
# row of Table 2 (their DIC-preferred model), R(z=0) from Sec. 3.2 (also the
# abstract).  R(z=0) is beamed: their Eq. 5 carries f_b C as one fitted factor.  Fermi/GBM-only sample (N = 478); not
# plotted in Section 3.5 because the axis there is Swift/BAT-normalised.
GAO25_LOCAL_RATE_FERMI_GBM = {
    "R0": 1.37,
    "R0_plus": 0.30,
    "R0_minus": 0.27,
    "tau_G_Gyr": 1.14,
    "sigma_G_Gyr": 0.26,  # upper bound, sigma_G < 0.26 (Table 2 entry)
    "detector": "Fermi/GBM",
    "note": "Not overlaid on the Swift/BAT-normalised axis; text-only anchor.",
}


# Burns (2026, arXiv:2612.11665v1, preprint) Table 5, neutron star merger short GRBs, on
# axis: local rates of bursts pointed at Earth [Gpc^-3 yr^-1], so they meet a model rate
# times 1 - cos theta_j.  Fermi/GBM flux distribution, forward modelled.  ``range`` spans
# every model that passes the paper's tests and ``best`` the best-fitting ones; neither is a
# credible interval.  L is the isotropic peak luminosity over 1 to 10,000 keV at 64 ms.
# The upper end of "all" is the gravitational-wave limit, not GRB data (Sec. 5.3).
# H0 = 67.66 (Sec. 3.6), within 0.4 percent in rate of ``COSMOLOGY``.
BURNS26_ON_AXIS_RATES = {
    "bright": {"L_min_erg_s": 5e49, "range": (0.34, 4.5), "best": (0.51, 0.96)},
    "all": {"L_min_erg_s": 1e47, "range": (3.7, 190.0), "best": (4.4, 7.1)},
}

# Cao et al. (2026, arXiv:2609.35994v1, ApJ accepted) Sec. 3: local rate of Type I GRBs
# over all energies and viewing angles [Gpc^-3 yr^-1], so it meets an intrinsic merger
# rate with no beaming.  Fermi/GBM, hierarchical fit with a Gaussian jet whose core angle
# varies from burst to burst (mean about 0.10 rad).  The text does not say which level
# the interval has: their Fig. 4 quotes 1 sigma and their Fig. 5 90 percent.  Other
# merger channels may contribute (Sec. 4).
CAO26_LOCAL_RATE = {"R0": 22.6, "R0_plus": 15.0, "R0_minus": 10.6, "detector": "Fermi/GBM"}


def cao26_interval():
    """Low end, central value and high end of ``CAO26_LOCAL_RATE`` [Gpc^-3 yr^-1]."""
    r = CAO26_LOCAL_RATE
    return r["R0"] - r["R0_minus"], r["R0"], r["R0"] + r["R0_plus"]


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
    t_LB_grid = lookback_time_Gyr(z_p_grid)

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
