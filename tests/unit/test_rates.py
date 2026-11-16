"""Validation tests for ``grb_rates.py``.

Anchors the cosmic-rate convolution and the per-class beaming helpers
to (a) the cited literature (Fong+ 2015,
Neijssel+ 2019, Madau and Dickinson 2014, Wanderman and Piran 2015) and
(b) the COMPAS reference implementation in
``compas_python_utils.cosmic_integration.FastCosmicIntegration``.

The COMPAS-vs-grb_rates agreement test is marked ``requires_data`` plus
``requires_compas`` because it loads ``data/COMPASCompactOutput_BNS_A.h5``
and runs the upstream find_formation_and_merger_rates side by side with
``compute_merger_rate``; it is skipped cleanly on machines that do not
have either piece available.
"""

from __future__ import annotations

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────
# Beaming round-trip: f_beam = 1 - cos(theta_j); Fong+ 2015 ApJ 815, 102
# ─────────────────────────────────────────────────────────────────────
def test_beaming_round_trip_sbgrb():
    """sbGRB fiducial: theta_j = 16 deg => f_beam ~ 0.0387 (Fong+ 2015 median)."""
    from grb_rates import CLASS_THETA_J, beamed_rate

    theta_fid = CLASS_THETA_J["sbGRB"]["fid"]
    expected = 100.0 * (1.0 - np.cos(np.radians(theta_fid)))
    got = beamed_rate(100.0, theta_fid)
    assert np.isclose(got, expected, rtol=1e-12)
    assert 3.87 < got < 3.88, got


def test_beaming_round_trip_lbgrb():
    """lbGRB fiducial: theta_j = 6.5 deg => f_beam ~ 0.00643."""
    from grb_rates import CLASS_THETA_J, beamed_rate

    theta_fid = CLASS_THETA_J["lbGRB"]["fid"]
    got = beamed_rate(100.0, theta_fid)
    assert 0.64 < got < 0.65, got


# ─────────────────────────────────────────────────────────────────────
# Cosmology pin: Planck 2015 (Ade et al. 2016, A&A 594, A13).
# ─────────────────────────────────────────────────────────────────────
def test_cosmology_planck15_h0():
    """Planck 2015 H0 = 67.74 km/s/Mpc (Planck Collaboration 2016
    A&A 594, A13).  This is the value the notebook prose claims and
    the value grb_main.ipynb passes to calculate_redshift_related_params
    after the 2026-05-06 cosmology fix.  If a future change reverts the
    notebook to the COMPAS Planck18 default (H0 = 67.4) this test
    catches it before the rates drift by ~2 percent at high z.
    """
    from astropy.cosmology import Planck15

    assert abs(Planck15.H0.value - 67.74) < 0.01


# Voronoi-bin metallicity test removed: ``_bin_averaged_dPdlogZ`` was
# deleted when the rate path migrated to FCI's ``find_metallicity_distribution``
# (see ``test_check_dPdlogZ_normalization_runs_on_compas_output`` for the
# FCI-side normalisation check).


@pytest.mark.requires_compas
def test_check_dPdlogZ_normalization_runs_on_compas_output():
    """``check_dPdlogZ_normalization`` should accept the COMPAS
    ``find_metallicity_distribution`` output without raising.
    Skips cleanly if the upstream package is unavailable."""
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )
    find_metallicity_distribution = fci.find_metallicity_distribution
    from grb_rates import check_dPdlogZ_normalization

    redshifts = np.linspace(0.0, 5.0, 51)
    dPdlogZ, metallicities, _ = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(1e-4),
        max_logZ_COMPAS=np.log(0.03),
    )
    norm = check_dPdlogZ_normalization(dPdlogZ, metallicities, rtol=0.10)
    assert np.all(np.isfinite(norm))


# ─────────────────────────────────────────────────────────────────────
# Per-class partition invariant for Section 7 BNS rate plot
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_compas
def test_per_class_rates_partition_total_bns_2024():
    """The four ``classify_bns_2024`` classes partition the BNS sample,
    so ``sum_c R_c(z) == R_total(z)`` to floating-point precision when
    ``compute_merger_rate`` is called with the same ``n_formed``,
    ``p_draw``, and shared FCI ``dPdlogZ``/``metallicities`` for each
    subset.

    Locks the invariant the Section 7 BNS rate plot relies on:
    ``compute_merger_rate`` is a pure additive accumulator (FCI's
    ``find_formation_and_merger_rates`` summed axis-0 across chunks),
    so disjoint masks that union to the full sample must produce rates
    that sum to the all-sample rate.
    """
    from astropy.cosmology import Planck15
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
        find_metallicity_distribution,
        find_sfr,
    )

    from grb_classify import classify_bns_2024
    from grb_rates import compute_merger_rate

    rng = np.random.default_rng(0)

    m1 = np.concatenate(
        [
            np.full(15, 1.20),
            np.full(15, 1.40),
            np.full(10, 2.10),
            np.full(10, 1.55),
        ]
    )
    m2 = np.concatenate(
        [
            np.full(15, 1.20),
            np.full(15, 1.30),
            np.full(10, 1.40),
            np.full(10, 1.45),
        ]
    )
    cls = classify_bns_2024(m1, m2)
    for label, c in cls.items():
        assert int(c.sum()) > 0, f"no test systems land in class {label!r}"

    Z_full = np.array([1e-4, 1e-3, 1e-2, 3e-2])
    Z_compas = rng.choice(Z_full, size=len(m1))
    delays = rng.uniform(50.0, 5000.0, size=len(m1))
    weights = rng.uniform(0.5, 2.0, size=len(m1))

    # Use FCI's coherent (z, t, time_first_SF) grid so the times_to_z
    # interpolation does not run out of bounds for any (binary, z) pair.
    redshifts, _, times, time_first_SF, _, _ = calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.1, cosmology=Planck15
    )
    sfr = find_sfr(redshifts)

    dPdlogZ, metallicities, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(Z_full[0]),
        max_logZ_COMPAS=np.log(Z_full[-1]),
    )

    common = dict(
        redshifts=redshifts,
        times=times,
        time_first_SF=time_first_SF,
        n_formed=sfr,
        p_draw=p_draw,
        dPdlogZ=dPdlogZ,
        metallicities=metallicities,
        smooth_sigma=0,
    )

    R_total = compute_merger_rate(
        COMPAS_Z=Z_compas,
        COMPAS_delay_times=delays,
        COMPAS_weights=weights,
        **common,
    )

    R_per_class = {}
    for label, mask in cls.items():
        R_per_class[label] = compute_merger_rate(
            COMPAS_Z=Z_compas[mask],
            COMPAS_delay_times=delays[mask],
            COMPAS_weights=weights[mask],
            **common,
        )
    R_sum = sum(R_per_class.values())

    np.testing.assert_allclose(R_total, R_sum, rtol=1e-12, atol=0)


# ─────────────────────────────────────────────────────────────────────
# Calibration anchor: MEAN_MASS_EVOLVED must be redshift_step-invariant
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_compas
def test_calibrate_mean_mass_evolved_redshift_step_invariant():
    """``MEAN_MASS_EVOLVED`` must be ~stable across ``redshift_step``.

    The function back-derives MEAN_MASS_EVOLVED from the Neijssel
    ``w_000`` anchor at the sharp pointwise R(z=0); ``smooth_sigma=0``
    is hard-coded inside the helper so the calibration does not pick
    up the ``gaussian_filter1d`` ``mode='reflect'`` boundary bias that
    would otherwise let the result drift with ``redshift_step``.

    With FCI's per-binary ceiling-snap (``np.ceil(z_form / dz)``)
    instead of the project's old linear interpolation, the residual
    drift is dominated by single-bin discretisation of ``z_form``;
    ~0.3 percent at dz between 0.005 and 0.01 (vs ~30 percent before
    the smooth_sigma=0 fix).  The 1 percent threshold below leaves
    headroom while still catching a regression of the boundary bias.
    """
    from astropy.cosmology import Planck15
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
    )

    from grb_rates import calibrate_mean_mass_evolved

    rng = np.random.default_rng(0)
    N = 500
    Z_grid = 10.0 ** np.linspace(-4, np.log10(0.03), 8)
    Z = rng.choice(Z_grid, size=N)
    delays = 10.0 ** rng.uniform(np.log10(10.0), np.log10(13000.0), size=N)
    w = rng.uniform(0.1, 1.0, size=N)
    expected = 33.0

    def _calibrate(dz):
        redshifts, _, times, time_first_SF, _, _ = calculate_redshift_related_params(
            max_redshift=10.0, redshift_step=dz, cosmology=Planck15
        )
        return calibrate_mean_mass_evolved(
            redshifts,
            times,
            time_first_SF=time_first_SF,
            COMPAS_Z=Z,
            COMPAS_delay_times=delays,
            COMPAS_weights=w,
            expected_local_rate=expected,
            Z_min_COMPAS=Z_grid[0],
            Z_max_COMPAS=Z_grid[-1],
        )

    m_coarse = _calibrate(0.01)
    m_fine = _calibrate(0.005)
    rel = abs(m_fine / m_coarse - 1.0)
    assert rel < 1e-2, (m_coarse, m_fine, rel)


# ─────────────────────────────────────────────────────────────────────
# kroupa_imf return-type contract (NumPy 1.25 deprecation guard)
# ─────────────────────────────────────────────────────────────────────
def test_kroupa_imf_size_one_array_returns_python_float_no_deprecation():
    """Length-1 ndarray input must return a Python ``float`` and must not
    raise a NumPy DeprecationWarning.

    Pre-fix the function returned ``float(result)`` directly on a length-1
    ndarray with ``ndim > 0``, which trips the NumPy 1.25 deprecation
    "Conversion of an array with ndim > 0 to a scalar is deprecated"
    and will become a hard error in a future NumPy release.  The fix
    routes through ``result.item()`` which is the documented scalar
    extractor for length-1 arrays.  This test pins both the return type
    and the warning-free contract so the regression cannot reappear.
    """
    import warnings

    from grb_rates import kroupa_imf

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = kroupa_imf(np.array([0.5]))

    assert isinstance(out, float), f"expected Python float, got {type(out).__name__}"


def test_kroupa_imf_scalar_input_returns_python_float():
    """Scalar input goes through the same ``np.atleast_1d`` -> size-1
    branch and must also return a Python ``float`` (not a 0-d ndarray
    or a NumPy scalar)."""
    from grb_rates import kroupa_imf

    out = kroupa_imf(0.5)
    assert isinstance(out, float), f"expected Python float, got {type(out).__name__}"


def test_kroupa_imf_array_input_returns_ndarray():
    """Multi-element input keeps the ndarray return path so downstream
    vectorised callers (Kroupa IMF integration, IMF-weighted means)
    are not silently demoted to per-element Python floats."""
    from grb_rates import kroupa_imf

    out = kroupa_imf(np.array([0.1, 1.0]))
    assert isinstance(out, np.ndarray), f"expected ndarray, got {type(out).__name__}"
    assert out.shape == (2,)


# ─────────────────────────────────────────────────────────────────────
# Chunking idempotency: compute_merger_rate is a chunked sum over FCI
# ─────────────────────────────────────────────────────────────────────
def _make_synth_population_for_rates(N, n_z, rng):
    redshifts = np.linspace(0.0, 5.0, n_z)
    times = np.linspace(13700.0, 100.0, n_z)
    sfr = np.full(n_z, 1e7)
    n_formed = sfr / 1.5e8
    Z_grid = 10.0 ** np.linspace(-4, np.log10(0.03), 8)
    COMPAS_Z = rng.choice(Z_grid, size=N)
    COMPAS_delays = 10.0 ** rng.uniform(np.log10(10.0), np.log10(13000.0), size=N)
    COMPAS_w = rng.uniform(0.1, 1.0, size=N)
    return (redshifts, times, sfr, n_formed, Z_grid, COMPAS_Z, COMPAS_delays, COMPAS_w)


@pytest.mark.requires_compas
def test_compute_merger_rate_chunking_is_idempotent():
    """``compute_merger_rate(..., n_chunk=N)`` is independent of ``N``.

    The wrapper sums FCI's per-chunk merger_rate.sum(axis=0) into a
    running ``(n_z,)`` accumulator, so changing ``n_chunk`` must only
    reshape the floating-point summation order (numpy float64 is not
    associative under permutation, so we tolerate ~1e-12).
    """
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_metallicity_distribution,
    )

    from grb_rates import compute_merger_rate

    rng = np.random.default_rng(2024)
    (redshifts, times, _, n_formed, Z_grid, Z, delays, w) = _make_synth_population_for_rates(
        N=2000, n_z=200, rng=rng
    )
    dPdlogZ, mets, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(Z_grid[0]),
        max_logZ_COMPAS=np.log(Z_grid[-1]),
    )
    common = dict(
        redshifts=redshifts,
        times=times,
        time_first_SF=times.min() + 10.0,
        n_formed=n_formed,
        p_draw=p_draw,
        dPdlogZ=dPdlogZ,
        metallicities=mets,
        COMPAS_Z=Z,
        COMPAS_delay_times=delays,
        COMPAS_weights=w,
        smooth_sigma=0,
    )
    R_500 = compute_merger_rate(n_chunk=500, **common)
    R_5000 = compute_merger_rate(n_chunk=5_000, **common)
    R_50000 = compute_merger_rate(n_chunk=50_000, **common)
    np.testing.assert_allclose(R_500, R_5000, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(R_5000, R_50000, rtol=1e-12, atol=1e-12)


@pytest.mark.requires_compas
def test_compute_merger_rate_empty_population_returns_zeros():
    """The empty-population guard returns a zero (n_z,) array."""
    from grb_rates import compute_merger_rate

    redshifts = np.linspace(0.0, 5.0, 100)
    times = np.linspace(13700.0, 100.0, 100)
    n_formed = np.full(100, 1e7 / 1.5e8)
    # Empty sample: dPdlogZ / metallicities are unused, but compute_merger_rate
    # short-circuits on len(COMPAS_delay_times)==0 before consuming them.
    R = compute_merger_rate(
        redshifts,
        times,
        time_first_SF=times.min() + 10.0,
        n_formed=n_formed,
        p_draw=0.1,
        dPdlogZ=np.zeros((100, 1)),
        metallicities=np.array([1e-2]),
        COMPAS_Z=np.array([]),
        COMPAS_delay_times=np.array([]),
        COMPAS_weights=np.array([]),
        smooth_sigma=30,
    )
    assert R.shape == redshifts.shape
    assert np.all(R == 0)


@pytest.mark.requires_compas
def test_compute_merger_rate_smoothing_intact():
    """smooth_sigma applies a Gaussian kernel to the unsmoothed rate."""
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        find_metallicity_distribution,
    )
    from scipy.ndimage import gaussian_filter1d

    from grb_rates import compute_merger_rate

    rng = np.random.default_rng(2025)
    (redshifts, times, _, n_formed, Z_grid, Z, delays, w) = _make_synth_population_for_rates(
        N=300, n_z=200, rng=rng
    )
    dPdlogZ, mets, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(Z_grid[0]),
        max_logZ_COMPAS=np.log(Z_grid[-1]),
    )

    common = dict(
        redshifts=redshifts,
        times=times,
        time_first_SF=times.min() + 10.0,
        n_formed=n_formed,
        p_draw=p_draw,
        dPdlogZ=dPdlogZ,
        metallicities=mets,
        COMPAS_Z=Z,
        COMPAS_delay_times=delays,
        COMPAS_weights=w,
    )

    R_unsmoothed = compute_merger_rate(smooth_sigma=0, **common)
    R_smoothed = compute_merger_rate(smooth_sigma=30, **common)
    np.testing.assert_allclose(
        R_smoothed,
        gaussian_filter1d(R_unsmoothed, sigma=30),
        rtol=1e-12,
        atol=1e-12,
    )


# ─────────────────────────────────────────────────────────────────────
# COMPAS-vs-grb_rates: numerical agreement on the same HDF5 at z = 0.
# ─────────────────────────────────────────────────────────────────────
@pytest.mark.requires_data
@pytest.mark.requires_compas
@pytest.mark.slow
def test_compute_merger_rate_matches_compas_exactly(bns_a_path):
    """``compute_merger_rate`` is now a chunked accumulator over FCI's
    own ``find_formation_and_merger_rates``, so passing the full sample
    in one chunk must reproduce ``merger_rate.sum(axis=0)`` from FCI to
    floating-point precision.
    """
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )
    calculate_redshift_related_params = fci.calculate_redshift_related_params
    find_sfr = fci.find_sfr
    find_metallicity_distribution = fci.find_metallicity_distribution
    find_formation_and_merger_rates = fci.find_formation_and_merger_rates

    from astropy.cosmology import Planck15

    from grb_io import load_bns
    from grb_rates import (
        MSSFR_PARAMS_LEVINA26_TNG100,
        SFR_PARAMS_LEVINA26_TNG100,
        compute_merger_rate,
    )

    data = load_bns(path=bns_a_path)
    Z = data["metallicity"]
    delays = data["delay_time"]
    w = data["weights"]

    redshifts, _, times, time_first_SF, _, _ = calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.05, cosmology=Planck15
    )
    sfr = find_sfr(redshifts, **SFR_PARAMS_LEVINA26_TNG100)

    dPdlogZ, metallicities, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(np.min(Z)),
        max_logZ_COMPAS=np.log(np.max(Z)),
        **MSSFR_PARAMS_LEVINA26_TNG100,
    )

    # Use a unit MEAN_MASS_EVOLVED (n_formed = sfr) so this is a pure
    # apples-to-apples comparison of the FCI loop body vs the chunked
    # accumulator; the calibration step is exercised separately.
    n_formed = sfr

    R_ours = compute_merger_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        metallicities,
        Z,
        delays,
        w,
        smooth_sigma=0,
        n_chunk=len(Z),
    )

    _, merger_rate_compas = find_formation_and_merger_rates(
        n_binaries=len(Z),
        redshifts=redshifts,
        times=times,
        time_first_SF=time_first_SF,
        n_formed=n_formed,
        dPdlogZ=dPdlogZ,
        metallicities=metallicities,
        p_draw_metallicity=p_draw,
        COMPAS_metallicites=Z,
        COMPAS_delay_times=delays,
        COMPAS_weights=w,
    )
    R_compas = merger_rate_compas.sum(axis=0)

    np.testing.assert_allclose(
        R_ours,
        R_compas,
        rtol=1e-12,
        atol=1e-12,
        err_msg="compute_merger_rate must equal sum-axis-0 of FCI exactly.",
    )


@pytest.mark.requires_compas
def test_per_system_rate_weights_matches_fci_formation_column_at_grid_aligned_z_target():
    """``per_system_rate_weights[i]`` equals FCI ``formation_rate[i, j_target]``
    when ``z_form`` lands on the grid (delays = 0, ``z_target`` on grid).

    Pins the algorithm-equivalence claim at ``grb_rates.per_system_rate_weights``
    (the ``np.digitize(Z, metallicities)`` column lookup mirrors
    ``find_formation_and_merger_rates``) to floating-point precision.
    With every binary's delay set to zero and ``z_target`` chosen on the
    redshift grid, ``z_form_i = z_target`` lies exactly on the grid for
    every i, so the linear-z interpolation in ``per_system_rate_weights``
    degenerates to the same expression FCI evaluates per row:

        n_formed[j_target] * dPdlogZ[j_target, digitize(Z[i])] / p_draw * w[i]
    """
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )
    from astropy.cosmology import Planck15

    from grb_rates import per_system_rate_weights

    redshifts, _, times, time_first_SF, _, _ = fci.calculate_redshift_related_params(
        max_redshift=2.0,
        redshift_step=0.01,
        cosmology=Planck15,
    )
    sfr = fci.find_sfr(redshifts)

    rng = np.random.default_rng(0)
    Z_lo, Z_hi = 1e-4, 0.03
    Z = np.exp(rng.uniform(np.log(Z_lo), np.log(Z_hi), size=24))
    delays = np.zeros_like(Z)
    w = np.full_like(Z, 1.0)

    dPdlogZ, mets, p_draw = fci.find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(Z_lo),
        max_logZ_COMPAS=np.log(Z_hi),
    )
    # n_formed scale cancels: identical inputs feed both pipelines.
    n_formed = sfr / 1.0e7

    j_target = 50
    z_target = float(redshifts[j_target])

    proj = per_system_rate_weights(
        z_target,
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        mets,
        Z,
        delays,
        w,
    )
    formation_rate_fci, _ = fci.find_formation_and_merger_rates(
        n_binaries=len(Z),
        redshifts=redshifts,
        times=times,
        time_first_SF=time_first_SF,
        n_formed=n_formed,
        dPdlogZ=dPdlogZ,
        metallicities=mets,
        p_draw_metallicity=p_draw,
        COMPAS_metallicites=Z,
        COMPAS_delay_times=delays,
        COMPAS_weights=w,
    )
    np.testing.assert_allclose(
        proj,
        formation_rate_fci[:, j_target],
        rtol=1e-12,
        atol=0.0,
        err_msg=(
            "per_system_rate_weights drifted from FCI's formation_rate "
            "column at a grid-aligned z_target; the np.digitize column "
            "lookup in grb_rates.per_system_rate_weights is no longer "
            "in sync with FastCosmicIntegration."
        ),
    )


@pytest.mark.requires_compas
def test_per_system_rate_weights_equal_fci_merger_rate_rows_with_delays():
    """With real delays, ``per_system_rate_weights(z_j)`` is FCI's ``merger_rate[:, j]``.

    FCI reads the formation rate at ``ceil(z_form / dz)`` and drops the last
    admissible slot before ``time_first_SF``.  An earlier version interpolated
    linearly in z_form and kept that slot, so its weights summed to the rate
    only to 0.1 to 0.8 percent; a rate-weighted histogram must integrate to the
    plotted R(z).  The slots tested include the high-z end, where the
    first-star-formation boundary bites.
    """
    fci = pytest.importorskip(
        "compas_python_utils.cosmic_integration.FastCosmicIntegration",
        reason="compas_python_utils not installed in this environment",
    )
    from astropy.cosmology import Planck15

    from grb_rates import per_system_rate_weights

    redshifts, _, times, time_first_SF, _, _ = fci.calculate_redshift_related_params(
        max_redshift=10.0, redshift_step=0.01, cosmology=Planck15
    )
    sfr = fci.find_sfr(redshifts)
    rng = np.random.default_rng(1)
    Z = np.exp(rng.uniform(np.log(1e-4), np.log(0.03), size=200))
    delays = 10 ** rng.uniform(-1.0, 4.1, size=Z.size)
    w = rng.uniform(0.5, 2.0, size=Z.size)
    dPdlogZ, mets, p_draw = fci.find_metallicity_distribution(
        redshifts, min_logZ_COMPAS=np.log(1e-4), max_logZ_COMPAS=np.log(0.03)
    )
    n_formed = sfr / 1.0e7
    _, merger_rate_fci = fci.find_formation_and_merger_rates(
        n_binaries=Z.size,
        redshifts=redshifts,
        times=times,
        time_first_SF=time_first_SF,
        n_formed=n_formed,
        dPdlogZ=dPdlogZ,
        metallicities=mets,
        p_draw_metallicity=p_draw,
        COMPAS_metallicites=Z,
        COMPAS_delay_times=delays,
        COMPAS_weights=w,
    )
    for j in (0, 1, 37, 100, 200, 500, 800, 950, 990, 999):
        proj = per_system_rate_weights(
            float(redshifts[j]),
            redshifts,
            times,
            time_first_SF,
            n_formed,
            p_draw,
            dPdlogZ,
            mets,
            Z,
            delays,
            w,
        )
        np.testing.assert_allclose(
            proj,
            merger_rate_fci[:, j],
            rtol=1e-12,
            atol=0.0,
            err_msg=f"slot j = {j} (z = {redshifts[j]:.2f})",
        )


# ─────────────────────────────────────────────────────────────────────
# detected_rate: GW selection effects via FCI
# ─────────────────────────────────────────────────────────────────────
def _make_synth_population_for_detection(N, rng):
    """Build a small BHNS-like sample (heavier chirp mass than BNS so
    O3 detection probability is non-trivial across the FCI default
    detection horizon z_det = 1.0)."""
    m1 = rng.uniform(5.0, 12.0, N)
    m2 = rng.uniform(1.0, 1.6, N)
    Z = rng.choice(10.0 ** np.linspace(-4, np.log10(0.03), 8), N)
    delays = 10.0 ** rng.uniform(np.log10(10.0), np.log10(13000.0), N)
    weights = rng.uniform(0.5, 1.5, N)
    return m1, m2, Z, delays, weights


@pytest.mark.requires_compas
def test_detected_rate_non_negative_and_empty_guard():
    """detected_rate returns a non-negative array of the right shape and
    a zero array on an empty sample."""
    from astropy.cosmology import Planck15
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
        find_metallicity_distribution,
        find_sfr,
    )

    from grb_rates import (
        MSSFR_PARAMS_LEVINA26_TNG100,
        SFR_PARAMS_LEVINA26_TNG100,
        detected_rate,
    )

    redshifts, n_z_det, times, time_first_SF, distances, _ = calculate_redshift_related_params(
        max_redshift=10.0,
        max_redshift_detection=2.0,
        redshift_step=0.05,
        cosmology=Planck15,
    )
    sfr = find_sfr(redshifts, **SFR_PARAMS_LEVINA26_TNG100)
    dPdlogZ, mets, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(1e-4),
        max_logZ_COMPAS=np.log(0.03),
        **MSSFR_PARAMS_LEVINA26_TNG100,
    )
    n_formed = sfr / 1e8

    rng = np.random.default_rng(2026)
    m1, m2, Z, delays, w = _make_synth_population_for_detection(N=200, rng=rng)

    R_det = detected_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        mets,
        m1,
        m2,
        Z,
        delays,
        w,
        distances,
        n_z_det,
        sensitivity="O3",
        snr_threshold=8.0,
    )
    assert R_det.shape == (n_z_det,)
    assert np.all(R_det >= 0.0), R_det.min()
    # At least one redshift bin must carry positive detected rate for a
    # 200-binary BHNS-like sample at O3 (otherwise the noise PSD or
    # SNR-grid lookup is broken).
    assert R_det.max() > 0.0, R_det

    R_empty = detected_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        mets,
        np.array([]),
        np.array([]),
        np.array([]),
        np.array([]),
        np.array([]),
        distances,
        n_z_det,
    )
    assert R_empty.shape == (n_z_det,)
    assert np.all(R_empty == 0.0)


@pytest.mark.requires_compas
def test_detected_rate_decreases_with_higher_snr_threshold():
    """At fixed sensitivity, raising the SNR threshold cannot increase the
    detected rate at any redshift (FCI ``find_detection_probability`` is
    monotonically non-increasing in ``snr_threshold``)."""
    from astropy.cosmology import Planck15
    from compas_python_utils.cosmic_integration.FastCosmicIntegration import (
        calculate_redshift_related_params,
        find_metallicity_distribution,
        find_sfr,
    )

    from grb_rates import (
        MSSFR_PARAMS_LEVINA26_TNG100,
        SFR_PARAMS_LEVINA26_TNG100,
        detected_rate,
    )

    redshifts, n_z_det, times, time_first_SF, distances, _ = calculate_redshift_related_params(
        max_redshift=10.0,
        max_redshift_detection=2.0,
        redshift_step=0.05,
        cosmology=Planck15,
    )
    sfr = find_sfr(redshifts, **SFR_PARAMS_LEVINA26_TNG100)
    dPdlogZ, mets, p_draw = find_metallicity_distribution(
        redshifts,
        min_logZ_COMPAS=np.log(1e-4),
        max_logZ_COMPAS=np.log(0.03),
        **MSSFR_PARAMS_LEVINA26_TNG100,
    )
    n_formed = sfr / 1e8
    rng = np.random.default_rng(2026)
    m1, m2, Z, delays, w = _make_synth_population_for_detection(N=200, rng=rng)

    R_8 = detected_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        mets,
        m1,
        m2,
        Z,
        delays,
        w,
        distances,
        n_z_det,
        sensitivity="O3",
        snr_threshold=8.0,
    )
    R_12 = detected_rate(
        redshifts,
        times,
        time_first_SF,
        n_formed,
        p_draw,
        dPdlogZ,
        mets,
        m1,
        m2,
        Z,
        delays,
        w,
        distances,
        n_z_det,
        sensitivity="O3",
        snr_threshold=12.0,
    )
    # Elementwise non-increasing within float tolerance.
    assert np.all(R_12 <= R_8 + 1e-12), (R_8, R_12)
    # Total detected rate must strictly decrease for a sample with
    # sub-threshold systems present.
    assert R_12.sum() < R_8.sum(), (R_8.sum(), R_12.sum())


# ─────────────────────────────────────────────────────────────────────
# Kish (1965) effective sample size; Section 5 small-N diagnostic.
# ─────────────────────────────────────────────────────────────────────
def test_kish_effective_sample_size_uniform_weights_equals_N():
    """Uniform weights yield n_eff = N exactly (Kish 1965 Sec. 1.6)."""
    from grb_rates import kish_effective_sample_size

    for N in (1, 10, 100, 10_000):
        w = np.ones(N)
        assert kish_effective_sample_size(w) == pytest.approx(float(N), rel=1e-12)


def test_kish_effective_sample_size_single_dominant_weight_approaches_one():
    """One weight much larger than the rest collapses n_eff toward 1."""
    from grb_rates import kish_effective_sample_size

    w = np.concatenate(([1e9], np.ones(999)))
    n_eff = kish_effective_sample_size(w)
    assert n_eff == pytest.approx(1.0, abs=1e-3), n_eff


def test_kish_effective_sample_size_bounded_by_N():
    """n_eff <= N for any non-negative weight distribution."""
    from grb_rates import kish_effective_sample_size

    rng = np.random.default_rng(0)
    for _ in range(20):
        N = int(rng.integers(2, 5000))
        w = rng.uniform(0.0, 10.0, N)
        n_eff = kish_effective_sample_size(w)
        assert 0.0 <= n_eff <= N + 1e-9, (N, n_eff)


def test_kish_effective_sample_size_two_equal_weights_returns_two():
    """A textbook case: two equal weights give n_eff = 2."""
    from grb_rates import kish_effective_sample_size

    assert kish_effective_sample_size([3.0, 3.0]) == pytest.approx(2.0)


def test_kish_effective_sample_size_zero_array_returns_zero():
    """All-zero weight array degenerates to n_eff = 0 (handled without ZeroDiv)."""
    from grb_rates import kish_effective_sample_size

    assert kish_effective_sample_size(np.zeros(10)) == 0.0
    assert kish_effective_sample_size([]) == 0.0


def test_kish_effective_sample_size_rejects_negative_weights():
    """Negative weights are not a valid importance-sample input."""
    from grb_rates import kish_effective_sample_size

    with pytest.raises(ValueError, match="non-negative"):
        kish_effective_sample_size([1.0, -0.1, 0.5])


# ─────────────────────────────────────────────────────────────────────
# Bootstrap class-fraction intervals
# ─────────────────────────────────────────────────────────────────────
def test_bootstrap_class_fractions_shape_and_ordering():
    from grb_rates import bootstrap_class_fractions

    rng = np.random.default_rng(0)
    n = 2000
    masks = np.zeros((3, n), dtype=bool)
    masks[0, :400] = True
    masks[1, 400:1200] = True
    masks[2, 1200:] = True
    w = rng.uniform(0.1, 5.0, n)
    out = bootstrap_class_fractions(masks, w, n_boot=300, rng=rng)
    assert out.shape == (3, 3)
    # lo <= med <= hi per class.
    assert np.all(out[:, 0] <= out[:, 1] + 1e-12)
    assert np.all(out[:, 1] <= out[:, 2] + 1e-12)
    # Median is close to the point-estimate fraction.
    f_point = (masks.astype(float) * w).sum(axis=1) / w.sum()
    assert np.allclose(out[:, 1], f_point, atol=0.02)


def test_bootstrap_class_fractions_reproducible_under_seed():
    from grb_rates import bootstrap_class_fractions

    n = 1000
    masks = np.zeros((2, n), dtype=bool)
    masks[0, :300] = True
    masks[1, 300:] = True
    w = np.random.default_rng(1).uniform(0.5, 2.0, n)
    a = bootstrap_class_fractions(masks, w, n_boot=200, rng=np.random.default_rng(42))
    b = bootstrap_class_fractions(masks, w, n_boot=200, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_bootstrap_class_fractions_empty_population_returns_nan():
    from grb_rates import bootstrap_class_fractions

    out = bootstrap_class_fractions(np.zeros((2, 0), dtype=bool), np.zeros(0), n_boot=10)
    assert out.shape == (2, 3)
    assert np.all(np.isnan(out))


# ─────────────────────────────────────────────────────────────────────
# EOS-marginalized BNS jet breakout (breakout_fraction_bns_eos)
# ─────────────────────────────────────────────────────────────────────
_CANON_BNS_CLASSES = (
    "sbGRB + blue KN",
    "lbGRB + red KN (HMNS)",
    "lbGRB + red KN (disk)",
    "Faint lbGRB",
)


def _bns_masses(n, seed):
    """Realistic m1 >= m2 BNS masses [Msun] for the EOS-marginalized tests."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(1.15, 1.65, n)
    b = rng.uniform(1.10, 1.55, n)
    return np.maximum(a, b), np.minimum(a, b)


def test_smooth_rate_curve_linear_edge_does_not_lift_z0():
    """A rising curve keeps its z = 0 value under edge='linear'.

    The reflective default lifts R(z=0) on a rising curve, which misplaces
    the curve against z = 0 markers (Section 6c).  Point reflection through
    R[0] leaves a linear curve exactly unbiased and a convex one close.
    """
    from grb_rates import smooth_rate_curve

    z = np.arange(0.0, 10.0, 0.01)
    linear = 1.0 + 2.0 * z
    np.testing.assert_allclose(
        smooth_rate_curve(linear, edge="linear")[:200], linear[:200], rtol=1e-10
    )
    rising = np.exp(z / 2.0)
    assert smooth_rate_curve(rising)[0] > 1.1 * rising[0]
    assert abs(smooth_rate_curve(rising, edge="linear")[0] / rising[0] - 1.0) < 0.02
    with pytest.raises(ValueError):
        smooth_rate_curve(rising, edge="nearest")


# ─────────────────────────────────────────────────────────────────────
# Weighted power-law index MLE; Section 3c delay-time tail fit.
# ─────────────────────────────────────────────────────────────────────
def _draw_truncated_powerlaw(rng, alpha, lo, hi, n):
    u = rng.uniform(size=n)
    b = alpha + 1.0
    if b == 0.0:
        return lo * np.exp(u * np.log(hi / lo))
    return (lo**b + u * (hi**b - lo**b)) ** (1.0 / b)


@pytest.mark.parametrize("alpha", [-2.0, -1.3, -1.0, -0.5, 0.5])
def test_powerlaw_index_mle_recovers_injected_index(alpha):
    """Unweighted draws from dp/dt ~ t^alpha on [100, 1e4] return alpha within 4 sigma."""
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(3)
    t = _draw_truncated_powerlaw(rng, alpha, 100.0, 1e4, 50_000)
    a, s = powerlaw_index_mle(t, np.ones_like(t), 100.0, 1e4)
    assert abs(a - alpha) < 4 * s, (alpha, a, s)
    assert 0 < s < 0.02


def test_powerlaw_index_mle_uses_the_weights():
    """Importance weights w ~ t^(alpha - alpha_draw) turn one draw into another index.

    This is the STROOPWAFEL situation: the sampled distribution is not the
    physical one, and an unweighted fit would return the sampling index.
    """
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(4)
    t = _draw_truncated_powerlaw(rng, -1.0, 100.0, 1e4, 200_000)
    a_w, s_w = powerlaw_index_mle(t, t**-1.0, 100.0, 1e4)
    a_u, _ = powerlaw_index_mle(t, np.ones_like(t), 100.0, 1e4)
    assert abs(a_w - (-2.0)) < 4 * s_w, a_w
    assert abs(a_u - (-1.0)) < 0.02, a_u


def test_powerlaw_index_mle_ignores_systems_outside_the_window():
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(5)
    t = _draw_truncated_powerlaw(rng, -1.5, 100.0, 1e4, 20_000)
    junk = np.array([1.0, 5.0, 2e4, 1e5])
    a0, _ = powerlaw_index_mle(t, np.ones_like(t), 100.0, 1e4)
    a1, _ = powerlaw_index_mle(np.r_[t, junk], np.ones(t.size + 4), 100.0, 1e4)
    assert a1 == pytest.approx(a0, abs=1e-12)


def test_powerlaw_index_mle_too_few_systems_returns_nan():
    from grb_rates import powerlaw_index_mle

    a, s = powerlaw_index_mle(np.array([150.0, 200.0, 5.0]), np.ones(3), 100.0, 1e4)
    assert np.isnan(a) and np.isnan(s)


def test_powerlaw_index_mle_rejects_bad_window():
    from grb_rates import powerlaw_index_mle

    with pytest.raises(ValueError):
        powerlaw_index_mle(np.ones(5), np.ones(5), 1e4, 100.0)


def test_powerlaw_index_mle_sandwich_error_matches_bootstrap_on_weighted_data():
    """With importance weights the sandwich error tracks a bootstrap over sampled units."""
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(11)
    t = _draw_truncated_powerlaw(rng, -1.0, 100.0, 1e4, 20_000)
    w = rng.lognormal(0.0, 1.0, t.size) * t**-0.3
    a, s = powerlaw_index_mle(t, w, 100.0, 1e4)
    boot = []
    for _ in range(300):
        i = rng.integers(0, t.size, t.size)
        boot.append(powerlaw_index_mle(t[i], w[i], 100.0, 1e4)[0])
    assert s == pytest.approx(np.std(boot), rel=0.15), (s, np.std(boot))


@pytest.mark.requires_compas
def test_cosmic_sf_mass_fraction_per_grid_point_sums_to_one_and_weights_high_z():
    """Levina TNG100-1 analytic fit, passed explicitly: fractions sum to 1, and the
    top cell carries far more than 1/53."""
    from grb_io import METALLICITY_GRID
    from grb_rates import (
        MSSFR_PARAMS_LEVINA26_TNG100,
        SFR_PARAMS_LEVINA26_TNG100,
        cosmic_sf_mass_fraction_per_grid_point,
    )

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    F = cosmic_sf_mass_fraction_per_grid_point(
        grid, (grid[0], grid[-1]), SFR_PARAMS_LEVINA26_TNG100, MSSFR_PARAMS_LEVINA26_TNG100
    )
    assert F.shape == grid.shape
    assert F.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(F >= 0)
    assert F[-1] == pytest.approx(0.232, abs=0.005)


# ─────────────────────────────────────────────────────────────────────
# Pracchia & Salafia (2026) Eq. 9 forward model; Section 3c.
# ─────────────────────────────────────────────────────────────────────
_Z_PS26 = np.linspace(0.0, 3.0, 61)


def test_ps26_powerlaw_shapes_match_module_rate_curve():
    """The grid helper reproduces pracchia_salafia_2026_Rz's Table 2 shapes."""
    from grb_rates import (
        madau_fragos_2017_sfr,
        pracchia_salafia_2026_powerlaw_shapes,
        pracchia_salafia_2026_Rz,
    )

    for row, a, t in (("ELF_powerlaw", 3.20, 0.03), ("QUSJ_powerlaw", 3.33, 0.04)):
        ref = pracchia_salafia_2026_Rz(_Z_PS26, row=row)["R_best"]
        got = pracchia_salafia_2026_powerlaw_shapes(_Z_PS26, [a], [t], sfr=madau_fragos_2017_sfr)[
            0, 0
        ]
        assert np.allclose(got, ref / ref[0], rtol=1e-3), row


def test_sfr_delay_convolution_of_power_law_sample_matches_parametric_shape():
    """A dense weighted sample of a power law convolves to the parametric shape."""
    from grb_rates import (
        madau_fragos_2017_sfr,
        pracchia_salafia_2026_powerlaw_shapes,
        sfr_delay_convolution_shape,
    )

    mf = madau_fragos_2017_sfr
    tau = np.logspace(np.log10(0.02), np.log10(14.0), 40_000)
    shape = sfr_delay_convolution_shape(_Z_PS26, tau, tau**-1.5 * np.gradient(tau), sfr=mf)
    ref = pracchia_salafia_2026_powerlaw_shapes(_Z_PS26, [1.5], [0.02], sfr=mf)[0, 0]
    assert np.allclose(shape, ref, rtol=2e-3)


@pytest.mark.parametrize(
    "alpha_tau, tau_min, tol", [(1.25, 0.022, 0.0), (2.0, 0.1, 0.0), (3.2, 0.03, 0.15)]
)
def test_fit_ps26_powerlaw_recovers_injected_dtd(alpha_tau, tau_min, tol):
    """Exact at the model indices; steep DTDs trade alpha_tau against tau_min."""
    from grb_rates import (
        fit_pracchia_salafia_2026_powerlaw,
        madau_fragos_2017_sfr,
        sfr_delay_convolution_shape,
    )

    mf = madau_fragos_2017_sfr
    tau = np.logspace(np.log10(tau_min), np.log10(14.0), 40_000)
    shape = sfr_delay_convolution_shape(_Z_PS26, tau, tau**-alpha_tau * np.gradient(tau), sfr=mf)
    r = fit_pracchia_salafia_2026_powerlaw(
        _Z_PS26,
        shape,
        np.round(np.arange(0.0, 5.0 + 1e-9, 0.05), 2),
        np.logspace(np.log10(0.005), 0.0, 121),
        sfr=mf,
    )
    assert abs(r["alpha_tau"] - alpha_tau) <= tol + 1e-9, r
    assert not r["at_tau_min_floor"]


def test_sfr_delay_convolution_rejects_sample_with_no_weight_at_z0():
    from grb_rates import madau_fragos_2017_sfr, sfr_delay_convolution_shape

    with pytest.raises(ValueError):
        sfr_delay_convolution_shape(
            _Z_PS26, np.array([20.0]), np.array([1.0]), sfr=madau_fragos_2017_sfr
        )


@pytest.mark.parametrize(
    "name",
    [
        "sfr_delay_convolution_shape",
        "merger_weighted_mean_delay_Gyr",
        "pracchia_salafia_2026_powerlaw_shapes",
        "fit_pracchia_salafia_2026_powerlaw",
    ],
)
def test_sfr_history_helpers_have_no_default_star_formation_history(name):
    """None of these may fall back to an analytic SFR: the caller names one."""
    import inspect

    import grb_rates

    p = inspect.signature(getattr(grb_rates, name)).parameters["sfr"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is inspect.Parameter.empty


def test_merger_weighted_mean_delay_constant_sfr_single_delay():
    """With one delay and a flat SFR every merger has that delay."""
    from grb_rates import merger_weighted_mean_delay_Gyr

    r = merger_weighted_mean_delay_Gyr(
        np.array([0.5]), np.array([1.0]), sfr=lambda z: np.ones_like(z)
    )
    assert r["at_z0"] == pytest.approx(0.5) and r["all_mergers"] == pytest.approx(0.5)


def test_merger_weighted_mean_delay_below_intrinsic_mean_for_long_tail():
    """Long delays cannot merge at high z, so the all-mergers mean sits below the
    intrinsic mean, while mergers at z = 0 favour the long delays."""
    from grb_rates import madau_fragos_2017_sfr, merger_weighted_mean_delay_Gyr

    tau = np.logspace(np.log10(0.02), np.log10(13.0), 4000)
    w = tau**-1.0 * np.gradient(tau)
    r = merger_weighted_mean_delay_Gyr(tau, w, sfr=madau_fragos_2017_sfr)
    intrinsic = np.average(tau, weights=w)
    assert r["all_mergers"] < intrinsic < r["at_z0"]


def test_cosmic_z_weights_scales_by_n_times_the_cell_share():
    from grb_rates import cosmic_z_weights

    grid = np.array([1e-4, 1e-3, 1e-2])
    F = np.array([0.2, 0.3, 0.5])
    w = np.array([1.0, 2.0, 4.0, 1.0])
    out = cosmic_z_weights(w, np.array([1e-4, 1e-3, 1e-2, 1e-2]), grid, F)
    np.testing.assert_allclose(out, w * np.array([0.6, 0.9, 1.5, 1.5]))
    # F = 1/N is the simulation's own weighting.
    np.testing.assert_allclose(
        cosmic_z_weights(w, np.array([1e-4, 1e-3, 1e-2, 1e-2]), grid, np.full(3, 1 / 3)), w
    )


@pytest.mark.parametrize("bad_Z", [5e-4, 0.05])
def test_cosmic_z_weights_rejects_a_metallicity_off_the_grid(bad_Z):
    from grb_rates import cosmic_z_weights

    grid = np.array([1e-4, 1e-3, 1e-2])
    with pytest.raises(ValueError, match="not on the grid"):
        cosmic_z_weights(np.ones(1), np.array([bad_Z]), grid, np.full(3, 1 / 3))


def test_cosmic_z_weights_rejects_mismatched_shares():
    from grb_rates import cosmic_z_weights

    with pytest.raises(ValueError, match="shape"):
        cosmic_z_weights(np.ones(1), np.array([1e-4]), np.array([1e-4, 1e-3]), np.ones(3) / 3)


def test_powerlaw_index_from_dpdt_peak_uses_dpdt_not_the_per_dex_maximum():
    """A flat per-dex curve has no per-dex maximum, but its dp/dt peaks at the low end."""
    from grb_rates import powerlaw_index_from_dpdt_peak

    x = np.logspace(1, 4, 301)
    t = np.logspace(1.0, 4.0, 2000)
    r = powerlaw_index_from_dpdt_peak(t, np.ones_like(t), x, np.ones_like(x), 1e4)
    assert r["t_peak"] == pytest.approx(10.0)
    assert r["w_frac"] == pytest.approx(1.0)
    # Uniform in log t is dp/dt ~ t^-1.
    assert r["alpha"] == pytest.approx(-1.0, abs=0.01)


def test_powerlaw_index_from_dpdt_peak_counts_the_weight_above_the_peak():
    from grb_rates import powerlaw_index_from_dpdt_peak

    x = np.logspace(1, 4, 301)
    density = np.where(x < 100.0, 0.0, 100.0 / x)
    density[np.argmin(np.abs(x - 100.0))] = 1.0
    t = np.array([50.0, 150.0, 300.0, 1000.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    r = powerlaw_index_from_dpdt_peak(t, w, x, density, 1e4)
    assert r["t_peak"] == pytest.approx(100.0, rel=0.02)
    assert r["w_frac"] == pytest.approx(0.75)


def _powerlaw_delays(rng, alpha, t_lo, t_hi, n):
    """Inverse-CDF draw of dp/dt ~ t^alpha on [t_lo, t_hi], including alpha = -1."""
    u = rng.random(n)
    if alpha == -1.0:
        return t_lo * (t_hi / t_lo) ** u
    q = alpha + 1.0
    return (t_lo**q + u * (t_hi**q - t_lo**q)) ** (1.0 / q)


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [-2.0, -1.5, -1.0, -0.7])
def test_powerlaw_index_mle_recovers_an_injected_slope_with_an_honest_error(alpha):
    """Importance-style weights: no bias, and the sandwich error matches the scatter."""
    from grb_rates import powerlaw_index_mle

    rng = np.random.default_rng(11)
    found, sigmas = [], []
    for _ in range(60):
        t = _powerlaw_delays(rng, alpha, 40.0, 14100.0, 20000)
        a, s = powerlaw_index_mle(t, rng.lognormal(0.0, 1.0, t.size), 40.0, 14100.0)
        found.append(a)
        sigmas.append(s)
    assert np.mean(found) == pytest.approx(alpha, abs=0.004)
    assert np.mean(sigmas) == pytest.approx(np.std(found), rel=0.35)


@pytest.mark.unit
@pytest.mark.parametrize("t0", [20.0, 40.0, 100.0, 300.0])
def test_peak_start_fit_is_unbiased_on_a_clean_rise(t0):
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_index_from_dpdt_peak

    rng = np.random.default_rng(3)
    t = _powerlaw_delays(rng, -1.2, t0, 14100.0, 200000)
    w = np.ones(t.size)
    x, p = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    fit = powerlaw_index_from_dpdt_peak(t, w, x, p, 14100.0)
    assert fit["alpha"] == pytest.approx(-1.2, abs=0.01)
    # The kernel puts the maximum just above the sharp rise.
    assert t0 <= fit["t_peak"] <= 1.25 * t0


@pytest.mark.unit
def test_peak_start_fit_is_pulled_by_an_early_bump_and_a_fixed_start_is_not():
    """A bump below the tail moves the start onto it, so the index stops describing the tail."""
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_index_from_dpdt_peak, powerlaw_index_mle

    rng = np.random.default_rng(11)
    n, n_bump = 200000, 120000
    t = np.r_[
        _powerlaw_delays(rng, -1.0, 40.0, 14100.0, n - n_bump),
        10 ** rng.normal(np.log10(20.0), 0.12, n_bump),
    ]
    t = t[(t >= 3.0) & (t <= 14100.0)]
    w = np.ones(t.size)
    x, p = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    fit = powerlaw_index_from_dpdt_peak(t, w, x, p, 14100.0)
    assert fit["t_peak"] < 25.0
    assert fit["alpha"] < -1.25
    assert powerlaw_index_mle(t, w, 100.0, 14100.0)[0] == pytest.approx(-1.0, abs=0.02)


def _loglog_by_hand(t, w, lo, hi, bin_dex=0.1):
    """The same line from np.polyfit, without grb_rates."""
    n = max(int(round(np.log10(hi / lo) / bin_dex)), 3)
    e = np.geomspace(lo, hi, n + 1)
    h = np.histogram(t, e, weights=w)[0]
    k = h > 0
    return np.polyfit(
        np.log10(np.sqrt(e[:-1] * e[1:]))[k], np.log10(h[k] / np.diff(e)[k] / w.sum()), 1
    )


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [-2.0, -1.5, -1.0, -0.7])
def test_powerlaw_index_loglog_recovers_an_injected_slope(alpha):
    from grb_rates import powerlaw_index_loglog

    rng = np.random.default_rng(5)
    t = _powerlaw_delays(rng, alpha, 40.0, 14100.0, 200000)
    fit = powerlaw_index_loglog(t, np.ones(t.size), 40.0, 14100.0)
    assert fit["alpha"] == pytest.approx(alpha, abs=0.01)
    assert fit["n_empty"] == 0
    assert fit["rms_dex"] < 0.05


@pytest.mark.unit
def test_powerlaw_index_loglog_matches_polyfit_and_recovers_the_normalisation():
    from grb_rates import powerlaw_index_loglog

    rng = np.random.default_rng(6)
    t = _powerlaw_delays(rng, -1.3, 40.0, 14100.0, 300000)
    w = rng.lognormal(0.0, 1.0, t.size)
    fit = powerlaw_index_loglog(t, w, 40.0, 14100.0)
    slope, intercept = _loglog_by_hand(t, w, 40.0, 14100.0)
    assert fit["alpha"] == pytest.approx(slope, abs=1e-10)
    assert fit["log10_norm"] == pytest.approx(intercept, abs=1e-10)
    # The line is the density: the truncated power law's own normalisation.
    q = -0.3
    assert 10 ** fit["log10_norm"] == pytest.approx(q / (14100.0**q - 40.0**q), rel=0.05)


@pytest.mark.unit
def test_powerlaw_index_loglog_error_matches_the_scatter_and_a_bootstrap():
    from grb_rates import powerlaw_index_loglog

    rng = np.random.default_rng(7)
    fits = [
        powerlaw_index_loglog(
            _powerlaw_delays(rng, -1.2, 40.0, 14100.0, 20000),
            rng.lognormal(0.0, 1.0, 20000),
            40.0,
            14100.0,
        )
        for _ in range(80)
    ]
    scatter = np.std([f["alpha"] for f in fits])
    assert np.mean([f["sigma"] for f in fits]) == pytest.approx(scatter, rel=0.3)

    t = _powerlaw_delays(rng, -1.2, 40.0, 14100.0, 20000)
    w = rng.lognormal(0.0, 1.0, t.size)
    boots = []
    for _ in range(80):
        j = rng.integers(0, t.size, t.size)
        boots.append(powerlaw_index_loglog(t[j], w[j], 40.0, 14100.0)["alpha"])
    assert powerlaw_index_loglog(t, w, 40.0, 14100.0)["sigma"] == pytest.approx(
        np.std(boots), rel=0.3
    )


@pytest.mark.unit
def test_powerlaw_index_loglog_does_not_depend_on_the_weight_scale_or_the_bin_width():
    from grb_rates import powerlaw_index_loglog

    rng = np.random.default_rng(8)
    t = _powerlaw_delays(rng, -1.1, 40.0, 14100.0, 400000)
    w = np.ones(t.size)
    base = powerlaw_index_loglog(t, w, 40.0, 14100.0)
    scaled = powerlaw_index_loglog(t, 7.0 * w, 40.0, 14100.0)
    assert scaled["alpha"] == pytest.approx(base["alpha"], abs=1e-12)
    assert scaled["log10_norm"] == pytest.approx(base["log10_norm"], abs=1e-12)
    for dex in (0.05, 0.2):
        assert powerlaw_index_loglog(t, w, 40.0, 14100.0, bin_dex=dex)["alpha"] == pytest.approx(
            base["alpha"], abs=0.005
        )


@pytest.mark.unit
def test_powerlaw_index_loglog_counts_a_system_on_the_upper_edge_and_ignores_those_outside():
    from grb_rates import powerlaw_index_loglog

    rng = np.random.default_rng(9)
    t = _powerlaw_delays(rng, -1.0, 40.0, 14100.0, 50000)
    w = np.ones(t.size)
    base = powerlaw_index_loglog(t, w, 40.0, 14100.0)["alpha"]
    outside = np.r_[t, 1.0, 20000.0]
    assert powerlaw_index_loglog(outside, np.ones(outside.size), 40.0, 14100.0)[
        "alpha"
    ] == pytest.approx(base, abs=1e-10)
    edge = np.r_[t, 14100.0]
    assert powerlaw_index_loglog(edge, np.ones(edge.size), 40.0, 14100.0)["alpha"] != base


@pytest.mark.unit
def test_powerlaw_index_loglog_edge_cases():
    from grb_rates import powerlaw_index_loglog

    with pytest.raises(ValueError):
        powerlaw_index_loglog([1.0], [1.0], 10.0, 5.0)
    with pytest.raises(ValueError):
        powerlaw_index_loglog([1.0], [1.0], 0.0, 5.0)
    with pytest.raises(ValueError):
        powerlaw_index_loglog([1.0], [1.0], 1.0, 5.0, bin_dex=0.0)
    # Fewer than three bins holding weight has no line.
    few = powerlaw_index_loglog([45.0, 46.0, 5000.0], [1.0, 1.0, 1.0], 40.0, 14100.0)
    assert np.isnan(few["alpha"]) and np.isnan(few["sigma"]) and few["n_empty"] == few["n_bins"] - 2
    assert np.isnan(powerlaw_index_loglog(np.array([]), np.array([]), 40.0, 14100.0)["alpha"])
    # Empty bins are dropped and counted, and a very sparse steep tail flattens.
    rng = np.random.default_rng(10)
    fits = [
        powerlaw_index_loglog(t, np.ones(t.size), 46.0, 14100.0)
        for t in (_powerlaw_delays(rng, -2.0, 46.0, 14100.0, 500) for _ in range(300))
    ]
    assert np.mean([f["n_empty"] for f in fits]) > 1.0
    assert np.mean([f["alpha"] for f in fits]) == pytest.approx(-1.93, abs=0.015)


@pytest.mark.unit
def test_powerlaw_loglog_from_dpdt_peak_starts_at_the_maximum_and_is_unbiased():
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_loglog_from_dpdt_peak

    rng = np.random.default_rng(11)
    t = _powerlaw_delays(rng, -1.2, 40.0, 14100.0, 200000)
    w = np.ones(t.size)
    x, p = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    fit = powerlaw_loglog_from_dpdt_peak(t, w, x, p, 14100.0)
    assert fit["t_peak"] == pytest.approx(x[np.argmax(p / x)])
    assert 40.0 <= fit["t_peak"] <= 50.0
    assert fit["alpha"] == pytest.approx(-1.2, abs=0.01)
    assert fit["w_frac"] == pytest.approx(w[t >= fit["t_peak"]].sum() / w.sum())


@pytest.mark.unit
def test_powerlaw_indices_in_windows_recovers_each_slope_of_a_broken_law():
    from grb_rates import DTD_INDEX_WINDOWS_MYR, powerlaw_indices_in_windows

    rng = np.random.default_rng(21)
    (lo, mid), (_, hi) = DTD_INDEX_WINDOWS_MYR
    # Equal weight on either side of the break: each window holds its own power law.
    t = np.r_[
        _powerlaw_delays(rng, -0.8, lo, mid, 200000), _powerlaw_delays(rng, -1.6, mid, hi, 200000)
    ]
    w = rng.lognormal(0.0, 1.0, t.size)
    fits = powerlaw_indices_in_windows(t, w)
    assert [f["alpha"] for f in fits] == pytest.approx([-0.8, -1.6], abs=0.02)
    assert [f["alpha_loglog"] for f in fits] == pytest.approx([-0.8, -1.6], abs=0.02)
    assert sum(f["w_frac"] for f in fits) == pytest.approx(1.0, abs=1e-6)
    assert sum(f["n"] for f in fits) == t.size
    assert all(f["ess"] < f["n"] for f in fits), "lognormal weights lower the effective sample"


@pytest.mark.unit
def test_powerlaw_indices_in_windows_sigma_matches_a_bootstrap():
    from grb_rates import powerlaw_indices_in_windows

    rng = np.random.default_rng(22)
    t = _powerlaw_delays(rng, -1.2, 100.0, 14100.0, 20000)
    w = rng.lognormal(0.0, 1.0, t.size)
    fits = powerlaw_indices_in_windows(t, w)
    boots = []
    for _ in range(120):
        j = rng.integers(0, t.size, t.size)
        boots.append([f["alpha"] for f in powerlaw_indices_in_windows(t[j], w[j])])
    assert [f["sigma"] for f in fits] == pytest.approx(np.std(boots, axis=0), rel=0.3)


@pytest.mark.unit
def test_powerlaw_indices_in_windows_ignores_a_change_outside_the_windows():
    from grb_rates import powerlaw_indices_in_windows

    rng = np.random.default_rng(23)
    t = _powerlaw_delays(rng, -1.2, 100.0, 14100.0, 5000)
    w = np.ones(t.size)
    base = powerlaw_indices_in_windows(t, w)
    # A peak moved around below the window cannot move a fixed-window index.
    more = powerlaw_indices_in_windows(np.r_[t, np.full(2000, 40.0)], np.r_[w, np.ones(2000)])
    assert [f["alpha"] for f in more] == pytest.approx([f["alpha"] for f in base], abs=1e-12)
    assert more[0]["w_frac"] < base[0]["w_frac"]


@pytest.mark.unit
def test_powerlaw_indices_in_windows_empty_and_sparse_windows_are_nan():
    from grb_rates import powerlaw_indices_in_windows

    empty = powerlaw_indices_in_windows(np.array([]), np.array([]))
    assert all(
        np.isnan(f["alpha"]) and f["n"] == 0 and f["ess"] == 0.0 and np.isnan(f["w_frac"])
        for f in empty
    )
    sparse = powerlaw_indices_in_windows(np.array([200.0, 300.0]), np.ones(2))
    assert np.isnan(sparse[0]["alpha"]) and sparse[0]["n"] == 2 and sparse[1]["n"] == 0


def _capped_mixture_delays(rng, alpha, f_expl, n, lo=1e3, hi=14100.0, mu=0.6, sd=0.4):
    """STROOPWAFEL's form: draws from the target and from a narrow target region, w = pi/Q."""
    from scipy.stats import norm

    span = np.log(hi / lo)
    n_expl = rng.binomial(n, f_expl)
    b = alpha + 1.0
    y_expl = np.log(1.0 + rng.random(n_expl) * np.expm1(b * span)) / b
    y_adapt = rng.normal(mu, sd, 4 * n)
    y_adapt = y_adapt[(y_adapt >= 0.0) & (y_adapt <= span)][: n - n_expl]
    y = np.r_[y_expl, y_adapt]
    target = b * np.exp(b * y) / np.expm1(b * span)
    norm_a = norm.cdf((span - mu) / sd) - norm.cdf(-mu / sd)
    w = target / (f_expl * target + (1.0 - f_expl) * norm.pdf(y, mu, sd) / norm_a)
    return lo * np.exp(y), w


@pytest.mark.unit
@pytest.mark.parametrize("f_expl, ess_low, ess_high", [(0.05, 100.0, 260.0), (0.1, 180.0, 360.0)])
def test_mle_error_stays_calibrated_for_capped_mixture_weights(f_expl, ess_low, ess_high):
    """Weights capped at 1/f, a bulk with a high-weight group, at the sparsest sizes drawn."""
    from grb_rates import kish_effective_sample_size, powerlaw_index_mle

    rng = np.random.default_rng(41)
    alpha = -1.5
    fits, ess = [], []
    for _ in range(300):
        t, w = _capped_mixture_delays(rng, alpha, f_expl, 771)
        assert w.max() <= 1.0 / f_expl + 1e-9
        fits.append(powerlaw_index_mle(t, w, 1e3, 14100.0))
        ess.append(kish_effective_sample_size(w))
    fits = np.array(fits)
    assert ess_low < np.median(ess) < ess_high
    assert abs(fits[:, 0].mean() - alpha) < 0.03, "unbiased"
    assert fits[:, 1].mean() == pytest.approx(fits[:, 0].std(), rel=0.2), (
        "sigma matches the scatter"
    )
    assert 0.6 < np.mean(np.abs(fits[:, 0] - alpha) < fits[:, 1]) < 0.76


@pytest.mark.unit
def test_powerlaw_index_from_dpdt_peak_reports_the_effective_sample_of_its_fit_range():
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import kish_effective_sample_size, powerlaw_index_from_dpdt_peak

    rng = np.random.default_rng(42)
    t = _powerlaw_delays(rng, -1.2, 40.0, 14100.0, 20000)
    w = rng.lognormal(0.0, 1.0, t.size)
    x, p = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    fit = powerlaw_index_from_dpdt_peak(t, w, x, p, 14100.0)
    assert fit["ess"] == pytest.approx(kish_effective_sample_size(w[t >= fit["t_peak"]]))
    assert fit["ess"] < t.size
