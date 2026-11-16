"""Behaviour and edge-case tests for ``grb_rates``.

Complements ``tests/unit/test_rates.py`` (compute_merger_rate /
detected_rate / calibrate_mean_mass_evolved / Wanderman-Piran /
Kroupa / Kish / beaming round-trips),
``tests/unit/test_phase4_helpers.py`` (marginalize_bh_spin /
observed_frame_rate / compute_eos_sensitivity / beamed_class_comparison),
``tests/unit/test_beaming.py`` (beaming + CLASS_THETA_J),
``tests/sections/test_section_05_metallicity_efficiency.py``
(formation_efficiency real-data), and the literature-anchor block in
``tests/anchors/test_literature_anchors.py``.

This file fills the gaps: the legacy ``marginalize`` helper,
``apply_bhns_misalignment``, ``frac4``, ``rate_label``,
``mcrit_sweep``, edge cases of the FCI wrappers, default behaviour of
``beamed_class_comparison``, and schema integrity of the two
published reference dicts (`OBSERVED_SGRB_RATES`,
`OBSERVED_RATES_BY_CLASS`).

References cited inline per test: Webbink (1984) ApJ 277, 355 (CE
energy formalism); Hurley et al. (2002) MNRAS 329, 897 (CE stability);
Levina et al. (2026) arXiv:2601.20202 (TNG MSSFR / SFR fits);
Broekgaarden et al. (2021) arXiv:2103.02608 (alpha_CE per model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# apply_bhns_misalignment
# ---------------------------------------------------------------------------
def test_apply_bhns_misalignment_default_factor_matches_grb_physics_constant():
    """``apply_bhns_misalignment`` defaults to ``MISALIGNMENT_SYSTEMATIC_FACTOR``."""
    from grb_physics import MISALIGNMENT_SYSTEMATIC_FACTOR
    from grb_rates import apply_bhns_misalignment

    rate = 10.0
    assert apply_bhns_misalignment(rate) == pytest.approx(
        rate * MISALIGNMENT_SYSTEMATIC_FACTOR, rel=1e-12
    )
    rate_arr = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        apply_bhns_misalignment(rate_arr),
        rate_arr * MISALIGNMENT_SYSTEMATIC_FACTOR,
        rtol=1e-12,
    )


def test_apply_bhns_misalignment_custom_factor_overrides_default():
    """Explicit ``factor=`` kwarg overrides the default and scales linearly."""
    from grb_rates import apply_bhns_misalignment

    rate = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        apply_bhns_misalignment(rate, factor=0.3),
        rate * 0.3,
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# rate_label
# ---------------------------------------------------------------------------
def test_rate_label_integer_format_for_values_above_one():
    """``rate_label(val)`` uses thousand-separator integer format when ``val >= 1``."""
    from grb_rates import rate_label

    assert rate_label(123.4) == "123"
    # Use a non-half value to avoid banker's rounding (Python's :,.0f
    # rounds 1234.5 to 1,234, not 1,235).
    assert rate_label(1234.7) == "1,235"


def test_rate_label_two_decimal_format_for_values_below_one():
    """``rate_label(val)`` uses two-decimal format when ``val < 1``."""
    from grb_rates import rate_label

    assert rate_label(0.05) == "0.05"
    assert rate_label(0.5) == "0.50"


def test_rate_label_boundary_at_one_uses_integer_format():
    """At exactly ``val == 1.0`` the ``>=`` branch fires and gives integer format."""
    from grb_rates import rate_label

    assert rate_label(1.0) == "1"


# ---------------------------------------------------------------------------
# mcrit_sweep
# ---------------------------------------------------------------------------
def _mcrit_sweep_inputs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    m_tot = rng.uniform(2.0, 3.5, size=n)
    q = rng.uniform(1.0, 1.5, size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    return m_tot, q, w


# ---------------------------------------------------------------------------
# metallicity_prior_mass_fraction
# ---------------------------------------------------------------------------
def test_metallicity_prior_mass_fraction_normalizes_and_preserves_order():
    """``f_i`` sums to 1, follows the input ordering, and is positive."""
    from grb_rates import metallicity_prior_mass_fraction

    grid = np.geomspace(1e-4, 0.03, 53)
    f = metallicity_prior_mass_fraction(grid)
    assert f.shape == grid.shape
    assert np.all(f > 0.0)
    assert f.sum() == pytest.approx(1.0, rel=1e-12)

    # Reversing the input reverses the output (no implicit sort leak).
    f_rev = metallicity_prior_mass_fraction(grid[::-1])
    np.testing.assert_allclose(f_rev[::-1], f, rtol=1e-12)


def test_metallicity_prior_mass_fraction_is_flat_including_the_edges():
    """Every grid point carries the same star-forming mass, edges included.

    Broekgaarden+ 2021 Table 1 samples the same ~10^6 binaries at each grid
    metallicity, so f_i = 1/N everywhere.  The edges are the discriminating
    case: a cell-width convention would hand them half the mass of an
    interior point and inflate eta there by a factor two.
    """
    from grb_rates import metallicity_prior_mass_fraction

    n = 11
    f = metallicity_prior_mass_fraction(np.geomspace(1e-4, 1e-1, n))
    np.testing.assert_allclose(f, 1.0 / n, rtol=1e-12)


def test_metallicity_prior_mass_fraction_is_insensitive_to_rounded_grid_values():
    """Rounding the published grid must not move f_i.

    The stored COMPAS grid is rounded to two significant figures at the
    low-Z end, which makes its apparent ln Z cell widths jitter by a factor
    2.54.  Equal mass per point is a statement about the run configuration,
    so it cannot depend on that rounding.
    """
    from grb_rates import metallicity_prior_mass_fraction

    design = np.geomspace(1e-4, 0.03, 53)
    rounded = np.array([float(f"{z:.2g}") for z in design])
    np.testing.assert_allclose(
        metallicity_prior_mass_fraction(rounded),
        metallicity_prior_mass_fraction(design),
        rtol=1e-12,
    )


def test_metallicity_prior_mass_fraction_rejects_bad_grids():
    """Empty, non-positive, and non-log-uniform grids raise ``ValueError``."""
    from grb_rates import metallicity_prior_mass_fraction

    with pytest.raises(ValueError):
        metallicity_prior_mass_fraction(np.array([]))
    with pytest.raises(ValueError):
        metallicity_prior_mass_fraction(np.array([0.0, 1e-3, 1e-2]))
    # Equal mass per point is only the right convention on the uniform-in-log
    # design grid the simulation used.
    with pytest.raises(ValueError, match="uniform in log"):
        metallicity_prior_mass_fraction(np.array([1e-4, 2e-4, 3e-4, 0.03]))


# ---------------------------------------------------------------------------
# per_system_rate_weights edge cases
# ---------------------------------------------------------------------------
def test_per_system_rate_weights_empty_input_returns_length_zero_array():
    """``per_system_rate_weights`` short-circuits on empty input.

    The early return prevents an empty-array NaN from leaking into
    rate computations downstream.
    """
    from grb_rates import per_system_rate_weights

    out = per_system_rate_weights(
        z_target=0.5,
        redshifts=np.linspace(0, 5, 10),
        times=np.linspace(13700, 100, 10),
        time_first_SF=100.0,
        n_formed=np.ones(10),
        p_draw=0.1,
        dPdlogZ=np.zeros((10, 1)),
        metallicities=np.array([0.01]),
        COMPAS_Z=np.array([]),
        COMPAS_delay_times=np.array([]),
        COMPAS_weights=np.array([]),
    )
    assert out.shape == (0,)


def test_per_system_rate_weights_all_out_of_range_returns_zeros():
    """When every binary's ``z_form`` predates star formation, every weight
    is zero and the output shape matches the input.

    Setting all delay times above the time-grid range puts every
    ``t_form = t_merge - delay`` below ``time_first_SF``, so the
    ``valid`` mask is empty and the routine returns its zero
    pre-allocation.
    """
    from grb_rates import per_system_rate_weights

    redshifts = np.linspace(0.0, 5.0, 100)
    times = np.linspace(13700.0, 100.0, 100)
    time_first_SF = 13000.0
    delays = np.full(4, 1e6)  # delays much larger than any t_merge
    out = per_system_rate_weights(
        z_target=0.5,
        redshifts=redshifts,
        times=times,
        time_first_SF=time_first_SF,
        n_formed=np.ones_like(redshifts),
        p_draw=0.1,
        dPdlogZ=np.ones((len(redshifts), 1)),
        metallicities=np.array([0.01]),
        COMPAS_Z=np.full(4, 0.01),
        COMPAS_delay_times=delays,
        COMPAS_weights=np.ones(4),
    )
    assert out.shape == (4,)
    np.testing.assert_array_equal(out, np.zeros(4))


def test_pracchia_salafia_2026_Rz_shape_preserved_for_array_input():
    """Length-N array input returns length-N arrays for the three bands."""
    from grb_rates import pracchia_salafia_2026_Rz

    z = np.linspace(0.0, 3.0, 10)
    out = pracchia_salafia_2026_Rz(z, row="ELF_powerlaw")
    for key in ("R_best", "R_rate_lo", "R_rate_hi"):
        assert out[key].shape == z.shape
        assert np.all(np.isfinite(out[key]))
        assert np.all(out[key] >= 0.0)
    # 90 percent CR ordering: rate_lo <= R_best <= rate_hi at every z.
    assert np.all(out["R_rate_lo"] <= out["R_best"])
    assert np.all(out["R_best"] <= out["R_rate_hi"])


# ---------------------------------------------------------------------------
# formation_efficiency_binned
# ---------------------------------------------------------------------------
def _binned_inputs(n_sys=20000, seed=0):
    grid = np.geomspace(1e-4, 0.03, 53)
    rng = np.random.default_rng(seed)
    Z = rng.choice(grid, size=n_sys)
    w = rng.exponential(size=n_sys)
    return grid, Z, w


def test_formation_efficiency_binned_is_additive_over_disjoint_masks():
    """Class curves sum to the total bin by bin (one shared denominator)."""
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    a = np.arange(Z.size) % 3 == 0
    masks = {"a": a, "b": ~a}
    res = formation_efficiency_binned(grid, Z, w, masks, mean_mass_evolved=1e9, n_bins=15)
    np.testing.assert_allclose(res["eta"]["a"] + res["eta"]["b"], res["eta"]["total"], rtol=1e-12)


def test_formation_efficiency_binned_is_independent_of_the_bin_count():
    """eta is intensive: pooling more grid points per bin must not move it.

    A denominator that did not pool alongside the numerator would scale with
    the number of native points in each coarse bin.
    """
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    # One system per grid point per unit weight makes eta flat, so the two
    # binnings are directly comparable without interpolating.
    Z_flat = np.repeat(grid, 40)
    w_flat = np.ones(Z_flat.size)
    a = formation_efficiency_binned(grid, Z_flat, w_flat, mean_mass_evolved=1e9, n_bins=10)
    b = formation_efficiency_binned(grid, Z_flat, w_flat, mean_mass_evolved=1e9, n_bins=53)
    np.testing.assert_allclose(a["eta"]["total"].mean(), b["eta"]["total"].mean(), rtol=1e-12)


def test_formation_efficiency_binned_gates_on_count_and_ess_only():
    """``ok`` is the precision gate; ``Z_cut`` flags and never rejects.

    Keeping the two separate is what lets a caller draw the artefact range
    rather than crop it, so a regression that folds ``Z_cut`` back into ``ok``
    would silently delete a fifth of the BNS sample from the figure again.
    """
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    kw = dict(mean_mass_evolved=1e9, n_bins=15)

    open_gate = formation_efficiency_binned(grid, Z, w, n_min=0, ess_min=0.0, **kw)
    assert open_gate["ok"]["total"].all()
    assert not open_gate["artifact"].any(), "no Z_cut given, so nothing is flagged"

    assert not formation_efficiency_binned(grid, Z, w, ess_min=1e12, **kw)["ok"]["total"].any()

    cut = formation_efficiency_binned(grid, Z, w, Z_cut=0.0105, n_min=0, ess_min=0.0, **kw)
    np.testing.assert_array_equal(cut["artifact"], cut["Z_hi"] >= 0.0105)
    assert cut["ok"]["total"].all(), "Z_cut must not touch the precision gate"


def test_formation_efficiency_binned_error_is_the_weighted_poisson_sigma():
    """``eta_err`` is sqrt(sum w^2)/M_SF, so eta/eta_err is sqrt(Kish ESS)."""
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    res = formation_efficiency_binned(grid, Z, w, mean_mass_evolved=1e9, n_bins=15)
    eta, err, ess = (res[k]["total"] for k in ("eta", "eta_err", "ess"))
    live = eta > 0
    np.testing.assert_allclose(eta[live] / err[live], np.sqrt(ess[live]), rtol=1e-12)


def test_formation_efficiency_binned_poisson_bars_stay_above_zero():
    """The asymmetric bars never reach the axis, and converge to ``eta_err``.

    A log ordinate cannot draw the lower half of a symmetric +/- 100 per
    cent bar, which is what sqrt(sum w^2) gives a bin holding one system.
    The Poisson pair has to stay strictly inside (0, eta) on the low side
    while still collapsing onto the Gaussian sigma once a bin is well
    populated.
    """
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    res = formation_efficiency_binned(grid, Z, w, mean_mass_evolved=1e9, n_bins=15)
    eta, err, lo, hi, ess = (
        res[k]["total"] for k in ("eta", "eta_err", "eta_err_lo", "eta_err_hi", "ess")
    )
    live = eta > 0
    assert (lo[live] < eta[live]).all(), "a bar foot would land on or below zero"
    assert (lo[live] > 0).all() and (hi[live] > 0).all()
    assert (hi[live] >= lo[live]).all(), "Poisson bars are skewed upward"
    # Well-populated bins: both halves agree with sqrt(sum w^2) to a few
    # per cent, so the change is a small-N refinement and not a rescaling.
    fat = live & (ess > 100)
    assert fat.any()
    np.testing.assert_allclose(lo[fat], err[fat], rtol=0.05)
    np.testing.assert_allclose(hi[fat], err[fat], rtol=0.05)

    # A single-system bin is the case that motivated the change.
    one = np.array([grid[0]])
    thin = formation_efficiency_binned(
        grid,
        np.concatenate([Z, one]),
        np.concatenate([w, [w[0]]]),
        {"one": np.concatenate([np.zeros(Z.size, bool), [True]])},
        mean_mass_evolved=1e9,
        n_bins=15,
    )
    k = np.argmax(thin["n_raw"]["one"] == 1)
    assert thin["n_raw"]["one"][k] == 1
    assert 0.0 < thin["eta"]["one"][k] - thin["eta_err_lo"]["one"][k]
    assert thin["eta_err_hi"]["one"][k] > thin["eta_err_lo"]["one"][k]


def test_formation_efficiency_binned_upper_limit_marks_the_empty_bins():
    """``eta_ul`` is finite exactly where a subset has no systems at all.

    An empty bin is a stronger statement than an imprecise one, and a log
    ordinate cannot draw the zero, so it is returned as a Gehrels (1986)
    one-sigma bound instead of being indistinguishable from missing data.
    """
    from grb_rates import GEHRELS86_UL_ZERO_COUNTS, formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    low = Z < np.median(Z)
    res = formation_efficiency_binned(grid, Z, w, {"low": low}, mean_mass_evolved=1e9, n_bins=15)
    n, ul, eta = (res[k]["low"] for k in ("n_raw", "eta_ul", "eta"))
    np.testing.assert_array_equal(np.isfinite(ul), n == 0)
    assert (n == 0).any(), "the split has to leave at least one empty bin to test"
    np.testing.assert_array_equal(eta[n == 0], 0.0)
    assert (ul[n == 0] > 0).all()
    assert GEHRELS86_UL_ZERO_COUNTS == pytest.approx(1.841)


def test_formation_efficiency_binned_states_are_a_partition():
    """Every bin of every curve is drawn, imprecise, or empty; never nothing."""
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs()
    a = np.arange(Z.size) % 7 == 0
    res = formation_efficiency_binned(
        grid, Z, w, {"a": a, "b": ~a}, mean_mass_evolved=1e9, n_bins=15
    )
    for key in ("total", "a", "b"):
        ok, n = res["ok"][key], res["n_raw"][key]
        drawn, thin, empty = ok & (n > 0), (~ok) & (n > 0), n == 0
        assert (drawn.astype(int) + thin + empty == 1).all(), key


def test_formation_efficiency_binned_rejects_off_grid_metallicities():
    """A system off the grid raises instead of vanishing from the numerator."""
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs(n_sys=100)
    Z[0] = 0.00013  # between two grid points
    with pytest.raises(ValueError, match="not on the supplied grid"):
        formation_efficiency_binned(grid, Z, w, mean_mass_evolved=1e9)


def test_formation_efficiency_binned_requires_mean_mass_evolved():
    """The normalisation is mandatory, as in ``formation_efficiency``."""
    from grb_rates import formation_efficiency_binned

    grid, Z, w = _binned_inputs(n_sys=100)
    with pytest.raises(ValueError, match="mean_mass_evolved"):
        formation_efficiency_binned(grid, Z, w)


# ---------------------------------------------------------------------------
# Sanity-keep: pandas import is used inside beamed_class_comparison; the
# top-level import here guards against a refactor that drops pandas.
# ---------------------------------------------------------------------------
def _pandas_import_guard():  # pragma: no cover
    _ = pd.DataFrame
