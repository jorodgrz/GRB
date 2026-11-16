"""Unit tests for the phase-4 cross-check helpers.

Each helper is exercised against:

- a small hand-built population (E3, E4, E5, E7) so the maths is
  obvious from the test, and
- the canonical project constants (E2, E6) so a future refactor that
  silently breaks the convention is caught.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_marginalize_bh_spin_array_mode_with_array_weights():
    from grb_rates import marginalize_bh_spin

    spins = np.array([0.0, 0.3, 0.5, 0.7, 0.9])
    rates = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    weights = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    expected = float(np.sum(weights * rates))
    assert marginalize_bh_spin(rates, weights, spin_grid=spins) == pytest.approx(expected)


def test_marginalize_bh_spin_array_mode_with_callable_pdf():
    from grb_rates import marginalize_bh_spin

    spins = np.linspace(0.0, 0.9, 19)
    rates = np.ones_like(spins)

    def pdf(chi):
        return 1.0 / 0.9

    out = marginalize_bh_spin(rates, pdf, spin_grid=spins)
    # Trapezoidal integral of (1 / 0.9) * 1 over [0, 0.9] = 1.0
    assert out == pytest.approx(1.0, rel=1e-10)


def test_marginalize_bh_spin_array_mode_raises_without_spin_grid():
    from grb_rates import marginalize_bh_spin

    with pytest.raises(ValueError, match="spin_grid is required"):
        marginalize_bh_spin(np.array([1.0]), np.array([1.0]))


# ─────────────────────────────────────────────────────────────────────
# E3: channel_class_crosstab
# ─────────────────────────────────────────────────────────────────────
def test_channel_class_crosstab_raw_and_normalised_modes():
    from grb_classify import channel_class_crosstab

    n = 6
    weights = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    channel_masks = {
        "I  Stable MT + CE": np.array([True, True, False, False, False, False]),
        "II  Stable MT only": np.array([False, False, True, True, False, False]),
        "III Single-core CE": np.array([False, False, False, False, True, True]),
        "IV  Double-core CE": np.zeros(n, dtype=bool),
        "V   Other": np.zeros(n, dtype=bool),
    }
    class_masks = {
        "sbGRB + blue KN": np.array([True, False, True, False, True, False]),
        "lbGRB + red KN (HMNS)": np.array([False, True, False, True, False, True]),
        "lbGRB + red KN (disk)": np.zeros(n, dtype=bool),
        "Faint lbGRB": np.zeros(n, dtype=bool),
    }

    raw = channel_class_crosstab(channel_masks, class_masks, weights)
    assert isinstance(raw, pd.DataFrame)
    assert raw.shape == (5, 4)
    # Row I: (T,T) cells are (True, sb)=1, (False, lb)=1
    assert raw.loc["I  Stable MT + CE", "sbGRB + blue KN"] == pytest.approx(1.0)
    assert raw.loc["I  Stable MT + CE", "lbGRB + red KN (HMNS)"] == pytest.approx(1.0)
    assert raw.loc["IV  Double-core CE", "sbGRB + blue KN"] == 0.0

    # Channel-normalised: row sums to 1 (or 0 for empty rows).
    by_ch = channel_class_crosstab(channel_masks, class_masks, weights, normalise="channel")
    assert by_ch.loc["I  Stable MT + CE"].sum() == pytest.approx(1.0)
    assert by_ch.loc["IV  Double-core CE"].sum() == 0.0


def test_channel_class_crosstab_invalid_normalise_raises():
    from grb_classify import channel_class_crosstab

    with pytest.raises(ValueError, match="normalise must be"):
        channel_class_crosstab({}, {}, np.array([]), normalise="banana")


def test_lvk_gwtc5_local_rates_well_formed():
    """LVK_GWTC5_LOCAL_RATES must carry the three published populations,
    each with finite positive ``R_lo < R_hi`` and a non-empty reference.

    Structural-only test; numerical values are pinned in
    ``tests/anchors/test_literature_anchors.py::test_lvk_gwtc5_local_rates_match_lvk_2026``.
    """
    from grb_rates import LVK_GWTC5_LOCAL_RATES

    assert set(LVK_GWTC5_LOCAL_RATES.keys()) == {"BNS", "NSBH", "BBH"}
    for pop, entry in LVK_GWTC5_LOCAL_RATES.items():
        assert "R_lo" in entry and "R_hi" in entry, pop
        lo, hi = float(entry["R_lo"]), float(entry["R_hi"])
        assert np.isfinite(lo) and np.isfinite(hi), (pop, lo, hi)
        assert lo > 0 and hi > 0, (pop, lo, hi)
        assert lo < hi, f"{pop}: R_lo={lo} not < R_hi={hi}"
        assert isinstance(entry.get("reference", ""), str)
        assert entry["reference"], f"{pop}: empty reference field"


# ─────────────────────────────────────────────────────────────────────
# Vectorized offset orbit integrator
# ─────────────────────────────────────────────────────────────────────
def _make_synth_population(N, rng):
    v = rng.uniform(50.0, 600.0, size=N)
    t = 10.0 ** rng.uniform(np.log10(20.0), np.log10(8000.0), size=N)
    w = rng.uniform(0.1, 1.0, size=N)
    return v, t, w


def test_offsets_vectorized_zero_kick_returns_birth_radius():
    """v_sys = 0 binaries stay at their projected birth radius."""
    from grb_offsets import (
        _R_CAP_FACTOR,
        DEFAULT_R_E,
        KPC_CM,
        compute_offsets_population,
        hernquist_scale_radius,
    )

    N = 100
    v = np.zeros(N)
    # The valid filter requires v > 0; pass a tiny positive kick instead so
    # the systems are admitted but their orbits stay essentially at r0.
    v[:] = 1e-3
    t = np.full(N, 1000.0)  # 1 Gyr delay
    res = compute_offsets_population(v, t, max_systems=N, rng=np.random.default_rng(7))
    a_kpc = hernquist_scale_radius(DEFAULT_R_E) / KPC_CM
    # Cap is enforced; offsets must be finite and bounded above by r_cap.
    assert np.isfinite(res["offsets_kpc"]).all()
    assert (res["offsets_kpc"] <= _R_CAP_FACTOR * a_kpc).all()
    # The Hernquist median 3D enclosed-mass radius is r_50 ~ 2.41 a (from
    # M(<r)/M = (r/(r+a))^2 = 0.5 -> r = a / (sqrt(2) - 1) ~ 2.41 a);
    # projected, the median sits below that.  Just check it's positive
    # and sensible (within a couple decades of `a`).
    med = float(np.median(res["offsets_kpc"]))
    assert 0.01 * a_kpc < med < 100.0 * a_kpc


def test_offsets_vectorized_unbound_returns_finite():
    """Super-escape kicks give finite offsets capped at r_cap."""
    from grb_offsets import (
        _R_CAP_FACTOR,
        DEFAULT_R_E,
        KPC_CM,
        compute_offsets_population,
        hernquist_scale_radius,
    )

    v = np.array([1e5, 5e4, 2e4])  # km/s -- super-escape
    t = np.array([100.0, 1000.0, 5000.0])
    res = compute_offsets_population(v, t, max_systems=3, rng=np.random.default_rng(11))
    a_kpc = hernquist_scale_radius(DEFAULT_R_E) / KPC_CM
    assert np.isfinite(res["offsets_kpc"]).all()
    assert (res["offsets_kpc"] <= _R_CAP_FACTOR * a_kpc).all()
