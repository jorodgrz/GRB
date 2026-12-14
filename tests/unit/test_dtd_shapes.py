"""Broken power law and flexible delay-time fits, on samples with a known shape."""

import numpy as np
import pytest

from grb_delay_times import (
    KHADKIKAR_2026_NODES_MYR,
    broken_powerlaw_mle,
    flexible_dtd_index,
    flexible_dtd_mle,
    powerlaw_index_mle,
)


def _sample(alpha, lo, hi, n, rng):
    q, u = alpha + 1.0, rng.random(n)
    return (lo**q + u * (hi**q - lo**q)) ** (1.0 / q)


def _broken(early, late, t_break, lo, hi, n, rng):
    """Draws from a continuous broken power law, importance sampled from t^-1.2."""
    t = _sample(-1.2, lo, hi, n, rng)
    shape = np.where(t < t_break, (t / t_break) ** early, (t / t_break) ** late)
    return t, shape / t**-1.2


def test_broken_powerlaw_recovers_known_slopes_and_break_with_weights():
    t, w = _broken(-0.9, -1.5, 1000.0, 100.0, 14100.0, 200_000, np.random.default_rng(1))
    b = broken_powerlaw_mle(t, w, 100.0, 14100.0)
    assert b["alpha_early"] == pytest.approx(-0.9, abs=0.02)
    assert b["alpha_late"] == pytest.approx(-1.5, abs=0.03)
    assert b["t_break"] == pytest.approx(1000.0, rel=0.08)
    assert b["ks"] < 0.005 < 0.02 < b["ks_single"]


def test_broken_powerlaw_height_gives_unit_area():
    t, w = _broken(-0.9, -1.5, 1000.0, 100.0, 14100.0, 50_000, np.random.default_rng(2))
    b = broken_powerlaw_mle(t, w, 100.0, 14100.0)
    x = np.geomspace(100.0, 14100.0, 20_001)
    late = np.where(x < b["t_break"], b["alpha_early"], b["alpha_late"])
    y = b["height_at_break"] * (x / b["t_break"]) ** late
    assert np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) == pytest.approx(1.0, abs=1e-4)


def test_broken_powerlaw_finds_no_gain_on_a_single_one():
    t = _sample(-1.2, 100.0, 14100.0, 100_000, np.random.default_rng(3))
    b = broken_powerlaw_mle(t, np.ones_like(t), 100.0, 14100.0)
    assert b["ks_single"] < 0.005 and b["ks"] < 0.005


def test_broken_powerlaw_rejects_a_bad_window():
    with pytest.raises(ValueError, match="t_lo < t_hi"):
        broken_powerlaw_mle(np.ones(5), np.ones(5), 10.0, 1.0)


def test_flexible_index_is_the_power_law_where_there_is_one():
    t = _sample(-1.3, 33.0, 13800.0, 200_000, np.random.default_rng(4))
    w = np.ones_like(t)
    slope = flexible_dtd_index(t, w, 136.0, 11400.0)
    assert slope == pytest.approx(-1.3, abs=0.02)
    assert slope == pytest.approx(powerlaw_index_mle(t, w, 136.0, 11400.0)[0], abs=0.02)


def test_flexible_fit_follows_a_bend_no_power_law_can():
    t, w = _broken(-0.5, -2.0, 776.0, 33.0, 13800.0, 200_000, np.random.default_rng(5))
    h = flexible_dtd_mle(t, w)
    slope = np.diff(h) / np.diff(np.log(KHADKIKAR_2026_NODES_MYR))
    assert slope[1:4] == pytest.approx(-0.5, abs=0.05)
    assert slope[5:7] == pytest.approx(-2.0, abs=0.1)


def test_khadkikar_nodes_are_the_published_ones():
    """Khadkikar et al. (2026, Sec. 2.4): 33 and 80 Myr, seven uniform in log t from 184 Myr
    to 13.8 Gyr; their 1 Myr node is left out."""
    n = KHADKIKAR_2026_NODES_MYR
    assert n[:3] == pytest.approx([33.0, 80.0, 184.0]) and n[-1] == pytest.approx(13800.0)
    assert n.size == 9
    assert np.diff(np.log10(n[2:])) == pytest.approx(np.log10(13800.0 / 184.0) / 6.0)
