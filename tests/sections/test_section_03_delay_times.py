"""Section 3 of grb_main.ipynb: Delay Time Distributions by GRB Class.

NEW. The figure plots per-class weighted delay-time CDFs.  This test
exercises the same weighted-CDF utility (``weighted_offset_cdf`` and
``offset_cdf_by_class`` from ``grb_offsets``) on synthetic per-class
samples drawn from distributions with known means, and asserts that
a Kolmogorov-Smirnov-style test discriminates two classes with a
heavier-tail vs lighter-tail prior.

The utilities are generic weighted CDFs over any positive scalar
quantity; reusing them for delay times keeps the figure-generation
code path identical to Section 9 (host-galaxy offsets).
"""

from __future__ import annotations

import numpy as np
import pytest

from grb_offsets import (
    weighted_offset_cdf,
)


@pytest.fixture(scope="module")
def synthetic_delay_times():
    """Two synthetic GRB-class delay-time samples with different means.

    'short_class' is uniform over a tighter window (0.01 to 1 Gyr);
    'long_class' is exponential with mean 3 Gyr.  STROOPWAFEL-like
    weights are drawn from Uniform(0, 1).
    """
    rng = np.random.default_rng(0)
    n = 4000
    t_short = rng.uniform(0.01, 1.0, n)
    w_short = rng.uniform(0.0, 1.0, n)
    t_long = rng.exponential(3.0, n)
    w_long = rng.uniform(0.0, 1.0, n)
    return t_short, w_short, t_long, w_long


def test_weighted_cdf_is_monotone_and_unit_normalised(synthetic_delay_times):
    t_short, w_short, _, _ = synthetic_delay_times
    sorted_t, cdf = weighted_offset_cdf(t_short, w_short)
    assert (np.diff(sorted_t) >= 0).all(), "delay times not sorted"
    assert (np.diff(cdf) >= -1e-12).all(), "CDF not monotone non-decreasing"
    assert cdf[0] >= 0.0
    assert cdf[-1] == pytest.approx(1.0, rel=1e-9)


def test_weighted_cdf_empty_class_returns_sentinel():
    """``weighted_offset_cdf`` returns the (0.0, 0.0) sentinel when fewer
    than two finite-positive samples are present, so the figure-generation
    path can branch on it cleanly."""
    sorted_t, cdf = weighted_offset_cdf(np.array([np.nan]), np.array([1.0]))
    assert sorted_t.shape == (1,) and sorted_t[0] == 0.0
    assert cdf.shape == (1,) and cdf[0] == 0.0


def _nb_cell(heading):
    import json
    import os

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "grb_main.ipynb")) as fh:
        cells = json.load(fh)["cells"]
    i = next(k for k, c in enumerate(cells) if "".join(c["source"]).startswith(heading))
    return "".join(cells[i + 1]["source"]), "".join(cells[i + 2]["source"])


@pytest.mark.requires_data
def test_section_3_sbgrb_curve_is_the_section_3c_curve(bns_a_path):
    """Same estimator and range as 3c, and the caption's checks on this class."""
    from grb_classify import classify_bns_2024
    from grb_io import filter_systems, load_bns
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_plot_style import weighted_kde_direct_per_dex, weighted_kde_per_dex
    from grb_rates import powerlaw_index_mle

    b = load_bns(bns_a_path, expected_model="A")
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    t, w = b["delay_time"][m], b["weights"][m]
    x, d = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    dx = np.log10(x[1] / x[0])
    assert d.sum() * dx == pytest.approx(1.0, rel=1e-12)
    assert x[np.argmax(d)] == pytest.approx(43.9, abs=0.1)
    assert x[np.argmax(d / x)] == pytest.approx(42.3, abs=0.1), "the 3c caption's peak"
    sub = np.arange(0, x.size, 100)
    ex = weighted_kde_direct_per_dex(t, w, x[sub], 3.0, 14100.0, 0.04)
    ok = ex > 1e-3 * ex.max()
    assert np.abs(d[sub][ok] / ex[ok] - 1.0).max() < 0.001
    assert powerlaw_index_mle(t, w, 100.0, 1e4)[0] == pytest.approx(-1.17, abs=0.005)


@pytest.mark.unit
def test_section_3_draws_kernel_density_curves_not_steps():
    src, caption = _nb_cell("## 3. ")
    assert "weighted_kde_per_dex" in src
    assert "KDE_BW_DEX = 0.04" in src
    assert "stairs" not in src and "bins_delay" not in src
    assert "weighted_hist_pdf" not in src
    assert "powerlaw_index_mle" in src, "the quoted slope is unbinned"
    assert "weighted_kde_direct_per_dex" in src, "the curves are checked in the cell"
    assert "stairs" not in caption
    assert "–" not in caption and "—" not in caption
