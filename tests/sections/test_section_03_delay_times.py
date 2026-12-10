"""Section 3 of grb_main.ipynb: delay-time distributions by GRB class.

The figure draws weighted Gaussian KDEs in log10 t (dp/dlog10 t,
Broekgaarden et al. 2021 Fig. 7 convention).  These tests pin the sbGRB
curve against the 3c estimator on Model A and check the cell keeps the
KDE path and the unbinned power-law index.
"""

from __future__ import annotations

import numpy as np
import pytest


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
    from grb_classify import classify_bns
    from grb_io import filter_systems, load_bns
    from grb_physics import M_TOV, cold_stable_ns_mask
    from grb_plot_style import weighted_kde_direct_per_dex, weighted_kde_per_dex
    from grb_rates import powerlaw_index_mle

    b = load_bns(bns_a_path, expected_model="A")
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    t, w = b["delay_time"][m], b["weights"][m]
    x, d = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    dx = np.log10(x[1] / x[0])
    assert d.sum() * dx == pytest.approx(1.0, rel=1e-12)
    assert x[np.argmax(d)] == pytest.approx(43.8, abs=0.1)
    assert x[np.argmax(d / x)] == pytest.approx(41.9, abs=0.1), "the 3c caption's peak"
    sub = np.arange(0, x.size, 100)
    ex = weighted_kde_direct_per_dex(t, w, x[sub], 3.0, 14100.0, 0.04)
    ok = ex > 1e-3 * ex.max()
    assert np.abs(d[sub][ok] / ex[ok] - 1.0).max() < 0.001
    assert powerlaw_index_mle(t, w, 100.0, 1e4)[0] == pytest.approx(-1.22, abs=0.005)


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
