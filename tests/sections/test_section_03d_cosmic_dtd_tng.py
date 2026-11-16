"""Section 3d: sbGRB cosmic-Z delay times across the TNG50/100/300 tables.

Source-level checks on the cell, and data-bound checks that pin the weights,
indices and curve ratios the caption quotes.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")
_DATA = os.path.join(_REPO_ROOT, "data")
_BOXES = ("TNG50-1", "TNG100-1", "TNG300-1")


def _section_cells():
    with open(_NB_PATH) as fh:
        cells = json.load(fh)["cells"]
    i = next(k for k, c in enumerate(cells) if "".join(c["source"]).startswith("## 3d."))
    code, caption = cells[i + 1], cells[i + 2]
    assert code["cell_type"] == "code"
    assert "".join(caption["source"]).startswith("**Figure 3d.**")
    return "".join(code["source"]), "".join(caption["source"])


@pytest.mark.unit
def test_section_3d_cell_keeps_the_3c_conventions():
    src, _ = _section_cells()
    assert "TNG_BOXES_3d = ('TNG50-1', 'TNG100-1', 'TNG300-1')" in src
    assert "KDE_BW_DEX_3d = 0.04" in src
    assert "T_LO_3d, T_HI_3d = 3.0, 14100.0" in src
    assert "cold_stable_ns_mask" in src, "reloaded masses must reapply the cut"
    assert "load_bns(" in src, "the section loads its own data"
    assert "cosmic_z_weights" in src
    assert "powerlaw_index_from_dpdt_peak" in src
    assert "_t_3c" not in src and "_F_3c" not in src, "no state borrowed from 3c"
    for ext in ("png", "pdf"):
        assert f"plots/delay_time_sbgrb_tng_sweep.{ext}" in src


@pytest.mark.unit
def test_section_3d_text_has_no_dashes():
    src, caption = _section_cells()
    for text in (src, caption):
        assert "–" not in text and "—" not in text


def _load(suffix):
    from grb_classify import classify_bns_2024
    from grb_io import filter_systems, load_bns
    from grb_physics import M_TOV, cold_stable_ns_mask

    path = os.path.join(_DATA, f"COMPASCompactOutput_BNS_{suffix}.h5")
    if not os.path.exists(path):
        pytest.skip(f"missing {path}")
    b = load_bns(path, expected_model=suffix)
    b = filter_systems(b, cold_stable_ns_mask(b["m1"], b["m2"], m_tov=M_TOV))
    m = classify_bns_2024(b["m1"], b["m2"], m_tov=M_TOV)["sbGRB + blue KN"]
    return b["delay_time"][m], b["weights"][m], b["metallicity"][m]


def _shares():
    from grb_io import (
        DEFAULT_BHNS_PATH,
        DEFAULT_BNS_PATH,
        METALLICITY_GRID,
        verify_shared_metallicity_prior,
    )
    from grb_rates import cosmic_sf_mass_fraction_per_grid_point

    grid = METALLICITY_GRID[np.concatenate(([True], np.diff(METALLICITY_GRID) != 0))]
    rng = verify_shared_metallicity_prior(DEFAULT_BNS_PATH, DEFAULT_BHNS_PATH)
    return grid, {b: cosmic_sf_mass_fraction_per_grid_point(grid, rng, tng_box=b) for b in _BOXES}


def _curve_and_fit(t, w):
    from grb_plot_style import weighted_kde_per_dex
    from grb_rates import powerlaw_index_from_dpdt_peak

    x, d = weighted_kde_per_dex(t, w, 3.0, 14100.0, 0.04)
    return x, d, powerlaw_index_from_dpdt_peak(t, w, x, d, 14100.0)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3d_shares_order_with_the_table():
    if not os.path.isdir(_DATA):
        pytest.skip("no data/")
    grid, F = _shares()
    mean_logZ = [float((F[b] * np.log10(grid)).sum()) for b in _BOXES]
    assert mean_logZ == pytest.approx([-1.876, -1.947, -1.989], abs=0.001)
    assert [F[b][-1] for b in _BOXES] == pytest.approx([0.269, 0.217, 0.167], abs=0.001)
    assert [F[b][0] for b in _BOXES] == pytest.approx([0.0022, 0.0059, 0.0132], abs=0.0001)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3d_model_a_indices_and_ratios_match_the_caption():
    from grb_rates import cosmic_z_weights

    t, w, Z = _load("A")
    grid, F = _shares()
    fits = {b: _curve_and_fit(t, cosmic_z_weights(w, Z, grid, F[b])) for b in _BOXES}
    assert [fits[b][2]["alpha"] for b in _BOXES] == pytest.approx(
        [-1.117, -1.130, -1.134], abs=0.001
    )
    x, ref = fits["TNG100-1"][0], fits["TNG100-1"][1]
    i_peak = np.argmin(np.abs(x - 43.0))
    assert fits["TNG50-1"][1][i_peak] / ref[i_peak] == pytest.approx(0.930, abs=0.002)
    assert fits["TNG300-1"][1][i_peak] / ref[i_peak] == pytest.approx(1.032, abs=0.002)


@pytest.mark.requires_data
@pytest.mark.slow
def test_section_3d_largest_index_spreads_are_g_and_f():
    """Spreads are keyed by paper-II letter, the labels the caption uses."""
    from grb_io import ALL_MODEL_SUFFIXES, BROEKGAARDEN22_PAPER_II_LETTERS
    from grb_rates import cosmic_z_weights

    grid, F = _shares()
    spread = {}
    for s in ALL_MODEL_SUFFIXES:
        t, w, Z = _load(s)
        if t.size < 100:  # E, not summarised
            continue
        a = [_curve_and_fit(t, cosmic_z_weights(w, Z, grid, F[b]))[2]["alpha"] for b in _BOXES]
        spread[BROEKGAARDEN22_PAPER_II_LETTERS.get(s, s)] = np.ptp(a)
    assert len(spread) == 19
    ordered = sorted(spread, key=spread.get, reverse=True)
    assert ordered[:2] == ["F", "G"]
    assert spread["F"] == pytest.approx(0.165, abs=0.002)
    assert spread["G"] == pytest.approx(0.085, abs=0.002)
    assert np.median(list(spread.values())) == pytest.approx(0.017, abs=0.002)
