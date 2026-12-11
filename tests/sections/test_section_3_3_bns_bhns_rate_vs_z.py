"""Section 3.3 of grb_main.ipynb: BNS and BHNS R(z) per class, two panels.

Source-level checks on the cell: star formation starts at z = 14 (Levina et
al. 2026, v2, Secs. II.1 and IV.1.1), the BHNS spin grid stays inside the
Foucart et al. (2018) calibration range chi in [-0.5, 0.9] (arXiv:1807.00011,
Sec. 3), the fiducial line is ``A_BH_FID``, every quoted rate is unsmoothed,
and the misalignment factor touches only the two BHNS GRB classes.
"""

from __future__ import annotations

import ast
import json
import os
import re

from grb_classification import A_BH_FID

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NB_PATH = os.path.join(_REPO_ROOT, "grb_main.ipynb")


def _cell_7():
    with open(_NB_PATH) as fh:
        nb = json.load(fh)
    cells = [
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "rates_09_bns_bhns_vs_z_two_panel" in "".join(c["source"])
    ]
    assert len(cells) == 1, f"expected one Section 3.3 code cell, found {len(cells)}"
    return cells[0]


def test_star_formation_starts_at_z14():
    src = _cell_7()
    assert "max_redshift=Z_FIRST_SF_LEVINA26" in src
    assert "z_first_SF=Z_FIRST_SF_LEVINA26" in src
    assert "cosmology=COSMOLOGY" in src


def test_spin_grid_inside_foucart_calibration_range():
    m = re.search(r"^_spin_grid\s*=\s*(\[[^\]]*\])", _cell_7(), re.M)
    assert m, "_spin_grid literal not found"
    grid = ast.literal_eval(m.group(1))
    assert all(-0.5 <= a <= 0.9 for a in grid), grid
    assert A_BH_FID in grid, (A_BH_FID, grid)


def test_fiducial_line_is_a_bh_fid():
    assert "[A_BH_FID]" in _cell_7()


def test_quoted_rates_are_unsmoothed():
    src = _cell_7()
    n_rate = src.count("compute_merger_rate(")
    n_raw = src.count("smooth_sigma=0)")
    assert n_rate >= 4 and n_raw == n_rate, (n_rate, n_raw)


def test_misalignment_applied_to_grb_classes_only():
    src = _cell_7()
    assert src.count("apply_bhns_misalignment(") == 1
    assert "_R_bhns_all = compute_merger_rate(" in src
